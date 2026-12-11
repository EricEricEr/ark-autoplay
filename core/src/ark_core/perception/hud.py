"""hud：720p（1280×720）战斗 HUD 轻量识别（目标生命/漏怪、费用 DP、3 星状态、暂停/倍速）。

设计原则：
1. 纯 `numpy` + `PIL` / `cv2` 轻量级实现，不依赖重型外部 OCR 或 MAA 资源目录；
2. 统一将任意 16:9 输入帧归一化至 `1280×720` RGB 基线做 ROI 裁剪与识别；
3. 严守严格 3 星无漏判定口径：局内一旦检测到防卫点扣血红字胶囊 `-1` 或红色防卫点图标
   （`leak_detected`），累积锁定本局漏怪标记；结算页仅在 3 颗星全亮（`third_star_cyan_ratio`
   达标或 3 星亮区命中）且全程未漏怪时返回 `three_star_confirmed=True`；
4. 所有数值读取均附带置信度（`0.0~1.0`），低置信度诚实返回 `None` 而不猜填。
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HUD_WIDTH = 1280
HUD_HEIGHT = 720
SKILL_READY_RECT_MOVE_720P: tuple[int, int, int, int] = (-28, -140, 64, 64)


@dataclass(frozen=True)
class HudRoiConfig:
    """1280×720 战斗 HUD 标准 ROI 配置 `(x, y, width, height)`。"""

    pause_roi: tuple[int, int, int, int] = (1178, 33, 53, 39)
    speed_roi: tuple[int, int, int, int] = (1060, 26, 95, 52)
    # 顶栏击杀计数 `<kills>/<total_kills>` 区域（位于骷髅图标 x=[499..522] 右侧）
    kills_roi: tuple[int, int, int, int] = (528, 15, 117, 27)
    # 顶栏生命数值区域（主 ROI 兼容合成帧，live ROI 裁掉真机左侧 x=[686..724] 蓝盾图标）
    life_roi: tuple[int, int, int, int] = (715, 6, 85, 40)
    life_live_roi: tuple[int, int, int, int] = (732, 15, 63, 29)
    life_shield_probe_roi: tuple[int, int, int, int] = (686, 14, 38, 28)
    # 顶栏防卫点图标与红底白字 `-1` 扣血胶囊区域
    hp_bar_roi: tuple[int, int, int, int] = (400, 0, 650, 60)
    leak_badge_roi: tuple[int, int, int, int] = (680, 0, 260, 42)
    # 右下角部署费用 (DP) 数字与下方回费进度条区域
    cost_marker_roi: tuple[int, int, int, int] = (1150, 480, 80, 80)
    cost_digit_roi: tuple[int, int, int, int] = (1180, 488, 88, 52)
    cost_live_digit_roi: tuple[int, int, int, int] = (1199, 494, 78, 44)
    cost_bar_roi: tuple[int, int, int, int] = (1155, 544, 118, 12)
    # 结算页面星级区域与第 3 颗星青色高亮检测区
    settlement_stars_roi: tuple[int, int, int, int] = (40, 270, 320, 130)
    star_boxes_rel: tuple[tuple[int, int, int, int], ...] = (
        (35, 25, 60, 60),
        (105, 25, 60, 60),
        (175, 25, 60, 60),
    )
    third_star_roi: tuple[int, int, int, int] = (215, 295, 60, 60)
    third_star_cyan_threshold: float = 0.18
    unlit_third_star_cyan_max: float = 0.05
    pause_luminance: int = 235
    pause_min_pixels: int = 180
    leak_badge_red_pixels: int = 40
    leak_badge_white_pixels: int = 8
    ocr_min_confidence: float = 0.45


def normalize_frame_720p(frame: Image.Image | np.ndarray) -> np.ndarray:
    """将 PIL Image 或 RGB numpy 帧统一规整为 `(720, 1280, 3)` uint8 RGB 数组。"""
    if isinstance(frame, Image.Image):
        if frame.size != (HUD_WIDTH, HUD_HEIGHT) or frame.mode != "RGB":
            return np.asarray(
                frame.convert("RGB").resize((HUD_WIDTH, HUD_HEIGHT), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        return np.asarray(frame, dtype=np.uint8)

    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"期望 3 通道图像，收到 shape={arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.shape[0] != HUD_HEIGHT or arr.shape[1] != HUD_WIDTH:
        pil = Image.fromarray(arr, mode="RGB").resize(
            (HUD_WIDTH, HUD_HEIGHT), Image.Resampling.BILINEAR
        )
        return np.asarray(pil, dtype=np.uint8)
    return arr


def _crop_roi(rgb: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(rgb.shape[1], x + w)
    y2 = min(rgb.shape[0], y + h)
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=rgb.dtype)
    return rgb[y1:y2, x1:x2]


def _render_canonical_glyph(mask_rows: tuple[str, ...]) -> np.ndarray:
    """将紧凑位图描述渲染为 16×24 归一化浮点字模。"""
    raw = np.array(
        [[1.0 if ch == "#" else 0.0 for ch in row] for row in mask_rows],
        dtype=np.float32,
    )
    return _normalize_glyph_canvas(raw > 0.5)


def _normalize_glyph_canvas(
    fg_mask: np.ndarray,
    out_w: int = 16,
    out_h: int = 24,
) -> np.ndarray:
    """等比缩放前景字形并居中落入 `out_h × out_w` 画布（保留 `1` 与 `8` 宽高比差异）。"""
    ys, xs = np.nonzero(fg_mask)
    if len(ys) == 0:
        return np.zeros((out_h, out_w), dtype=np.float32)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = fg_mask[y0:y1, x0:x1].astype(np.uint8) * 255

    ch, cw = crop.shape
    target_h = out_h - 2
    scale = target_h / max(float(ch), 1.0)
    target_w = max(2, min(out_w - 2, int(round(cw * scale))))

    pil_crop = Image.fromarray(crop, mode="L").resize(
        (target_w, target_h), Image.Resampling.BILINEAR
    )
    resized = np.asarray(pil_crop, dtype=np.float32) / 255.0
    canvas = np.zeros((out_h, out_w), dtype=np.float32)
    ox = (out_w - target_w) // 2
    oy = (out_h - target_h) // 2
    canvas[oy : oy + target_h, ox : ox + target_w] = resized
    return canvas


def _build_digit_prototypes() -> dict[str, list[np.ndarray]]:
    """构造多风格数字原型库（几何七段/无衬线手绘字模 + PIL 字体渲染）。"""
    # 1) 几何无衬线 / 七段混合字模（保证在无系统字体环境下也能 100% 工作）
    bitmap_specs: dict[str, tuple[str, ...]] = {
        "0": (
            ".######.",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            ".######.",
        ),
        "1": (
            "..##.",
            "####.",
            "..##.",
            "..##.",
            "..##.",
            "..##.",
            "..##.",
            "..##.",
            "..##.",
            "#####",
        ),
        "1_thin": (
            ".##",
            "###",
            ".##",
            ".##",
            ".##",
            ".##",
            ".##",
            ".##",
            ".##",
            ".##",
        ),
        "2": (
            ".######.",
            "##....##",
            "......##",
            ".....##.",
            "....##..",
            "...##...",
            "..##....",
            ".##.....",
            "##......",
            "########",
        ),
        "3": (
            ".######.",
            "##....##",
            "......##",
            ".....##.",
            "..#####.",
            "......##",
            "......##",
            "##....##",
            "##....##",
            ".######.",
        ),
        "4": (
            ".....###",
            "....####",
            "...##.##",
            "..##..##",
            ".##...##",
            "##....##",
            "########",
            "......##",
            "......##",
            "......##",
        ),
        "5": (
            "########",
            "##......",
            "##......",
            "#######.",
            "......##",
            "......##",
            "......##",
            "##....##",
            "##....##",
            ".######.",
        ),
        "6": (
            ".######.",
            "##....##",
            "##......",
            "##......",
            "#######.",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            ".######.",
        ),
        "7": (
            "########",
            "......##",
            ".....##.",
            ".....##.",
            "....##..",
            "....##..",
            "...##...",
            "...##...",
            "..##....",
            "..##....",
        ),
        "8": (
            ".######.",
            "##....##",
            "##....##",
            "##....##",
            ".######.",
            "##....##",
            "##....##",
            "##....##",
            "##....##",
            ".######.",
        ),
        "9": (
            ".######.",
            "##....##",
            "##....##",
            "##....##",
            ".#######",
            "......##",
            "......##",
            "##....##",
            "##....##",
            ".######.",
        ),
    }

    protos: dict[str, list[np.ndarray]] = {str(d): [] for d in range(10)}
    for key, rows in bitmap_specs.items():
        digit = key[0]
        protos[digit].append(_render_canonical_glyph(rows))

    # 2) 尝试渲染常见无衬线矢量字体 + PIL 默认字体以覆盖游戏 UI 抗锯齿字体形态
    fonts: list[ImageFont.ImageFont | ImageFont.FreeTypeFont] = [ImageFont.load_default(size=28)]
    for font_name in ("arial.ttf", "arialbd.ttf", "segoeui.ttf", "segoeuib.ttf", "DejaVuSans.ttf"):
        try:
            fonts.append(ImageFont.truetype(font_name, 28))
        except OSError:
            continue

    for fnt in fonts:
        for d in range(10):
            img = Image.new("L", (40, 48), 0)
            draw = ImageDraw.Draw(img)
            draw.text((6, 4), str(d), fill=255, font=fnt)
            arr = np.asarray(img, dtype=np.uint8) > 96
            if arr.any():
                protos[str(d)].append(_normalize_glyph_canvas(arr))
    return protos


class DigitSegmentOCR:
    """超轻量级连通域切分 + 等比字模相关数字识别器（适用于 HUD 亮色数字）。"""

    def __init__(self, *, min_confidence: float = 0.45) -> None:
        self.min_confidence = float(min_confidence)
        self._protos = _build_digit_prototypes()
        digits_list: list[str] = []
        unit_rows: list[np.ndarray] = []
        bin_rows: list[np.ndarray] = []
        for digit, templates in self._protos.items():
            for tpl in templates:
                flat = tpl.astype(np.float32).reshape(-1)
                t_centered = flat - float(flat.mean())
                t_norm = float(np.linalg.norm(t_centered))
                if t_norm < 1e-6:
                    continue
                digits_list.append(digit)
                unit_rows.append(t_centered / t_norm)
                bin_rows.append((flat > 0.35).astype(np.float32))
        self._proto_digits: tuple[str, ...] = tuple(digits_list)
        self._proto_unit: np.ndarray = (
            np.stack(unit_rows, axis=0) if unit_rows else np.zeros((0, 384), dtype=np.float32)
        )
        self._proto_bin: np.ndarray = (
            np.stack(bin_rows, axis=0) if bin_rows else np.zeros((0, 384), dtype=np.float32)
        )
        self._proto_bin_sum: np.ndarray = self._proto_bin.sum(axis=1)

    @staticmethod
    def _extract_foreground(patch_rgb: np.ndarray) -> np.ndarray:
        """自适应明度/高对比度前景提取（兼容白字/浅青字/珊瑚粉生命字，抑制纯红扣血胶囊底色）。"""
        if patch_rgb.size == 0:
            return np.zeros((0, 0), dtype=bool)
        r = patch_rgb[..., 0].astype(np.float32)
        g = patch_rgb[..., 1].astype(np.float32)
        b = patch_rgb[..., 2].astype(np.float32)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        vmax = np.maximum(np.maximum(r, g), b)
        # 纯饱和暗红扣血胶囊底板（G<65 且 B<65 且 R-G>110）保持低灰度，
        # 而带白度的亮珊瑚粉红生命字（如 RGB=(253,119,119)）、浅青字与白字采用高明度增强。
        pure_red_badge_bg = (r > 150.0) & (g < 65.0) & (b < 65.0) & ((r - g) > 110.0)
        sig = np.where(pure_red_badge_bg, gray, 0.55 * vmax + 0.45 * gray)
        hi = float(np.percentile(sig, 98))
        lo = float(np.percentile(sig, 25))
        if hi - lo < 45.0 or hi < 130.0:
            return np.zeros(sig.shape, dtype=bool)
        thr = max(140.0, lo + 0.58 * (hi - lo))
        return sig >= thr

    @staticmethod
    def _split_wide_box(
        fg: np.ndarray,
        box: tuple[int, int, int, int],
        depth: int = 0,
    ) -> list[tuple[int, int, int, int]]:
        """对双线性缩放或抗锯齿造成的粘连多数字宽框按投影深谷切分。"""
        x0, y0, x1, y1 = box
        bw = x1 - x0
        bh = y1 - y0
        if depth >= 2 or bh < 8 or bw < max(12, int(round(1.12 * bh))):
            return [box]
        sub = fg[y0:y1, x0:x1]
        col_sums = sub.sum(axis=0)
        lo = max(3, int(round(0.26 * bw)))
        hi = min(bw - 3, int(round(0.74 * bw)))
        if hi <= lo:
            return [box]
        valley_rel = int(lo + int(np.argmin(col_sums[lo:hi])))
        if int(col_sums[valley_rel]) > max(3, int(round(0.32 * bh))):
            return [box]
        sx_mid = x0 + valley_rel
        out: list[tuple[int, int, int, int]] = []
        for cx0, cx1 in ((x0, sx_mid), (sx_mid + 1, x1)):
            if cx1 - cx0 < 3:
                return [box]
            c_sub = fg[:, cx0:cx1]
            ys = np.nonzero(c_sub.any(axis=1))[0]
            if len(ys) == 0:
                return [box]
            cy0, cy1 = int(ys.min()), int(ys.max()) + 1
            if (cy1 - cy0) < 6 or int(c_sub[cy0:cy1].sum()) < 6:
                return [box]
            out.extend(DigitSegmentOCR._split_wide_box(fg, (cx0, cy0, cx1, cy1), depth + 1))
        return out

    @staticmethod
    def _segment_columns(fg: np.ndarray) -> list[tuple[int, int, int, int]]:
        """按垂直投影切分独立数字框 `(x0, y0, x1, y1)`（从左到右）。"""
        if fg.size == 0 or not fg.any():
            return []
        col_has = fg.any(axis=0)
        raw_boxes: list[tuple[int, int, int, int]] = []
        in_seg = False
        sx = 0
        for x in range(fg.shape[1]):
            if col_has[x] and not in_seg:
                in_seg = True
                sx = x
            elif not col_has[x] and in_seg:
                in_seg = False
                sub = fg[:, sx:x]
                ys = np.nonzero(sub.any(axis=1))[0]
                if len(ys) > 0:
                    y0, y1 = int(ys.min()), int(ys.max()) + 1
                    if (y1 - y0) >= 6 and int(sub[y0:y1].sum()) >= 6:
                        raw_boxes.append((sx, y0, x, y1))
        if in_seg:
            sub = fg[:, sx:]
            ys = np.nonzero(sub.any(axis=1))[0]
            if len(ys) > 0:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                if (y1 - y0) >= 6 and int(sub[y0:y1].sum()) >= 6:
                    raw_boxes.append((sx, y0, fg.shape[1], y1))
        boxes: list[tuple[int, int, int, int]] = []
        for b in raw_boxes:
            boxes.extend(DigitSegmentOCR._split_wide_box(fg, b))
        # 过滤过小噪点（高度远小于主数字高度一半）
        if len(boxes) > 1:
            max_h = max(b[3] - b[1] for b in boxes)
            boxes = [b for b in boxes if (b[3] - b[1]) >= max(6, int(0.55 * max_h))]
        return boxes

    def _match_digit(self, glyph: np.ndarray) -> tuple[str, float]:
        """将单个归一化 16×24 字形与预计算原型矩阵做向量化零均值 NCC + IoU 综合打分。"""
        if self._proto_unit.shape[0] == 0:
            return "0", 0.0
        g_flat = glyph.astype(np.float32).reshape(-1)
        g_centered = g_flat - float(g_flat.mean())
        g_norm = float(np.linalg.norm(g_centered))
        if g_norm < 1e-6:
            return "0", 0.0
        nccs = (self._proto_unit @ g_centered) / g_norm
        g_bin = (g_flat > 0.35).astype(np.float32)
        inter = self._proto_bin @ g_bin
        union = np.maximum(self._proto_bin_sum + float(g_bin.sum()) - inter, 1.0)
        scores = 0.65 * nccs + 0.35 * (inter / union)
        best_idx = int(np.argmax(scores))
        return (
            self._proto_digits[best_idx],
            float(np.clip(float(scores[best_idx]), 0.0, 1.0)),
        )

    def _recognize_boxes(
        self, fg: np.ndarray, boxes: list[tuple[int, int, int, int]]
    ) -> tuple[int | None, float]:
        if not boxes:
            return None, 0.0
        digits: list[str] = []
        confs: list[float] = []
        for x0, y0, x1, y1 in boxes:
            glyph = _normalize_glyph_canvas(fg[y0:y1, x0:x1])
            ch, conf = self._match_digit(glyph)
            digits.append(ch)
            confs.append(conf)
        mean_conf = float(np.mean(confs))
        if mean_conf < self.min_confidence:
            return None, mean_conf
        return int("".join(digits)), mean_conf

    @staticmethod
    def _slash_score(sub: np.ndarray) -> float:
        """评估连通框是否符合斜杠 `/` 几何特征（右上至左下窄对角线，排除 1/2/7）。"""
        bh, bw = sub.shape
        if bh < 8 or bw < 3:
            return -1.0
        ratio = float(bw) / float(bh)
        if ratio < 0.16 or ratio > 0.95:
            return -1.0
        t_end = max(2, bh // 3)
        b_start = min(bh - 2, bh - max(2, bh // 3))
        top = sub[:t_end, :]
        mid = sub[t_end:b_start, :]
        bot = sub[b_start:, :]
        if not top.any() or not bot.any():
            return -1.0
        _, tx = np.nonzero(top)
        _, bx = np.nonzero(bot)
        cx_top = float(tx.mean())
        cx_bot = float(bx.mean())
        shift = cx_top - cx_bot
        if shift < max(1.6, 0.28 * float(bw)):
            return -1.0

        # 排除数字 7（顶四分之一存在跨度宽且起于左侧的顶横杠）与数字 2（底宽横杠）
        top_q = sub[: max(2, bh // 4), :]
        _, tqx = np.nonzero(top_q)
        if (
            len(tqx) > 0
            and (int(tqx.max()) - int(tqx.min()) + 1) >= max(5, int(round(0.76 * bw)))
            and int(tqx.min()) <= int(0.18 * bw)
        ):
            return -1.0
        bot_q = sub[bh - max(2, bh // 4) :, :]
        _, bqx = np.nonzero(bot_q)
        if (
            len(bqx) > 0
            and (int(bqx.max()) - int(bqx.min()) + 1) >= max(5, int(round(0.76 * bw)))
            and int(bqx.max()) >= int(0.82 * bw)
        ):
            return -1.0

        row_widths = sub.sum(axis=1)
        if float(row_widths.mean()) > max(5.2, 0.64 * float(bw)):
            return -1.0
        if mid.any():
            _, mx = np.nonzero(mid)
            cx_mid = float(mx.mean())
            if not (cx_top >= cx_mid - 0.6 and cx_mid >= cx_bot - 0.6):
                return -1.0
        return shift / max(float(bw), 1.0)

    def recognize_int(self, patch_rgb: np.ndarray) -> tuple[int | None, float]:
        """识别裁剪区域中的非负整数，返回 `(value, confidence)`。"""
        fg = self._extract_foreground(patch_rgb)
        boxes = self._segment_columns(fg)
        return self._recognize_boxes(fg, boxes)

    def recognize_slash_pair(self, patch_rgb: np.ndarray) -> tuple[int | None, int | None, float]:
        """识别 `<kills>/<total_kills>` 斜杠整数对并校验 `0 <= kills <= total_kills`。"""
        fg = self._extract_foreground(patch_rgb)
        boxes = self._segment_columns(fg)
        if not boxes:
            return None, None, 0.0

        # 1. 优先在独立中间连通框中定位斜杠 `/`
        if len(boxes) >= 3:
            best_idx = -1
            best_sc = 0.0
            for idx in range(1, len(boxes) - 1):
                x0, y0, x1, y1 = boxes[idx]
                sc = self._slash_score(fg[y0:y1, x0:x1])
                if sc > best_sc:
                    best_sc = sc
                    best_idx = idx
            if best_idx > 0:
                lv, lc = self._recognize_boxes(fg, boxes[:best_idx])
                rv, rc = self._recognize_boxes(fg, boxes[best_idx + 1 :])
                conf = 0.5 * (lc + rc)
                if lv is not None and rv is not None and 0 <= lv <= rv:
                    return lv, rv, conf
                return None, None, conf

        # 2. 粘连兜底：在宽连通框内部搜索列投影谷底切开斜杠与相邻数字
        col_sums = fg.sum(axis=0)
        ys_all, xs_all = np.nonzero(fg)
        if len(xs_all) < 12:
            return None, None, 0.0
        xmin, xmax = int(xs_all.min()), int(xs_all.max())
        span = xmax - xmin + 1
        if span < 14:
            return None, None, 0.0
        s_lo = xmin + max(3, int(round(0.22 * span)))
        s_hi = xmin + min(span - 4, int(round(0.78 * span)))
        best_pair: tuple[int, int, float] | None = None
        for win_w in (6, 8, 10):
            for sx in range(s_lo, max(s_lo, s_hi - win_w + 1)):
                ex = min(xmax, sx + win_w)
                sub = fg[:, sx:ex]
                ys_s = np.nonzero(sub.any(axis=1))[0]
                if len(ys_s) == 0:
                    continue
                sc = self._slash_score(sub[int(ys_s.min()) : int(ys_s.max()) + 1, :])
                if sc <= 0.0:
                    continue
                if int(col_sums[max(xmin, sx - 1)]) > 6 and int(col_sums[ex]) > 6:
                    continue
                fg_l = fg[:, :sx]
                fg_r = fg[:, ex:]
                b_l = self._segment_columns(fg_l)
                b_r = self._segment_columns(fg_r)
                if not b_l or not b_r:
                    continue
                lv, lc = self._recognize_boxes(fg_l, b_l)
                rv, rc = self._recognize_boxes(fg_r, b_r)
                conf = 0.5 * (lc + rc)
                if lv is not None and rv is not None and 0 <= lv <= rv:
                    if best_pair is None or conf > best_pair[2]:
                        best_pair = (lv, rv, conf)
        if best_pair is not None:
            return best_pair
        return None, None, 0.0


@dataclass
class HudObservation:
    """单帧 720p 战斗 HUD 轻量识别输出。"""

    in_battle: bool
    paused: bool
    speed_2x: bool | None
    life: int | None
    life_confidence: float
    leak_detected: bool
    frame_leak_detected: bool
    leak_badge_pixels: int
    cost: int | None
    cost_progress: float
    cost_confidence: float
    settlement_detected: bool
    stars: int | None
    three_star_confirmed: bool
    third_star_cyan_ratio: float
    latency_ms: float
    details: dict[str, Any] = field(default_factory=dict)
    kills: int | None = None
    total_kills: int | None = None
    kills_confidence: float = 0.0


def detect_top_leak_badge(
    rgb_720p: np.ndarray,
    roi: tuple[int, int, int, int],
    *,
    min_red_pixels: int = 40,
    min_white_pixels: int = 8,
) -> tuple[bool, int]:
    """检测 720p 局内顶栏防卫点旁红色扣血胶囊气泡（紧凑红底包裹内嵌白字 `-1`）。"""
    patch = _crop_roi(rgb_720p, roi)
    if patch.size == 0:
        return False, 0
    p = patch.astype(np.int32)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    red_mask = (r > 155) & (g < 45) & (b < 45) & ((r - g) > 110)
    red_px = int(red_mask.sum())
    if red_px < min_red_pixels:
        return False, red_px

    white_mask = (r > 210) & (g > 210) & (b > 210)
    if int(white_mask.sum()) < min_white_pixels:
        return False, red_px

    # 结构约束：白色 `-1` 字形必须被同一红色胶囊在水平与垂直两侧同时包裹，
    # 杜绝左侧白色生命数字 + 右侧远端红色屋顶/地形异地拼凑造成的伪阳性（如 2-7）。
    red_i = red_mask.astype(np.int32)
    row_csum = np.pad(red_i, ((0, 0), (1, 0)), mode="constant").cumsum(axis=1)
    col_csum = np.pad(red_i, ((1, 0), (0, 0)), mode="constant").cumsum(axis=0)
    ph, pw = red_mask.shape
    xs = np.arange(pw)
    ys = np.arange(ph)
    left_red = row_csum[:, xs] - row_csum[:, np.maximum(0, xs - 22)]
    right_red = row_csum[:, np.minimum(pw, xs + 23)] - row_csum[:, xs + 1]
    up_red = col_csum[ys, :] - col_csum[np.maximum(0, ys - 14), :]
    down_red = col_csum[np.minimum(ph, ys + 15), :] - col_csum[ys + 1, :]

    enclosed_white = (
        white_mask & (left_red >= 2) & (right_red >= 2) & (up_red >= 1) & (down_red >= 1)
    )
    enclosed_cnt = int(enclosed_white.sum())
    hit = red_px >= min_red_pixels and enclosed_cnt >= min_white_pixels
    return hit, red_px


def compute_third_star_cyan_ratio(
    rgb_720p: np.ndarray,
    roi: tuple[int, int, int, int],
) -> float:
    """计算 720p 结算页第 3 颗星区域青色高亮像素占比。"""
    patch = _crop_roi(rgb_720p, roi)
    if patch.size == 0:
        return 0.0
    p = patch.astype(np.int32)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    cyan = (b > 170) & (g > 150) & ((b - r) > 45)
    return float(cyan.mean())


def count_lit_settlement_stars(
    rgb_720p: np.ndarray,
    cfg: HudRoiConfig,
) -> tuple[bool, int | None, float]:
    """统计结算星级区域点亮星数（支持青色与金色亮星）。"""
    panel = _crop_roi(rgb_720p, cfg.settlement_stars_roi)
    third_cyan = compute_third_star_cyan_ratio(rgb_720p, cfg.third_star_roi)
    if panel.size == 0:
        return False, None, third_cyan

    lit_count = 0
    ratios: list[float] = []
    for rel_x, rel_y, bw, bh in cfg.star_boxes_rel:
        sub = panel[rel_y : rel_y + bh, rel_x : rel_x + bw]
        if sub.size == 0:
            ratios.append(0.0)
            continue
        p = sub.astype(np.int32)
        r, g, b = p[..., 0], p[..., 1], p[..., 2]
        cyan = (b > 170) & (g > 150) & ((b - r) > 45)
        gold = (r > 180) & (g > 140) & (b < 130)
        ratio = float(np.logical_or(cyan, gold).mean())
        ratios.append(ratio)
        if ratio >= cfg.third_star_cyan_threshold:
            lit_count += 1

    # 对齐第 3 颗星专用 ROI 兜底
    if (
        third_cyan >= cfg.third_star_cyan_threshold
        and lit_count < 3
        and ratios
        and ratios[0] >= 0.12
    ):
        lit_count = 3

    if lit_count == 0 and third_cyan < cfg.unlit_third_star_cyan_max:
        return False, None, third_cyan
    return True, lit_count, third_cyan


class HudRecognizer:
    """720p 战斗 HUD 轻量识别器（支持单帧及跨帧累积漏怪状态跟踪）。"""

    def __init__(self, config: HudRoiConfig | None = None) -> None:
        self.config = config or HudRoiConfig()
        self.ocr = DigitSegmentOCR(min_confidence=self.config.ocr_min_confidence)
        self.leak_detected: bool = False
        self.life_drop_confirmed: bool = False
        self._hp_red_baseline: float | None = None
        self._badge_red_baseline: float | None = None
        self._banner_pulse_streak: int = 0
        self._banner_latched_by_pulse: bool = False
        self._initial_steady_life: int | None = None
        self._init_life_cand: int | None = None
        self._init_life_streak: int = 0
        self._life_drop_cand: int | None = None
        self._life_drop_streak: int = 0

    def reset(self) -> None:
        """重置跨帧累积漏怪标记与顶栏背景红基线（新对局开始时调用）。"""
        self.leak_detected = False
        self.life_drop_confirmed = False
        self._hp_red_baseline = None
        self._badge_red_baseline = None
        self._banner_pulse_streak = 0
        self._banner_latched_by_pulse = False
        self._initial_steady_life = None
        self._init_life_cand = None
        self._init_life_streak = 0
        self._life_drop_cand = None
        self._life_drop_streak = 0

    def _detect_pause(self, rgb: np.ndarray) -> tuple[bool, int, bool]:
        """检测右上角暂停/继续按钮是否存在及形态（双竖线 `||` 进行中 vs 实心三角 `▶` 已暂停）。"""
        patch = _crop_roi(rgb, self.config.pause_roi)
        if patch.size == 0:
            return False, 0, False
        lum = (
            0.299 * patch[..., 0].astype(np.float32)
            + 0.587 * patch[..., 1].astype(np.float32)
            + 0.114 * patch[..., 2].astype(np.float32)
        )
        bright_mask = lum > self.config.pause_luminance
        bright_px = int(bright_mask.sum())
        hit = bright_px >= self.config.pause_min_pixels
        if not hit:
            return False, bright_px, False

        # 区分双竖线 `||`（中心存在明显暗色竖缝）与实心三角 `▶`（中心像素高亮连续填充）
        shape_mask = lum > min(float(self.config.pause_luminance), 200.0)
        col_counts = shape_mask.sum(axis=0)
        active_cols = np.flatnonzero(col_counts >= 4)
        if active_cols.size < 8:
            return True, bright_px, False
        x_left = int(active_cols[0])
        x_right = int(active_cols[-1])
        span = x_right - x_left + 1
        if span < 8:
            return True, bright_px, False

        mid_f = 0.5 * float(x_left + x_right)
        half_band = max(1, int(round(0.09 * float(span))))
        c1 = max(x_left + 1, int(round(mid_f)) - half_band)
        c2 = min(x_right, int(round(mid_f)) + half_band + 1)
        if c2 <= c1:
            return True, bright_px, False

        mid_band = col_counts[c1:c2]
        left_wing = col_counts[x_left:c1]
        right_wing = col_counts[c2 : x_right + 1]
        left_peak = int(left_wing.max()) if left_wing.size > 0 else 0
        right_peak = int(right_wing.max()) if right_wing.size > 0 else 0
        max_peak = max(int(col_counts[x_left : x_right + 1].max()), 1)
        mid_min = int(mid_band.min())
        mid_mean = float(mid_band.mean())

        # 双竖线 `||`：左右双峰均高且中央竖缝暗色低谷
        if left_peak >= 8 and right_peak >= 8 and mid_min <= int(0.22 * min(left_peak, right_peak)):
            return True, bright_px, False

        # 实心三角 `▶`：中央无竖缝、连续高亮填充，且左翼厚于右尖端
        left_half = col_counts[x_left : int(round(mid_f)) + 1]
        right_half = col_counts[int(round(mid_f)) : x_right + 1]
        left_mean = float(left_half.mean()) if left_half.size > 0 else 0.0
        right_mean = float(right_half.mean()) if right_half.size > 0 else 0.0
        is_triangle_paused = bool(
            mid_min >= max(4, int(0.25 * max_peak))
            and mid_mean >= 0.35 * float(max_peak)
            and left_mean >= 0.85 * right_mean
        )
        return True, bright_px, is_triangle_paused

    def recognize_slash_pair(self, patch_rgb: np.ndarray) -> tuple[int | None, int | None, float]:
        """识别裁剪区域中的 `<kills>/<total_kills>` 整数对。"""
        return self.ocr.recognize_slash_pair(patch_rgb)

    def _recognize_cost_roi_clamped(
        self,
        rgb: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        max_valid_dp: int = 99,
    ) -> tuple[int | None, float]:
        """识别 DP 裁剪框并硬拒超物理上限（>99）的三位数伪前导误识（如 ``516~529``）。"""
        val, conf = self.ocr.recognize_int(_crop_roi(rgb, roi))
        if val is not None and 0 <= int(val) <= max_valid_dp:
            return int(val), conf
        # 若误把左侧 DP 徽标残留切作第 3 位前导数字（100..999），尝试收紧左边界裁除 ~26% 重读
        rx, ry, rw, rh = roi
        if val is not None and int(val) > max_valid_dp and rw >= 32:
            trim = max(8, int(round(0.26 * float(rw))))
            tight_roi = (rx + trim, ry, rw - trim, rh)
            val_t, conf_t = self.ocr.recognize_int(_crop_roi(rgb, tight_roi))
            if val_t is not None and 0 <= int(val_t) <= max_valid_dp:
                return int(val_t), conf_t
        return None, 0.0

    def _recognize_cost_adaptive(self, rgb: np.ndarray) -> tuple[int | None, float]:
        """兼容合成测试图 `cost_digit_roi` 与真机裁除左侧 DP 图标后的 `cost_live_digit_roi`。"""
        cfg = self.config
        if cfg.cost_digit_roi == (1180, 488, 88, 52):
            # 真机右下角在 y=[488..493] 存在水平亮白顶框线，且 x=[1174..1185] 跨界存在 DP 图标
            top_line = rgb[488:494, 1180:1218]
            left_icon = rgb[495:536, 1172:1184]
            has_top_border = (
                top_line.size > 0 and float((top_line.max(axis=-1) > 175).mean()) >= 0.25
            )
            has_left_icon = left_icon.size > 0 and int((left_icon.max(axis=-1) > 165).sum()) >= 18
            if has_top_border or has_left_icon:
                val, conf = self._recognize_cost_roi_clamped(rgb, cfg.cost_live_digit_roi)
                if val is not None:
                    return val, conf
        val_main, conf_main = self._recognize_cost_roi_clamped(rgb, cfg.cost_digit_roi)
        if val_main is not None:
            return val_main, conf_main
        if cfg.cost_live_digit_roi != cfg.cost_digit_roi:
            val_live, conf_live = self._recognize_cost_roi_clamped(rgb, cfg.cost_live_digit_roi)
            if val_live is not None:
                return val_live, conf_live
        return None, 0.0

    def _recognize_life_adaptive(self, rgb: np.ndarray) -> tuple[int | None, float]:
        """按 `life_roi` 宽度比例通用裁除左侧盾标，兼容任意缩放/自定义 ROI 与合成图。"""
        cfg = self.config
        lx, ly, lw, lh = cfg.life_roi
        if lw <= 0 or lh <= 0:
            return None, 0.0

        # 按 life_roi 宽高比例通用推导左侧盾牌图标探测区与右侧纯数字区（零字面量坐标硬编码）
        probe_roi = (
            max(0, int(round(lx - 0.34 * lw))),
            max(0, int(round(ly + 0.20 * lh))),
            max(8, int(round(0.45 * lw))),
            max(8, int(round(0.70 * lh))),
        )
        prop_trimmed_roi = (
            lx + int(round(0.20 * lw)),
            ly + int(round(0.225 * lh)),
            max(12, int(round(0.74 * lw))),
            max(10, int(round(0.725 * lh))),
        )
        # 若用户显式配置了不同于 life_roi 且落在其内部的 life_live_roi，亦保留作为次选候选
        trimmed_candidates: list[tuple[int, int, int, int]] = [prop_trimmed_roi]
        if cfg.life_live_roi != cfg.life_roi and cfg.life_live_roi not in trimmed_candidates:
            trimmed_candidates.append(cfg.life_live_roi)

        shield_probe = _crop_roi(rgb, probe_roi)
        min_shield_px = max(8, int(round(0.033 * float(probe_roi[2] * probe_roi[3]))))
        has_shield_icon = (
            shield_probe.size > 0 and int((shield_probe.max(axis=-1) > 130).sum()) >= min_shield_px
        )
        if has_shield_icon:
            for t_roi in trimmed_candidates:
                val, conf = self.ocr.recognize_int(_crop_roi(rgb, t_roi))
                if val is not None:
                    return val, conf

        val_main, conf_main = self.ocr.recognize_int(_crop_roi(rgb, cfg.life_roi))
        if val_main is not None:
            return val_main, conf_main
        for t_roi in trimmed_candidates:
            val_live, conf_live = self.ocr.recognize_int(_crop_roi(rgb, t_roi))
            if val_live is not None:
                return val_live, conf_live
        return val_main, conf_main

    def _detect_speed_2x(self, rgb: np.ndarray) -> bool | None:
        patch = _crop_roi(rgb, self.config.speed_roi)
        if patch.size == 0:
            return None
        p = patch.astype(np.int32)
        r, g, b = p[..., 0], p[..., 1], p[..., 2]
        # 1. 兼容合成帧/着色主题的青蓝或暖黄高亮态
        cyan_accent = ((b > 170) & (g > 130) & (r < 120)).mean()
        warm_accent = ((r > 190) & (g > 110) & (b < 90)).mean()
        if cyan_accent > 0.08 or warm_accent > 0.08:
            return True
        # 2. 实机明日方舟原版 1X/2X 均为白字深灰底：
        #    1X 下方为单三角 ▶（列跨度 ~18px、白像素 ~137），
        #    2X 下方为双三角 ▶▶（列跨度 ~30px、白像素 ~256）且左上方数字为 "2"
        ph, pw = patch.shape[:2]
        if ph >= 50 and pw >= 74:
            tri_sub = patch[35:51, 16:74].astype(np.float32).mean(axis=2) > 185.0
            tri_white_px = int(tri_sub.sum())
            tri_col_span = int(tri_sub.any(axis=0).sum())
            if tri_col_span >= 24 and tri_white_px >= 195:
                return True
            if tri_col_span >= 21 and tri_white_px >= 165:
                digit_val, digit_conf = self.ocr.recognize_int(patch[4:31, 14:36])
                if digit_val == 2 and digit_conf >= 0.55:
                    return True
        bright = ((r > 200) & (g > 200) & (b > 200)).mean()
        if bright > 0.03:
            return False
        return None

    def _detect_cost_progress(self, rgb: np.ndarray) -> float:
        bar = _crop_roi(rgb, self.config.cost_bar_roi)
        if bar.size == 0:
            return 0.0
        # 进度条由左侧起亮色填充（白/浅青）
        lum = (
            0.299 * bar[..., 0].astype(np.float32)
            + 0.587 * bar[..., 1].astype(np.float32)
            + 0.114 * bar[..., 2].astype(np.float32)
        )
        col_bright = lum.mean(axis=0) > 165.0
        return float(col_bright.mean())

    def recognize(self, frame: Image.Image | np.ndarray) -> HudObservation:
        """从单帧图像中识别 720p HUD 关键状态（生命/漏怪、费用、3 星结算、暂停/倍速）。"""
        t0 = time.perf_counter()
        rgb = normalize_frame_720p(frame)
        cfg = self.config

        pause_hit, pause_px, pause_triangle = self._detect_pause(rgb)
        cost_val, cost_conf = self._recognize_cost_adaptive(rgb)
        cost_prog = self._detect_cost_progress(rgb)
        life_val, life_conf = self._recognize_life_adaptive(rgb)

        settlement_hit, stars, third_cyan = count_lit_settlement_stars(rgb, cfg)
        has_valid_cost = cost_val is not None and cost_conf >= cfg.ocr_min_confidence
        if pause_hit and has_valid_cost:
            # 战斗 HUD 双重铁证（右上角高亮暂停按钮 + 右下角高置信度 DP 数字）同时成立时，
            # 真实结算页不可能同时具备这两项，强制屏蔽左侧暖黄沙地/地形触发的伪结算星级。
            settlement_hit = False
            stars = None

        # 顶栏漏怪红底白字胶囊脉冲与稳态生命净扣减检测（彻底废除静态单帧 hp_red_px>=90 永久锁死！）
        badge_leak, badge_red_px = detect_top_leak_badge(
            rgb,
            cfg.leak_badge_roi,
            min_red_pixels=cfg.leak_badge_red_pixels,
            min_white_pixels=cfg.leak_badge_white_pixels,
        )
        hp_patch = _crop_roi(rgb, cfg.hp_bar_roi)
        hp_red_px = 0
        if hp_patch.size > 0:
            hp_i = hp_patch.astype(np.int32)
            hp_red_px = int(
                ((hp_i[..., 0] > 165) & (hp_i[..., 1] < 45) & (hp_i[..., 2] < 45)).sum()
            )

        in_battle = bool(not settlement_hit and (pause_hit or has_valid_cost))
        paused = bool(in_battle and pause_hit and pause_triangle)

        frame_leak = False
        if in_battle:
            # 1) 顶栏静态红背景基线建模 + 显著高于静态基线的瞬态红底白字警示横幅脉冲
            if not badge_leak:
                if self._hp_red_baseline is None:
                    self._hp_red_baseline = float(hp_red_px)
                    self._badge_red_baseline = float(badge_red_px)
                else:
                    # 脉冲回落确认：此前数帧出现显著高于静态基线的红底白字横幅脉冲，现回落回基线
                    if 1 <= self._banner_pulse_streak <= 24:
                        self.leak_detected = True
                        self._banner_latched_by_pulse = True
                    self._hp_red_baseline = 0.88 * self._hp_red_baseline + 0.12 * float(hp_red_px)
                    self._badge_red_baseline = 0.88 * float(
                        self._badge_red_baseline or 0.0
                    ) + 0.12 * float(badge_red_px)
                self._banner_pulse_streak = 0
            else:
                # 检出内嵌白字红胶囊：核验是否显著高于本局已建立的静态背景基线
                above_baseline = (
                    self._hp_red_baseline is None
                    or (float(hp_red_px) - self._hp_red_baseline) >= 30.0
                    or (float(badge_red_px) - float(self._badge_red_baseline or 0.0)) >= 25.0
                )
                if above_baseline:
                    self._banner_pulse_streak += 1
                    if self._banner_pulse_streak <= 24:
                        frame_leak = True
                        self.leak_detected = True
                        self._banner_latched_by_pulse = True
                    elif (
                        self._banner_pulse_streak > 24
                        and self._banner_latched_by_pulse
                        and not self.life_drop_confirmed
                    ):
                        # 连续 >24 帧静止不回落属于常驻静态贴图而非瞬态脉冲，解除误锁并纳入基线
                        self.leak_detected = False
                        self._banner_latched_by_pulse = False
                        self._hp_red_baseline = float(hp_red_px)
                        self._badge_red_baseline = float(badge_red_px)

            # 2) 连续 >= 3 帧非暂停稳态确认顶栏 life 较开局初始稳态生命值真实净扣减
            steady_conf_thr = max(float(cfg.ocr_min_confidence), 0.52)
            if (
                not paused
                and life_val is not None
                and int(life_val) >= 0
                and float(life_conf) >= steady_conf_thr
            ):
                lv_i = int(life_val)
                if self._initial_steady_life is None:
                    if lv_i > 0:
                        if self._init_life_cand == lv_i:
                            self._init_life_streak += 1
                        else:
                            self._init_life_cand = lv_i
                            self._init_life_streak = 1
                        if self._init_life_streak >= 2:
                            self._initial_steady_life = lv_i
                elif lv_i < self._initial_steady_life:
                    self._life_drop_streak += 1
                    self._life_drop_cand = lv_i
                    if self._life_drop_streak >= 3:
                        self.life_drop_confirmed = True
                        self.leak_detected = True
                        frame_leak = True
                else:
                    self._life_drop_streak = 0
                    self._life_drop_cand = None

        kills_val: int | None = None
        total_kills_val: int | None = None
        kills_conf = 0.0
        if in_battle:
            kills_val, total_kills_val, kills_conf = self.recognize_slash_pair(
                _crop_roi(rgb, cfg.kills_roi)
            )

        # 严格 3 星无漏：仅当结算 3 星且全程未漏怪才确认 three_star_confirmed=True
        three_star_confirmed = bool(
            settlement_hit
            and stars == 3
            and third_cyan >= cfg.third_star_cyan_threshold
            and not self.leak_detected
        )
        speed_2x = self._detect_speed_2x(rgb) if in_battle else None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return HudObservation(
            in_battle=in_battle,
            paused=paused,
            speed_2x=speed_2x,
            life=life_val,
            life_confidence=life_conf,
            leak_detected=self.leak_detected or frame_leak,
            frame_leak_detected=frame_leak,
            leak_badge_pixels=badge_red_px,
            cost=cost_val,
            cost_progress=cost_prog,
            cost_confidence=cost_conf,
            settlement_detected=settlement_hit,
            stars=stars,
            three_star_confirmed=three_star_confirmed,
            third_star_cyan_ratio=third_cyan,
            latency_ms=latency_ms,
            details={
                "pause_bright_pixels": pause_px,
                "pause_triangle": pause_triangle,
                "hp_bar_red_pixels": hp_red_px,
                "hp_red_baseline": (
                    round(self._hp_red_baseline, 2) if self._hp_red_baseline is not None else None
                ),
                "life_drop_confirmed": self.life_drop_confirmed,
            },
            kills=kills_val,
            total_kills=total_kills_val,
            kills_confidence=kills_conf,
        )


def _frame_to_rgb_native(frame: Image.Image | np.ndarray) -> np.ndarray:
    """将 PIL Image 或 numpy 帧转为原生分辨率 `(H, W, 3)` uint8 RGB 数组（不做整图缩放）。"""
    if isinstance(frame, Image.Image):
        rgb_img = frame if frame.mode == "RGB" else frame.convert("RGB")
        return np.asarray(rgb_img, dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"期望 3 通道图像，收到 shape={arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


@dataclass(frozen=True)
class SkillReadyResult:
    """干员头顶手动技能就绪（亮黄满 SP 标志）单帧检测结果。"""

    ready: bool
    eligible: bool
    reason: str
    yellow_pixels: int
    yellow_ratio: float
    roi: tuple[int, int, int, int]
    confidence: float


def detect_skill_ready_from_frame(
    frame: Image.Image | np.ndarray,
    tile_xy: tuple[float, float],
    *,
    skill_type: str | None = "MANUAL",
    coord_space: Literal["frame", "720p"] = "frame",
    rect_move_720p: tuple[int, int, int, int] = SKILL_READY_RECT_MOVE_720P,
    min_yellow_ratio: float = 0.025,
    min_yellow_pixels_720p: int = 90,
    left_panel_occluded: bool | None = None,
    in_battle: bool | None = None,
) -> SkillReadyResult:
    """在原生分辨率帧上检测在场手动技能干员头顶满 SP 黄标。

    - 仅当 `skill_type == "MANUAL"`（大小写不敏感）时允许判定为就绪；
    - `coord_space == "720p"` 时将 `tile_xy` 等比映射至当前帧尺寸，否则直接按原生像素坐标；
    - 基于 `SKILL_READY_RECT_MOVE_720P = (-28, -140, 64, 64)` 按 `(W/1280, H/720)` 等比缩放裁剪。
    """
    if str(skill_type or "").strip().upper() != "MANUAL":
        return SkillReadyResult(
            ready=False,
            eligible=False,
            reason="non_manual_skill",
            yellow_pixels=0,
            yellow_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )
    if in_battle is False:
        return SkillReadyResult(
            ready=False,
            eligible=False,
            reason="non_battle_frame",
            yellow_pixels=0,
            yellow_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    rgb = _frame_to_rgb_native(frame)
    h_img, w_img = rgb.shape[:2]
    if h_img <= 0 or w_img <= 0:
        return SkillReadyResult(
            ready=False,
            eligible=False,
            reason="out_of_bounds",
            yellow_pixels=0,
            yellow_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    sx = float(w_img) / float(HUD_WIDTH)
    sy = float(h_img) / float(HUD_HEIGHT)
    ax = float(tile_xy[0]) * sx if coord_space == "720p" else float(tile_xy[0])
    ay = float(tile_xy[1]) * sy if coord_space == "720p" else float(tile_xy[1])

    if ax < 0.0 or ax >= float(w_img) or ay < 0.0 or ay >= float(h_img):
        return SkillReadyResult(
            ready=False,
            eligible=False,
            reason="out_of_bounds",
            yellow_pixels=0,
            yellow_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    if left_panel_occluded is True and ax < 0.36 * float(w_img):
        return SkillReadyResult(
            ready=False,
            eligible=False,
            reason="occluded_left_panel",
            yellow_pixels=0,
            yellow_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    rx, ry, w0, h0 = rect_move_720p
    dx = int(round(rx * sx))
    dy = int(round(ry * sy))
    rw = max(8, int(round(w0 * sx)))
    rh = max(8, int(round(h0 * sy)))

    x1 = int(round(ax)) + dx
    y1 = int(round(ay)) + dy
    x2 = x1 + rw
    y2 = y1 + rh

    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(w_img, x2)
    cy2 = min(h_img, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return SkillReadyResult(
            ready=False,
            eligible=False,
            reason="out_of_bounds",
            yellow_pixels=0,
            yellow_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    roi_box = (cx1, cy1, cx2 - cx1, cy2 - cy1)
    patch = rgb[cy1:cy2, cx1:cx2].astype(np.int32)
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    yellow = (r > 200) & (g > 175) & (b < 85) & ((r - b) > 125) & ((g - b) > 105)
    yellow_pixels = int(yellow.sum())
    area = max(1, roi_box[2] * roi_box[3])
    yellow_ratio = float(yellow_pixels) / float(area)
    min_px = max(20, int(round(min_yellow_pixels_720p * sx * sy)))
    hit = bool(yellow_pixels >= min_px and yellow_ratio >= float(min_yellow_ratio))
    confidence = float(min(1.0, yellow_ratio / 0.06))
    return SkillReadyResult(
        ready=hit,
        eligible=True,
        reason="ok" if hit else "not_ready",
        yellow_pixels=yellow_pixels,
        yellow_ratio=yellow_ratio,
        roi=roi_box,
        confidence=confidence,
    )


@dataclass
class _TrackerState:
    streak: int = 0
    last_seen_s: float | None = None
    last_triggered_s: float | None = None


class SkillReadyTracker:
    """手动技能跨帧去抖与触发冷却跟踪器（防止特效闪烁连点或假阳性）。"""

    def __init__(
        self,
        *,
        confirm_frames: int = 2,
        post_trigger_cooldown_s: float = 1.2,
        stale_reset_s: float = 3.0,
    ) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.post_trigger_cooldown_s = max(0.0, float(post_trigger_cooldown_s))
        self.stale_reset_s = max(0.0, float(stale_reset_s))
        self._states: dict[str, _TrackerState] = {}

    def update(
        self,
        operator_key: str,
        res: SkillReadyResult,
        *,
        now_s: float | None = None,
    ) -> bool:
        """更新单名干员的检测结果，返回经去抖与冷却过滤后的就绪态。"""
        t = time.monotonic() if now_s is None else float(now_s)
        st = self._states.setdefault(operator_key, _TrackerState())

        if st.last_seen_s is not None and (t - st.last_seen_s) > self.stale_reset_s:
            st.streak = 0
        st.last_seen_s = t

        if (
            st.last_triggered_s is not None
            and (t - st.last_triggered_s) < self.post_trigger_cooldown_s
        ):
            st.streak = 0
            return False

        if not res.eligible or not res.ready:
            st.streak = 0
            return False

        st.streak += 1
        return st.streak >= self.confirm_frames

    def mark_triggered(self, operator_key: str, *, now_s: float | None = None) -> None:
        """标记该干员技能已被触发，进入触发后抑振冷却窗口。"""
        t = time.monotonic() if now_s is None else float(now_s)
        st = self._states.setdefault(operator_key, _TrackerState())
        st.streak = 0
        st.last_seen_s = t
        st.last_triggered_s = t

    def reset(self, operator_key: str | None = None) -> None:
        """清空指定干员或全部干员的去抖/冷却状态。"""
        if operator_key is None:
            self._states.clear()
        else:
            self._states.pop(operator_key, None)


class PureVisualHudTracker:
    """跨帧纯视觉 HUD 物理约束滤波跟踪器（零 MAA 心跳依赖）。

    负责：
    1. 锁定单局 ``total_kills``（支持 ``expected_total_kills`` 静态初始化或高置信众数锁定）；
    2. 维护单调不减的 ``kills``（满足 ``prev <= kills <= total_kills``，大幅跳变需连续 2 帧确认）；
    3. 维护物理受限的 ``cost``（过滤 ``dt < 1.5s`` 无撤退时 ``> 25 DP`` 的异常突增毛刺）；
    4. 维护防跳变 ``life`` 与跨帧累积 ``leak_detected``。
    """

    def __init__(
        self,
        *,
        expected_total_kills: int | None = None,
        initial_life: int | None = None,
        max_dp: int = 99,
        min_confidence: float = 0.45,
        high_confidence: float = 0.70,
        kills_jump_confirm_delta: int = 8,
        dp_spike_threshold: int = 25,
        dp_spike_window_s: float = 1.5,
        dp_spike_high_conf: float = 0.88,
        hold_missing_s: float = 2.5,
    ) -> None:
        self.max_dp = max(1, int(max_dp))
        self.min_confidence = float(min_confidence)
        self.high_confidence = float(high_confidence)
        self.kills_jump_confirm_delta = max(2, int(kills_jump_confirm_delta))
        self.dp_spike_threshold = max(5, int(dp_spike_threshold))
        self.dp_spike_window_s = max(0.1, float(dp_spike_window_s))
        self.dp_spike_high_conf = float(dp_spike_high_conf)
        self.hold_missing_s = max(0.0, float(hold_missing_s))

        self.total_kills: int | None = None
        self._total_kills_locked: bool = False
        self._total_kills_votes: Counter[int] = Counter()

        self.kills: int | None = None
        self._pending_kills_jump: int | None = None

        self.cost: int | None = None
        self._last_cost_ts: float | None = None
        self._pending_cost_spike: int | None = None
        self._last_retreat_ts: float | None = None

        self.life: int | None = None
        self._initial_steady_life: int | None = None
        self._init_life_cand: int | None = None
        self._init_life_streak: int = 0
        self._pending_life_val: int | None = None
        self._pending_life_streak: int = 0
        self._life_drop_streak: int = 0
        self.life_drop_confirmed: bool = False
        self.leak_detected: bool = False

        self.reset(
            expected_total_kills=expected_total_kills,
            initial_life=initial_life,
        )

    def reset(
        self,
        *,
        expected_total_kills: int | None = None,
        initial_life: int | None = None,
    ) -> None:
        """重置单局滤波状态。"""
        self._total_kills_votes.clear()
        if expected_total_kills is not None and int(expected_total_kills) > 0:
            self.total_kills = int(expected_total_kills)
            self._total_kills_locked = True
        else:
            self.total_kills = None
            self._total_kills_locked = False

        self.kills = 0 if self.total_kills is not None else None
        self._pending_kills_jump = None

        self.cost = None
        self._last_cost_ts = None
        self._pending_cost_spike = None
        self._last_retreat_ts = None

        self.life = (
            int(initial_life) if initial_life is not None and int(initial_life) >= 0 else None
        )
        self._initial_steady_life = (
            int(initial_life) if initial_life is not None and int(initial_life) > 0 else None
        )
        self._init_life_cand = None
        self._init_life_streak = 0
        self._pending_life_val = None
        self._pending_life_streak = 0
        self._life_drop_streak = 0
        self.life_drop_confirmed = False
        self.leak_detected = False

    def notify_retreat(self, *, now_s: float | None = None) -> None:
        """通知刚刚执行撤退动作，放宽紧随其后的返费 DP 上跳校验。"""
        self._last_retreat_ts = time.monotonic() if now_s is None else float(now_s)

    def _update_total_kills(self, obs: HudObservation) -> int | None:
        raw_tk = obs.total_kills
        conf = float(obs.kills_confidence)
        if (
            not self._total_kills_locked
            and raw_tk is not None
            and int(raw_tk) > 0
            and conf >= self.min_confidence
        ):
            tk_i = int(raw_tk)
            weight = 2 if conf >= self.high_confidence else 1
            self._total_kills_votes[tk_i] += weight
            top_val, top_votes = self._total_kills_votes.most_common(1)[0]
            self.total_kills = top_val
            if top_votes >= 4:
                self._total_kills_locked = True
        return self.total_kills

    def _update_kills(self, obs: HudObservation, eff_tk: int | None) -> int | None:
        raw_k = obs.kills
        conf = float(obs.kills_confidence)
        if raw_k is None or conf < self.min_confidence:
            return self.kills

        k_i = int(raw_k)
        if k_i < 0:
            return self.kills
        if eff_tk is not None and k_i > eff_tk:
            self._pending_kills_jump = None
            return self.kills

        if self.kills is None:
            self.kills = k_i
            self._pending_kills_jump = None
            return self.kills

        if k_i < self.kills:
            self._pending_kills_jump = None
            return self.kills

        delta = k_i - self.kills
        if delta >= self.kills_jump_confirm_delta:
            if self._pending_kills_jump is not None and abs(k_i - self._pending_kills_jump) <= 3:
                self.kills = k_i
                self._pending_kills_jump = None
            else:
                self._pending_kills_jump = k_i
            return self.kills

        self.kills = k_i
        self._pending_kills_jump = None
        return self.kills

    def _update_cost(
        self,
        obs: HudObservation,
        t: float,
        *,
        retreated_recently: bool,
    ) -> int | None:
        raw_c = obs.cost
        conf = float(obs.cost_confidence)
        raw_out_of_range = raw_c is not None and (int(raw_c) < 0 or int(raw_c) > self.max_dp)
        if raw_c is None or raw_out_of_range or conf < self.min_confidence:
            if (
                self.cost is not None
                and self._last_cost_ts is not None
                and (t - self._last_cost_ts) <= self.hold_missing_s
            ):
                return self.cost
            return None

        c_i = int(raw_c)
        if self.cost is None or self._last_cost_ts is None:
            self.cost = c_i
            self._last_cost_ts = t
            self._pending_cost_spike = None
            return self.cost

        dt = max(0.0, t - self._last_cost_ts)
        has_retreat = retreated_recently or (
            self._last_retreat_ts is not None and (t - self._last_retreat_ts) <= 2.2
        )
        delta_dp = c_i - self.cost
        if (
            dt < self.dp_spike_window_s
            and not has_retreat
            and delta_dp > self.dp_spike_threshold
            and conf < self.dp_spike_high_conf
        ):
            if self._pending_cost_spike is not None and abs(c_i - self._pending_cost_spike) <= 4:
                self.cost = c_i
                self._last_cost_ts = t
                self._pending_cost_spike = None
                return self.cost
            self._pending_cost_spike = c_i
            return self.cost

        self.cost = c_i
        self._last_cost_ts = t
        self._pending_cost_spike = None
        return self.cost

    def _update_life(self, obs: HudObservation) -> int | None:
        raw_l = obs.life
        conf = float(obs.life_confidence)
        # 暂停遮挡帧或低置信度帧不更新生命值、不计入扣血确认连拍
        if obs.paused or raw_l is None or conf < max(self.min_confidence, 0.52) or int(raw_l) < 0:
            return self.life

        l_i = int(raw_l)
        if self._initial_steady_life is None and l_i > 0:
            if self._init_life_cand == l_i:
                self._init_life_streak += 1
            else:
                self._init_life_cand = l_i
                self._init_life_streak = 1
            if self._init_life_streak >= 2:
                self._initial_steady_life = l_i

        if self._initial_steady_life is not None:
            if l_i < self._initial_steady_life:
                self._life_drop_streak += 1
                if self._life_drop_streak >= 3:
                    self.life_drop_confirmed = True
                    self.leak_detected = True
            else:
                self._life_drop_streak = 0

        if self.life is None:
            self.life = l_i
            self._pending_life_val = None
            self._pending_life_streak = 0
            return self.life

        if l_i == self.life:
            self._pending_life_val = None
            self._pending_life_streak = 0
            return self.life

        # 扣血变化要求连续 >= 3 帧一致（或伴随帧内经基线核验的红底白字胶囊脉冲连续 2 帧确认）
        if l_i < self.life:
            if self._pending_life_val == l_i:
                self._pending_life_streak += 1
            else:
                self._pending_life_val = l_i
                self._pending_life_streak = 1
            need_frames = 2 if obs.frame_leak_detected else 3
            if self._pending_life_streak >= need_frames:
                self.life = l_i
                self._pending_life_val = None
                self._pending_life_streak = 0
                if self._life_drop_streak >= 3 or obs.frame_leak_detected:
                    self.life_drop_confirmed = True
                    self.leak_detected = True
            return self.life

        # 上跳恢复（如首帧误读较低值后回到真实初始生命值）：连续 2 帧一致即修正
        if self._pending_life_val == l_i:
            self.life = l_i
            self._pending_life_val = None
            self._pending_life_streak = 0
        else:
            self._pending_life_val = l_i
            self._pending_life_streak = 1
        return self.life

    def update(
        self,
        obs: HudObservation,
        *,
        now_s: float | None = None,
        retreated_recently: bool = False,
    ) -> HudObservation:
        """输入单帧原始 `HudObservation`，返回物理滤波后的 `HudObservation`。"""
        t = time.monotonic() if now_s is None else float(now_s)
        if bool(obs.details.get("life_drop_confirmed")):
            self.life_drop_confirmed = True
            self.leak_detected = True
        elif obs.leak_detected or obs.frame_leak_detected:
            self.leak_detected = True

        if not obs.in_battle:
            if (
                obs.settlement_detected
                and obs.stars == 3
                and not self.life_drop_confirmed
                and not obs.frame_leak_detected
            ):
                # 战后结算页明确点亮 3 星且全程无稳态 life 净扣减时，防止单帧红背景噪声污判
                three_star_ok = bool(
                    obs.third_star_cyan_ratio >= HudRoiConfig.third_star_cyan_threshold
                    or obs.three_star_confirmed
                )
                if three_star_ok and not self.leak_detected:
                    return replace(
                        obs,
                        life=obs.life if obs.life is not None else self.life,
                        kills=self.kills if obs.kills is None else obs.kills,
                        total_kills=(
                            self.total_kills if obs.total_kills is None else obs.total_kills
                        ),
                        leak_detected=False,
                        three_star_confirmed=True,
                    )
            three_star_ok = bool(obs.three_star_confirmed and not self.leak_detected)
            return replace(
                obs,
                life=obs.life if obs.life is not None else self.life,
                kills=self.kills if obs.kills is None else obs.kills,
                total_kills=(self.total_kills if obs.total_kills is None else obs.total_kills),
                leak_detected=self.leak_detected,
                three_star_confirmed=three_star_ok,
            )

        eff_tk = self._update_total_kills(obs)
        eff_k = self._update_kills(obs, eff_tk)
        eff_c = self._update_cost(obs, t, retreated_recently=retreated_recently)
        eff_l = self._update_life(obs)
        new_details = dict(obs.details)
        new_details["life_drop_confirmed"] = self.life_drop_confirmed

        return replace(
            obs,
            life=eff_l,
            leak_detected=self.leak_detected,
            cost=eff_c,
            kills=eff_k,
            total_kills=eff_tk,
            details=new_details,
        )

    def observe(
        self,
        frame: Image.Image | np.ndarray,
        recognizer: HudRecognizer,
        *,
        now_s: float | None = None,
        retreated_recently: bool = False,
    ) -> HudObservation:
        """一步完成 `recognizer.recognize(frame)` 与物理状态滤波。"""
        raw_obs = recognizer.recognize(frame)
        return self.update(
            raw_obs,
            now_s=now_s,
            retreated_recently=retreated_recently,
        )
