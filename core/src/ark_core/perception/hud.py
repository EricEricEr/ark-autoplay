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
from dataclasses import dataclass, field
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
    # 顶栏生命数值区域（位于防卫点盾牌/旗帜图标右侧）
    life_roi: tuple[int, int, int, int] = (715, 6, 85, 40)
    # 顶栏防卫点图标与红底白字 `-1` 扣血胶囊区域
    hp_bar_roi: tuple[int, int, int, int] = (400, 0, 650, 60)
    leak_badge_roi: tuple[int, int, int, int] = (680, 0, 260, 42)
    # 右下角部署费用 (DP) 数字与下方回费进度条区域
    cost_marker_roi: tuple[int, int, int, int] = (1150, 480, 80, 80)
    cost_digit_roi: tuple[int, int, int, int] = (1180, 488, 88, 52)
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
    resized = (np.asarray(pil_crop, dtype=np.float32) / 255.0)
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

    @staticmethod
    def _extract_foreground(patch_rgb: np.ndarray) -> np.ndarray:
        """自适应亮度/高对比度前景提取（兼容白字/浅青字/高对比合成字）。"""
        if patch_rgb.size == 0:
            return np.zeros((0, 0), dtype=bool)
        gray = (
            0.299 * patch_rgb[..., 0].astype(np.float32)
            + 0.587 * patch_rgb[..., 1].astype(np.float32)
            + 0.114 * patch_rgb[..., 2].astype(np.float32)
        )
        hi = float(np.percentile(gray, 98))
        lo = float(np.percentile(gray, 25))
        if hi - lo < 45.0 or hi < 130.0:
            return np.zeros(gray.shape, dtype=bool)
        thr = max(140.0, lo + 0.58 * (hi - lo))
        return gray >= thr

    @staticmethod
    def _segment_columns(fg: np.ndarray) -> list[tuple[int, int, int, int]]:
        """按垂直投影切分独立数字框 `(x0, y0, x1, y1)`（从左到右）。"""
        if fg.size == 0 or not fg.any():
            return []
        col_has = fg.any(axis=0)
        boxes: list[tuple[int, int, int, int]] = []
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
                        boxes.append((sx, y0, x, y1))
        if in_seg:
            sub = fg[:, sx:]
            ys = np.nonzero(sub.any(axis=1))[0]
            if len(ys) > 0:
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                if (y1 - y0) >= 6 and int(sub[y0:y1].sum()) >= 6:
                    boxes.append((sx, y0, fg.shape[1], y1))
        # 过滤过小噪点（高度远小于主数字高度一半）
        if len(boxes) > 1:
            max_h = max(b[3] - b[1] for b in boxes)
            boxes = [b for b in boxes if (b[3] - b[1]) >= max(6, int(0.55 * max_h))]
        return boxes

    def _match_digit(self, glyph: np.ndarray) -> tuple[str, float]:
        """将单个归一化 16×24 字形与原型库做零均值 NCC + IoU 综合打分。"""
        g = glyph.astype(np.float32)
        g_centered = g - float(g.mean())
        g_norm = float(np.linalg.norm(g_centered))
        if g_norm < 1e-6:
            return "0", 0.0
        g_bin = g > 0.35

        best_digit = "0"
        best_score = -1.0
        for digit, templates in self._protos.items():
            for tpl in templates:
                t_centered = tpl - float(tpl.mean())
                t_norm = float(np.linalg.norm(t_centered))
                if t_norm < 1e-6:
                    continue
                ncc = float(np.sum(g_centered * t_centered) / (g_norm * t_norm))
                t_bin = tpl > 0.35
                inter = float(np.logical_and(g_bin, t_bin).sum())
                union = float(np.logical_or(g_bin, t_bin).sum())
                iou = inter / max(union, 1.0)
                score = 0.65 * ncc + 0.35 * iou
                if score > best_score:
                    best_score = score
                    best_digit = digit
        return best_digit, float(np.clip(best_score, 0.0, 1.0))

    def recognize_int(self, patch_rgb: np.ndarray) -> tuple[int | None, float]:
        """识别裁剪区域中的非负整数，返回 `(value, confidence)`。"""
        fg = self._extract_foreground(patch_rgb)
        boxes = self._segment_columns(fg)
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


def detect_top_leak_badge(
    rgb_720p: np.ndarray,
    roi: tuple[int, int, int, int],
    *,
    min_red_pixels: int = 40,
    min_white_pixels: int = 8,
) -> tuple[bool, int]:
    """检测 720p 局内顶栏防卫点旁红色扣血胶囊气泡（红底 + 白字 `-1`）。"""
    patch = _crop_roi(rgb_720p, roi)
    if patch.size == 0:
        return False, 0
    p = patch.astype(np.int32)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    red_mask = (r > 155) & (g < 45) & (b < 45) & ((r - g) > 110)
    white_mask = (r > 210) & (g > 210) & (b > 210)
    red_px = int(red_mask.sum())
    white_px = int(white_mask.sum())
    hit = red_px >= min_red_pixels and white_px >= min_white_pixels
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

    def reset(self) -> None:
        """重置跨帧累积漏怪标记（新对局开始时调用）。"""
        self.leak_detected = False

    def _detect_pause(self, rgb: np.ndarray) -> tuple[bool, int]:
        patch = _crop_roi(rgb, self.config.pause_roi)
        if patch.size == 0:
            return False, 0
        lum = (
            0.299 * patch[..., 0].astype(np.float32)
            + 0.587 * patch[..., 1].astype(np.float32)
            + 0.114 * patch[..., 2].astype(np.float32)
        )
        bright_px = int((lum > self.config.pause_luminance).sum())
        return bright_px >= self.config.pause_min_pixels, bright_px

    def _detect_speed_2x(self, rgb: np.ndarray) -> bool | None:
        patch = _crop_roi(rgb, self.config.speed_roi)
        if patch.size == 0:
            return None
        p = patch.astype(np.int32)
        r, g, b = p[..., 0], p[..., 1], p[..., 2]
        # 2X 激活态通常带有高亮青蓝/橙黄底或亮像素明显偏高
        cyan_accent = ((b > 170) & (g > 130) & (r < 120)).mean()
        warm_accent = ((r > 190) & (g > 110) & (b < 90)).mean()
        if cyan_accent > 0.08 or warm_accent > 0.08:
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

        pause_hit, pause_px = self._detect_pause(rgb)
        cost_val, cost_conf = self.ocr.recognize_int(_crop_roi(rgb, cfg.cost_digit_roi))
        cost_prog = self._detect_cost_progress(rgb)
        life_val, life_conf = self.ocr.recognize_int(_crop_roi(rgb, cfg.life_roi))

        settlement_hit, stars, third_cyan = count_lit_settlement_stars(rgb, cfg)

        # 顶栏漏怪胶囊或红色防卫点警示检测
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
        frame_leak = bool(badge_leak or hp_red_px >= 90)

        in_battle = bool(
            not settlement_hit
            and (pause_hit or (cost_val is not None and cost_conf >= cfg.ocr_min_confidence))
        )
        if in_battle and frame_leak:
            self.leak_detected = True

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
            paused=pause_hit and not in_battle,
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
                "hp_bar_red_pixels": hp_red_px,
            },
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
