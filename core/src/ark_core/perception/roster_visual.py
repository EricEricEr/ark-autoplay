"""纯视觉截图名册识别器（零 MAA / 零 bridge / 零 pyarrow / 零 torch）。

支持：
1. 干员列表网格截图解析（`parse_roster_grid_screenshot`）：720p/1080p 自适应切分卡片、
   识别精英化阶数（E0/E1/E2）、几何剥离 `"Lv."` 前缀后识别纯数字等级，并通过注入的
   `ocr_fn` 或可选本地 PaddleOCR ONNX 识别干员中文名；
2. 干员详情页截图解析（`parse_operator_detail_screenshot`）：提取干员名、精英阶数、
   等级、技能等级（`1..7` 与专精 `I/II/III -> 8/9/10`）与潜能（`1..6`）；
3. 多图融合入口（`recognize_roster_from_screenshots`）：详情页信息覆盖列表页，输出兼容
   `roster_state/1.0` 的标准 JSON 字典；无外部 OCR 无法识出名称时诚实写入 `unresolved`，
   严禁生成 `name=""` 无效条目；未从详情页确证的技能等级保持 `skill_level=None`。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ark_core.perception.hud import DigitSegmentOCR

OcrCallable = Callable[[np.ndarray], tuple[str, float] | str | None]
ImageInput = Path | str | Image.Image | np.ndarray

_SPECIALTY_MAP: dict[str, int] = {
    "专精三": 10,
    "专精Ⅲ": 10,
    "专精III": 10,
    "专三": 10,
    "M3": 10,
    "专精二": 9,
    "专精Ⅱ": 9,
    "专精II": 9,
    "专二": 9,
    "M2": 9,
    "专精一": 8,
    "专精Ⅰ": 8,
    "专精I": 8,
    "专一": 8,
    "M1": 8,
}


@dataclass(frozen=True)
class GridLayoutConfig:
    """干员列表网格截图 1280×720 基准几何布局配置。"""

    grid_roi_720p: tuple[int, int, int, int] = (72, 110, 1188, 570)
    rows: int = 2
    cols: int = 7
    gap_x_720p: int = 12
    gap_y_720p: int = 14
    # 卡片内部相对 ROI (x0, y0, x1, y1)
    elite_rel: tuple[float, float, float, float] = (0.04, 0.42, 0.30, 0.64)
    level_box_rel: tuple[float, float, float, float] = (0.02, 0.65, 0.36, 0.87)
    name_rel: tuple[float, float, float, float] = (0.04, 0.86, 0.96, 0.99)
    min_name_confidence: float = 0.35


@dataclass(frozen=True)
class DetailLayoutConfig:
    """干员详情页截图 1280×720 基准几何布局配置。"""

    name_roi_720p: tuple[int, int, int, int] = (28, 475, 420, 105)
    elite_roi_720p: tuple[int, int, int, int] = (810, 215, 165, 115)
    level_roi_720p: tuple[int, int, int, int] = (645, 205, 155, 125)
    skill_roi_720p: tuple[int, int, int, int] = (650, 345, 530, 165)
    skill_rank_roi_720p: tuple[int, int, int, int] = (660, 445, 140, 60)
    potential_roi_720p: tuple[int, int, int, int] = (1010, 205, 195, 115)
    min_name_confidence: float = 0.35


@dataclass
class VisualOperatorCard:
    """单张干员卡片或详情页解析结果。"""

    card_index: int
    bbox: tuple[int, int, int, int]
    name: str
    name_confidence: float
    elite: int
    level: int
    level_confidence: float
    skill_level: int | None = None
    skill_verified: bool = False
    potential: int = 1
    resolved: bool = False
    reason: str = ""
    digit_roi_bbox: tuple[int, int, int, int] | None = None
    prefix_stripped: bool = False


@dataclass
class VisualRosterResult:
    """纯视觉截图名册识别完整结果（兼容 roster_state/1.0 字典导出）。"""

    own_opers: list[dict[str, Any]] = field(default_factory=list)
    unresolved: list[dict[str, Any]] = field(default_factory=list)
    cards: list[VisualOperatorCard] = field(default_factory=list)
    screenshot_type: str = "grid"
    provenance: str = "visual_screenshot"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "roster_state/1.0",
            "provenance": self.provenance,
            "screenshot_type": self.screenshot_type,
            "n_own": len(self.own_opers),
            "n_unresolved": len(self.unresolved),
            "provenance_counts": {self.provenance: len(self.own_opers)},
            "own_opers": list(self.own_opers),
            "unresolved": list(self.unresolved),
            "cards": [asdict(c) for c in self.cards],
        }


def _to_rgb_array(image: ImageInput) -> np.ndarray:
    """将路径、PIL Image 或 numpy 数组统一转为 `(H, W, 3)` uint8 RGB 数组。"""
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil:
            return np.asarray(pil.convert("RGB"), dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"期望 3 通道图像，收到 shape={arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _scale_roi_from_720p(
    roi_720p: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    sx = float(img_w) / 1280.0
    sy = float(img_h) / 720.0
    x, y, w, h = roi_720p
    x1 = max(0, int(round(x * sx)))
    y1 = max(0, int(round(y * sy)))
    x2 = min(img_w, max(x1 + 1, int(round((x + w) * sx))))
    y2 = min(img_h, max(y1 + 1, int(round((y + h) * sy))))
    return (x1, y1, x2 - x1, y2 - y1)


def _crop_xywh(rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = bbox
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(rgb.shape[1], int(x + w))
    y2 = min(rgb.shape[0], int(y + h))
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=rgb.dtype)
    return rgb[y1:y2, x1:x2]


def _crop_rel(
    card_rgb: np.ndarray,
    rel: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    ch, cw = card_rgb.shape[:2]
    x1 = max(0, min(cw - 1, int(round(rel[0] * cw))))
    y1 = max(0, min(ch - 1, int(round(rel[1] * ch))))
    x2 = max(x1 + 1, min(cw, int(round(rel[2] * cw))))
    y2 = max(y1 + 1, min(ch, int(round(rel[3] * ch))))
    return card_rgb[y1:y2, x1:x2], (x1, y1, x2 - x1, y2 - y1)


def strip_lv_prefix_for_digit_roi(
    level_patch_rgb: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int], bool]:
    """几何剥离 `"Lv."` / `"LV"` 前缀区域，仅返回纯数字 ROI 与相对裁切框。

    明日方舟干员列表与详情页等级徽章常见两种形态：
    1. 上下排布：上方小字 `"LV"`，下方大字数字（如 `"80"`）；
    2. 左右排布：左侧小字 `"Lv."`，右侧大字数字。
    本函数通过行/列投影查找上下行间断或左右前缀边界，剥离前缀后再送入
    `DigitSegmentOCR`，避免将 `L`/`v`/`.` 误切为数字。
    """
    ph, pw = level_patch_rgb.shape[:2]
    if ph < 8 or pw < 8:
        return level_patch_rgb, (0, 0, pw, ph), False

    r = level_patch_rgb[..., 0].astype(np.float32)
    g = level_patch_rgb[..., 1].astype(np.float32)
    b = level_patch_rgb[..., 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    hi = float(np.percentile(lum, 97))
    lo = float(np.percentile(lum, 25))
    fg = lum >= max(135.0, lo + 0.52 * max(0.0, hi - lo))

    y_start, y_end = 0, ph
    x_start, x_end = 0, pw
    stripped = False

    # 1) 检测上下排布：上 45% 区域存在 `"LV"` 行且中部存在水平空白谷底，下方存在更大主数字行
    row_sums = fg.sum(axis=1)
    if ph >= 18:
        search_lo = max(2, int(round(0.20 * ph)))
        search_hi = min(ph - 6, int(round(0.55 * ph)))
        if search_hi > search_lo:
            top_active = int(row_sums[:search_lo].max()) > 0
            bot_active = int(row_sums[search_hi:].max()) > 0
            valley_rel = int(search_lo + int(np.argmin(row_sums[search_lo:search_hi])))
            if top_active and bot_active and int(row_sums[valley_rel]) <= max(1, int(0.08 * pw)):
                # 确认上下两段都有较高亮像素，说明上方是 LV 标签
                if int(fg[:valley_rel].sum()) >= 4 and int(fg[valley_rel + 1 :].sum()) >= 8:
                    y_start = min(ph - 6, valley_rel + 1)
                    stripped = True

    # 若未找到明显水平空白谷，但上三分之一明显偏窄且为小字（"LV" 无分隔紧邻），做保守上裁
    if not stripped and ph >= 24:
        sub_fg = fg[y_start:y_end, x_start:x_end]
        rs = sub_fg.sum(axis=1)
        top_band = rs[: max(2, len(rs) // 3)]
        bot_band = rs[max(2, len(rs) // 3) :]
        if top_band.size > 0 and bot_band.size > 0:
            if (
                float(bot_band.max()) > 1.35 * max(1.0, float(top_band.mean()))
                and top_band.min() <= 2
            ):
                gap_idx = int(np.argmin(top_band))
                if gap_idx >= 2:
                    y_start = min(ph - 6, y_start + gap_idx + 1)
                    stripped = True

    # 2) 检测左右排布的 `"Lv."` 前缀（裁切区域左半包含较矮的 L/v/. 字符且右侧主数字更高）
    sub_fg = fg[y_start:y_end, x_start:x_end]
    col_has = sub_fg.any(axis=0)
    segs: list[tuple[int, int, int]] = []  # (sx, ex, height)
    in_seg = False
    sx = 0
    for cx in range(sub_fg.shape[1]):
        if col_has[cx] and not in_seg:
            in_seg = True
            sx = cx
        elif not col_has[cx] and in_seg:
            in_seg = False
            ys = np.nonzero(sub_fg[:, sx:cx].any(axis=1))[0]
            if len(ys) > 0:
                segs.append((sx, cx, int(ys.max() - ys.min() + 1)))
    if in_seg:
        ys = np.nonzero(sub_fg[:, sx:].any(axis=1))[0]
        if len(ys) > 0:
            segs.append((sx, sub_fg.shape[1], int(ys.max() - ys.min() + 1)))

    if len(segs) >= 3:
        # 若左侧连续段中有高度明显低于右侧主数字高度（< 0.65 * max_h）的窄点或矮小写字母
        max_h = max(s[2] for s in segs)
        cut_idx = 0
        for idx, (s_x, e_x, h_val) in enumerate(segs[:-1]):
            w_val = e_x - s_x
            if h_val < 0.62 * max_h or (idx == 0 and len(segs) >= 4 and w_val >= int(0.45 * max_h)):
                # 若发现小点 '.' 或矮字符 'v'，将其以及更左侧内容一并剥离
                if h_val < 0.62 * max_h:
                    cut_idx = idx + 1
        if cut_idx > 0 and cut_idx < len(segs):
            new_x_rel = max(0, segs[cut_idx][0] - 1)
            x_start = min(pw - 4, x_start + new_x_rel)
            stripped = True

    crop = level_patch_rgb[y_start:y_end, x_start:x_end]
    return crop, (x_start, y_start, x_end - x_start, y_end - y_start), stripped


def _classify_elite_badge(elite_patch_rgb: np.ndarray) -> int:
    """根据卡片/详情页精英化徽章区域像素特征判别精英阶段 E0 / E1 / E2。"""
    if elite_patch_rgb.size == 0:
        return 0
    r = elite_patch_rgb[..., 0].astype(np.float32)
    g = elite_patch_rgb[..., 1].astype(np.float32)
    b = elite_patch_rgb[..., 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    bright = lum > 175.0
    bright_ratio = float(bright.mean())
    if bright_ratio < 0.025:
        return 0

    # 金色/青白高光点（E2 图标常带金色芯点或更大面积对称双翼）
    gold = (r > 180.0) & (g > 140.0) & (b < 130.0)
    gold_ratio = float(gold.mean())

    ys, xs = np.nonzero(bright)
    eh, ew = elite_patch_rgb.shape[:2]
    span_y = float(ys.max() - ys.min() + 1) / max(1.0, float(eh))
    span_x = float(xs.max() - xs.min() + 1) / max(1.0, float(ew))

    # 分析上下半区双层特征：E2 上半双翼与下半菱心均存在显著高亮，总面积明显大于 E1
    mid_y = eh // 2
    top_ratio = float(bright[:mid_y].mean()) if mid_y > 0 else 0.0
    bot_ratio = float(bright[mid_y:].mean()) if mid_y < eh else 0.0

    if gold_ratio >= 0.025 or (
        bright_ratio >= 0.14
        and span_y >= 0.48
        and span_x >= 0.45
        and top_ratio >= 0.08
        and bot_ratio >= 0.08
    ):
        return 2
    return 1


class _PaddleOnnxRec:
    """可选本地 PaddleOCR ONNX 文本识别封装（仅在传入 ocr_model_dir 时延迟加载）。"""

    def __init__(self, ocr_model_dir: Path) -> None:
        import onnxruntime as ort  # 仅在显式提供本地模型目录时按需导入

        rec_dir = ocr_model_dir / "rec" if (ocr_model_dir / "rec").is_dir() else ocr_model_dir
        model_path = rec_dir / "inference.onnx"
        keys_path = rec_dir / "keys.txt"
        if not model_path.is_file() or not keys_path.is_file():
            raise FileNotFoundError(f"PaddleOCR ONNX 目录缺少 rec 模型或 keys.txt: {rec_dir}")
        self._keys = keys_path.read_text(encoding="utf-8").splitlines()
        self._sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._inp_name = self._sess.get_inputs()[0].name

    def __call__(self, crop_rgb: np.ndarray) -> tuple[str, float]:
        if crop_rgb.size == 0 or crop_rgb.shape[0] < 4 or crop_rgb.shape[1] < 4:
            return "", 0.0
        ch, cw = crop_rgb.shape[:2]
        target_h = 48
        target_w = max(32, min(640, int(round(cw * (target_h / max(1.0, float(ch)))))))
        pil = Image.fromarray(crop_rgb, mode="RGB").resize(
            (target_w, target_h), Image.Resampling.BILINEAR
        )
        arr = (np.asarray(pil, dtype=np.float32) / 255.0 - 0.5) / 0.5
        x = np.transpose(arr, (2, 0, 1))[None, ...]
        probs = self._sess.run(None, {self._inp_name: x})[0][0]  # (T, C)
        indices = probs.argmax(axis=-1)
        max_p = probs.max(axis=-1)

        chars: list[str] = []
        confs: list[float] = []
        prev = 0
        for idx, p in zip(indices, max_p, strict=True):
            idx_i = int(idx)
            if idx_i != 0 and idx_i != prev and (idx_i - 1) < len(self._keys):
                chars.append(self._keys[idx_i - 1])
                confs.append(float(p))
            prev = idx_i
        text = "".join(chars).strip()
        conf = float(np.mean(confs)) if confs else 0.0
        return text, conf


def _resolve_ocr_fn(
    ocr_fn: OcrCallable | None,
    ocr_model_dir: Path | str | None,
) -> OcrCallable | None:
    if ocr_fn is not None:
        return ocr_fn
    if ocr_model_dir is not None:
        return _PaddleOnnxRec(Path(ocr_model_dir))
    return None


def _run_ocr(
    fn: OcrCallable | None,
    crop_rgb: np.ndarray,
) -> tuple[str, float]:
    if fn is None or crop_rgb.size == 0:
        return "", 0.0
    res = fn(crop_rgb)
    if res is None:
        return "", 0.0
    if isinstance(res, tuple):
        txt = str(res[0] or "").strip()
        conf = float(res[1]) if len(res) > 1 and res[1] is not None else 0.0
        return txt, conf
    txt = str(res).strip()
    return txt, (0.9 if txt else 0.0)


def _match_known_name(raw_name: str, known_names: Iterable[str] | None) -> str:
    cleaned = re.sub(r"\s+", "", str(raw_name or "")).strip()
    if not cleaned or known_names is None:
        return cleaned
    known_list = [str(n).strip() for n in known_names if str(n).strip()]
    known_set = set(known_list)
    if cleaned in known_set:
        return cleaned
    # 轻量最长公共前缀/字符重合度纠偏，仅在高度匹配时替换
    best_name = cleaned
    best_score = 0.0
    c_set = set(cleaned)
    for kn in known_list:
        k_set = set(kn)
        if not k_set:
            continue
        jaccard = len(c_set & k_set) / float(len(c_set | k_set))
        if jaccard >= 0.65 and abs(len(kn) - len(cleaned)) <= 1 and jaccard > best_score:
            best_score = jaccard
            best_name = kn
    return best_name


def _detect_or_build_grid_boxes(
    rgb: np.ndarray,
    layout: GridLayoutConfig,
) -> list[tuple[int, int, int, int]]:
    """按 720p/1080p 自适应生成卡片网格框 `(x, y, w, h)`（过滤空白空槽）。"""
    img_h, img_w = rgb.shape[:2]
    gx, gy, gw, gh = _scale_roi_from_720p(layout.grid_roi_720p, img_w, img_h)
    sx = float(img_w) / 1280.0
    sy = float(img_h) / 720.0
    gap_x = max(2, int(round(layout.gap_x_720p * sx)))
    gap_y = max(2, int(round(layout.gap_y_720p * sy)))

    card_w = max(24, (gw - gap_x * (layout.cols - 1)) // layout.cols)
    card_h = max(36, (gh - gap_y * (layout.rows - 1)) // layout.rows)

    boxes: list[tuple[int, int, int, int]] = []
    for r_idx in range(layout.rows):
        for c_idx in range(layout.cols):
            cx = gx + c_idx * (card_w + gap_x)
            cy = gy + r_idx * (card_h + gap_y)
            patch = _crop_xywh(rgb, (cx, cy, card_w, card_h))
            if patch.size == 0:
                continue
            # 若卡片区在空间维度上为纯色空槽背景（按空间灰度方差而非跨 RGB 通道方差判断），跳过
            spatial_std = float(patch.astype(np.float32).mean(axis=2).std())
            if spatial_std < 4.0:
                continue
            boxes.append((cx, cy, card_w, card_h))
    return boxes


def parse_roster_grid_screenshot(
    image: ImageInput,
    *,
    ocr_fn: OcrCallable | None = None,
    ocr_model_dir: Path | str | None = None,
    known_names: Iterable[str] | None = None,
    digit_ocr: DigitSegmentOCR | None = None,
    layout: GridLayoutConfig | None = None,
    card_boxes: Sequence[tuple[int, int, int, int]] | None = None,
) -> dict[str, Any]:
    """解析干员列表网格截图，输出兼容 `roster_state/1.0` 的字典。

    当 `ocr_fn=None` 且未提供有效 `ocr_model_dir` 时，仍准确提取 `elite` 与 `level`，
    但严禁猜测姓名或生成 `name=""` 条目，而是将卡片记录在 `unresolved` 列表。
    """
    rgb = _to_rgb_array(image)
    cfg = layout or GridLayoutConfig()
    d_ocr = digit_ocr or DigitSegmentOCR(min_confidence=0.40)
    resolved_ocr = _resolve_ocr_fn(ocr_fn, ocr_model_dir)

    boxes = (
        list(card_boxes)
        if card_boxes is not None
        else _detect_or_build_grid_boxes(rgb, cfg)
    )

    own_opers: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    cards: list[VisualOperatorCard] = []

    for idx, bbox in enumerate(boxes):
        card_rgb = _crop_xywh(rgb, bbox)
        if card_rgb.size == 0:
            continue

        elite_patch, _ = _crop_rel(card_rgb, cfg.elite_rel)
        elite = _classify_elite_badge(elite_patch)

        lvl_patch, lvl_rel_box = _crop_rel(card_rgb, cfg.level_box_rel)
        digit_patch, digit_sub_box, prefix_stripped = strip_lv_prefix_for_digit_roi(
            lvl_patch
        )
        level_val, level_conf = d_ocr.recognize_int(digit_patch)
        level = int(level_val) if level_val is not None and level_val >= 1 else 1
        digit_abs_bbox = (
            bbox[0] + lvl_rel_box[0] + digit_sub_box[0],
            bbox[1] + lvl_rel_box[1] + digit_sub_box[1],
            digit_sub_box[2],
            digit_sub_box[3],
        )

        name_patch, _ = _crop_rel(card_rgb, cfg.name_rel)
        raw_name, name_conf = _run_ocr(resolved_ocr, name_patch)
        name = _match_known_name(raw_name, known_names) if raw_name else ""

        if resolved_ocr is None:
            reason = "name_ocr_unavailable"
            is_resolved = False
        elif not name or name_conf < cfg.min_name_confidence:
            reason = "name_ocr_low_confidence"
            is_resolved = False
        else:
            reason = "ok"
            is_resolved = True

        card = VisualOperatorCard(
            card_index=idx,
            bbox=tuple(int(v) for v in bbox),  # type: ignore[arg-type]
            name=name if is_resolved else "",
            name_confidence=float(name_conf),
            elite=int(elite),
            level=int(level),
            level_confidence=float(level_conf),
            skill_level=None,
            skill_verified=False,
            potential=1,
            resolved=is_resolved,
            reason=reason,
            digit_roi_bbox=digit_abs_bbox,
            prefix_stripped=prefix_stripped,
        )
        cards.append(card)

        if is_resolved:
            own_opers.append(
                {
                    "name": name,
                    "elite": int(elite),
                    "level": int(level),
                    "potential": 1,
                    "skill_level": None,
                    "skill_verified": False,
                    "provenance": "visual_screenshot",
                }
            )
        else:
            unresolved.append(
                {
                    "card_index": idx,
                    "bbox": list(bbox),
                    "elite": int(elite),
                    "level": int(level) if level_val is not None else None,
                    "level_confidence": round(float(level_conf), 4),
                    "reason": reason,
                }
            )

    return VisualRosterResult(
        own_opers=own_opers,
        unresolved=unresolved,
        cards=cards,
        screenshot_type="grid",
    ).to_dict()


def _parse_skill_level_text(text: str) -> int | None:
    s = str(text or "").strip().upper()
    if not s:
        return None
    for tok, lvl in _SPECIALTY_MAP.items():
        if tok.upper() in s:
            return lvl
    m = re.search(r"(?:LV\.?|RANK|SKILL|技能)?\s*(\d{1,2})", s)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 10:
            return val
    return None


def _detect_specialty_pips(skill_patch_rgb: np.ndarray) -> int | None:
    """检测干员详情页技能图标右上角专精菱点数量（1/2/3 -> 8/9/10）。"""
    if skill_patch_rgb.size == 0:
        return None
    sh, sw = skill_patch_rgb.shape[:2]
    # 在技能图标角标区域统计高亮青/金/白菱点
    badge = skill_patch_rgb[: max(4, sh // 2), : max(4, sw // 3)]
    r = badge[..., 0].astype(np.float32)
    g = badge[..., 1].astype(np.float32)
    b = badge[..., 2].astype(np.float32)
    bright = (0.299 * r + 0.587 * g + 0.114 * b) > 215.0
    if int(bright.sum()) < 8:
        return None
    # 沿 x 轴统计独立亮点簇个数（1..3）
    col_has = bright.any(axis=0)
    clusters = 0
    in_c = False
    for c in col_has:
        if c and not in_c:
            clusters += 1
            in_c = True
        elif not c and in_c:
            in_c = False
    if 1 <= clusters <= 3 and float(bright.mean()) < 0.35:
        return 7 + clusters
    return None


def _detect_potential_level(pot_patch_rgb: np.ndarray) -> int:
    """从潜能区检测潜能等级 1..6（默认为 1）。"""
    if pot_patch_rgb.size == 0:
        return 1
    r = pot_patch_rgb[..., 0].astype(np.float32)
    g = pot_patch_rgb[..., 1].astype(np.float32)
    b = pot_patch_rgb[..., 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    bright = lum > 195.0
    col_has = bright.any(axis=0)
    clusters = 0
    in_c = False
    for c in col_has:
        if c and not in_c:
            clusters += 1
            in_c = True
        elif not c and in_c:
            in_c = False
    if 1 <= clusters <= 6:
        return clusters
    return 1


def parse_operator_detail_screenshot(
    image: ImageInput,
    *,
    ocr_fn: OcrCallable | None = None,
    ocr_model_dir: Path | str | None = None,
    known_names: Iterable[str] | None = None,
    digit_ocr: DigitSegmentOCR | None = None,
    layout: DetailLayoutConfig | None = None,
) -> dict[str, Any]:
    """解析干员详情页截图，提取名称、精英阶、等级、技能等级（1..10）与潜能。"""
    rgb = _to_rgb_array(image)
    img_h, img_w = rgb.shape[:2]
    cfg = layout or DetailLayoutConfig()
    d_ocr = digit_ocr or DigitSegmentOCR(min_confidence=0.40)
    resolved_ocr = _resolve_ocr_fn(ocr_fn, ocr_model_dir)

    name_bbox = _scale_roi_from_720p(cfg.name_roi_720p, img_w, img_h)
    elite_bbox = _scale_roi_from_720p(cfg.elite_roi_720p, img_w, img_h)
    level_bbox = _scale_roi_from_720p(cfg.level_roi_720p, img_w, img_h)
    skill_bbox = _scale_roi_from_720p(cfg.skill_roi_720p, img_w, img_h)
    skill_rank_bbox = _scale_roi_from_720p(cfg.skill_rank_roi_720p, img_w, img_h)
    pot_bbox = _scale_roi_from_720p(cfg.potential_roi_720p, img_w, img_h)

    elite = _classify_elite_badge(_crop_xywh(rgb, elite_bbox))

    lvl_patch = _crop_xywh(rgb, level_bbox)
    digit_patch, digit_sub_box, prefix_stripped = strip_lv_prefix_for_digit_roi(lvl_patch)
    level_val, level_conf = d_ocr.recognize_int(digit_patch)
    level = int(level_val) if level_val is not None and level_val >= 1 else 1
    digit_abs_bbox = (
        level_bbox[0] + digit_sub_box[0],
        level_bbox[1] + digit_sub_box[1],
        digit_sub_box[2],
        digit_sub_box[3],
    )

    # 识别技能等级：先尝试 OCR 技能区文本，再尝试 RANK 纯数字 ROI 与专精菱点
    skill_level: int | None = None
    skill_verified = False
    skill_patch = _crop_xywh(rgb, skill_bbox)
    if resolved_ocr is not None:
        sk_txt, sk_conf = _run_ocr(resolved_ocr, skill_patch)
        parsed_sk = _parse_skill_level_text(sk_txt)
        if parsed_sk is not None and sk_conf >= 0.30:
            skill_level = parsed_sk
            skill_verified = True
    if skill_level is None:
        rank_patch = _crop_xywh(rgb, skill_rank_bbox)
        rank_digits, _, _ = strip_lv_prefix_for_digit_roi(rank_patch)
        rv, rconf = d_ocr.recognize_int(rank_digits)
        if rv is not None and 1 <= rv <= 7 and rconf >= 0.45:
            skill_level = int(rv)
            skill_verified = True
    if skill_level is None:
        pips_lvl = _detect_specialty_pips(skill_patch)
        if pips_lvl is not None:
            skill_level = pips_lvl
            skill_verified = True

    potential = _detect_potential_level(_crop_xywh(rgb, pot_bbox))

    raw_name, name_conf = _run_ocr(resolved_ocr, _crop_xywh(rgb, name_bbox))
    name = _match_known_name(raw_name, known_names) if raw_name else ""

    if resolved_ocr is None:
        reason = "name_ocr_unavailable"
        is_resolved = False
    elif not name or name_conf < cfg.min_name_confidence:
        reason = "name_ocr_low_confidence"
        is_resolved = False
    else:
        reason = "ok"
        is_resolved = True

    card = VisualOperatorCard(
        card_index=0,
        bbox=(0, 0, img_w, img_h),
        name=name if is_resolved else "",
        name_confidence=float(name_conf),
        elite=int(elite),
        level=int(level),
        level_confidence=float(level_conf),
        skill_level=skill_level,
        skill_verified=skill_verified,
        potential=int(potential),
        resolved=is_resolved,
        reason=reason,
        digit_roi_bbox=digit_abs_bbox,
        prefix_stripped=prefix_stripped,
    )

    own_opers: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    if is_resolved:
        own_opers.append(
            {
                "name": name,
                "elite": int(elite),
                "level": int(level),
                "potential": int(potential),
                "skill_level": skill_level,
                "skill_verified": skill_verified,
                "provenance": "visual_screenshot",
            }
        )
    else:
        unresolved.append(
            {
                "card_index": 0,
                "bbox": [0, 0, img_w, img_h],
                "elite": int(elite),
                "level": int(level) if level_val is not None else None,
                "level_confidence": round(float(level_conf), 4),
                "skill_level": skill_level,
                "skill_verified": skill_verified,
                "reason": reason,
            }
        )

    return VisualRosterResult(
        own_opers=own_opers,
        unresolved=unresolved,
        cards=[card],
        screenshot_type="detail",
    ).to_dict()


def _infer_screenshot_mode(rgb: np.ndarray) -> str:
    """启发式判断截图是干员列表网格图（grid）还是干员详情页（detail）。"""
    img_h, img_w = rgb.shape[:2]
    # 检查右下侧技能区与左下干员大名区对比多格立绘方差分布
    # 列表网格在 2x7 个子块中有多块高纹理分布；详情页仅右侧信息面板集中文字
    gx, gy, gw, gh = _scale_roi_from_720p((72, 110, 1188, 570), img_w, img_h)
    cell_w = max(8, gw // 7)
    cell_h = max(8, gh // 2)
    active_cells = 0
    for r in range(2):
        for c in range(7):
            patch = rgb[
                gy + r * cell_h : gy + (r + 1) * cell_h,
                gx + c * cell_w : gx + (c + 1) * cell_w,
            ]
            if patch.size > 0 and float(patch.astype(np.float32).mean(axis=2).std()) >= 12.0:
                active_cells += 1
    # 若多格均有变化，进一步检查详情页特征（左侧大面积单立绘、右上单栏高对比）
    # 为保稳妥，可通过显式传 (image, "detail") / (image, "grid") 指定；自动模式下默认以多卡激活判断
    return "grid" if active_cells >= 4 else "detail"


def recognize_roster_from_screenshots(
    images: Sequence[ImageInput | tuple[ImageInput, str]],
    *,
    ocr_fn: OcrCallable | None = None,
    ocr_model_dir: Path | str | None = None,
    known_names: Iterable[str] | None = None,
    digit_ocr: DigitSegmentOCR | None = None,
) -> dict[str, Any]:
    """多图批处理融合入口：去重合并列表与详情页截图（详情页信息覆盖列表页）。"""
    d_ocr = digit_ocr or DigitSegmentOCR(min_confidence=0.40)
    resolved_ocr = _resolve_ocr_fn(ocr_fn, ocr_model_dir)

    merged_ops: dict[str, dict[str, Any]] = {}
    all_unresolved: list[dict[str, Any]] = []

    for img_idx, item in enumerate(images):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], str):
            raw_img, mode = item[0], item[1].lower()
        else:
            raw_img = item  # type: ignore[assignment]
            rgb = _to_rgb_array(raw_img)
            mode = _infer_screenshot_mode(rgb)

        if mode == "detail":
            res = parse_operator_detail_screenshot(
                raw_img,
                ocr_fn=resolved_ocr,
                known_names=known_names,
                digit_ocr=d_ocr,
            )
        else:
            res = parse_roster_grid_screenshot(
                raw_img,
                ocr_fn=resolved_ocr,
                known_names=known_names,
                digit_ocr=d_ocr,
            )

        for op in res.get("own_opers") or ():
            name = str(op.get("name") or "").strip()
            if not name:
                continue
            cur = merged_ops.get(name)
            if cur is None:
                merged_ops[name] = dict(op)
                continue
            # 详情页优先级高于列表页；保留确证技能等级与较高精英阶段对应的等级
            prev_elite = int(cur.get("elite") or 0)
            new_elite = int(op.get("elite") or 0)
            if new_elite > prev_elite:
                cur["elite"] = new_elite
                cur["level"] = int(op.get("level") or 1)
            elif new_elite == prev_elite:
                cur["level"] = max(int(cur.get("level") or 1), int(op.get("level") or 1))
            # 若 new_elite < prev_elite，保留原有更高精英阶及其对应等级
            cur["potential"] = max(int(cur.get("potential") or 1), int(op.get("potential") or 1))
            if op.get("skill_verified") and op.get("skill_level") is not None:
                cur["skill_level"] = int(op["skill_level"])
                cur["skill_verified"] = True

        for unres in res.get("unresolved") or ():
            rec = dict(unres)
            rec["image_index"] = img_idx
            rec["screenshot_type"] = mode
            all_unresolved.append(rec)

    own_opers = [merged_ops[k] for k in sorted(merged_ops)]
    return {
        "schema": "roster_state/1.0",
        "provenance": "visual_screenshot",
        "n_own": len(own_opers),
        "n_unresolved": len(all_unresolved),
        "provenance_counts": {"visual_screenshot": len(own_opers)},
        "own_opers": own_opers,
        "unresolved": all_unresolved,
    }
