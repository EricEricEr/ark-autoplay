"""enemy_det：零重型依赖的轻量格级粗视觉敌情与友军血条感知器。

严格保持纯 NumPy 实现（零 ``cv2``、``torch``、``bridge``、``MaaCore`` 依赖），
供 ``ark_core`` 与阶段 5 桌面端 ``client`` 直接在 CPU 实时调用，
与 ``v10`` / ``retrain_v10_4`` 训练与推理期的粗视觉四档离散口径对齐：
- 敌情存在强度 ``presence_level`` 量化集合：``{0.0, 0.33, 0.67, 1.0}``；
- 友方粗粒度血量 ``hp_ratio_coarse`` 量化集合：``{0.25, 0.50, 0.75, 1.0}``；
- 格级视觉特征 ``coarse_vis_grid`` 形状 ``(rows * cols, 4)``，四通道依次为：
  ``[presence_level, hp_bar_flag, motion_norm, near_goal_alert]``。
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ark_core.perception.hud import HUD_HEIGHT, HUD_WIDTH, normalize_frame_720p

ENEMY_PRESENCE_LEVELS: tuple[float, float, float, float] = (0.0, 0.33, 0.67, 1.0)
ALLY_HP_LEVELS: tuple[float, float, float, float] = (0.25, 0.50, 0.75, 1.0)


def quantize_enemy_presence_level(score: float) -> float:
    """将连续敌情置信强度量化到 ``{0.0, 0.33, 0.67, 1.0}`` 四档。"""
    v = float(score)
    if v < 0.18:
        return 0.0
    if v < 0.48:
        return 0.33
    if v < 0.82:
        return 0.67
    return 1.0


def quantize_ally_hp_ratio(ratio: float) -> float:
    """将友方血条填充比例量化到 ``{0.25, 0.50, 0.75, 1.0}`` 四档。"""
    v = float(ratio)
    if v <= 0.35:
        return 0.25
    if v <= 0.62:
        return 0.50
    if v <= 0.86:
        return 0.75
    return 1.0


def _ensure_rgb_u8(frame: Any) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
        if arr.shape[0] == HUD_HEIGHT and arr.shape[1] == HUD_WIDTH:
            return arr
        return np.ascontiguousarray(arr)
    return normalize_frame_720p(arr)


def _dilate_bool_3x3(mask: np.ndarray) -> np.ndarray:
    if mask.size == 0:
        return mask.copy()
    padded = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    h, w = mask.shape
    out = padded[1 : h + 1, 1 : w + 1].copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def _compute_red_candidates(rgb: np.ndarray, *, loose: bool = False) -> np.ndarray:
    r_u8 = rgb[..., 0]
    g_u8 = rgb[..., 1]
    b_u8 = rgb[..., 2]
    if loose:
        cand = (r_u8 >= 152) & (g_u8 <= 142) & (b_u8 <= 105)
        return cand & ((r_u8 - g_u8) >= 38) & ((r_u8 - b_u8) >= 65)
    cand = (r_u8 >= 175) & (g_u8 <= 128) & (b_u8 <= 88)
    return cand & ((r_u8 - g_u8) >= 58) & ((r_u8 - b_u8) >= 95)


def _compute_thick_static_red_mask(rgb: np.ndarray, min_thickness: int = 7) -> np.ndarray:
    """仅标记首帧中垂直厚度较大的静态红背景（红门/岩浆），避免屏蔽细长敌方血条。"""
    red_bg = _compute_red_candidates(rgb, loose=True)
    if not red_bg.any():
        return red_bg
    k = max(3, int(min_thickness))
    h, w = red_bg.shape
    if h < k:
        return np.zeros_like(red_bg)
    csum = np.zeros((h + 1, w), dtype=np.int32)
    np.cumsum(red_bg, axis=0, out=csum[1:])
    win = csum[k:] - csum[:-k]
    thick_start = win >= (k - 1)
    if not thick_start.any():
        return np.zeros_like(red_bg)
    thick = np.zeros_like(red_bg)
    for offset in range(k):
        thick[offset : offset + h - k + 1] |= thick_start
    return _dilate_bool_3x3(thick)


def build_battlefield_valid_mask(
    frame_hw: tuple[int, int],
    *,
    exclude_bottom_cards_ratio: float = 0.835,
    exclude_left_panel: bool = False,
    left_panel_ratio: float = 0.34,
    extra_occluded_rects: Sequence[Sequence[int | float]] | None = None,
) -> np.ndarray:
    """生成 ``(H, W)`` 布尔有效战场视野掩码，屏蔽固定 HUD 与可选遮挡区。"""
    fh = max(1, int(frame_hw[0]))
    fw = max(1, int(frame_hw[1]))
    valid = np.ones((fh, fw), dtype=bool)

    bottom_cut = max(0, min(fh, int(round(float(exclude_bottom_cards_ratio) * fh))))
    valid[bottom_cut:, :] = False
    # 右上角倍速与暂停按钮
    valid[: int(round(0.13 * fh)), int(round(0.80 * fw)) :] = False
    # 顶部中央生命值红心 / 击杀统计条
    valid[
        : int(round(0.085 * fh)),
        int(round(0.28 * fw)) : int(round(0.76 * fw)),
    ] = False
    # 右下角费用数字底板
    valid[int(round(0.68 * fh)) :, int(round(0.88 * fw)) :] = False

    if exclude_left_panel:
        left_cut = max(0, min(fw, int(round(float(left_panel_ratio) * fw))))
        valid[:, :left_cut] = False

    if extra_occluded_rects:
        for rect in extra_occluded_rects:
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                continue
            if not all(
                isinstance(v, numbers.Real) and not isinstance(v, bool) for v in rect
            ):
                continue
            x1 = max(0, min(fw, int(round(float(rect[0])))))
            y1 = max(0, min(fh, int(round(float(rect[1])))))
            x2 = max(0, min(fw, int(round(float(rect[0]) + float(rect[2])))))
            y2 = max(0, min(fh, int(round(float(rect[1]) + float(rect[3])))))
            if x2 > x1 and y2 > y1:
                valid[y1:y2, x1:x2] = False
    return valid


def compute_tile_rects(
    frame_wh: tuple[int, int],
    grid_hw: tuple[int, int],
    *,
    camera: Any | None = None,
    elevation: float = 0.0,
) -> np.ndarray:
    """计算目标分辨率下每格屏幕投影包围框 ``(rows, cols, 4)``，元素为 ``[x, y, w, h]``。"""
    fw = max(1, int(frame_wh[0]))
    fh = max(1, int(frame_wh[1]))
    rows = max(1, int(grid_hw[0]))
    cols = max(1, int(grid_hw[1]))
    out = np.zeros((rows, cols, 4), dtype=np.int32)

    proj = camera
    if proj is not None and callable(getattr(proj, "scale_to_resolution", None)):
        proj = proj.scale_to_resolution(fw, fh)

    if proj is not None and callable(getattr(proj, "tile_bounding_box", None)):
        for r in range(rows):
            for c in range(cols):
                try:
                    x1, y1, x2, y2 = proj.tile_bounding_box(r, c, elevation=elevation)
                except TypeError:
                    x1, y1, x2, y2 = proj.tile_bounding_box(r, c)
                ix1 = max(0, min(fw - 1, int(round(float(x1)))))
                iy1 = max(0, min(fh - 1, int(round(float(y1)))))
                ix2 = max(ix1 + 4, min(fw, int(round(float(x2)))))
                iy2 = max(iy1 + 4, min(fh, int(round(float(y2)))))
                out[r, c] = (ix1, iy1, max(1, ix2 - ix1), max(1, iy2 - iy1))
        return out

    if proj is not None and callable(getattr(proj, "project_tiles", None)):
        rr_g, cc_g = np.meshgrid(
            np.arange(rows, dtype=np.float64),
            np.arange(cols, dtype=np.float64),
            indexing="ij",
        )
        cx, cy = proj.project_tiles(rr_g.reshape(-1), cc_g.reshape(-1), elevation=elevation)
        cx = cx.reshape(rows, cols)
        cy = cy.reshape(rows, cols)
        default_w = max(8.0, 0.84 * fw / float(cols))
        default_h = max(8.0, 0.69 * fh / float(rows))
        for r in range(rows):
            for c in range(cols):
                tw = abs(cx[r, min(cols - 1, c + 1)] - cx[r, max(0, c - 1)])
                tw = tw / 2.0 if 0 < c < cols - 1 else (tw if cols > 1 else default_w)
                th = abs(cy[min(rows - 1, r + 1), c] - cy[max(0, r - 1), c])
                th = th / 2.0 if 0 < r < rows - 1 else (th if rows > 1 else default_h)
                tw = max(8.0, float(tw))
                th = max(8.0, float(th))
                ix1 = max(0, min(fw - 1, int(round(float(cx[r, c]) - 0.5 * tw))))
                iy1 = max(0, min(fh - 1, int(round(float(cy[r, c]) - 0.5 * th))))
                iw = max(4, min(fw - ix1, int(round(tw))))
                ih = max(4, min(fh - iy1, int(round(th))))
                out[r, c] = (ix1, iy1, iw, ih)
        return out

    # 纯几何均匀视口网格切分回退（对齐 720p 主战场区域）
    x_left = 0.08 * fw
    x_right = 0.92 * fw
    y_top = 0.11 * fh
    y_bot = 0.80 * fh
    step_x = (x_right - x_left) / float(cols)
    step_y = (y_bot - y_top) / float(rows)
    for r in range(rows):
        for c in range(cols):
            ix1 = max(0, min(fw - 1, int(round(x_left + c * step_x))))
            iy1 = max(0, min(fh - 1, int(round(y_top + r * step_y))))
            iw = max(4, min(fw - ix1, int(round(step_x))))
            ih = max(4, min(fh - iy1, int(round(step_y))))
            out[r, c] = (ix1, iy1, iw, ih)
    return out


@dataclass(frozen=True)
class EnemyHpBarHit:
    """单格敌方红/橙横向血条检测结果。"""

    detected: bool
    bar_count_est: int
    red_pixel_count: int
    strength: float


def detect_enemy_hp_bar_in_tile(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    tile_rect: Sequence[int],
    *,
    static_red_mask: np.ndarray | None = None,
) -> EnemyHpBarHit:
    """在单格及其头顶窗口检测敌方红/橙色横向生命条（带窄厚度与暗色血槽底框校验）。"""
    fh, fw = rgb.shape[:2]
    tx, ty, tw, th = (int(tile_rect[i]) for i in range(4))
    if tw < 6 or th < 6 or fh < 16 or fw < 16:
        return EnemyHpBarHit(False, 0, 0, 0.0)

    rx1 = max(0, tx + int(round(0.04 * tw)))
    rx2 = min(fw, tx + int(round(0.96 * tw)))
    ry1 = max(0, ty - int(round(0.45 * th)))
    ry2 = min(fh, ty + int(round(0.84 * th)))
    if rx2 - rx1 < 6 or ry2 - ry1 < 4:
        return EnemyHpBarHit(False, 0, 0, 0.0)

    sub_valid = valid_mask[ry1:ry2, rx1:rx2]
    if not sub_valid.any():
        return EnemyHpBarHit(False, 0, 0, 0.0)

    patch_u8 = rgb[ry1:ry2, rx1:rx2]
    r_u8 = patch_u8[..., 0]
    g_u8 = patch_u8[..., 1]
    b_u8 = patch_u8[..., 2]
    cand_red = sub_valid & (r_u8 >= 175) & (g_u8 <= 128) & (b_u8 <= 88)
    if static_red_mask is not None and static_red_mask.shape == (fh, fw):
        cand_red = cand_red & (~static_red_mask[ry1:ry2, rx1:rx2])
    if not cand_red.any():
        return EnemyHpBarHit(False, 0, 0, 0.0)

    red_px = cand_red & ((r_u8 - g_u8) >= 58) & ((r_u8 - b_u8) >= 95)
    total_red = int(np.count_nonzero(red_px))
    sx = float(fw) / float(HUD_WIDTH)
    sy = float(fh) / float(HUD_HEIGHT)
    min_bar_len = max(6, int(round(10.0 * sx)))
    if total_red < min_bar_len:
        return EnemyHpBarHit(False, 0, total_red, 0.0)

    candidate_rows = np.flatnonzero(red_px.sum(axis=1) >= min_bar_len)
    if candidate_rows.size == 0:
        return EnemyHpBarHit(False, 0, total_red, 0.0)

    lum_scaled = (
        299 * r_u8.astype(np.uint32)
        + 587 * g_u8.astype(np.uint32)
        + 114 * b_u8.astype(np.uint32)
    )
    max_c = np.maximum(np.maximum(r_u8, g_u8), b_u8)
    min_c = np.minimum(np.minimum(r_u8, g_u8), b_u8)
    low_chroma = (max_c - min_c) <= 28
    abs_black_trough = sub_valid & low_chroma & (lum_scaled <= 36000)

    max_bar_thickness = max(4, int(round(5.0 * sy)))
    half_vert_win = max(3, max_bar_thickness)
    ph, pw = red_px.shape
    valid_bar_bands = 0
    last_band_y = -10
    peak_span_ratio = 0.0

    for ry in candidate_rows.tolist():
        xs = np.flatnonzero(red_px[ry])
        if xs.size < min_bar_len:
            continue
        bg_y_up = max(0, ry - max(4, int(round(6.0 * sy))))
        bg_y_dn = min(ph - 1, ry + max(4, int(round(6.0 * sy))))
        bg_ref_lum = (lum_scaled[bg_y_up, :] + lum_scaled[bg_y_dn, :]) // 2
        rel_dark_row = (
            sub_valid
            & low_chroma
            & (lum_scaled <= 54000)
            & (lum_scaled + 10000 <= bg_ref_lum[None, :])
        )
        trough_mask = abs_black_trough | rel_dark_row

        gaps = np.diff(xs)
        runs = np.split(xs, np.flatnonzero(gaps > 2) + 1)
        best_seg_len = 0
        for seg in runs:
            if seg.size == 0:
                continue
            x0 = int(seg[0])
            x1 = int(seg[-1]) + 1
            seg_len = x1 - x0
            if seg_len < min_bar_len:
                continue

            v_lo = max(0, ry - half_vert_win)
            v_hi = min(ph, ry + half_vert_win + 1)
            col_thick = red_px[v_lo:v_hi, x0:x1].sum(axis=0)
            thin_ratio = float(
                np.count_nonzero((col_thick >= 1) & (col_thick <= max_bar_thickness))
            ) / float(max(1, seg_len))
            if thin_ratio < 0.76:
                continue

            y_up = max(0, ry - max_bar_thickness)
            y_dn = min(ph - 1, ry + max_bar_thickness)
            if (
                float(red_px[y_up, x0:x1].mean()) > 0.24
                or float(red_px[y_dn, x0:x1].mean()) > 0.24
            ):
                continue

            dx0 = max(0, x0 - 1)
            dx1 = min(pw, x1 + max(4, int(round(10.0 * sx))))
            dy0 = max(0, ry - max(2, int(round(2.5 * sy))))
            dy1 = min(ph, ry + max(3, int(round(3.5 * sy))))
            local_dark = int(trough_mask[dy0:dy1, dx0:dx1].sum())
            right_dark = int(
                trough_mask[
                    max(0, ry - 1) : min(ph, ry + 2),
                    x1 : min(pw, x1 + max(5, int(round(12.0 * sx)))),
                ].sum()
            )
            if local_dark < max(4, seg_len // 2) and right_dark < max(3, int(round(4.0 * sx))):
                continue
            if seg_len > best_seg_len:
                best_seg_len = seg_len

        if best_seg_len < min_bar_len:
            continue
        peak_span_ratio = max(peak_span_ratio, float(best_seg_len) / max(float(pw), 1.0))
        if ry - last_band_y >= max(3, int(round(4.0 * sy))):
            valid_bar_bands += 1
            last_band_y = ry

    if valid_bar_bands <= 0:
        return EnemyHpBarHit(False, 0, total_red, 0.0)

    strength = min(
        1.0,
        0.52 + 0.22 * min(valid_bar_bands, 2) + 0.25 * min(1.0, peak_span_ratio * 2.0),
    )
    return EnemyHpBarHit(True, valid_bar_bands, total_red, round(float(strength), 3))


@dataclass(frozen=True)
class AllyHpBarHit:
    """在场友方干员粗粒度生命条视觉检测结果。"""

    bar_visible: bool
    fill_ratio: float
    hp_ratio_coarse: float
    under_pressure: int


def detect_ally_hp_bar_in_tile(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    tile_rect: Sequence[int],
    *,
    nearby_enemy_active: bool = False,
) -> AllyHpBarHit:
    """检测在场友方干员所在格周边的蓝/青/绿生命条，满血默认返回 ``1.0``。"""
    default_hit = AllyHpBarHit(False, 1.0, 1.0, 1 if nearby_enemy_active else 0)
    fh, fw = rgb.shape[:2]
    tx, ty, tw, th = (int(tile_rect[i]) for i in range(4))
    if tw < 6 or th < 6:
        return default_hit

    rx1 = max(0, tx - int(round(0.08 * tw)))
    rx2 = min(fw, tx + int(round(1.08 * tw)))
    ry1 = max(0, ty - int(round(0.35 * th)))
    ry2 = min(fh, ty + int(round(1.18 * th)))
    if rx2 - rx1 < 8 or ry2 - ry1 < 4:
        return default_hit

    sub_valid = valid_mask[ry1:ry2, rx1:rx2]
    if not sub_valid.any():
        return default_hit

    patch_u8 = rgb[ry1:ry2, rx1:rx2]
    r_u8 = patch_u8[..., 0]
    g_u8 = patch_u8[..., 1]
    b_u8 = patch_u8[..., 2]
    max_gb = np.maximum(g_u8, b_u8)
    ally_px = sub_valid & (r_u8 <= 145) & (max_gb >= 170) & ((max_gb - r_u8) >= 50)

    sx = float(fw) / float(HUD_WIDTH)
    min_fill_px = max(3, int(round(5.0 * sx)))
    expected_full_w = max(max(8.0, 14.0 * sx), min(float(tw) * 0.62, 46.0 * sx))
    if int(np.count_nonzero(ally_px)) < min_fill_px:
        return default_hit

    cand_rows = np.flatnonzero(ally_px.sum(axis=1) >= min_fill_px)
    if cand_rows.size == 0:
        return default_hit

    ph, pw = ally_px.shape
    lum = (
        0.299 * r_u8.astype(np.float32)
        + 0.587 * g_u8.astype(np.float32)
        + 0.114 * b_u8.astype(np.float32)
    )
    chroma = np.maximum(r_u8, max_gb) - np.minimum(r_u8, np.minimum(g_u8, b_u8))
    best_score = -1.0
    best_fill = 1.0

    for ry in cand_rows.tolist():
        if float(ally_px[max(0, ry - 4) : min(ph, ry + 5), :].mean()) > 0.60:
            continue
        xs = np.flatnonzero(ally_px[ry])
        runs = np.split(xs, np.flatnonzero(np.diff(xs) > 2) + 1)
        longest = max(runs, key=lambda seg: seg.size)
        if longest.size < min_fill_px:
            continue
        x_start = int(longest[0])
        x_end = int(longest[-1]) + 1
        filled_w = float(x_end - x_start)

        bg_ref = 0.5 * (lum[max(0, ry - 7), :] + lum[min(ph - 1, ry + 8), :])
        max_scan_x = min(pw, x_start + int(round(expected_full_w * 1.35)))
        empty_w = 0
        miss = 1
        for xc in range(x_end, max_scan_x):
            lv = float(lum[ry, xc])
            is_trough = (
                bool(sub_valid[ry, xc])
                and lv <= 46.0
                and int(chroma[ry, xc]) <= 24
                and (float(bg_ref[xc]) - lv >= 10.0 or lv <= 30.0)
            )
            if is_trough:
                empty_w += 1
            elif miss > 0:
                miss -= 1
            else:
                break

        if empty_w >= max(2, int(round(3.0 * sx))):
            denom = max(filled_w + float(empty_w), expected_full_w * 0.65)
        else:
            denom = filled_w if filled_w >= expected_full_w * 0.78 else expected_full_w
        fill_ratio = max(0.05, min(1.0, filled_w / max(denom, 1.0)))
        score = filled_w + 0.85 * float(empty_w)
        if score > best_score:
            best_score = score
            best_fill = fill_ratio

    if best_score < 0.0:
        return default_hit

    coarse = quantize_ally_hp_ratio(best_fill)
    pressure = 1 if (coarse <= 0.75 or nearby_enemy_active) else 0
    return AllyHpBarHit(True, round(float(best_fill), 3), coarse, pressure)


@dataclass(frozen=True)
class CoarseEnemyGridObservation:
    """单帧格级粗视觉态势观测结果。"""

    coarse_vis_grid: np.ndarray
    presence_grid: np.ndarray
    hp_bar_grid: np.ndarray
    motion_grid: np.ndarray
    near_goal_alert_grid: np.ndarray
    active_cell_count: int
    max_near_goal_alert: float
    flash_suppressed: bool
    ally_hp_by_cell: dict[int, AllyHpBarHit] = field(default_factory=dict)


class CoarseEnemyGridDetector:
    """基于静态底图 EMA 前景差分 + 红橙敌血条 + 蓝青友血条的轻量格级检测器。"""

    def __init__(
        self,
        grid_hw: tuple[int, int] = (8, 12),
        *,
        camera: Any | None = None,
        bg_ema_alpha: float = 0.03,
        global_flash_ratio_threshold: float = 0.55,
        goal_cells: Sequence[tuple[int, int]] = (),
    ) -> None:
        h, w = int(grid_hw[0]), int(grid_hw[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"grid_hw 必须为正整数二元组，收到 {grid_hw}")
        self.grid_hw = (h, w)
        self.camera = camera
        self.bg_ema_alpha = float(max(0.0, min(0.5, bg_ema_alpha)))
        self.global_flash_ratio_threshold = float(global_flash_ratio_threshold)
        self.goal_cells: tuple[tuple[int, int], ...] = tuple(
            (int(r), int(c)) for r, c in goal_cells
        )

        self._clean_bg_ema: np.ndarray | None = None
        self._clean_bg_u8: np.ndarray | None = None
        self._prev_rgb_u8: np.ndarray | None = None
        self._static_red_mask: np.ndarray | None = None
        self._obs_ticks: int = 0
        self._cached_rect_hw: tuple[int, int] | None = None
        self._cached_rects: np.ndarray | None = None
        self._cached_valid_key: tuple[int, int, bool] | None = None
        self._cached_valid_mask: np.ndarray | None = None

    def reset(self) -> None:
        """新开对局时清空背景底图 EMA 与静态红背景缓存。"""
        self._clean_bg_ema = None
        self._clean_bg_u8 = None
        self._prev_rgb_u8 = None
        self._static_red_mask = None
        self._obs_ticks = 0

    def seed_background(self, frame_rgb: Any) -> None:
        """使用已知开局空场帧初始化静态背景 EMA 与全量静态红背景掩码。"""
        rgb = _ensure_rgb_u8(frame_rgb)
        self._clean_bg_ema = rgb.astype(np.float32)
        self._clean_bg_u8 = rgb.copy()
        self._prev_rgb_u8 = rgb.copy()
        self._static_red_mask = _dilate_bool_3x3(_compute_red_candidates(rgb, loose=True))
        self._obs_ticks = 0

    def _get_rects(self, fw: int, fh: int) -> np.ndarray:
        if self._cached_rect_hw != (fw, fh) or self._cached_rects is None:
            self._cached_rects = compute_tile_rects((fw, fh), self.grid_hw, camera=self.camera)
            self._cached_rect_hw = (fw, fh)
        return self._cached_rects

    def _get_valid_mask(self, fh: int, fw: int, exclude_left_panel: bool) -> np.ndarray:
        key = (fh, fw, bool(exclude_left_panel))
        if self._cached_valid_key != key or self._cached_valid_mask is None:
            self._cached_valid_mask = build_battlefield_valid_mask(
                (fh, fw),
                exclude_left_panel=exclude_left_panel,
            )
            self._cached_valid_key = key
        return self._cached_valid_mask

    def observe(
        self,
        frame_rgb: Any,
        *,
        deployed_cells: Iterable[int] = (),
        goal_cells: Sequence[tuple[int, int]] | None = None,
        exclude_left_panel: bool = False,
    ) -> CoarseEnemyGridObservation:
        """分析单帧战斗 RGB 图像，输出 ``(rows * cols, 4)`` 粗视觉态势张量与友军血量。"""
        rgb = _ensure_rgb_u8(frame_rgb)
        fh, fw = rgb.shape[:2]
        rows, cols = self.grid_hw
        rects = self._get_rects(fw, fh)
        valid_mask = self._get_valid_mask(fh, fw, exclude_left_panel)

        first_or_reset = self._clean_bg_u8 is None or self._clean_bg_u8.shape != rgb.shape
        flash_suppressed = False
        sum_bg: np.ndarray | None = None
        sum_prev: np.ndarray | None = None

        if first_or_reset:
            self._clean_bg_ema = rgb.astype(np.float32)
            self._clean_bg_u8 = rgb.copy()
            self._prev_rgb_u8 = rgb.copy()
            self._static_red_mask = _compute_thick_static_red_mask(rgb)
            self._obs_ticks = 1
        else:
            assert self._clean_bg_u8 is not None and self._prev_rgb_u8 is not None
            rgb_i16 = rgb.astype(np.int16)
            sum_bg = np.abs(rgb_i16 - self._clean_bg_u8.astype(np.int16)).sum(axis=-1)
            sum_prev = np.abs(rgb_i16 - self._prev_rgb_u8.astype(np.int16)).sum(axis=-1)
            valid_cnt = max(1, int(np.count_nonzero(valid_mask)))
            changed_ratio = float(np.count_nonzero((sum_prev >= 90) & valid_mask)) / float(
                valid_cnt
            )
            if changed_ratio >= self.global_flash_ratio_threshold:
                flash_suppressed = True
            self._obs_ticks += 1

        ally_cell_set = {int(c) for c in deployed_cells if 0 <= int(c) < rows * cols}
        ally_coords = {divmod(c, cols) for c in ally_cell_set}

        presence = np.zeros((rows, cols), dtype=np.float32)
        hp_bar = np.zeros((rows, cols), dtype=np.float32)
        motion = np.zeros((rows, cols), dtype=np.float32)
        near_goal = np.zeros((rows, cols), dtype=np.float32)

        for r in range(rows):
            for c in range(cols):
                rect = rects[r, c]
                hit = detect_enemy_hp_bar_in_tile(
                    rgb,
                    valid_mask,
                    rect,
                    static_red_mask=self._static_red_mask,
                )
                hp_flag = 1.0 if hit.detected else 0.0
                motion_norm = 0.0

                if not first_or_reset and not flash_suppressed:
                    assert sum_bg is not None and sum_prev is not None
                    tx, ty, tw, th = (int(rect[i]) for i in range(4))
                    mx1 = max(0, tx + int(round(0.12 * tw)))
                    mx2 = min(fw, tx + int(round(0.88 * tw)))
                    my1 = max(0, ty - int(round(0.15 * th)))
                    my2 = min(fh, ty + int(round(0.88 * th)))
                    sub_v = valid_mask[my1:my2, mx1:mx2]
                    if sub_v.size >= 16:
                        v_cnt = int(np.count_nonzero(sub_v))
                        if v_cnt * 4 >= sub_v.size:
                            sub_bg = sum_bg[my1:my2, mx1:mx2]
                            if int(sub_bg.max()) >= 72:
                                bg_d = sub_bg[sub_v]
                                pr_d = sum_prev[my1:my2, mx1:mx2][sub_v]
                                inv_v = 1.0 / float(v_cnt)
                                moving_ratio = (
                                    float(np.count_nonzero((bg_d >= 72) & (pr_d >= 36))) * inv_v
                                )
                                strong_ratio = float(np.count_nonzero(bg_d >= 114)) * inv_v
                                fg_ratio = max(
                                    moving_ratio,
                                    0.75 * strong_ratio
                                    if (strong_ratio >= 0.14 or float(pr_d.mean()) >= 12.0)
                                    else 0.0,
                                )
                                raw_m = min(1.0, fg_ratio / 0.22)
                                if (r, c) in ally_coords and not hit.detected:
                                    raw_m = max(0.0, (raw_m - 0.28) * 0.45)
                                motion_norm = round(float(raw_m), 3)

                if hit.detected:
                    raw_pres = max(
                        0.67,
                        0.68 + (0.22 if hit.bar_count_est >= 2 else 0.0) + 0.25 * motion_norm,
                    )
                else:
                    raw_pres = 0.80 * motion_norm

                presence[r, c] = quantize_enemy_presence_level(raw_pres)
                hp_bar[r, c] = hp_flag
                motion[r, c] = motion_norm

        eff_goals = self.goal_cells if goal_cells is None else tuple(goal_cells)
        if eff_goals:
            active_rcs = np.argwhere(presence > 0.0)
            for ri_np, ci_np in active_rcs:
                ri, ci = int(ri_np), int(ci_np)
                dist = min(abs(ri - gr) + abs(ci - gc) for gr, gc in eff_goals)
                alert_v = max(0.0, min(1.0, (5.0 - float(dist)) / 5.0)) * float(presence[ri, ci])
                near_goal[ri, ci] = round(alert_v, 3)

        ally_hp_by_cell: dict[int, AllyHpBarHit] = {}
        for cell_idx in sorted(ally_cell_set):
            ri, ci = divmod(cell_idx, cols)
            nearby = bool(presence[ri, ci] > 0.0)
            if not nearby:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = ri + dr, ci + dc
                    if 0 <= nr < rows and 0 <= nc < cols and float(presence[nr, nc]) >= 0.67:
                        nearby = True
                        break
            ally_hp_by_cell[cell_idx] = detect_ally_hp_bar_in_tile(
                rgb,
                valid_mask,
                rects[ri, ci],
                nearby_enemy_active=nearby,
            )

        if (
            self._clean_bg_ema is not None
            and not first_or_reset
            and not flash_suppressed
            and self.bg_ema_alpha > 0.0
            and (self._obs_ticks % 4 == 0)
        ):
            assert sum_bg is not None and sum_prev is not None
            static_mask = valid_mask & (sum_prev < 24) & (sum_bg < 66)
            for r in range(rows):
                for c in range(cols):
                    if presence[r, c] > 0.0 or (r, c) in ally_coords:
                        tx, ty, tw, th = (int(rects[r, c, i]) for i in range(4))
                        y_lo = max(0, ty - int(round(0.45 * th)))
                        y_hi = min(fh, ty + th)
                        x_lo = max(0, tx)
                        x_hi = min(fw, tx + tw)
                        static_mask[y_lo:y_hi, x_lo:x_hi] = False
            if static_mask.any():
                alpha = min(0.5, self.bg_ema_alpha * 4.0)
                self._clean_bg_ema[static_mask] += alpha * (
                    rgb[static_mask].astype(np.float32) - self._clean_bg_ema[static_mask]
                )
                self._clean_bg_u8 = np.clip(np.rint(self._clean_bg_ema), 0.0, 255.0).astype(
                    np.uint8
                )

        if not first_or_reset:
            self._prev_rgb_u8 = rgb.copy()

        vis_grid = np.stack((presence, hp_bar, motion, near_goal), axis=-1).reshape(rows * cols, 4)
        return CoarseEnemyGridObservation(
            coarse_vis_grid=vis_grid.astype(np.float32, copy=False),
            presence_grid=presence,
            hp_bar_grid=hp_bar,
            motion_grid=motion,
            near_goal_alert_grid=near_goal,
            active_cell_count=int(np.count_nonzero(presence > 0.0)),
            max_near_goal_alert=float(near_goal.max()) if near_goal.size > 0 else 0.0,
            flash_suppressed=flash_suppressed,
            ally_hp_by_cell=ally_hp_by_cell,
        )


__all__ = [
    "ALLY_HP_LEVELS",
    "ENEMY_PRESENCE_LEVELS",
    "AllyHpBarHit",
    "CoarseEnemyGridDetector",
    "CoarseEnemyGridObservation",
    "EnemyHpBarHit",
    "build_battlefield_valid_mask",
    "compute_tile_rects",
    "detect_ally_hp_bar_in_tile",
    "detect_enemy_hp_bar_in_tile",
    "quantize_ally_hp_ratio",
    "quantize_enemy_presence_level",
]
