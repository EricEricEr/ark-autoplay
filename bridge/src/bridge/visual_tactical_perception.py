"""零内存粗粒度视觉态势感知模块（100% 零 maacore / asst 运行时依赖）。

设计目标
--------
在严格遵守“成品不读游戏内存、零 MAA 运行时依赖、仅消费 RGB 截图与公开关卡几何”
的前提下，为 ``Skill`` / ``Retreat`` / ``StageDevice`` 决策提供与 ``v10`` 同构的
粗粒度可见态势：

1. **格级粗粒度敌情感知**：
   - 结合 ``TilePosProjector`` / ``BattleCameraModel`` 或 ``tile_rects`` 检测：
     ① 敌方头顶红/橙色生命条像素簇（高置信接敌/已受伤敌人）；
     ② 相对于静态干净开战底图（首拍底图初始化 + 慢速 EMA 更新）的前景运动能量
       （捕捉满血未亮血条的行进敌人，并对已知在场友军待机微动做衰减）；
   - 输出每格 ``[enemy_presence_level, enemy_hp_bar_detected, motion_intensity_norm]``
     以及全局 ``active_enemy_tiles_count``、``nearest_goal_enemy_dist``。
2. **在场友方干员粗粒度血条感知**：
   - 针对在场干员所在格底部/周边的蓝/青/绿友方生命条（排除橙黄 SP 技力条干扰），
     提取 ``hp_ratio_coarse``（``1.0/0.75/0.50/0.25``）与 ``under_pressure``。
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

try:
    import cv2 as _cv2  # type: ignore[import-not-found]
except ImportError:
    _cv2 = None

HUD_LOGICAL_WIDTH = 1280
HUD_LOGICAL_HEIGHT = 720

# 友方血量与格级敌情的离散量化档位（与 v10 学生网络输入严格同构）
ENEMY_PRESENCE_LEVELS: tuple[float, float, float, float] = (0.0, 0.33, 0.67, 1.0)
ALLY_HP_COARSE_LEVELS: tuple[float, float, float, float] = (0.25, 0.50, 0.75, 1.0)

# 默认禁止地面行进的纯高台/围墙 tileKey 前缀（未显式传入 walkable_mask 时作兜底过滤）
_NON_WALKABLE_TILE_KEYS: frozenset[str] = frozenset(
    {
        "tile_forbidden",
        "tile_wall",
        "tile_deepwater",
        "tile_hole",
    }
)


def _to_rgb_array(frame: Any) -> np.ndarray:
    """将 PIL.Image 或 RGB/RGBA 数组规整为 ``(H, W, 3)`` uint8 RGB 数组。"""
    if hasattr(frame, "mode") and hasattr(frame, "convert"):
        rgb_img = frame if frame.mode == "RGB" else frame.convert("RGB")
        return np.asarray(rgb_img, dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"期望 3 通道 RGB 图像，收到 shape={arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def quantize_enemy_presence_level(raw_score: float) -> float:
    """将连续敌情置信度量化为 ``{0.0, 0.33, 0.67, 1.0}`` 四档。"""
    val = float(raw_score)
    if val >= 0.84:
        return 1.0
    if val >= 0.50:
        return 0.67
    if val >= 0.22:
        return 0.33
    return 0.0


def quantize_ally_hp_ratio(fill_ratio: float) -> float:
    """将友方血条填充比例量化为 ``{1.0, 0.75, 0.50, 0.25}`` 四档。"""
    r = max(0.0, min(1.0, float(fill_ratio)))
    if r >= 0.86:
        return 1.0
    if r >= 0.62:
        return 0.75
    if r >= 0.38:
        return 0.50
    return 0.25


def build_battle_ui_valid_mask(
    frame_hw: tuple[int, int],
    *,
    exclude_bottom_cards_ratio: float = 0.835,
    exclude_left_panel: bool = False,
    left_panel_ratio: float = 0.34,
    extra_occluded_rects: Sequence[Sequence[int | float]] | None = None,
) -> np.ndarray:
    """生成 ``(H, W)`` 布尔有效战场视野掩码，屏蔽固定 HUD 与弹出面板干扰。

    屏蔽区域包括：
    - 底部待部署手牌栏（``y >= 0.835 * H``）；
    - 右上角暂停与 ``1X/2X`` 橙色倍速按钮（``x >= 0.80 * W, y <= 0.13 * H``）；
    - 顶部中央红心生命/击杀统计徽标（``0.28 * W <= x <= 0.76 * W, y <= 0.085 * H``）；
    - 右下角费用条与撤退提示区（``x >= 0.88 * W, y >= 0.68 * H``）；
    - 可选左侧干员详情半透明面板（``x < 0.34 * W``）及外部传入的手牌框。
    """
    fh = max(1, int(frame_hw[0]))
    fw = max(1, int(frame_hw[1]))
    valid = np.ones((fh, fw), dtype=bool)

    bottom_cut = max(0, min(fh, int(round(float(exclude_bottom_cards_ratio) * fh))))
    valid[bottom_cut:, :] = False

    # 右上角倍速 / 暂停按钮区
    valid[: int(round(0.13 * fh)), int(round(0.80 * fw)) :] = False
    # 顶部中央红心生命值 / 击杀面板（避免红心图标被误判为顶行敌人红血条）
    valid[
        : int(round(0.085 * fh)),
        int(round(0.28 * fw)) : int(round(0.76 * fw)),
    ] = False
    # 右下角 DP 费用数字底板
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


def detect_left_detail_panel_open(rgb: np.ndarray) -> bool:
    """轻量启发式检测左侧干员详情暗色半透明大面板是否处于展开态。"""
    fh, fw = rgb.shape[:2]
    if fh < 64 or fw < 96:
        return False
    # 先用左上撤退/取消亮白圆钮做 uint8 快速短路（常规战斗帧在此 <0.01ms 返回）
    retreat_btn = rgb[
        int(round(0.05 * fh)) : int(round(0.16 * fh)),
        int(round(0.02 * fw)) : int(round(0.10 * fw)),
    ]
    if retreat_btn.size == 0:
        return False
    bright_ring = (
        (retreat_btn[..., 0] > 225)
        & (retreat_btn[..., 1] > 225)
        & (retreat_btn[..., 2] > 225)
    )
    if float(np.count_nonzero(bright_ring)) / float(bright_ring.size) < 0.06:
        return False

    y1, y2 = int(round(0.18 * fh)), int(round(0.76 * fh))
    x1, x2 = int(round(0.02 * fw)), int(round(0.26 * fw))
    patch_u8 = rgb[y1:y2, x1:x2]
    if patch_u8.size == 0:
        return False
    # uint8 下 max >= min 恒成立，绝无无符号下溢
    chroma_u8 = patch_u8.max(axis=-1) - patch_u8.min(axis=-1)
    if float(np.count_nonzero(chroma_u8 < 18)) / float(chroma_u8.size) < 0.78:
        return False
    patch_f32 = patch_u8.astype(np.float32)
    lum = (
        0.299 * patch_f32[..., 0]
        + 0.587 * patch_f32[..., 1]
        + 0.114 * patch_f32[..., 2]
    )
    return bool(float(np.count_nonzero(lum < 58.0)) / float(lum.size) >= 0.72)


def _infer_grid_shape_from_projector(
    projector: Any | None,
    default_hw: tuple[int, int] = (8, 12),
) -> tuple[int, int]:
    if projector is None:
        return (max(1, int(default_hw[0])), max(1, int(default_hw[1])))
    lvl = getattr(projector, "level", None)
    if lvl is not None:
        rows = getattr(lvl, "rows", None)
        cols = getattr(lvl, "cols", None)
        if isinstance(rows, numbers.Integral) and isinstance(cols, numbers.Integral):
            return (max(1, int(rows)), max(1, int(cols)))
    rows_p = getattr(projector, "rows", None)
    cols_p = getattr(projector, "cols", None)
    if isinstance(rows_p, numbers.Integral) and isinstance(cols_p, numbers.Integral):
        return (max(1, int(rows_p)), max(1, int(cols_p)))
    return (max(1, int(default_hw[0])), max(1, int(default_hw[1])))


def _infer_walkable_mask_from_projector(
    projector: Any | None,
    rows: int,
    cols: int,
) -> np.ndarray:
    """未显式传入 walkable_mask 时，从 TilePosProjector.level 推断地面可行走掩码。"""
    mask = np.ones((rows, cols), dtype=bool)
    lvl = getattr(projector, "level", None)
    if lvl is None:
        return mask
    h_types = getattr(lvl, "height_types", None)
    t_keys = getattr(lvl, "tile_keys", None)
    for r in range(rows):
        for c in range(cols):
            is_high = False
            if (
                isinstance(h_types, (list, tuple))
                and r < len(h_types)
                and c < len(h_types[r])
            ):
                is_high = int(h_types[r][c]) > 0
            t_key = ""
            if (
                isinstance(t_keys, (list, tuple))
                and r < len(t_keys)
                and c < len(t_keys[r])
            ):
                t_key = str(t_keys[r][c] or "").strip().lower()
            if is_high or t_key in _NON_WALKABLE_TILE_KEYS:
                mask[r, c] = False
    return mask


def _infer_goal_positions_from_projector(
    projector: Any | None,
    rows: int,
    cols: int,
) -> list[tuple[int, int]]:
    """从 ``TilePosProjector.level.tile_keys`` 提取蓝门终点 ``tile_end`` 坐标。"""
    goals: list[tuple[int, int]] = []
    lvl = getattr(projector, "level", None)
    t_keys = getattr(lvl, "tile_keys", None) if lvl is not None else None
    if not isinstance(t_keys, (list, tuple)):
        return goals
    for r in range(min(rows, len(t_keys))):
        row_keys = t_keys[r]
        if not isinstance(row_keys, (list, tuple)):
            continue
        for c in range(min(cols, len(row_keys))):
            tk = str(row_keys[c] or "").strip().lower()
            if "end" in tk:
                goals.append((r, c))
    return goals


def build_tile_screen_rects(
    frame_wh: tuple[int, int],
    *,
    rows: int | None = None,
    cols: int | None = None,
    projector: Any | None = None,
    tile_rects: Sequence[Sequence[Sequence[int | float]]] | np.ndarray | None = None,
    coord_space: Literal["frame", "720p"] = "frame",
    ground_plane: bool = True,
) -> np.ndarray:
    """计算目标分辨率下每格屏幕投影包围框 ``(rows, cols, 4)``，元素为 ``[x, y, w, h]``。

    支持三种输入源：
    1. 显式传入 ``tile_rects``（形状 ``(rows, cols, 4)``，支持 ``720p`` 自动缩放）；
    2. 传入 ``ark_core.perception.tile_map.TilePosProjector`` 或 ``BattleCameraModel``；
    3. 纯几何回退视口网格切分。
    """
    fw = max(1, int(frame_wh[0]))
    fh = max(1, int(frame_wh[1]))

    if tile_rects is not None:
        arr = np.asarray(tile_rects, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"tile_rects 期望形状 (rows, cols, 4)，收到 {arr.shape}")
        sx = float(fw) / float(HUD_LOGICAL_WIDTH) if coord_space == "720p" else 1.0
        sy = float(fh) / float(HUD_LOGICAL_HEIGHT) if coord_space == "720p" else 1.0
        scaled = np.empty_like(arr, dtype=np.int32)
        scaled[..., 0] = np.clip(np.round(arr[..., 0] * sx), 0, max(0, fw - 1)).astype(
            np.int32
        )
        scaled[..., 1] = np.clip(np.round(arr[..., 1] * sy), 0, max(0, fh - 1)).astype(
            np.int32
        )
        scaled[..., 2] = np.maximum(4, np.round(arr[..., 2] * sx)).astype(np.int32)
        scaled[..., 3] = np.maximum(4, np.round(arr[..., 3] * sy)).astype(np.int32)
        scaled[..., 2] = np.minimum(fw - scaled[..., 0], scaled[..., 2])
        scaled[..., 3] = np.minimum(fh - scaled[..., 1], scaled[..., 3])
        return scaled

    inf_r, inf_c = _infer_grid_shape_from_projector(
        projector, default_hw=(rows or 8, cols or 12)
    )
    r_cnt = max(1, int(rows if rows is not None else inf_r))
    c_cnt = max(1, int(cols if cols is not None else inf_c))

    if projector is not None:
        proj = (
            projector.scale_to_resolution(fw, fh)
            if callable(getattr(projector, "scale_to_resolution", None))
            else projector
        )
        out = np.zeros((r_cnt, c_cnt, 4), dtype=np.int32)
        has_bbox = callable(getattr(proj, "tile_bounding_box", None))
        has_level = getattr(proj, "level", None) is not None
        for r in range(r_cnt):
            for c in range(c_cnt):
                if has_bbox and not has_level:
                    elev = (
                        0.0
                        if ground_plane
                        else float(getattr(proj, "highland_elevation", 0.0))
                    )
                    x1, y1, x2, y2 = proj.tile_bounding_box(r, c, elevation=elev)
                else:
                    corners = (
                        (r - 0.5, c - 0.5),
                        (r - 0.5, c + 0.5),
                        (r + 0.5, c + 0.5),
                        (r + 0.5, c - 0.5),
                    )
                    xs: list[float] = []
                    ys: list[float] = []
                    for cr, cc in corners:
                        if has_level:
                            if ground_plane:
                                ux, uy = proj.tile_to_pixel(
                                    cr, cc, side=False, is_highland=False
                                )
                            else:
                                ux, uy = proj.tile_to_pixel(cr, cc, side=False)
                        else:
                            ux, uy = proj.tile_to_pixel(cr, cc)
                        xs.append(float(ux))
                        ys.append(float(uy))
                    x1, x2 = min(xs), max(xs)
                    y1, y2 = min(ys), max(ys)

                ix1 = max(0, min(fw - 1, int(math.floor(x1))))
                iy1 = max(0, min(fh - 1, int(math.floor(y1))))
                ix2 = max(ix1 + 4, min(fw, int(math.ceil(x2))))
                iy2 = max(iy1 + 4, min(fh, int(math.ceil(y2))))
                out[r, c] = (ix1, iy1, max(1, ix2 - ix1), max(1, iy2 - iy1))
        return out

    # 纯几何均匀视口回退网格
    x_start = 0.08 * fw
    x_span = 0.84 * fw
    y_start = 0.11 * fh
    y_span = 0.69 * fh
    cell_w = x_span / float(c_cnt)
    cell_h = y_span / float(r_cnt)
    out = np.zeros((r_cnt, c_cnt, 4), dtype=np.int32)
    for r in range(r_cnt):
        for c in range(c_cnt):
            ix1 = max(0, min(fw - 1, int(round(x_start + c * cell_w))))
            iy1 = max(0, min(fh - 1, int(round(y_start + r * cell_h))))
            ix2 = max(ix1 + 4, min(fw, int(round(x_start + (c + 1) * cell_w))))
            iy2 = max(iy1 + 4, min(fh, int(round(y_start + (r + 1) * cell_h))))
            out[r, c] = (ix1, iy1, max(1, ix2 - ix1), max(1, iy2 - iy1))
    return out


@dataclass(frozen=True)
class EnemyHpBarDetection:
    """单格区域内敌方红/橙色头顶生命条检测结果。"""

    detected: bool
    bar_count_est: int
    red_pixel_count: int
    strength: float


def _dilate_bool_3x3(mask: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """对 2D 布尔掩码执行零分配/单缓冲极速 3×3 邻域膨胀（抑制 1px 抗锯齿抖动）。"""
    dst = np.zeros_like(mask, dtype=bool) if out is None else out
    np.copyto(dst, mask)
    dst[:-1, :] |= mask[1:, :]
    dst[1:, :] |= mask[:-1, :]
    horiz = dst.copy()
    dst[:, :-1] |= horiz[:, 1:]
    dst[:, 1:] |= horiz[:, :-1]
    return dst


def _extract_static_red_mask_u8(
    rgb: np.ndarray, out: np.ndarray | None = None
) -> np.ndarray:
    """提取图像中的静态红/暖红背景像素掩码（略宽于血条颜色阈值以覆盖红门框边缘过渡带）。"""
    r_u8 = rgb[..., 0]
    g_u8 = rgb[..., 1]
    b_u8 = rgb[..., 2]
    cand = (r_u8 >= 152) & (g_u8 <= 142) & (b_u8 <= 105)
    red_bg = cand & ((r_u8 - g_u8) >= 38) & ((r_u8 - b_u8) >= 65)
    return _dilate_bool_3x3(red_bg, out=out)


def detect_enemy_hp_bar_in_roi(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    tile_rect: Sequence[int],
    *,
    static_red_mask: np.ndarray | None = None,
) -> EnemyHpBarDetection:
    """在单格及其上方头顶窗口检测敌方红/橙色横向生命条像素簇。

    明日方舟敌方受伤后在头顶渲染细长红/橙色水平血条（2~6px 窄垂直厚度、>=10px 水平跨度、
    紧邻上下深色底框或左红右黑未满血槽结构），并支持传入开局空场 `static_red_mask`
    做静态红门/暖红地板背景差分抑制。
    """
    fh, fw = rgb.shape[:2]
    tx, ty, tw, th = (
        int(tile_rect[0]),
        int(tile_rect[1]),
        int(tile_rect[2]),
        int(tile_rect[3]),
    )
    if tw < 6 or th < 6 or fh < 16 or fw < 16:
        return EnemyHpBarDetection(False, 0, 0, 0.0)

    # 敌方站在地面格内时，头顶生命条通常落在格子上半部至格顶上方 0.45*th 区间
    rx1 = max(0, tx + int(round(0.06 * tw)))
    rx2 = min(fw, tx + int(round(0.94 * tw)))
    ry1 = max(0, ty - int(round(0.45 * th)))
    ry2 = min(fh, ty + int(round(0.82 * th)))
    if rx2 - rx1 < 6 or ry2 - ry1 < 4:
        return EnemyHpBarDetection(False, 0, 0, 0.0)

    sub_valid = valid_mask[ry1:ry2, rx1:rx2]
    if not sub_valid.any():
        return EnemyHpBarDetection(False, 0, 0, 0.0)

    # uint8 零拷贝快速短路：当 r >= 175 且 g <= 128, b <= 88 时，r > g 且 r > b 恒成立，
    # 在 uint8 下直接算 (r - g) 与 (r - b) 绝无无符号下溢，无血条格零内存分配即刻返回。
    patch_u8 = rgb[ry1:ry2, rx1:rx2]
    r_u8 = patch_u8[..., 0]
    g_u8 = patch_u8[..., 1]
    b_u8 = patch_u8[..., 2]
    cand_red = sub_valid & (r_u8 >= 175) & (g_u8 <= 128) & (b_u8 <= 88)
    if static_red_mask is not None and static_red_mask.shape == (fh, fw):
        cand_red = cand_red & (~static_red_mask[ry1:ry2, rx1:rx2])
    if not cand_red.any():
        return EnemyHpBarDetection(False, 0, 0, 0.0)

    red_px = cand_red & ((r_u8 - g_u8) >= 58) & ((r_u8 - b_u8) >= 95)
    total_red = int(np.count_nonzero(red_px))
    sx = float(fw) / float(HUD_LOGICAL_WIDTH)
    sy = float(fh) / float(HUD_LOGICAL_HEIGHT)
    min_bar_len = max(6, int(round(10.0 * sx)))
    if total_red < min_bar_len:
        return EnemyHpBarDetection(False, 0, total_red, 0.0)

    # 逐行统计红色像素，要求存在细长横向血条且紧邻上下有深色槽底或左红右黑未满血槽结构
    row_counts = red_px.sum(axis=1)
    candidate_rows = np.flatnonzero(row_counts >= min_bar_len)
    if candidate_rows.size == 0:
        return EnemyHpBarDetection(False, 0, total_red, 0.0)

    lum_scaled = (
        299 * r_u8.astype(np.uint32)
        + 587 * g_u8.astype(np.uint32)
        + 114 * b_u8.astype(np.uint32)
    )
    max_c = np.maximum(np.maximum(r_u8, g_u8), b_u8)
    min_c = np.minimum(np.minimum(r_u8, g_u8), b_u8)
    low_chroma = (max_c - min_c) <= 28
    # 血槽黑底框/右侧空槽为低色度纯黑（lum<=36）或显著暗于邻近地面（lum<=54）
    abs_black_trough = sub_valid & low_chroma & (lum_scaled <= 36000)

    # 真实血条在 720p/1080p 下垂直厚度为 2~6px（540p 降采样平面下为 1~4px）
    max_bar_thickness = max(4, int(round(5.0 * sy)))
    half_vert_win = max(3, max_bar_thickness)

    valid_bar_bands = 0
    last_band_y = -10
    peak_span_ratio = 0.0
    ph, pw = red_px.shape

    for ry in candidate_rows.tolist():
        row_mask = red_px[ry]
        xs = np.flatnonzero(row_mask)
        if xs.size < min_bar_len:
            continue
        # 取血条上方/下方 5~7px 处的局部地面参考亮度，排除灰暗柏油路面与路线红流光伪触发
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

        # 计算近似连续水平段（允许 1px 抗锯齿断口）
        gaps = np.diff(xs)
        split_pts = np.flatnonzero(gaps > 2) + 1
        runs = np.split(xs, split_pts)

        best_seg_len = 0
        for seg in runs:
            if seg.size == 0:
                continue
            x0 = int(seg[0])
            x1 = int(seg[-1]) + 1
            seg_len = x1 - x0
            if seg_len < min_bar_len:
                continue

            # 1. 列向窄垂直厚度约束：淘汰大块匀质红地板、火山熔岩与红门粗竖框
            v_lo = max(0, ry - half_vert_win)
            v_hi = min(ph, ry + half_vert_win + 1)
            col_thick = red_px[v_lo:v_hi, x0:x1].sum(axis=0)
            thin_col_ratio = float(
                np.count_nonzero((col_thick >= 1) & (col_thick <= max_bar_thickness))
            ) / float(max(1, seg_len))
            if thin_col_ratio < 0.76:
                continue

            # 2. 上下紧邻外沿必须迅速截断为非红像素（水平独立横条而非竖向连通块）
            y_up_edge = max(0, ry - max_bar_thickness)
            y_dn_edge = min(ph - 1, ry + max_bar_thickness)
            if (
                float(red_px[y_up_edge, x0:x1].mean()) > 0.24
                or float(red_px[y_dn_edge, x0:x1].mean()) > 0.24
            ):
                continue

            # 3. 紧邻上下黑色血槽底框或同行右侧连续纯黑空血槽校验（剔除无黑框红流光）
            dx0 = max(0, x0 - 1)
            dx1 = min(pw, x1 + max(4, int(round(10.0 * sx))))
            dy0 = max(0, ry - max(2, int(round(2.5 * sy))))
            dy1 = min(ph, ry + max(3, int(round(3.5 * sy))))
            local_dark = int(trough_mask[dy0:dy1, dx0:dx1].sum())
            right_trough_dark = int(
                trough_mask[
                    max(0, ry - 1) : min(ph, ry + 2),
                    x1 : min(pw, x1 + max(5, int(round(12.0 * sx)))),
                ].sum()
            )
            min_need_dark = max(4, seg_len // 2)
            if local_dark < min_need_dark and right_trough_dark < max(
                3, int(round(4.0 * sx))
            ):
                continue

            if seg_len > best_seg_len:
                best_seg_len = seg_len

        if best_seg_len < min_bar_len:
            continue

        peak_span_ratio = max(
            peak_span_ratio, float(best_seg_len) / max(float(pw), 1.0)
        )
        if ry - last_band_y >= max(3, int(round(4.0 * sy))):
            valid_bar_bands += 1
            last_band_y = ry

    if valid_bar_bands <= 0:
        return EnemyHpBarDetection(False, 0, total_red, 0.0)

    strength = min(
        1.0,
        0.52 + 0.22 * min(valid_bar_bands, 2) + 0.25 * min(1.0, peak_span_ratio * 2.0),
    )
    return EnemyHpBarDetection(
        detected=True,
        bar_count_est=valid_bar_bands,
        red_pixel_count=total_red,
        strength=round(float(strength), 3),
    )


@dataclass(frozen=True)
class AllyHpBarDetection:
    """在场友方干员粗粒度生命条视觉检测结果。"""

    bar_visible: bool
    fill_ratio: float
    hp_ratio_coarse: float
    under_pressure: int


def _detect_ally_hp_bar_u8(
    rgb: np.ndarray,
    tile_rect: Sequence[int],
    v_mask: np.ndarray,
    nearby_enemy_active: bool,
) -> AllyHpBarDetection:
    """在已规整的 uint8 RGB 数组上利用无符号短路极速检测友方血条。"""
    fh, fw = rgb.shape[:2]
    tx, ty, tw, th = (
        int(tile_rect[0]),
        int(tile_rect[1]),
        int(tile_rect[2]),
        int(tile_rect[3]),
    )
    if tw < 6 or th < 6:
        return AllyHpBarDetection(
            bar_visible=False,
            fill_ratio=1.0,
            hp_ratio_coarse=1.0,
            under_pressure=1 if nearby_enemy_active else 0,
        )

    # 覆盖干员脚底至头顶周边的友方血条搜索窗（兼容常规视角底部血条与侧视高台偏移）
    rx1 = max(0, tx - int(round(0.08 * tw)))
    rx2 = min(fw, tx + int(round(1.08 * tw)))
    ry1 = max(0, ty - int(round(0.35 * th)))
    ry2 = min(fh, ty + int(round(1.18 * th)))
    if rx2 - rx1 < 8 or ry2 - ry1 < 4:
        return AllyHpBarDetection(
            bar_visible=False,
            fill_ratio=1.0,
            hp_ratio_coarse=1.0,
            under_pressure=1 if nearby_enemy_active else 0,
        )

    sub_valid = v_mask[ry1:ry2, rx1:rx2]
    if not sub_valid.any():
        return AllyHpBarDetection(
            bar_visible=False,
            fill_ratio=1.0,
            hp_ratio_coarse=1.0,
            under_pressure=1 if nearby_enemy_active else 0,
        )

    # uint8 零拷贝短路：当 r <= 145 且 max(g, b) >= 170 时，max_gb > r 恒成立，
    # (max_gb - r) >= 50 在 uint8 下绝无下溢且与原 int16 双通道或判据 100% 数学恒等。
    patch_u8 = rgb[ry1:ry2, rx1:rx2]
    r_u8 = patch_u8[..., 0]
    g_u8 = patch_u8[..., 1]
    b_u8 = patch_u8[..., 2]
    max_gb = np.maximum(g_u8, b_u8)
    ally_px = sub_valid & (r_u8 <= 145) & (max_gb >= 170) & ((max_gb - r_u8) >= 50)

    sx = float(fw) / float(HUD_LOGICAL_WIDTH)
    min_fill_px = max(3, int(round(5.0 * sx)))
    expected_full_w = max(max(8.0, 14.0 * sx), min(float(tw) * 0.62, 46.0 * sx))

    if int(np.count_nonzero(ally_px)) < min_fill_px:
        return AllyHpBarDetection(
            bar_visible=False,
            fill_ratio=1.0,
            hp_ratio_coarse=1.0,
            under_pressure=1 if nearby_enemy_active else 0,
        )

    ph, pw = ally_px.shape
    row_counts = ally_px.sum(axis=1)
    cand_rows = np.flatnonzero(row_counts >= min_fill_px)
    if cand_rows.size == 0:
        return AllyHpBarDetection(
            bar_visible=False,
            fill_ratio=1.0,
            hp_ratio_coarse=1.0,
            under_pressure=1 if nearby_enemy_active else 0,
        )

    # 仅对检出候选血条的极少数干员框计算 lum 与 chroma
    lum = (
        0.299 * r_u8.astype(np.float32)
        + 0.587 * g_u8.astype(np.float32)
        + 0.114 * b_u8.astype(np.float32)
    )
    chroma = np.maximum(r_u8, max_gb) - np.minimum(r_u8, np.minimum(g_u8, b_u8))

    best_score = -1.0
    best_fill_ratio = 1.0

    for ry in cand_rows.tolist():
        y_lo = max(0, ry - 4)
        y_hi = min(ph, ry + 5)
        if float(ally_px[y_lo:y_hi, :].mean()) > 0.60:
            # 过滤大块蓝色水池/技能特效背景
            continue

        xs = np.flatnonzero(ally_px[ry])
        gaps = np.diff(xs)
        runs = np.split(xs, np.flatnonzero(gaps > 2) + 1)
        longest = max(runs, key=lambda seg: seg.size)
        if longest.size < min_fill_px:
            continue

        x_start = int(longest[0])
        x_end = int(longest[-1]) + 1
        filled_w = float(x_end - x_start)

        # 取血条上方/下方 6~9px 处的局部地面背景亮度，避免暗色废墟地面被误算进空血底槽
        bg_y_up = max(0, ry - 7)
        bg_y_dn = min(ph - 1, ry + 8)
        bg_ref_lum = 0.5 * (lum[bg_y_up, :] + lum[bg_y_dn, :])

        # 向右扫描同行紧邻的纯黑/深暗色空血底槽长度（要求比上下地面显著更暗或绝对纯黑）
        max_scan_x = min(pw, x_start + int(round(expected_full_w * 1.35)))
        empty_w = 0
        miss_tolerance = 1
        for x_cur in range(x_end, max_scan_x):
            is_trough = (
                bool(sub_valid[ry, x_cur])
                and float(lum[ry, x_cur]) <= 46.0
                and int(chroma[ry, x_cur]) <= 24
                and (
                    float(bg_ref_lum[x_cur] - lum[ry, x_cur]) >= 10.0
                    or float(lum[ry, x_cur]) <= 30.0
                )
            )
            if is_trough:
                empty_w += 1
            elif miss_tolerance > 0:
                miss_tolerance -= 1
            else:
                break

        observed_total_w = filled_w + float(empty_w)
        if empty_w >= max(2, int(round(3.0 * sx))):
            denom_w = max(observed_total_w, expected_full_w * 0.65)
        else:
            denom_w = (
                filled_w if filled_w >= expected_full_w * 0.78 else expected_full_w
            )
        fill_ratio = max(0.05, min(1.0, filled_w / max(denom_w, 1.0)))

        # 优先选择横向条状清晰、总槽宽最贴近标准血条的行
        bar_score = filled_w + 0.85 * float(empty_w)
        if bar_score > best_score:
            best_score = bar_score
            best_fill_ratio = fill_ratio

    if best_score < 0.0:
        return AllyHpBarDetection(
            bar_visible=False,
            fill_ratio=1.0,
            hp_ratio_coarse=1.0,
            under_pressure=1 if nearby_enemy_active else 0,
        )

    coarse = quantize_ally_hp_ratio(best_fill_ratio)
    pressure = 1 if (coarse <= 0.75 or nearby_enemy_active) else 0
    return AllyHpBarDetection(
        bar_visible=True,
        fill_ratio=round(float(best_fill_ratio), 3),
        hp_ratio_coarse=coarse,
        under_pressure=pressure,
    )


def detect_ally_hp_bar(
    frame: Any,
    tile_rect: Sequence[int],
    *,
    valid_mask: np.ndarray | None = None,
    nearby_enemy_active: bool = False,
) -> AllyHpBarDetection:
    """检测已部署友方干员所在格底部/周边的蓝/青/绿生命条，输出粗粒度四档血量。

    规则：
    - 明日方舟友方满血未受伤时默认不显示血条 -> ``hp_ratio_coarse = 1.0``；
    - 一旦亮出蓝/青/绿血条，按填充段与右侧暗色空槽宽度比量化为 ``1.0/0.75/0.50/0.25``，
      并在掉血（``<= 0.75``）或邻格交战时置 ``under_pressure = 1``；
    - 颜色判据要求 ``B`` 或 ``G`` 显著高于 ``R``，正交排除下方橙黄/纯白 SP 技力条。
    """
    rgb = _to_rgb_array(frame)
    fh, fw = rgb.shape[:2]
    v_mask = (
        valid_mask
        if valid_mask is not None and valid_mask.shape == (fh, fw)
        else build_battle_ui_valid_mask((fh, fw))
    )
    return _detect_ally_hp_bar_u8(rgb, tile_rect, v_mask, nearby_enemy_active)


def _compute_goal_distance_grid(
    rows: int,
    cols: int,
    goal_positions: Sequence[tuple[int, int]],
    walkable_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """计算每格到最近蓝门终点的最短步数距离矩阵（无蓝门信息时返回 ``None``）。"""
    valid_goals = [
        (int(r), int(c))
        for r, c in goal_positions
        if 0 <= int(r) < rows and 0 <= int(c) < cols
    ]
    if not valid_goals:
        return None

    # 优先在可行走地面连通图上 BFS 求真实路径步数，不可达格回退曼哈顿距离
    inf = float(rows + cols + 4)
    dist = np.full((rows, cols), inf, dtype=np.float32)
    queue: list[tuple[int, int]] = []
    for gr, gc in valid_goals:
        dist[gr, gc] = 0.0
        queue.append((gr, gc))

    head = 0
    while head < len(queue):
        cr, cc = queue[head]
        head += 1
        nd = float(dist[cr, cc]) + 1.0
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if walkable_mask is not None and not bool(walkable_mask[nr, nc]):
                continue
            if nd < float(dist[nr, nc]):
                dist[nr, nc] = nd
                queue.append((nr, nc))

    for r in range(rows):
        for c in range(cols):
            if float(dist[r, c]) >= inf:
                dist[r, c] = float(
                    min(abs(r - gr) + abs(c - gc) for gr, gc in valid_goals)
                )
    return dist


class VisualTacticalPerceptionTracker:
    """跨帧零内存粗粒度视觉态势感知跟踪器（EMA 干净底图 + 敌我血条与前景运动）。"""

    def __init__(
        self,
        *,
        rows: int | None = None,
        cols: int | None = None,
        projector: Any | None = None,
        tile_rects: Sequence[Sequence[Sequence[int | float]]]
        | np.ndarray
        | None = None,
        coord_space: Literal["frame", "720p"] = "frame",
        walkable_mask: Sequence[Sequence[bool]] | np.ndarray | None = None,
        goal_positions: Sequence[tuple[int, int]] | None = None,
        bg_ema_alpha: float = 0.06,
        global_flash_ratio_threshold: float = 0.48,
        max_work_width: int = 1280,
    ) -> None:
        self._explicit_rows = rows
        self._explicit_cols = cols
        self._projector = projector
        self._explicit_tile_rects = tile_rects
        self._coord_space: Literal["frame", "720p"] = coord_space
        self._explicit_walkable = (
            np.asarray(walkable_mask, dtype=bool) if walkable_mask is not None else None
        )
        self._explicit_goals = (
            list(goal_positions) if goal_positions is not None else None
        )
        self.bg_ema_alpha = float(max(0.0, min(0.5, bg_ema_alpha)))
        self.global_flash_ratio_threshold = float(global_flash_ratio_threshold)
        self.max_work_width = max(320, int(max_work_width))

        self._clean_bg_ema: np.ndarray | None = None
        self._clean_bg_u8: np.ndarray | None = None
        self._prev_rgb_u8: np.ndarray | None = None
        self._prev_camera_sig: tuple[float, ...] | None = None
        self._obs_ticks: int = 0
        self._static_red_bg_mask: np.ndarray | None = None
        self._static_red_tmp: np.ndarray | None = None

        # 每格部署前空地板基准块与部署后干员站场纹理基准（用于纯视觉阵亡与空地板检测）
        self._empty_floor_patches: dict[tuple[int, int], np.ndarray] = {}
        self._empty_floors_seeded: bool = False
        self._ally_sprite_state: dict[tuple[str, int, int], dict[str, Any]] = {}

        self._cached_rects_key: tuple[int, int, int, int] | None = None
        self._cached_ground_rects: np.ndarray | None = None
        self._cached_ally_rects: np.ndarray | None = None

        self._cached_grid_hw: tuple[int, int] | None = None
        self._cached_walkable: np.ndarray | None = None
        self._cached_goal_dist_grid: np.ndarray | None = None
        self._cached_ui_masks: dict[tuple[int, int, bool], np.ndarray] = {}

        # 预分配紧凑 uint8 / uint16 / bool 工作缓冲池（装入 L2/L3 缓存，零堆上重复分配）
        self._buf_work_u8: np.ndarray | None = None
        self._buf_abs_3c: np.ndarray | None = None
        self._buf_min_3c: np.ndarray | None = None
        self._buf_sum_bg_u16: np.ndarray | None = None
        self._buf_sum_prev_u16: np.ndarray | None = None
        self._buf_tmp_3c: np.ndarray | None = None
        self._buf_static_mask: np.ndarray | None = None
        self._buf_static_mask2: np.ndarray | None = None

    def reset(self) -> None:
        """新开一局时清空 EMA 背景底图、静态红背景基线与干员站场基准缓存。"""
        self._clean_bg_ema = None
        self._clean_bg_u8 = None
        self._prev_rgb_u8 = None
        self._prev_camera_sig = None
        self._obs_ticks = 0
        self._static_red_bg_mask = None
        self._empty_floor_patches.clear()
        self._empty_floors_seeded = False
        self._ally_sprite_state.clear()

    def _normalize_camera_sig(self, camera_shift: Any) -> tuple[float, ...] | None:
        if isinstance(camera_shift, (list, tuple)):
            vals: list[float] = []
            for v in camera_shift:
                if isinstance(v, numbers.Real) and not isinstance(v, bool):
                    vals.append(round(float(v), 3))
            return tuple(vals) if vals else None
        if isinstance(camera_shift, numbers.Real) and not isinstance(
            camera_shift, bool
        ):
            return (round(float(camera_shift), 3),)
        return None

    def _get_tile_rects(
        self,
        work_fw: int,
        work_fh: int,
        *,
        orig_fw: int | None = None,
        orig_fh: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        src_fw = work_fw if orig_fw is None else int(orig_fw)
        src_fh = work_fh if orig_fh is None else int(orig_fh)
        cache_key = (work_fw, work_fh, src_fw, src_fh)
        if (
            self._cached_rects_key != cache_key
            or self._cached_ground_rects is None
            or self._cached_ally_rects is None
        ):
            eff_tile_rects = self._explicit_tile_rects
            if (
                eff_tile_rects is not None
                and self._coord_space == "frame"
                and (work_fw != src_fw or work_fh != src_fh)
            ):
                arr_raw = np.asarray(eff_tile_rects, dtype=np.float64)
                if arr_raw.ndim != 3 or arr_raw.shape[2] != 4:
                    raise ValueError(
                        f"tile_rects 期望形状 (rows, cols, 4)，收到 {arr_raw.shape}"
                    )
                rx = float(work_fw) / float(max(1, src_fw))
                ry = float(work_fh) / float(max(1, src_fh))
                scaled_tr = arr_raw.copy()
                scaled_tr[..., 0] *= rx
                scaled_tr[..., 2] *= rx
                scaled_tr[..., 1] *= ry
                scaled_tr[..., 3] *= ry
                eff_tile_rects = scaled_tr

            self._cached_ground_rects = build_tile_screen_rects(
                (work_fw, work_fh),
                rows=self._explicit_rows,
                cols=self._explicit_cols,
                projector=self._projector,
                tile_rects=eff_tile_rects,
                coord_space=self._coord_space,
                ground_plane=True,
            )
            self._cached_ally_rects = (
                self._cached_ground_rects
                if self._explicit_tile_rects is not None
                else build_tile_screen_rects(
                    (work_fw, work_fh),
                    rows=self._explicit_rows,
                    cols=self._explicit_cols,
                    projector=self._projector,
                    tile_rects=None,
                    coord_space=self._coord_space,
                    ground_plane=False,
                )
            )
            self._cached_rects_key = cache_key
        return self._cached_ground_rects, self._cached_ally_rects

    def _get_static_grid_meta(
        self, rows: int, cols: int
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if self._cached_grid_hw != (rows, cols) or self._cached_walkable is None:
            if (
                self._explicit_walkable is not None
                and self._explicit_walkable.shape == (rows, cols)
            ):
                walkable = self._explicit_walkable
            else:
                walkable = _infer_walkable_mask_from_projector(
                    self._projector, rows, cols
                )
            goals = (
                self._explicit_goals
                if self._explicit_goals is not None
                else _infer_goal_positions_from_projector(self._projector, rows, cols)
            )
            self._cached_walkable = walkable
            self._cached_goal_dist_grid = _compute_goal_distance_grid(
                rows, cols, goals, walkable
            )
            self._cached_grid_hw = (rows, cols)
        return self._cached_walkable, self._cached_goal_dist_grid

    def _get_work_valid_mask(
        self,
        wh_h: int,
        wh_w: int,
        *,
        panel_open: bool,
        hand_rects: Sequence[Sequence[int | float]] | None,
        stride: int,
    ) -> np.ndarray:
        key = (wh_h, wh_w, panel_open)
        base_mask = self._cached_ui_masks.get(key)
        if base_mask is None:
            base_mask = build_battle_ui_valid_mask(
                (wh_h, wh_w),
                exclude_left_panel=panel_open,
                extra_occluded_rects=None,
            )
            self._cached_ui_masks[key] = base_mask
        if not hand_rects:
            return base_mask

        mask = base_mask.copy()
        inv_s = 1.0 / float(max(1, stride))
        for rect in hand_rects:
            if not isinstance(rect, (list, tuple)) or len(rect) != 4:
                continue
            if not all(
                isinstance(v, numbers.Real) and not isinstance(v, bool) for v in rect
            ):
                continue
            x1 = max(0, min(wh_w, int(round(float(rect[0]) * inv_s))))
            y1 = max(0, min(wh_h, int(round(float(rect[1]) * inv_s))))
            x2 = max(
                0, min(wh_w, int(round((float(rect[0]) + float(rect[2])) * inv_s)))
            )
            y2 = max(
                0, min(wh_h, int(round((float(rect[1]) + float(rect[3])) * inv_s)))
            )
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = False
        return mask

    def _ensure_work_buffers(self, wh_h: int, wh_w: int) -> None:
        shape_3c = (wh_h, wh_w, 3)
        shape_2d = (wh_h, wh_w)
        if self._buf_work_u8 is None or self._buf_work_u8.shape != shape_3c:
            self._buf_work_u8 = np.empty(shape_3c, dtype=np.uint8)
        if self._buf_abs_3c is None or self._buf_abs_3c.shape != shape_3c:
            self._buf_abs_3c = np.empty(shape_3c, dtype=np.uint8)
        if _cv2 is None and (
            self._buf_min_3c is None or self._buf_min_3c.shape != shape_3c
        ):
            self._buf_min_3c = np.empty(shape_3c, dtype=np.uint8)
        if self._buf_sum_bg_u16 is None or self._buf_sum_bg_u16.shape != shape_2d:
            self._buf_sum_bg_u16 = np.empty(shape_2d, dtype=np.uint16)
        if self._buf_sum_prev_u16 is None or self._buf_sum_prev_u16.shape != shape_2d:
            self._buf_sum_prev_u16 = np.empty(shape_2d, dtype=np.uint16)
        if self._buf_static_mask is None or self._buf_static_mask.shape != shape_2d:
            self._buf_static_mask = np.empty(shape_2d, dtype=bool)
        if self._buf_static_mask2 is None or self._buf_static_mask2.shape != shape_2d:
            self._buf_static_mask2 = np.empty(shape_2d, dtype=bool)

    def _compute_absdiff_sum3_u16(
        self,
        a_u8: np.ndarray,
        b_u8: np.ndarray,
        out_sum_u16: np.ndarray,
    ) -> None:
        assert self._buf_abs_3c is not None
        if _cv2 is not None:
            _cv2.absdiff(a_u8, b_u8, dst=self._buf_abs_3c)
        else:
            assert self._buf_min_3c is not None
            np.maximum(a_u8, b_u8, out=self._buf_abs_3c)
            np.minimum(a_u8, b_u8, out=self._buf_min_3c)
            np.subtract(self._buf_abs_3c, self._buf_min_3c, out=self._buf_abs_3c)
        np.add(
            self._buf_abs_3c[..., 0],
            self._buf_abs_3c[..., 1],
            out=out_sum_u16,
            dtype=np.uint16,
        )
        np.add(out_sum_u16, self._buf_abs_3c[..., 2], out=out_sum_u16)

    def observe(
        self,
        frame: Any,
        *,
        deployed: Sequence[Mapping[str, Any]] | None = None,
        hand_rects: Sequence[Sequence[int | float]] | None = None,
        camera_shift: Any = None,
        left_panel_open: bool | None = None,
    ) -> dict[str, Any]:
        """处理单帧截图，输出粗粒度格级态势字典与在场干员血量映射。

        返回字典包含：
        - ``coarse_visual_grid``：可直接挂入 ``battle_state`` 的可序列化网格态势；
        - ``ally_status_by_name``：按干员名索引的友方粗粒度血量与承压标志；
        - ``ally_status_by_coord``：按 ``(row, col)`` 索引的友方粗血量状态。
        """
        rgb_full = _to_rgb_array(frame)
        orig_fh, orig_fw = rgb_full.shape[:2]

        # 对 > max_work_width 的高清帧做步进降采样并拷入连续 uint8 工作平面，
        # 对 <= 1280x720 保持原分辨率确保全部合成小图单测 100% 像素级不变。
        if orig_fw > self.max_work_width:
            stride = max(2, int(math.ceil(float(orig_fw) / float(self.max_work_width))))
            rgb_view = rgb_full[::stride, ::stride]
            fh, fw = rgb_view.shape[:2]
            self._ensure_work_buffers(fh, fw)
            assert self._buf_work_u8 is not None
            np.copyto(self._buf_work_u8, rgb_view)
            rgb = self._buf_work_u8
        else:
            stride = 1
            fh, fw = rgb_full.shape[:2]
            self._ensure_work_buffers(fh, fw)
            if rgb_full.flags["C_CONTIGUOUS"]:
                rgb = rgb_full
            else:
                assert self._buf_work_u8 is not None
                np.copyto(self._buf_work_u8, rgb_full)
                rgb = self._buf_work_u8

        ground_rects, ally_rects = self._get_tile_rects(
            fw, fh, orig_fw=orig_fw, orig_fh=orig_fh
        )
        rows, cols = ground_rects.shape[:2]
        walkable, goal_dist_grid = self._get_static_grid_meta(rows, cols)

        panel_open = (
            bool(left_panel_open)
            if left_panel_open is not None
            else detect_left_detail_panel_open(rgb)
        )
        valid_mask = self._get_work_valid_mask(
            fh,
            fw,
            panel_open=panel_open,
            hand_rects=hand_rects,
            stride=stride,
        )

        assert self._buf_sum_bg_u16 is not None
        assert self._buf_sum_prev_u16 is not None
        assert self._buf_static_mask is not None
        assert self._buf_static_mask2 is not None

        sum_bg_map = self._buf_sum_bg_u16
        sum_prev_map = self._buf_sum_prev_u16

        cam_sig = self._normalize_camera_sig(camera_shift)
        camera_shifted = bool(
            self._prev_camera_sig is not None
            and cam_sig is not None
            and cam_sig != self._prev_camera_sig
        )
        self._prev_camera_sig = cam_sig

        # 初始化或重置干净开战底图及开局静态红色背景基线掩码
        if (
            self._clean_bg_u8 is None
            or self._clean_bg_u8.shape != rgb.shape
            or camera_shifted
        ):
            self._clean_bg_u8 = rgb.copy()
            self._clean_bg_ema = rgb.astype(np.float32)
            if self._prev_rgb_u8 is None or self._prev_rgb_u8.shape != rgb.shape:
                self._prev_rgb_u8 = rgb.copy()
            else:
                np.copyto(self._prev_rgb_u8, rgb)
            sum_bg_map.fill(0)
            sum_prev_map.fill(0)
            motion_suppressed = camera_shifted
            first_or_reset = True
            self._obs_ticks = 1
            self._static_red_bg_mask = _extract_static_red_mask_u8(rgb)
            if camera_shifted:
                self._empty_floor_patches.clear()
                self._empty_floors_seeded = False
                self._ally_sprite_state.clear()
        else:
            first_or_reset = False
            self._obs_ticks += 1
            self._compute_absdiff_sum3_u16(rgb, self._clean_bg_u8, sum_bg_map)
            if self._prev_rgb_u8 is not None and self._prev_rgb_u8.shape == rgb.shape:
                self._compute_absdiff_sum3_u16(rgb, self._prev_rgb_u8, sum_prev_map)
            else:
                sum_prev_map.fill(0)

            # 全屏镜头晃动 / 慢动作变暗 / 大招闪光抑制（26.0 * 3 == 78）
            valid_px_cnt = int(np.count_nonzero(valid_mask))
            if valid_px_cnt > 0:
                np.greater(sum_prev_map, 78, out=self._buf_static_mask)
                np.logical_and(
                    self._buf_static_mask, valid_mask, out=self._buf_static_mask
                )
                global_spike_ratio = float(
                    np.count_nonzero(self._buf_static_mask)
                ) / float(valid_px_cnt)
            else:
                global_spike_ratio = 0.0
            motion_suppressed = bool(
                global_spike_ratio >= self.global_flash_ratio_threshold
            )

            # 开局第 2 拍融合与首拍静止一致的红门呼吸微光背景，绝不把移动新敌人学入背景
            if (
                self._obs_ticks == 2
                and not motion_suppressed
                and self._static_red_bg_mask is not None
                and self._static_red_bg_mask.shape == (fh, fw)
            ):
                if self._static_red_tmp is None or self._static_red_tmp.shape != (
                    fh,
                    fw,
                ):
                    self._static_red_tmp = np.empty((fh, fw), dtype=bool)
                cur_red_bg = _extract_static_red_mask_u8(rgb, out=self._static_red_tmp)
                np.less(sum_bg_map, 48, out=self._buf_static_mask)
                np.less(sum_prev_map, 30, out=self._buf_static_mask2)
                np.logical_and(
                    self._buf_static_mask,
                    self._buf_static_mask2,
                    out=self._buf_static_mask,
                )
                np.logical_and(
                    cur_red_bg, self._buf_static_mask, out=self._buf_static_mask
                )
                self._static_red_bg_mask |= self._buf_static_mask

        # 收集已知友方部署坐标（衰减其原地呼吸待机动画对敌情前景运动的干扰）
        ally_coords: set[tuple[int, int]] = set()
        valid_deployed: list[tuple[Mapping[str, Any], int, int]] = []
        for dep in deployed or ():
            if not isinstance(dep, Mapping):
                continue
            r_raw, c_raw = dep.get("row"), dep.get("col")
            if (
                isinstance(r_raw, numbers.Integral)
                and not isinstance(r_raw, bool)
                and isinstance(c_raw, numbers.Integral)
                and not isinstance(c_raw, bool)
            ):
                ri, ci = int(r_raw), int(c_raw)
                if 0 <= ri < rows and 0 <= ci < cols:
                    ally_coords.add((ri, ci))
                    valid_deployed.append((dep, ri, ci))

        cells_out: list[list[list[float | int]]] = []
        presence_mat = np.zeros((rows, cols), dtype=np.float32)
        hp_bar_mat = np.zeros((rows, cols), dtype=np.int32)
        motion_mat = np.zeros((rows, cols), dtype=np.float32)

        for r in range(rows):
            row_cells: list[list[float | int]] = []
            for c in range(cols):
                if not bool(walkable[r, c]):
                    row_cells.append([0.0, 0, 0.0])
                    continue

                t_rect = ground_rects[r, c]
                hp_det = detect_enemy_hp_bar_in_roi(
                    rgb,
                    valid_mask,
                    t_rect,
                    static_red_mask=self._static_red_bg_mask,
                )
                hp_flag = 1 if hp_det.detected else 0

                motion_norm = 0.0
                if not motion_suppressed and not first_or_reset:
                    tx, ty, tw, th = (
                        int(t_rect[0]),
                        int(t_rect[1]),
                        int(t_rect[2]),
                        int(t_rect[3]),
                    )
                    # 取格子核心通行面计算前景偏离与帧间运动能量
                    mx1 = max(0, tx + int(round(0.12 * tw)))
                    mx2 = min(fw, tx + int(round(0.88 * tw)))
                    my1 = max(0, ty - int(round(0.15 * th)))
                    my2 = min(fh, ty + int(round(0.88 * th)))
                    sub_v = valid_mask[my1:my2, mx1:mx2]
                    if sub_v.size >= 16:
                        v_cnt = int(np.count_nonzero(sub_v))
                        if v_cnt * 4 >= sub_v.size:
                            sub_bg = sum_bg_map[my1:my2, mx1:mx2]
                            # 静态格最大底图三通道绝对差和 < 72 时前景恒为零
                            if int(sub_bg.max()) >= 72:
                                bg_d = sub_bg[sub_v]
                                pr_d = sum_prev_map[my1:my2, mx1:mx2][sub_v]
                                inv_vcnt = 1.0 / float(v_cnt)
                                moving_ratio = (
                                    float(
                                        np.count_nonzero((bg_d >= 72) & (pr_d >= 36))
                                    )
                                    * inv_vcnt
                                )
                                strong_ratio = (
                                    float(np.count_nonzero(bg_d >= 114)) * inv_vcnt
                                )
                                fg_ratio = max(
                                    moving_ratio,
                                    0.75 * strong_ratio
                                    if (
                                        strong_ratio >= 0.14
                                        or float(pr_d.mean()) >= 12.0
                                    )
                                    else 0.0,
                                )
                                raw_motion = min(1.0, fg_ratio / 0.22)
                                if (r, c) in ally_coords and not hp_det.detected:
                                    # 友军站场格衰减纯待机呼吸动画
                                    raw_motion = max(0.0, (raw_motion - 0.28) * 0.45)
                                motion_norm = round(float(raw_motion), 3)

                if hp_det.detected:
                    raw_pres = max(
                        0.67,
                        0.68
                        + (0.22 if hp_det.bar_count_est >= 2 else 0.0)
                        + 0.25 * motion_norm,
                    )
                else:
                    raw_pres = 0.80 * motion_norm

                pres_lvl = quantize_enemy_presence_level(raw_pres)
                presence_mat[r, c] = pres_lvl
                hp_bar_mat[r, c] = hp_flag
                motion_mat[r, c] = motion_norm
                row_cells.append([pres_lvl, hp_flag, motion_norm])
            cells_out.append(row_cells)

        # 慢速 EMA 每 4 拍更新一次静态干净像素，并同步紧凑 _clean_bg_u8 参考底图
        if (
            self._clean_bg_ema is not None
            and not first_or_reset
            and not motion_suppressed
            and not camera_shifted
            and self.bg_ema_alpha > 0.0
            and (self._obs_ticks % 4 == 0)
        ):
            static_mask = self._buf_static_mask
            np.less(sum_prev_map, 24, out=static_mask)
            np.logical_and(static_mask, valid_mask, out=static_mask)
            np.less(sum_bg_map, 66, out=self._buf_static_mask2)
            np.logical_and(static_mask, self._buf_static_mask2, out=static_mask)
            for r in range(rows):
                for c in range(cols):
                    if presence_mat[r, c] > 0.0 or (r, c) in ally_coords:
                        tx, ty, tw, th = ground_rects[r, c]
                        y_lo = max(0, int(ty) - int(round(0.45 * th)))
                        y_hi = min(fh, int(ty) + int(th))
                        x_lo = max(0, int(tx))
                        x_hi = min(fw, int(tx) + int(tw))
                        static_mask[y_lo:y_hi, x_lo:x_hi] = False
            if static_mask.any():
                shape_3c = (fh, fw, 3)
                if self._buf_tmp_3c is None or self._buf_tmp_3c.shape != shape_3c:
                    self._buf_tmp_3c = np.empty(shape_3c, dtype=np.float32)
                a = min(0.5, self.bg_ema_alpha * 4.0)
                np.copyto(self._buf_tmp_3c, rgb)
                np.subtract(self._buf_tmp_3c, self._clean_bg_ema, out=self._buf_tmp_3c)
                self._buf_tmp_3c *= a
                np.multiply(
                    self._buf_tmp_3c,
                    static_mask[..., None],
                    out=self._buf_tmp_3c,
                )
                np.add(
                    self._clean_bg_ema,
                    self._buf_tmp_3c,
                    out=self._clean_bg_ema,
                )
                assert self._clean_bg_u8 is not None
                np.rint(self._clean_bg_ema, out=self._buf_tmp_3c)
                np.clip(self._buf_tmp_3c, 0.0, 255.0, out=self._buf_tmp_3c)
                np.copyto(self._clean_bg_u8, self._buf_tmp_3c, casting="unsafe")

        # 更新上一帧紧凑 uint8 参考缓冲
        if not first_or_reset:
            if self._prev_rgb_u8 is None or self._prev_rgb_u8.shape != rgb.shape:
                self._prev_rgb_u8 = rgb.copy()
            else:
                np.copyto(self._prev_rgb_u8, rgb)

        # 全局活跃敌情格数与最近蓝门敌距
        active_coords = np.argwhere(presence_mat > 0.0)
        active_count = int(active_coords.shape[0])
        nearest_goal_dist: float | None = None
        near_goal_alert = np.zeros((rows, cols), dtype=np.float32)

        if goal_dist_grid is not None and active_count > 0:
            dists = [
                float(goal_dist_grid[int(rc[0]), int(rc[1])]) for rc in active_coords
            ]
            nearest_goal_dist = round(float(min(dists)), 2)
            for rc in active_coords:
                ri, ci = int(rc[0]), int(rc[1])
                d_val = float(goal_dist_grid[ri, ci])
                # 距离蓝门 <= 4 格时触发渐进高危告警
                alert_v = max(0.0, min(1.0, (5.0 - d_val) / 5.0)) * float(
                    presence_mat[ri, ci]
                )
                near_goal_alert[ri, ci] = round(alert_v, 3)

        # 记录部署前尚未站人且无敌情的干净空地板基准块（全部采满后短路跳过双层循环）
        active_ally_keys: set[tuple[str, int, int]] = set()
        if (
            not self._empty_floors_seeded
            and not panel_open
            and not motion_suppressed
        ):
            missing_any = False
            for r in range(rows):
                for c in range(cols):
                    if (r, c) in self._empty_floor_patches:
                        continue
                    if (r, c) in ally_coords or float(presence_mat[r, c]) > 0.0:
                        missing_any = True
                        continue
                    ax, ay, aw, ah = (int(v) for v in ally_rects[r, c])
                    px1 = max(0, ax + int(round(0.16 * aw)))
                    px2 = min(fw, ax + int(round(0.84 * aw)))
                    py1 = max(0, ay + int(round(0.05 * ah)))
                    py2 = min(fh, ay + int(round(0.86 * ah)))
                    if px2 - px1 >= 6 and py2 - py1 >= 6:
                        sub_vm = valid_mask[py1:py2, px1:px2]
                        if sub_vm.size > 0 and float(sub_vm.mean()) >= 0.75:
                            self._empty_floor_patches[(r, c)] = rgb[
                                py1:py2, px1:px2
                            ].astype(np.float32)
            if not missing_any:
                self._empty_floors_seeded = True

        # 在场友方干员粗粒度血条检测 + 空地板退场特征跟踪
        ally_by_name: dict[str, dict[str, Any]] = {}
        ally_by_coord: dict[tuple[int, int], dict[str, Any]] = {}
        for dep, ri, ci in valid_deployed:
            op_name = str(dep.get("name") or "").strip()
            ally_key = (op_name or f"@{ri},{ci}", ri, ci)
            active_ally_keys.add(ally_key)

            nearby_enemy = bool(presence_mat[ri, ci] > 0.0)
            if not nearby_enemy:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = ri + dr, ci + dc
                    if (
                        0 <= nr < rows
                        and 0 <= nc < cols
                        and float(presence_mat[nr, nc]) >= 0.67
                    ):
                        nearby_enemy = True
                        break
            ally_det = _detect_ally_hp_bar_u8(
                rgb,
                ally_rects[ri, ci],
                valid_mask,
                nearby_enemy,
            )
            hp_coarse = float(ally_det.hp_ratio_coarse)
            under_press = int(ally_det.under_pressure)

            # 比对部署前空地板基准与部署后干员站场纹理基准
            sp_st = self._ally_sprite_state.setdefault(
                ally_key,
                {
                    "peak_floor_mad": 0.0,
                    "sprite_patch": None,
                    "min_hp_seen": 1.0,
                    "saw_bar": False,
                    "empty_floor_streak": 0,
                },
            )
            if ally_det.bar_visible:
                sp_st["saw_bar"] = True
                sp_st["min_hp_seen"] = min(float(sp_st["min_hp_seen"]), hp_coarse)

            empty_floor_hit = False
            ax, ay, aw, ah = (int(v) for v in ally_rects[ri, ci])
            px1 = max(0, ax + int(round(0.16 * aw)))
            px2 = min(fw, ax + int(round(0.84 * aw)))
            py1 = max(0, ay + int(round(0.05 * ah)))
            py2 = min(fh, ay + int(round(0.86 * ah)))
            floor_ref = self._empty_floor_patches.get((ri, ci))
            if (
                floor_ref is not None
                and not panel_open
                and not motion_suppressed
                and (px2 - px1) == floor_ref.shape[1]
                and (py2 - py1) == floor_ref.shape[0]
            ):
                sub_vm = valid_mask[py1:py2, px1:px2]
                if sub_vm.size > 0 and float(sub_vm.mean()) >= 0.75:
                    cur_patch = rgb[py1:py2, px1:px2].astype(np.float32)
                    floor_mad = float(np.abs(cur_patch - floor_ref).mean())
                    if floor_mad >= 14.0:
                        if floor_mad > float(sp_st["peak_floor_mad"]):
                            sp_st["peak_floor_mad"] = floor_mad
                        if sp_st["sprite_patch"] is None:
                            sp_st["sprite_patch"] = cur_patch.copy()
                        else:
                            sp_st["sprite_patch"] = (
                                0.85 * sp_st["sprite_patch"] + 0.15 * cur_patch
                            )

                    had_unit_evidence = (
                        float(sp_st["peak_floor_mad"]) >= 14.0
                        or bool(sp_st["saw_bar"])
                        or float(sp_st["min_hp_seen"]) <= 0.75
                    )
                    sprite_ref = sp_st["sprite_patch"]
                    sprite_mad = (
                        float(np.abs(cur_patch - sprite_ref).mean())
                        if sprite_ref is not None
                        else 99.0
                    )
                    if (
                        not ally_det.bar_visible
                        and had_unit_evidence
                        and floor_mad <= 9.5
                        and (sprite_mad >= 10.0 or float(sp_st["min_hp_seen"]) <= 0.50)
                    ):
                        empty_floor_hit = True

            if empty_floor_hit:
                sp_st["empty_floor_streak"] = int(sp_st["empty_floor_streak"]) + 1
                # 在场格已退回空地板特征：严禁默认回报 hp_ratio_coarse=1.0 满血！
                hp_coarse = 0.0
                under_press = 1
            else:
                sp_st["empty_floor_streak"] = 0

            status_entry: dict[str, Any] = {
                "hp_ratio_coarse": hp_coarse,
                "under_pressure": under_press,
                "bar_visible": bool(ally_det.bar_visible),
                "empty_floor_detected": empty_floor_hit,
                "empty_floor_streak": int(sp_st["empty_floor_streak"]),
                "min_hp_seen": float(sp_st["min_hp_seen"]),
            }
            ally_by_coord[(ri, ci)] = status_entry
            if op_name:
                ally_by_name[op_name] = status_entry

        # 清理已主动撤退或不在场的历史站场缓存键，允许后续再部署重新建模
        if len(self._ally_sprite_state) > len(active_ally_keys):
            for stale_k in list(self._ally_sprite_state.keys()):
                if stale_k not in active_ally_keys:
                    self._ally_sprite_state.pop(stale_k, None)

        coarse_visual_grid: dict[str, Any] = {
            "rows": int(rows),
            "cols": int(cols),
            "cells": cells_out,
            "near_goal_alert": [
                [round(float(near_goal_alert[r, c]), 3) for c in range(cols)]
                for r in range(rows)
            ],
            "active_enemy_tiles_count": active_count,
            "nearest_goal_enemy_dist": nearest_goal_dist,
            "camera_shift_suppressed": bool(motion_suppressed or camera_shifted),
        }
        return {
            "coarse_visual_grid": coarse_visual_grid,
            "ally_status_by_name": ally_by_name,
            "ally_status_by_coord": ally_by_coord,
        }


def normalize_coarse_visual_grid(raw: Any) -> dict[str, Any] | None:
    """校验并规范化 ``coarse_visual_grid`` 字典（供白名单落盘使用）。"""
    if not isinstance(raw, Mapping):
        return None
    cells = raw.get("cells")
    if not isinstance(cells, list) or not cells:
        return None
    rows = len(cells)
    if not isinstance(cells[0], list) or not cells[0]:
        return None
    cols = len(cells[0])

    norm_cells: list[list[list[float | int]]] = []
    active_cnt = 0
    for r in range(rows):
        row_src = cells[r]
        if not isinstance(row_src, list) or len(row_src) != cols:
            return None
        norm_row: list[list[float | int]] = []
        for c in range(cols):
            item = row_src[c]
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                return None
            if any(
                isinstance(item[idx], bool) or not isinstance(item[idx], numbers.Real)
                for idx in range(3)
            ):
                return None
            pres = quantize_enemy_presence_level(float(item[0]))
            hp_b = 1 if float(item[1]) >= 0.5 else 0
            mot = round(max(0.0, min(1.0, float(item[2]))), 3)
            if pres > 0.0:
                active_cnt += 1
            norm_row.append([pres, hp_b, mot])
        norm_cells.append(norm_row)

    out: dict[str, Any] = {
        "rows": int(rows),
        "cols": int(cols),
        "cells": norm_cells,
        "active_enemy_tiles_count": int(
            raw["active_enemy_tiles_count"]
            if isinstance(raw.get("active_enemy_tiles_count"), numbers.Integral)
            and not isinstance(raw.get("active_enemy_tiles_count"), bool)
            else active_cnt
        ),
    }

    raw_dist = raw.get("nearest_goal_enemy_dist")
    if (
        isinstance(raw_dist, numbers.Real)
        and not isinstance(raw_dist, bool)
        and math.isfinite(float(raw_dist))
        and float(raw_dist) >= 0.0
    ):
        out["nearest_goal_enemy_dist"] = round(float(raw_dist), 2)
    else:
        out["nearest_goal_enemy_dist"] = None

    raw_alert = raw.get("near_goal_alert")
    if (
        isinstance(raw_alert, list)
        and len(raw_alert) == rows
        and all(isinstance(ar, list) and len(ar) == cols for ar in raw_alert)
    ):
        out["near_goal_alert"] = [
            [
                round(max(0.0, min(1.0, float(raw_alert[r][c]))), 3)
                if isinstance(raw_alert[r][c], numbers.Real)
                and not isinstance(raw_alert[r][c], bool)
                else 0.0
                for c in range(cols)
            ]
            for r in range(rows)
        ]

    if "camera_shift_suppressed" in raw:
        out["camera_shift_suppressed"] = bool(raw["camera_shift_suppressed"])

    return out


def coarse_visual_grid_to_v10_tensor(
    coarse_visual_grid: Mapping[str, Any] | None,
    *,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """将 ``coarse_visual_grid`` 转为与 v10 同构的 ``(4, H, W)`` float32 张量。

    4 通道顺序固定为：
    ``[presence_coarse, hp_bar_vis, motion_coarse, near_goal_alert]``。
    """
    norm = normalize_coarse_visual_grid(coarse_visual_grid)
    if norm is None:
        th, tw = target_hw if target_hw is not None else (8, 12)
        return np.zeros((4, max(1, int(th)), max(1, int(tw))), dtype=np.float32)

    rows, cols = int(norm["rows"]), int(norm["cols"])
    th, tw = (
        (max(1, int(target_hw[0])), max(1, int(target_hw[1])))
        if target_hw is not None
        else (rows, cols)
    )
    arr = np.zeros((4, th, tw), dtype=np.float32)
    cells = norm["cells"]
    alerts = norm.get("near_goal_alert")
    copy_r = min(rows, th)
    copy_c = min(cols, tw)
    for r in range(copy_r):
        for c in range(copy_c):
            c_entry = cells[r][c]
            arr[0, r, c] = float(c_entry[0])
            arr[1, r, c] = float(c_entry[1])
            arr[2, r, c] = float(c_entry[2])
            if alerts is not None:
                arr[3, r, c] = float(alerts[r][c])
    return arr
