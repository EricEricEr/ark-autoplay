"""v9 纯 Python 视觉感知辅助层（100% 零 maacore / asst 运行时依赖）。

覆盖两类真机闭环关键视觉信号：
1. 底部手牌栏动态卡槽切分（干员卡 + 关卡道具卡 + 召唤物卡混排）与暗色冷却遮罩 /
   不可用低饱和灰阶态实时检测，用于刷新 ``stage_tokens`` / ``summon_cards`` 的
   ``cooling``、``available``、``rect`` 与 ``slot_index``；
2. 已知地图坐标 ``stage_devices``（场地预置机关）与 ``deployed_summons``（在场召唤物）
   头顶技力就绪高亮徽标（亮绿色 / 亮金色图标）检测与跨帧冷却抑振跟踪。
"""

from __future__ import annotations

import numbers
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from bridge.battle_state import DYNAMIC_GRANT_TOKEN_IDS

HUD_LOGICAL_WIDTH = 1280
HUD_LOGICAL_HEIGHT = 720

# 覆盖常规召唤物头顶 (-140px) 与较矮场地预置机关头顶 (-90px) 的联合检测窗
DEVICE_READY_RECT_MOVE_720P: tuple[int, int, int, int] = (-32, -142, 68, 84)


def _to_rgb_array(frame: Any) -> np.ndarray:
    """将 PIL.Image 或 RGB/RGBA numpy 数组规整为 `(H, W, 3)` uint8 RGB 数组。"""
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


@dataclass(frozen=True)
class HandCardSlotLayout720p:
    """1280×720 底部手牌栏动态卡槽几何参数（从右向左第 0 槽递增，2.7.91 实测标定）。"""

    card_right_x: float = 1280.0 - 0.5 * (178.0 / 1.5)
    card_step_x: float = 178.0 / 1.5
    card_y: float = 657.0
    card_width: float = 106.0
    card_height: float = 118.0
    min_left_center_x: float = 53.3333

    def slot_rect_720p(
        self, slot_index: int, total_cards: int
    ) -> tuple[int, int, int, int]:
        """计算第 `slot_index` 槽在 720p 下的 `[x, y, width, height]` 整数像素框。"""
        n_total = max(1, int(total_cards))
        idx = max(0, min(int(slot_index), n_total - 1))
        is_calibrated_default = (
            abs(float(self.card_step_x) - (178.0 / 1.5)) < 1e-2
            and abs(float(self.card_y) - 657.0) < 1e-2
            and abs(float(self.card_height) - 118.0) < 1e-2
        )
        if is_calibrated_default and n_total <= 12:
            step = (178.0 / 1.5) if n_total <= 10 else (1280.0 / float(n_total))
            raw_x1 = float(HUD_LOGICAL_WIDTH) - (idx + 1) * step
            raw_x2 = raw_x1 + step
            x1 = max(0, int(round(raw_x1)))
            x2 = min(HUD_LOGICAL_WIDTH, int(round(raw_x2)))
            y = max(
                0,
                min(
                    HUD_LOGICAL_HEIGHT - int(round(self.card_height)),
                    int(round(float(self.card_y) - 0.5 * float(self.card_height))),
                ),
            )
            return (x1, y, max(16, x2 - x1), max(20, int(round(self.card_height))))

        max_span = max(1.0, float(self.card_right_x) - float(self.min_left_center_x))
        if n_total > 1 and (n_total - 1) * float(self.card_step_x) > max_span:
            eff_step = max_span / float(n_total - 1)
            eff_w = min(float(self.card_width), max(36.0, eff_step * 0.92))
        else:
            eff_step = float(self.card_step_x)
            eff_w = float(self.card_width)
        cx = max(
            float(self.min_left_center_x), float(self.card_right_x) - idx * eff_step
        )
        cy = float(self.card_y)
        x = int(round(cx - eff_w * 0.5))
        y = int(round(cy - float(self.card_height) * 0.5))
        w = max(16, int(round(eff_w)))
        h = max(20, int(round(self.card_height)))
        x = max(0, min(HUD_LOGICAL_WIDTH - w, x))
        y = max(0, min(HUD_LOGICAL_HEIGHT - h, y))
        return (x, y, w, h)


def segment_hand_card_slots(
    total_cards: int,
    *,
    frame_wh: tuple[int, int] = (HUD_LOGICAL_WIDTH, HUD_LOGICAL_HEIGHT),
    layout: HandCardSlotLayout720p | None = None,
    explicit_rects_720p: Sequence[Sequence[int | float] | None] | None = None,
) -> list[tuple[int, int, int, int]]:
    """切分底部手牌栏全部可见卡槽，返回目标分辨率下的 `(x, y, w, h)` 列表。"""
    n_cards = max(0, int(total_cards))
    if n_cards == 0:
        return []
    lay = layout or HandCardSlotLayout720p()
    fw = max(1, int(frame_wh[0]))
    fh = max(1, int(frame_wh[1]))
    sx = float(fw) / float(HUD_LOGICAL_WIDTH)
    sy = float(fh) / float(HUD_LOGICAL_HEIGHT)

    rects: list[tuple[int, int, int, int]] = []
    for idx in range(n_cards):
        exp_r = (
            explicit_rects_720p[idx]
            if (explicit_rects_720p is not None and idx < len(explicit_rects_720p))
            else None
        )
        if (
            isinstance(exp_r, (list, tuple))
            and len(exp_r) == 4
            and all(
                isinstance(v, numbers.Real) and not isinstance(v, bool) for v in exp_r
            )
        ):
            rx, ry, rw, rh = (
                float(exp_r[0]),
                float(exp_r[1]),
                float(exp_r[2]),
                float(exp_r[3]),
            )
        else:
            rx, ry, rw, rh = lay.slot_rect_720p(idx, n_cards)

        ox = max(0, int(round(rx * sx)))
        oy = max(0, int(round(ry * sy)))
        ow = max(8, int(round(rw * sx)))
        oh = max(8, int(round(rh * sy)))
        ox = min(max(0, fw - 1), ox)
        oy = min(max(0, fh - 1), oy)
        ow = min(fw - ox, ow)
        oh = min(fh - oy, oh)
        rects.append((ox, oy, ow, oh))
    return rects


@dataclass(frozen=True)
class HandCardVisualStatus:
    """单张手牌槽位的纯视觉状态检测结果。"""

    slot_index: int
    rect: tuple[int, int, int, int]
    cooling: bool
    available: bool
    dark_mask_ratio: float
    grayscale_ratio: float
    mean_luminance: float
    mean_saturation: float
    confidence: float


def detect_hand_card_status(
    frame: Any,
    rect: Sequence[int | float],
    *,
    slot_index: int = 0,
    coord_space: Literal["720p", "frame"] = "720p",
    dark_luminance_threshold: float = 62.0,
    cooling_dark_ratio_threshold: float = 0.55,
    unavailable_gray_ratio_threshold: float = 0.80,
    unavailable_max_luminance: float = 115.0,
) -> HandCardVisualStatus:
    """检测单个手牌卡框内的暗色冷却遮罩与低饱和不可用灰阶状态。"""
    rgb = _to_rgb_array(frame)
    fh, fw = rgb.shape[:2]
    if len(rect) != 4 or fh <= 0 or fw <= 0:
        return HandCardVisualStatus(
            slot_index=int(slot_index),
            rect=(0, 0, 0, 0),
            cooling=False,
            available=False,
            dark_mask_ratio=0.0,
            grayscale_ratio=0.0,
            mean_luminance=0.0,
            mean_saturation=0.0,
            confidence=0.0,
        )

    sx = float(fw) / float(HUD_LOGICAL_WIDTH) if coord_space == "720p" else 1.0
    sy = float(fh) / float(HUD_LOGICAL_HEIGHT) if coord_space == "720p" else 1.0
    x = int(round(float(rect[0]) * sx))
    y = int(round(float(rect[1]) * sy))
    w = int(round(float(rect[2]) * sx))
    h = int(round(float(rect[3]) * sy))

    cx1 = max(0, x)
    cy1 = max(0, y)
    cx2 = min(fw, x + max(1, w))
    cy2 = min(fh, y + max(1, h))
    norm_box = (cx1, cy1, max(0, cx2 - cx1), max(0, cy2 - cy1))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return HandCardVisualStatus(
            slot_index=int(slot_index),
            rect=norm_box,
            cooling=False,
            available=False,
            dark_mask_ratio=0.0,
            grayscale_ratio=0.0,
            mean_luminance=0.0,
            mean_saturation=0.0,
            confidence=0.0,
        )

    # 取卡片核心立绘区，避开顶部 DP 黑底角标与外框描边干扰
    bw = cx2 - cx1
    bh = cy2 - cy1
    ix1 = cx1 + int(bw * 0.10)
    ix2 = cx1 + max(int(bw * 0.10) + 2, int(bw * 0.90))
    iy1 = cy1 + int(bh * 0.22)
    iy2 = cy1 + max(int(bh * 0.22) + 2, int(bh * 0.86))
    core = rgb[iy1:iy2, ix1:ix2].astype(np.float32)
    if core.size == 0:
        core = rgb[cy1:cy2, cx1:cx2].astype(np.float32)

    r, g, b = core[..., 0], core[..., 1], core[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    chroma = c_max - c_min
    sat = chroma / np.maximum(c_max, 1.0)

    dark_ratio = float((lum < float(dark_luminance_threshold)).mean())
    gray_ratio = float(((chroma < 18.0) | (sat < 0.12)).mean())
    mean_lum = float(lum.mean())
    median_lum = float(np.median(lum))
    mean_sat = float(sat.mean())
    vivid_ratio = float(((sat >= 0.18) & (lum >= 90.0)).mean())

    is_cooling = bool(
        dark_ratio >= float(cooling_dark_ratio_threshold)
        and (median_lum < float(dark_luminance_threshold) or mean_lum < 72.0)
    )
    if is_cooling:
        is_available = False
        conf = float(min(1.0, dark_ratio / 0.75))
    elif (
        gray_ratio >= float(unavailable_gray_ratio_threshold)
        and mean_sat < 0.12
        and mean_lum < float(unavailable_max_luminance)
        and vivid_ratio < 0.05
    ):
        is_available = False
        conf = float(min(1.0, gray_ratio))
    else:
        is_available = True
        conf = float(min(1.0, max(mean_lum / 160.0, mean_sat / 0.25, 0.55)))

    return HandCardVisualStatus(
        slot_index=int(slot_index),
        rect=norm_box,
        cooling=is_cooling,
        available=is_available,
        dark_mask_ratio=dark_ratio,
        grayscale_ratio=gray_ratio,
        mean_luminance=mean_lum,
        mean_saturation=mean_sat,
        confidence=conf,
    )


def _card_has_stock(card: dict[str, Any], stock_keys: tuple[str, ...]) -> bool:
    for k in stock_keys:
        val = card.get(k)
        if isinstance(val, numbers.Integral) and not isinstance(val, bool):
            return int(val) > 0
    return True


def _is_dynamic_grant_candidate(card: dict[str, Any]) -> bool:
    """判断零初始库存卡是否属于局内动态发放候选（如 5-6 干扰器、7-16 地雷）。"""
    raw_dg = card.get("dynamic_grant")
    if raw_dg is True:
        return True
    if raw_dg is False:
        return False
    cid = str(card.get("id") or card.get("token_id") or "").strip()
    return cid in DYNAMIC_GRANT_TOKEN_IDS


def _probe_slot_occupied_against_scene(
    rgb: np.ndarray,
    rect_720p: Sequence[int | float],
) -> bool:
    """检测指定 720p 手牌槽位是否真实渲染了手牌卡（而非左侧未占用的战场空地背景）。"""
    fh, fw = rgb.shape[:2]
    if len(rect_720p) != 4 or fh < 32 or fw < 32:
        return False
    sx = float(fw) / float(HUD_LOGICAL_WIDTH)
    sy = float(fh) / float(HUD_LOGICAL_HEIGHT)
    x1 = max(0, min(fw - 1, int(round(float(rect_720p[0]) * sx))))
    y1 = max(0, min(fh - 1, int(round(float(rect_720p[1]) * sy))))
    x2 = max(
        x1 + 1, min(fw, int(round((float(rect_720p[0]) + float(rect_720p[2])) * sx)))
    )
    y2 = max(
        y1 + 1, min(fh, int(round((float(rect_720p[1]) + float(rect_720p[3])) * sy)))
    )
    bw = x2 - x1
    bh = y2 - y1
    if bw < 6 or bh < 8:
        return False

    # 取卡槽核心区与紧邻正上方战场地面参考带做像素分布差分
    ix1 = x1 + int(bw * 0.12)
    ix2 = max(ix1 + 2, x1 + int(bw * 0.88))
    iy1 = y1 + int(bh * 0.14)
    iy2 = max(iy1 + 2, y1 + int(bh * 0.86))
    slot_patch = rgb[iy1:iy2, ix1:ix2].astype(np.float32)
    if slot_patch.size == 0:
        return False

    ref_h = max(4, int(round(24.0 * sy)))
    ref_gap = max(2, int(round(6.0 * sy)))
    ry2 = max(2, y1 - ref_gap)
    ry1 = max(0, ry2 - ref_h)
    above_ref = rgb[ry1:ry2, ix1:ix2].astype(np.float32)

    slot_mean = slot_patch.mean(axis=(0, 1))
    slot_std = float(slot_patch.std())
    if above_ref.size > 0:
        ref_mean = above_ref.mean(axis=(0, 1))
        mean_diff = float(np.abs(slot_mean - ref_mean).mean())
        ref_std = float(above_ref.std())
    else:
        mean_diff = 0.0
        ref_std = 0.0

    # 真实手牌卡顶角 DP 徽标暗带与中部立绘的垂直明度阶跃
    top_band = rgb[y1 : min(y2, y1 + max(2, int(bh * 0.22))), ix1:ix2].astype(
        np.float32
    )
    mid_band = rgb[
        min(y2 - 1, y1 + int(bh * 0.30)) : min(y2, y1 + int(bh * 0.78)),
        ix1:ix2,
    ].astype(np.float32)
    top_mid_contrast = (
        float(np.abs(mid_band.mean(axis=(0, 1)) - top_band.mean(axis=(0, 1))).mean())
        if (top_band.size > 0 and mid_band.size > 0)
        else 0.0
    )

    return bool(
        mean_diff >= 18.0
        or top_mid_contrast >= 22.0
        or (slot_std >= 24.0 and slot_std >= ref_std + 12.0)
    )


def detect_visible_hand_slot_count(
    frame: Any,
    *,
    base_card_count: int,
    max_extra_slots: int = 4,
    layout: HandCardSlotLayout720p | None = None,
) -> int:
    """探测底部手牌栏实际可见卡槽总数 `n_vis`（用于检测动态发放进第 0 槽的道具卡）。"""
    rgb = _to_rgb_array(frame)
    lay = layout or HandCardSlotLayout720p()
    n_base = max(0, int(base_card_count))
    max_probe = min(12, n_base + max(0, int(max_extra_slots)))
    if max_probe <= n_base:
        return n_base

    detected_n = n_base
    for cand_total in range(n_base + 1, max_probe + 1):
        # 若手牌栏真有 cand_total 张可见卡，则右起第 0 槽（新插入道具卡）与
        # 被向左挤出的第 (cand_total - 1) 槽（最左侧常规干员卡）必须同时存在卡片实体
        r_right = lay.slot_rect_720p(0, cand_total)
        r_left = lay.slot_rect_720p(cand_total - 1, cand_total)
        if _probe_slot_occupied_against_scene(
            rgb, r_right
        ) and _probe_slot_occupied_against_scene(rgb, r_left):
            detected_n = cand_total
        else:
            break
    return detected_n


def update_virtual_hand_from_frame(
    frame: Any,
    *,
    stage_tokens: Sequence[dict[str, Any]] | None = None,
    summon_cards: Sequence[dict[str, Any]] | None = None,
    hand: Sequence[dict[str, Any]] | None = None,
    layout: HandCardSlotLayout720p | None = None,
    observed_visible_slots: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """在单帧上执行混排手牌动态切分，实时刷新道具/召唤卡的 `cooling` 与 `available`。

    支持动态发牌道具（`dynamic_grant=True` 或 `5-6` 干扰器 / `7-16` 地雷等）：
    当初始 `count == 0` 但手牌栏实际可见卡槽数 `n_vis` 大于当前在手常规卡数时，
    自动激活插入最右侧（`slot_index=0`）的动态道具卡并将后续常规干员卡向左顺移对齐。

    返回 `(updated_stage_tokens, updated_summon_cards, updated_hand)` 新列表。
    """
    lay = layout or HandCardSlotLayout720p()
    rgb = _to_rgb_array(frame)
    tok_out = [dict(t) for t in (stage_tokens or ()) if isinstance(t, dict)]
    sum_out = [dict(s) for s in (summon_cards or ()) if isinstance(s, dict)]
    hand_out = [dict(h) for h in (hand or ()) if isinstance(h, dict)]

    # 汇总当前在底部手牌栏可见的卡片引用，并收集零库存但可动态发放的候选道具卡
    visible_refs: list[tuple[str, dict[str, Any]]] = []
    dynamic_zero_tokens: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()

    for t in tok_out:
        if not _card_has_stock(t, ("count", "stock")):
            if _is_dynamic_grant_candidate(t):
                dynamic_zero_tokens.append(("token", t))
            t["available"] = False
            continue
        key = str(t.get("id") or t.get("token_id") or t.get("name") or "")
        if key:
            seen_ids.add(key)
        visible_refs.append(("token", t))

    for s in sum_out:
        if not _card_has_stock(s, ("stock", "count")):
            if _is_dynamic_grant_candidate(s):
                dynamic_zero_tokens.append(("summon", s))
            s["available"] = False
            continue
        key = str(
            s.get("key") or s.get("card_key") or s.get("id") or s.get("name") or ""
        )
        if key:
            seen_ids.add(key)
        visible_refs.append(("summon", s))

    hand_refs: list[tuple[str, dict[str, Any]]] = []
    for h in hand_out:
        key = str(
            h.get("id") or h.get("token_id") or h.get("card_key") or h.get("name") or ""
        )
        if key and key in seen_ids:
            continue
        hand_refs.append(("hand", h))

    base_count = len(visible_refs) + len(hand_refs)
    if dynamic_zero_tokens:
        if (
            isinstance(observed_visible_slots, numbers.Integral)
            and not isinstance(observed_visible_slots, bool)
            and int(observed_visible_slots) > base_count
        ):
            n_detected = int(observed_visible_slots)
        else:
            n_detected = detect_visible_hand_slot_count(
                rgb,
                base_card_count=base_count,
                max_extra_slots=len(dynamic_zero_tokens),
                layout=lay,
            )
        extra_granted = min(len(dynamic_zero_tokens), max(0, n_detected - base_count))
        if extra_granted > 0:
            granted_refs: list[tuple[str, dict[str, Any]]] = []
            for g_idx in range(extra_granted):
                g_kind, g_card = dynamic_zero_tokens[g_idx]
                if "count" in g_card or g_kind == "token":
                    cur_c = g_card.get("count")
                    if not (
                        isinstance(cur_c, numbers.Integral)
                        and not isinstance(cur_c, bool)
                        and int(cur_c) >= 1
                    ):
                        g_card["count"] = 1
                if "stock" in g_card or g_kind == "summon":
                    cur_s = g_card.get("stock")
                    if not (
                        isinstance(cur_s, numbers.Integral)
                        and not isinstance(cur_s, bool)
                        and int(cur_s) >= 1
                    ):
                        g_card["stock"] = 1
                g_card["dynamic_granted_active"] = True
                g_card["slot_index"] = g_idx
                # 清除旧静态 rect，使下方统一按新总槽位数重新切分并顺移后续常规手牌
                g_card.pop("rect", None)
                g_key = str(
                    g_card.get("id")
                    or g_card.get("token_id")
                    or g_card.get("key")
                    or g_card.get("name")
                    or ""
                )
                if g_key:
                    seen_ids.add(g_key)
                granted_refs.append((g_kind, g_card))
            # 动态发放道具插入最右侧（slot 0），其余可见卡与常规手牌整体向左顺移
            for _, prev_c in (*visible_refs, *hand_refs):
                prev_c.pop("rect", None)
                prev_c.pop("slot_index", None)
            visible_refs = [*granted_refs, *visible_refs]

    visible_refs.extend(hand_refs)

    if not visible_refs:
        return tok_out, sum_out, hand_out

    # 存在显式 slot_index/index 时按指定槽位稳定排序；全带 rect 时按中心右->左排
    all_have_rect = all(
        isinstance(c.get("rect"), (list, tuple)) and len(c["rect"]) == 4
        for _, c in visible_refs
    )
    if all_have_rect:
        visible_refs.sort(
            key=lambda pair: (
                -(float(pair[1]["rect"][0]) + 0.5 * float(pair[1]["rect"][2]))
            )
        )
    elif any(
        isinstance(c.get("slot_index", c.get("index")), numbers.Integral)
        and not isinstance(c.get("slot_index", c.get("index")), bool)
        for _, c in visible_refs
    ):
        total_vis = len(visible_refs)
        anchored: dict[int, tuple[str, dict[str, Any]]] = {}
        floating: list[tuple[str, dict[str, Any]]] = []
        for kind_tag, card_obj in visible_refs:
            raw_si = card_obj.get("slot_index", card_obj.get("index"))
            if (
                isinstance(raw_si, numbers.Integral)
                and not isinstance(raw_si, bool)
                and 0 <= int(raw_si) < total_vis
                and int(raw_si) not in anchored
            ):
                anchored[int(raw_si)] = (kind_tag, card_obj)
            else:
                floating.append((kind_tag, card_obj))
        rebuilt: list[tuple[str, dict[str, Any]]] = []
        fl_iter = iter(floating)
        for idx in range(total_vis):
            if idx in anchored:
                rebuilt.append(anchored[idx])
            else:
                rebuilt.append(next(fl_iter))
        visible_refs = rebuilt

    n_vis = len(visible_refs)
    for slot_idx, (kind_tag, card_obj) in enumerate(visible_refs):
        raw_rect = card_obj.get("rect")
        if (
            isinstance(raw_rect, (list, tuple))
            and len(raw_rect) == 4
            and all(
                isinstance(v, numbers.Real) and not isinstance(v, bool)
                for v in raw_rect
            )
        ):
            r720 = [
                int(v) if isinstance(v, numbers.Integral) else float(v)
                for v in raw_rect
            ]
        else:
            r720 = list(lay.slot_rect_720p(slot_idx, n_vis))
            card_obj["rect"] = r720
        card_obj["slot_index"] = slot_idx

        status = detect_hand_card_status(
            rgb,
            r720,
            slot_index=slot_idx,
            coord_space="720p",
        )
        if kind_tag in ("token", "summon"):
            card_obj["cooling"] = status.cooling
            max_act = card_obj.get("max_active", card_obj.get("max_deploy_count"))
            cur_act = card_obj.get("active_count", card_obj.get("deployed", 0))
            capped = (
                isinstance(max_act, numbers.Integral)
                and not isinstance(max_act, bool)
                and int(max_act) > 0
                and isinstance(cur_act, numbers.Integral)
                and not isinstance(cur_act, bool)
                and int(cur_act) >= int(max_act)
            )
            card_obj["available"] = bool(
                status.available and not status.cooling and not capped
            )
        elif kind_tag == "hand" and bool(card_obj.get("cooling")):
            # 若台账中某干员处于再部署冷却，但手牌视觉确认遮罩已退且明亮可拖，标记可恢复
            card_obj["visual_cooling"] = status.cooling
            card_obj["visual_ready_unmasked"] = bool(
                not status.cooling
                and status.available
                and status.dark_mask_ratio < 0.30
                and status.confidence >= 0.60
            )

    return tok_out, sum_out, hand_out


@dataclass(frozen=True)
class DeviceSkillReadyResult:
    """场地预置机关 / 在场召唤物头顶绿色或金色技能就绪徽标检测结果。"""

    ready: bool
    eligible: bool
    dominant_color: Literal["green", "gold", "none"]
    green_pixels: int
    gold_pixels: int
    highlight_ratio: float
    roi: tuple[int, int, int, int]
    confidence: float


def detect_device_or_summon_skill_ready(
    frame: Any,
    tile_xy: tuple[float, float],
    *,
    coord_space: Literal["frame", "720p"] = "frame",
    rect_move_720p: tuple[int, int, int, int] = DEVICE_READY_RECT_MOVE_720P,
    min_highlight_ratio: float = 0.018,
    max_highlight_ratio: float = 0.45,
    min_highlight_pixels_720p: int = 75,
    min_compact_core_density: float = 0.22,
    min_local_contrast: float = 42.0,
    in_battle: bool | None = True,
) -> DeviceSkillReadyResult:
    """检测已知地图坐标上的场地机关或召唤物头顶是否亮起绿色/金色技力就绪图标。

    包含局部紧凑高亮连通性（峰值核心子窗密度）与外边框漫射抑制，防止大面积医疗绿光误触发。
    """
    if in_battle is False:
        return DeviceSkillReadyResult(
            ready=False,
            eligible=False,
            dominant_color="none",
            green_pixels=0,
            gold_pixels=0,
            highlight_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    rgb = _to_rgb_array(frame)
    h_img, w_img = rgb.shape[:2]
    if h_img <= 0 or w_img <= 0:
        return DeviceSkillReadyResult(
            ready=False,
            eligible=False,
            dominant_color="none",
            green_pixels=0,
            gold_pixels=0,
            highlight_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    sx = float(w_img) / float(HUD_LOGICAL_WIDTH)
    sy = float(h_img) / float(HUD_LOGICAL_HEIGHT)
    ax = float(tile_xy[0]) * sx if coord_space == "720p" else float(tile_xy[0])
    ay = float(tile_xy[1]) * sy if coord_space == "720p" else float(tile_xy[1])

    if ax < 0.0 or ax >= float(w_img) or ay < 0.0 or ay >= float(h_img):
        return DeviceSkillReadyResult(
            ready=False,
            eligible=False,
            dominant_color="none",
            green_pixels=0,
            gold_pixels=0,
            highlight_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    rx, ry, w0, h0 = rect_move_720p
    x1 = int(round(ax)) + int(round(rx * sx))
    y1 = int(round(ay)) + int(round(ry * sy))
    rw = max(8, int(round(w0 * sx)))
    rh = max(8, int(round(h0 * sy)))

    cx1 = max(0, x1)
    cy1 = max(0, y1)
    cx2 = min(w_img, x1 + rw)
    cy2 = min(h_img, y1 + rh)
    if cx2 <= cx1 or cy2 <= cy1:
        return DeviceSkillReadyResult(
            ready=False,
            eligible=False,
            dominant_color="none",
            green_pixels=0,
            gold_pixels=0,
            highlight_ratio=0.0,
            roi=(0, 0, 0, 0),
            confidence=0.0,
        )

    roi_box = (cx1, cy1, cx2 - cx1, cy2 - cy1)
    patch = rgb[cy1:cy2, cx1:cx2].astype(np.int32)
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]

    # 1. 金色 / 亮黄色手动技能就绪徽标
    gold_mask = (r > 195) & (g > 165) & (b < 95) & ((r - b) > 115) & ((g - b) > 95)
    # 2. 亮绿色 / 翠绿色机关充能满格就绪徽标
    green_mask = (g > 185) & ((g - r) > 55) & ((g - b) > 35) & (b < 185)

    gold_px = int(gold_mask.sum())
    green_px = int(green_mask.sum())
    union_mask = np.logical_or(gold_mask, green_mask)
    union_px = int(union_mask.sum())
    ph_r, pw_r = union_mask.shape
    area = max(1, ph_r * pw_r)
    ratio = float(union_px) / float(area)
    min_px = max(16, int(round(float(min_highlight_pixels_720p) * sx * sy)))

    hit = bool(
        union_px >= min_px
        and float(min_highlight_ratio) <= ratio <= float(max_highlight_ratio)
    )
    if hit:
        # 1. 外边框漫射抑制：大面积治疗绿光会漫过检测窗四周边框，而真实头顶徽标紧凑居中
        b_pad = max(1, min(3, min(ph_r, pw_r) // 10))
        border_mask = np.zeros_like(union_mask, dtype=bool)
        border_mask[:b_pad, :] = True
        border_mask[-b_pad:, :] = True
        border_mask[:, :b_pad] = True
        border_mask[:, -b_pad:] = True
        border_ratio = (
            float(union_mask[border_mask].mean()) if border_mask.any() else 0.0
        )

        # 2. 紧凑核心子窗峰值密度与局部非高亮背景对比度校验
        core_h = min(ph_r, max(6, int(round(16.0 * sy))))
        core_w = min(pw_r, max(6, int(round(16.0 * sx))))
        u_int = union_mask.astype(np.int32)
        csum = (
            np.pad(u_int, ((1, 0), (1, 0)), mode="constant")
            .cumsum(axis=0)
            .cumsum(axis=1)
        )
        win_sums = (
            csum[core_h:, core_w:]
            - csum[:-core_h, core_w:]
            - csum[core_h:, :-core_w]
            + csum[:-core_h, :-core_w]
        )
        peak_core_density = (
            float(win_sums.max()) / float(max(1, core_h * core_w))
            if win_sums.size > 0
            else ratio
        )

        bg_mask = ~union_mask
        if bg_mask.any():
            if green_px >= gold_px:
                fg_c = float(g[union_mask].mean())
                bg_c = float(g[bg_mask].mean())
            else:
                fg_c = float((0.5 * (r[union_mask] + g[union_mask])).mean())
                bg_c = float((0.5 * (r[bg_mask] + g[bg_mask])).mean())
            local_contrast = fg_c - bg_c
        else:
            local_contrast = 0.0

        is_diffuse_aura = (
            border_ratio >= 0.32 and peak_core_density < border_ratio * 1.85
        )
        if (
            is_diffuse_aura
            or peak_core_density < float(min_compact_core_density)
            or local_contrast < float(min_local_contrast)
        ):
            hit = False
    if not hit:
        dom: Literal["green", "gold", "none"] = "none"
    elif green_px >= gold_px:
        dom = "green"
    else:
        dom = "gold"

    conf = float(min(1.0, ratio / 0.05))
    return DeviceSkillReadyResult(
        ready=hit,
        eligible=True,
        dominant_color=dom,
        green_pixels=green_px,
        gold_pixels=gold_px,
        highlight_ratio=ratio,
        roi=roi_box,
        confidence=conf,
    )


@dataclass
class _EntityReadyState:
    streak: int = 0
    last_seen_s: float | None = None
    last_triggered_s: float | None = None


class EntitySkillReadyTracker:
    """场地机关 / 召唤物跨帧技能就绪确认与释放冷却抑振跟踪器。"""

    def __init__(
        self,
        *,
        confirm_frames: int = 1,
        post_trigger_cooldown_s: float = 1.2,
        stale_reset_s: float = 3.0,
    ) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.post_trigger_cooldown_s = max(0.0, float(post_trigger_cooldown_s))
        self.stale_reset_s = max(0.0, float(stale_reset_s))
        self._states: dict[str, _EntityReadyState] = {}

    def update(
        self,
        entity_key: str,
        res: DeviceSkillReadyResult,
        *,
        now_s: float | None = None,
    ) -> bool:
        t_now = time.monotonic() if now_s is None else float(now_s)
        st = self._states.setdefault(str(entity_key), _EntityReadyState())
        if st.last_seen_s is not None and (t_now - st.last_seen_s) > self.stale_reset_s:
            st.streak = 0
        st.last_seen_s = t_now

        if (
            st.last_triggered_s is not None
            and (t_now - st.last_triggered_s) < self.post_trigger_cooldown_s
        ):
            st.streak = 0
            return False

        if res.eligible and res.ready:
            st.streak += 1
        else:
            st.streak = 0
        return st.streak >= self.confirm_frames

    def mark_triggered(self, entity_key: str, *, now_s: float | None = None) -> None:
        t_now = time.monotonic() if now_s is None else float(now_s)
        st = self._states.setdefault(str(entity_key), _EntityReadyState())
        st.last_triggered_s = t_now
        st.streak = 0

    def reset(self) -> None:
        self._states.clear()
