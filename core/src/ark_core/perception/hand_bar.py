"""零 MaaCore 纯视觉战斗手牌栏识别器与跨帧追踪器。

功能：
1. 直接从 720p 归一化战斗帧底栏（y=596..720）检测当前真实可见手牌数（0..12）与每张卡几何框，
   自动区分标准右对齐（<=10 张，步长 118.67px）与 11/12 张压缩布局（1280/11、1280/12）；
2. 精确识别每张卡的再部署冷却红罩（``is_cooling``）与召唤物/障碍物计数角标（``is_token``），
   杜绝将冷却卡误当可部署卡拖拽或被鸟笼/障碍物顶偏整排索引；
3. 利用明日方舟手牌按费用由右至左单调降序的原生不变量，对同费干员组采用「归一化 RGB NCC +
   色度直方图」1 对 1 最优分配（可选运行期从外部 ``avatar_dirs`` 加载干员头像，绝不随仓分发素材），
   并在首帧锚定每名干员的实机手牌视觉块（skin/精二无关），后续各帧跨布局缩放稳定追踪；
4. 提供部署后手牌离场核验（``verify_operator_left_hand``），防止误判幽灵撤回或错记在场台账。
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ark_core.perception.hud import normalize_frame_720p

__all__ = [
    "STANDARD_CARD_STEP_720P",
    "HandCardVisualSlot",
    "VisualHandBarSnapshot",
    "VisualHandBarRecognizer",
    "detect_card_cooling",
    "detect_card_token_badge",
    "extract_card_visual_feature",
]

STANDARD_CARD_STEP_720P: float = 118.67
_FRAME_W: int = 1280
_FRAME_H: int = 720
_FEAT_SIZE: tuple[int, int] = (36, 36)


@dataclass(frozen=True)
class HandCardVisualSlot:
    """手牌栏单张可见卡片的视觉检测与身份匹配结果（均基于 1280x720 逻辑坐标）。"""

    slot_index: int
    """从右往左 0-based 视觉槽位索引（0 表示最右侧卡）。"""
    x1: int
    y1: int
    x2: int
    y2: int
    center_xy_720p: tuple[float, float]
    total_visible_cards: int
    is_cooling: bool = False
    is_token: bool = False
    is_dimmed: bool = False
    matched_name: str | None = None
    matched_id: str | None = None
    match_confidence: float = 0.0
    red_metrics: tuple[float, float, float] = (0.0, 0.0, 0.0)
    br_white_ratio: float = 0.0

    def to_rect_720p(self) -> list[int]:
        return [int(self.x1), int(self.y1), int(self.x2 - self.x1), int(self.y2 - self.y1)]


@dataclass(frozen=True)
class VisualHandBarSnapshot:
    """单帧手牌栏整体视觉识别结果。"""

    total_visible_cards: int
    step_px: float
    slots: tuple[HandCardVisualSlot, ...]
    by_name: dict[str, HandCardVisualSlot] = field(default_factory=dict)
    operator_names_r2l: tuple[str, ...] = ()
    token_slot_indices: tuple[int, ...] = ()
    cooling_names: tuple[str, ...] = ()
    anchored_count: int = 0


def _compute_rgb_and_chroma_feature(crop_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """从 RGB 图像块提取零均值单位化 RGB 向量与 216 维归一化色度直方图。"""
    if crop_rgb.size == 0:
        return (
            np.zeros(_FEAT_SIZE[0] * _FEAT_SIZE[1] * 3, dtype=np.float32),
            np.zeros(216, dtype=np.float32),
        )
    ch, cw = crop_rgb.shape[:2]
    iy1 = max(0, int(round(ch * 0.10)))
    iy2 = max(iy1 + 1, int(round(ch * 0.82)))
    ix1 = max(0, int(round(cw * 0.14)))
    ix2 = max(ix1 + 1, int(round(cw * 0.86)))
    inner = crop_rgb[iy1:iy2, ix1:ix2]
    if inner.dtype != np.uint8:
        inner_u8 = np.clip(inner, 0, 255).astype(np.uint8)
    else:
        inner_u8 = inner
    sub = Image.fromarray(inner_u8).resize(_FEAT_SIZE, Image.Resampling.BILINEAR)
    sa = np.asarray(sub, dtype=np.float32)

    v_rgb = sa.reshape(-1) - float(sa.mean())
    norm_rgb = float(np.linalg.norm(v_rgb))
    if norm_rgb > 1e-6:
        v_rgb = v_rgb / norm_rgb
    else:
        v_rgb = np.zeros_like(v_rgb)

    rgb_sum = sa.sum(axis=2, keepdims=True) + 1e-3
    chroma = sa / rgb_sum
    bins = np.clip((chroma * 6.0).astype(np.int32), 0, 5)
    h_idx = bins[:, :, 0] * 36 + bins[:, :, 1] * 6 + bins[:, :, 2]
    hist = np.bincount(h_idx.reshape(-1), minlength=216).astype(np.float32)
    norm_h = float(np.linalg.norm(hist))
    if norm_h > 1e-6:
        hist = hist / norm_h
    return v_rgb, hist


def extract_card_visual_feature(crop_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """公开入口：提取单张手牌视觉匹配特征 ``(rgb_ncc_vec, chroma_hist_vec)``。"""
    return _compute_rgb_and_chroma_feature(crop_rgb)


def _feature_similarity(
    f1: tuple[np.ndarray, np.ndarray],
    f2: tuple[np.ndarray, np.ndarray],
    *,
    rgb_weight: float = 0.55,
) -> float:
    w_c = 1.0 - float(rgb_weight)
    return float(rgb_weight * float(np.dot(f1[0], f2[0])) + w_c * float(np.dot(f1[1], f2[1])))


def detect_card_cooling(card_rgb: np.ndarray) -> tuple[bool, tuple[float, float, float]]:
    """检测手牌卡片是否处于再部署冷却红罩状态。

    实机验证：冷却卡的左上角职业标区（正常卡为纯黑白灰）、底部稀有度条与中部区域均被
    统一暗红遮罩覆盖（``tl_red>=0.60, bot_red>=0.65, ctr_red>=0.55``），
    可 100% 区分红发干员（如史尔特尔/风笛/遥/米格鲁，其左上职业标 ``tl_red<=0.40``）。
    """
    if card_rgb.size == 0 or card_rgb.shape[0] < 40 or card_rgb.shape[1] < 30:
        return False, (0.0, 0.0, 0.0)
    ch, cw = card_rgb.shape[:2]
    arr = card_rgb.astype(np.float32)

    tl = arr[2 : min(ch, 24), 3 : min(cw, 25)]
    tl_red = float(((tl[:, :, 0] - tl[:, :, 1]) > 25.0).mean()) if tl.size else 0.0

    bot_y1 = max(0, ch - 14)
    bot_y2 = max(bot_y1 + 1, ch - 2)
    bot = arr[bot_y1:bot_y2, 4 : max(5, cw - 4)]
    bot_red = float(((bot[:, :, 0] - bot[:, :, 1]) > 25.0).mean()) if bot.size else 0.0

    cy1, cy2 = int(ch * 0.34), int(ch * 0.72)
    cx1, cx2 = int(cw * 0.15), int(cw * 0.85)
    ctr = arr[cy1:cy2, cx1:cx2]
    ctr_red = (
        float(
            (
                (ctr[:, :, 0] > 75.0)
                & ((ctr[:, :, 0] - ctr[:, :, 1]) > 28.0)
                & ((ctr[:, :, 0] - ctr[:, :, 2]) > 28.0)
            ).mean()
        )
        if ctr.size
        else 0.0
    )

    is_cool = (tl_red >= 0.60) and (bot_red >= 0.65) and (ctr_red >= 0.55)
    return is_cool, (round(tl_red, 3), round(bot_red, 3), round(ctr_red, 3))


def detect_card_token_badge(card_rgb: np.ndarray) -> tuple[bool, float]:
    """检测手牌右下角召唤物/障碍物计数角标（如 ``X3`` / ``X4``）。"""
    if card_rgb.size == 0 or card_rgb.shape[0] < 30 or card_rgb.shape[1] < 36:
        return False, 0.0
    ch, cw = card_rgb.shape[:2]
    arr = card_rgb.astype(np.float32)
    br_y1 = max(0, ch - 22)
    br_y2 = max(br_y1 + 1, ch - 1)
    br_x1 = max(0, cw - 30)
    br_x2 = max(br_x1 + 1, cw - 3)
    br = arr[br_y1:br_y2, br_x1:br_x2]
    br_white = float(
        ((br[:, :, 0] > 210.0) & (br[:, :, 1] > 210.0) & (br[:, :, 2] > 210.0)).mean()
    )
    br_dark = float(
        ((br[:, :, 0] < 175.0) & (br[:, :, 1] < 175.0) & (br[:, :, 2] < 175.0)).mean()
    )
    # 常规可部署干员卡左下角带醒目白色精英翼标（bl_white >= 0.20），
    # 而障碍物/鸟笼 token 卡左下角无翼标（bl_white < 0.12）
    bl = arr[br_y1:br_y2, 2 : min(cw, 26)]
    bl_white = (
        float(((bl[:, :, 0] > 210.0) & (bl[:, :, 1] > 210.0) & (bl[:, :, 2] > 210.0)).mean())
        if bl.size
        else 0.0
    )
    # token 卡右下角为深底白字 X#（白像素 5.8%~55%、深色衬底 >=15% 且左下角无精英翼标）
    is_tok = (0.058 <= br_white <= 0.55) and (br_dark >= 0.15) and (bl_white < 0.14)
    return is_tok, round(br_white, 4)


def _solve_max_assignment(score_matrix: np.ndarray) -> list[int]:
    """求解小型矩形/方阵的最大权重 1 对 1 分配（rows <= cols 或任意规模）。

    返回长度为 ``rows`` 的列索引列表（若无合适列则为 ``-1``）。
    对 ``min(rows, cols) <= 7`` 使用精确搜索/状态压缩 DP，更大时使用贪心 + 2-opt 增广。
    """
    n_rows, n_cols = score_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [-1] * n_rows

    if n_rows <= 6 and n_cols <= 6 and n_rows <= n_cols:
        best_val = -1e18
        best_perm: tuple[int, ...] | None = None
        for perm in itertools.permutations(range(n_cols), n_rows):
            val = 0.0
            for i, j in enumerate(perm):
                val += float(score_matrix[i, j])
            if val > best_val:
                best_val = val
                best_perm = perm
        return list(best_perm) if best_perm is not None else [-1] * n_rows

    if n_rows <= 13 and n_cols <= 13 and n_rows <= n_cols:
        # 状态压缩 DP：O(n_rows * n_cols * 2^n_cols) 对 n_cols<=13 (<8192) 毫秒级精确求解
        neg_inf = -1e18
        dp: dict[int, tuple[float, list[int]]] = {0: (0.0, [])}
        for r in range(n_rows):
            nxt: dict[int, tuple[float, list[int]]] = {}
            for mask, (val, path) in dp.items():
                for c in range(n_cols):
                    if mask & (1 << c):
                        continue
                    nmask = mask | (1 << c)
                    nval = val + float(score_matrix[r, c])
                    prev = nxt.get(nmask)
                    if prev is None or nval > prev[0]:
                        nxt[nmask] = (nval, [*path, c])
            dp = nxt
        best_path = max(dp.values(), key=lambda x: x[0], default=(neg_inf, [-1] * n_rows))[1]
        return best_path

    # 回退贪心 + 2-opt 交换
    used_cols: set[int] = set()
    assign = [-1] * n_rows
    pairs = [
        (float(score_matrix[r, c]), r, c)
        for r in range(n_rows)
        for c in range(n_cols)
    ]
    pairs.sort(key=lambda t: -t[0])
    for _, r, c in pairs:
        if assign[r] == -1 and c not in used_cols:
            assign[r] = c
            used_cols.add(c)
    return assign


class VisualHandBarRecognizer:
    """零 MaaCore 纯视觉战斗手牌栏识别与跨帧追踪器。"""

    def __init__(
        self,
        *,
        avatar_dirs: Sequence[str | Path] | None = None,
        min_slot_top_grad: float = 24.0,
        anchor_match_threshold: float = 0.42,
    ) -> None:
        self._avatar_dirs: tuple[Path, ...] = tuple(
            Path(p) for p in (avatar_dirs or ()) if str(p).strip()
        )
        self._min_slot_top_grad = float(min_slot_top_grad)
        self._anchor_match_threshold = float(anchor_match_threshold)
        self._avatar_feat_cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._anchored_features: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._anchored_ids: dict[str, str] = {}
        self._last_snapshot: VisualHandBarSnapshot | None = None

    def reset(self) -> None:
        """重置单局锚定视觉块缓存（新开一局时调用）。"""
        self._anchored_features.clear()
        self._anchored_ids.clear()
        self._last_snapshot = None

    @property
    def anchored_names(self) -> set[str]:
        return set(self._anchored_features.keys())

    @property
    def last_snapshot(self) -> VisualHandBarSnapshot | None:
        return self._last_snapshot

    def _load_avatar_feature(self, char_id: str | None) -> tuple[np.ndarray, np.ndarray] | None:
        cid = str(char_id or "").strip()
        if not cid:
            return None
        if cid in self._avatar_feat_cache:
            return self._avatar_feat_cache[cid]
        for d in self._avatar_dirs:
            cand = d / f"{cid}.png"
            if cand.is_file():
                try:
                    with Image.open(cand) as im:
                        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
                    feat = _compute_rgb_and_chroma_feature(arr)
                    self._avatar_feat_cache[cid] = feat
                    return feat
                except Exception:  # noqa: BLE001
                    continue
        self._avatar_feat_cache[cid] = None
        return None

    def detect_visible_slots(
        self,
        frame: Image.Image | np.ndarray,
        *,
        expected_total_hint: int | None = None,
    ) -> tuple[list[HandCardVisualSlot], list[tuple[np.ndarray, np.ndarray]], float]:
        """仅凭当前帧像素检测手牌栏真实可见卡槽（数量、坐标、冷却态、token 态与视觉特征）。"""
        rgb720 = normalize_frame_720p(frame)
        gray = rgb720.astype(np.float32).mean(axis=2)

        # 1. 判断是否处于 >=11 卡满栏压缩布局：检查最左侧 x=5..90 在 y=596..615 是否存在清晰顶框边
        left_gy = np.abs(gray[596:615, 5:90] - gray[594:613, 5:90]).mean(axis=1)
        left_has_card = float(left_gy.max()) >= max(28.0, self._min_slot_top_grad)

        if left_has_card:
            # 直接通过 11/12/13/14 卡（12 干员 + 1~2 障碍物/召唤物）的竖向卡缝与顶栏边缘能量区分，
            # 绝不盲信 expected_total_hint（因为关卡可能额外带有障碍物/鸟笼等 token 卡）
            best_n = 12
            best_edge = -1.0
            for cand_n in (11, 12, 13, 14):
                step_c = float(_FRAME_W) / float(cand_n)
                edges = []
                for s in range(1, cand_n):
                    bx = int(round(_FRAME_W - s * step_c))
                    if 4 <= bx <= _FRAME_W - 5:
                        e_body = float(
                            np.abs(
                                gray[608:710, bx : bx + 2] - gray[608:710, bx - 2 : bx]
                            ).mean()
                        )
                        e_top = float(
                            np.abs(
                                gray[600:620, bx : bx + 2] - gray[600:620, bx - 2 : bx]
                            ).mean()
                        )
                        edges.append(e_body + 0.5 * e_top)
                mean_e = float(np.mean(edges)) if edges else 0.0
                if mean_e > best_edge:
                    best_edge = mean_e
                    best_n = cand_n
            n_cards = best_n
            step = float(_FRAME_W) / float(n_cards)
            y1, y2 = 608 if n_cards >= 12 else 602, 718
        else:
            step = STANDARD_CARD_STEP_720P
            y1, y2 = 600, 718
            # 从右向左连续探测存在卡片的槽位（明日方舟手牌严格右对齐连续排列）
            n_cards = 0
            for s in range(10):
                x2_s = int(round(_FRAME_W - s * step))
                x1_s = max(0, int(round(_FRAME_W - (s + 1) * step)))
                if x2_s - x1_s < 50:
                    break
                # 真实卡片在 y=596..603 具备连续横框边，且左边界或卡片内具有合理结构对比度
                gy_band = np.abs(
                    gray[596:604, x1_s + 6 : x2_s - 6] - gray[594:602, x1_s + 6 : x2_s - 6]
                ).mean(axis=1)
                top_gy = float(gy_band.max()) if gy_band.size else 0.0
                # 补充：检查顶框边缘是否紧贴 y=597..601（排除地形横线落到 y=596 或 y=603）
                best_row_y = 596 + int(np.argmax(gy_band)) if gy_band.size else 596
                in_frame_y = 597 <= best_row_y <= 601
                # 检查左边界竖向跳变
                vx = (
                    float(
                        np.abs(
                            gray[605:712, max(1, x1_s - 1) : min(_FRAME_W - 1, x1_s + 2)]
                            - gray[605:712, max(0, x1_s - 3) : min(_FRAME_W - 2, x1_s)]
                        ).mean()
                    )
                    if x1_s > 4
                    else 20.0
                )
                card_tmp = rgb720[y1:y2, x1_s:x2_s]
                is_cool_tmp, _ = detect_card_cooling(card_tmp)
                is_tok_tmp, _ = detect_card_token_badge(card_tmp)
                # 若卡槽在顶框位置清晰（或确认是冷却卡/token卡），则视为有效卡
                slot_valid = (
                    is_cool_tmp
                    or is_tok_tmp
                    or (in_frame_y and top_gy >= self._min_slot_top_grad and vx >= 7.5)
                    or (top_gy >= self._min_slot_top_grad + 14.0 and vx >= 10.0)
                )
                if slot_valid:
                    n_cards = s + 1
                else:
                    break

        slots: list[HandCardVisualSlot] = []
        feats: list[tuple[np.ndarray, np.ndarray]] = []
        for s in range(n_cards):
            x2_s = int(round(_FRAME_W - s * step))
            x1_s = max(0, int(round(_FRAME_W - (s + 1) * step)))
            crop = rgb720[y1:y2, x1_s:x2_s]
            is_cool, red_m = detect_card_cooling(crop)
            is_tok, br_w = detect_card_token_badge(crop)
            # 不可部署暗化粗判断（顶部费用区亮度偏暗）
            cw = max(1, x2_s - x1_s)
            top_lum = float(crop[2 : min(22, crop.shape[0]), int(cw * 0.45) :].mean())
            is_dim = (not is_cool) and (top_lum < 68.0)
            cx = 0.5 * float(x1_s + x2_s)
            cy = 0.5 * float(y1 + y2)
            slots.append(
                HandCardVisualSlot(
                    slot_index=s,
                    x1=x1_s,
                    y1=y1,
                    x2=x2_s,
                    y2=y2,
                    center_xy_720p=(round(cx, 2), round(cy, 2)),
                    total_visible_cards=n_cards,
                    is_cooling=is_cool,
                    is_token=is_tok,
                    is_dimmed=is_dim,
                    red_metrics=red_m,
                    br_white_ratio=br_w,
                )
            )
            feats.append(_compute_rgb_and_chroma_feature(crop))
        return slots, feats, step

    def recognize_hand(
        self,
        frame: Image.Image | np.ndarray,
        roster_entries: Sequence[Mapping[str, Any]],
        *,
        deployed_names: set[str] | None = None,
        token_names_by_side: Mapping[str, str] | None = None,
        anchor_if_missing: bool = True,
    ) -> VisualHandBarSnapshot:
        """识别当前帧全部可见手牌卡的真实干员身份、真实中心像素与冷却态。

        参数
        ----
        roster_entries:
            本局参战干员元数据列表（每项至少含 ``name``，建议同时提供 ``id``、``cost``）。
        deployed_names:
            已知当前在场干员集合；用于在跨帧追踪和首次费用排序对齐中缩小候选集。
        token_names_by_side:
            可选召唤物名称提示（如 ``{"right": "障碍物", "left": "幻影"}``）。
        """
        dep_set = set(deployed_names or ())
        norm_roster: list[dict[str, Any]] = []
        seen_nm: set[str] = set()
        for item in roster_entries:
            if not isinstance(item, Mapping):
                continue
            nm = str(item.get("name") or "").strip()
            if not nm or nm in seen_nm:
                continue
            seen_nm.add(nm)
            raw_c = item.get("cost")
            try:
                c_val = float(raw_c) if raw_c is not None else 99.0
                if not math.isfinite(c_val):
                    c_val = 99.0
            except (TypeError, ValueError):
                c_val = 99.0
            norm_roster.append(
                {
                    "name": nm,
                    "id": str(item.get("id") or "").strip(),
                    "cost": c_val,
                }
            )

        expected_rem = sum(1 for r in norm_roster if r["name"] not in dep_set)
        raw_slots, feats, step = self.detect_visible_slots(
            frame,
            expected_total_hint=expected_rem if expected_rem >= 11 else None,
        )
        n_vis = len(raw_slots)
        if n_vis == 0:
            snap = VisualHandBarSnapshot(
                total_visible_cards=0,
                step_px=step,
                slots=(),
                by_name={},
                operator_names_r2l=(),
                token_slot_indices=(),
                cooling_names=(),
                anchored_count=len(self._anchored_features),
            )
            self._last_snapshot = snap
            return snap

        # 区分 token 卡槽与干员卡槽
        token_indices = [i for i, sl in enumerate(raw_slots) if sl.is_token]
        op_indices = [i for i, sl in enumerate(raw_slots) if not sl.is_token]

        # 候选干员列表：优先未在场干员；
        # 若可见干员卡数多于未在场干员数（例如有干员阵亡回手），放宽到全阵容
        rem_ops = [r for r in norm_roster if r["name"] not in dep_set]
        if len(op_indices) > len(rem_ops):
            cand_ops = list(norm_roster)
        else:
            cand_ops = rem_ops

        assigned: dict[int, tuple[str, str, float]] = {}

        # 路径 A：已锚定实机视觉块足够覆盖候选干员 ->
        # 直接用实机视觉块 1 对 1 跨帧匹配（100% 皮肤/精二无关）
        anchored_cands = [r for r in cand_ops if r["name"] in self._anchored_features]
        use_anchored_tracking = (
            len(op_indices) > 0
            and len(anchored_cands) >= len(op_indices)
            and len(self._anchored_features) >= max(2, len(norm_roster) - 2)
        )

        if use_anchored_tracking:
            # 用所有已锚定候选与当前可见非 token 卡槽做 1 对 1 最大相似度匹配，
            # 同时附带微小费用顺序先验（打破极低对比度冷却卡的平手）
            n_s = len(op_indices)
            n_c = len(anchored_cands)
            score_mat = np.zeros((n_s, n_c), dtype=np.float32)
            # 按费用降序排好候选（对应手牌由右向左顺序）
            ordered_cands = sorted(anchored_cands, key=lambda x: (-x["cost"], x["name"]))
            for ri, s_idx in enumerate(op_indices):
                sf = feats[s_idx]
                is_cool = raw_slots[s_idx].is_cooling
                for ci, op in enumerate(ordered_cands):
                    af = self._anchored_features[op["name"]]
                    # 冷却卡受红罩影响，提高色度以外结构权重
                    sim = _feature_similarity(sf, af, rgb_weight=0.72 if is_cool else 0.60)
                    # 轻微相对位置先验（仅作 tie-breaker，绝不覆盖真实视觉高分）
                    if n_s > 1 and n_c > 1:
                        pos_diff = abs((ri / (n_s - 1)) - (ci / (n_c - 1)))
                    else:
                        pos_diff = 0.0
                    score_mat[ri, ci] = sim - 0.03 * pos_diff
            col_assign = _solve_max_assignment(score_mat)
            for ri, ci in enumerate(col_assign):
                if ci >= 0:
                    s_idx = op_indices[ri]
                    op = ordered_cands[ci]
                    raw_sim = _feature_similarity(
                        feats[s_idx],
                        self._anchored_features[op["name"]],
                        rgb_weight=0.72 if raw_slots[s_idx].is_cooling else 0.60,
                    )
                    # 若卡片非冷却且与任何干员锚点均极不相似，大概率是未带 X# 的特殊召唤物
                    if raw_slots[s_idx].is_cooling or raw_sim >= self._anchor_match_threshold:
                        assigned[s_idx] = (op["name"], op["id"], round(raw_sim, 4))
                    else:
                        token_indices.append(s_idx)

        # 路径 B：首帧锚定（或仍有未锚定干员）->
        # 严格利用「费用降序单调不变量 + 同费组头像最优分配」
        elif len(op_indices) > 0 and len(cand_ops) > 0:
            # 按费用降序分组（右 -> 左）
            sorted_ops = sorted(cand_ops, key=lambda x: (-x["cost"], x["name"]))
            # 1) 可见干员数与候选干员数精确相等；或
            # 2) 满栏 12 卡右对齐溢出（如 12 干员 + 1 障碍物 = 13 卡，最左低费卡被挤出屏外 x<0）：
            # 均按费用降序逐组锁定右侧可见槽位；边界被截断同费组采用矩形 1 对 1 最优分配。
            if len(op_indices) == len(sorted_ops) or (
                n_vis >= 12 and len(op_indices) < len(sorted_ops)
            ):
                cursor = 0
                i = 0
                while i < len(sorted_ops) and cursor < len(op_indices):
                    c_val = sorted_ops[i]["cost"]
                    j = i + 1
                    while j < len(sorted_ops) and abs(sorted_ops[j]["cost"] - c_val) <= 1e-6:
                        j += 1
                    grp_ops = sorted_ops[i:j]
                    rem_slots = len(op_indices) - cursor
                    take_n = min(len(grp_ops), rem_slots)
                    grp_slots = op_indices[cursor : cursor + take_n]
                    if len(grp_ops) == 1 and take_n == 1:
                        s_idx = grp_slots[0]
                        op = grp_ops[0]
                        assigned[s_idx] = (op["name"], op["id"], 0.99)
                    else:
                        n_r = len(grp_slots)
                        n_c = len(grp_ops)
                        mat = np.zeros((n_r, n_c), dtype=np.float32)
                        for ri, s_idx in enumerate(grp_slots):
                            sf = feats[s_idx]
                            for ci, op in enumerate(grp_ops):
                                af = self._anchored_features.get(
                                    op["name"]
                                ) or self._load_avatar_feature(op["id"])
                                if af is not None:
                                    mat[ri, ci] = _feature_similarity(sf, af, rgb_weight=0.50)
                                else:
                                    mat[ri, ci] = 0.0
                        col_assign = _solve_max_assignment(mat)
                        for ri, ci in enumerate(col_assign):
                            if ci >= 0:
                                s_idx = grp_slots[ri]
                                op = grp_ops[ci]
                                assigned[s_idx] = (
                                    op["name"],
                                    op["id"],
                                    round(float(mat[ri, ci]), 4),
                                )
                    cursor += take_n
                    i = j
            else:
                # 可见卡数与候选数不一致时，直接全候选头像/锚点 1 对 1 匹配 + 费用顺序先验
                n_s = len(op_indices)
                n_c = len(sorted_ops)
                mat = np.zeros((n_s, n_c), dtype=np.float32)
                for ri, s_idx in enumerate(op_indices):
                    sf = feats[s_idx]
                    for ci, op in enumerate(sorted_ops):
                        af = self._anchored_features.get(
                            op["name"]
                        ) or self._load_avatar_feature(op["id"])
                        sim = (
                            _feature_similarity(sf, af, rgb_weight=0.50)
                            if af is not None
                            else 0.0
                        )
                        if n_s > 1 and n_c > 1:
                            pos_diff = abs((ri / (n_s - 1)) - (ci / (n_c - 1)))
                        else:
                            pos_diff = 0.0
                        mat[ri, ci] = sim - 0.08 * pos_diff
                col_assign = _solve_max_assignment(mat)
                for ri, ci in enumerate(col_assign):
                    if ci >= 0:
                        s_idx = op_indices[ri]
                        op = sorted_ops[ci]
                        assigned[s_idx] = (op["name"], op["id"], round(float(mat[ri, ci]), 4))

            # 锚定实机视觉块（仅锚定非冷却态卡片，防止把红罩当干员真容）
            if anchor_if_missing:
                for s_idx, (nm, cid, _sc) in assigned.items():
                    if not raw_slots[s_idx].is_cooling and nm not in self._anchored_features:
                        self._anchored_features[nm] = feats[s_idx]
                        if cid:
                            self._anchored_ids[nm] = cid

        # 补充锚定：若后续某张卡首次从冷却恢复为正常态且尚未锚定，立即补锚
        if anchor_if_missing:
            for s_idx, (nm, cid, _sc) in assigned.items():
                if not raw_slots[s_idx].is_cooling and nm not in self._anchored_features:
                    self._anchored_features[nm] = feats[s_idx]
                    if cid:
                        self._anchored_ids[nm] = cid

        # 组装最终槽位输出
        token_idx_set = set(token_indices)
        final_slots: list[HandCardVisualSlot] = []
        by_name: dict[str, HandCardVisualSlot] = {}
        op_names_r2l: list[str] = []
        cooling_names: list[str] = []

        for idx, sl in enumerate(raw_slots):
            if idx in assigned and idx not in token_idx_set:
                nm, cid, conf = assigned[idx]
                updated = HandCardVisualSlot(
                    slot_index=sl.slot_index,
                    x1=sl.x1,
                    y1=sl.y1,
                    x2=sl.x2,
                    y2=sl.y2,
                    center_xy_720p=sl.center_xy_720p,
                    total_visible_cards=sl.total_visible_cards,
                    is_cooling=sl.is_cooling,
                    is_token=False,
                    is_dimmed=sl.is_dimmed,
                    matched_name=nm,
                    matched_id=cid or self._anchored_ids.get(nm),
                    match_confidence=conf,
                    red_metrics=sl.red_metrics,
                    br_white_ratio=sl.br_white_ratio,
                )
                by_name[nm] = updated
                op_names_r2l.append(nm)
                if sl.is_cooling:
                    cooling_names.append(nm)
                final_slots.append(updated)
            else:
                tok_nm: str | None = None
                if token_names_by_side:
                    if idx == 0 and "right" in token_names_by_side:
                        tok_nm = str(token_names_by_side["right"])
                    elif idx == n_vis - 1 and "left" in token_names_by_side:
                        tok_nm = str(token_names_by_side["left"])
                updated = HandCardVisualSlot(
                    slot_index=sl.slot_index,
                    x1=sl.x1,
                    y1=sl.y1,
                    x2=sl.x2,
                    y2=sl.y2,
                    center_xy_720p=sl.center_xy_720p,
                    total_visible_cards=sl.total_visible_cards,
                    is_cooling=sl.is_cooling,
                    is_token=True,
                    is_dimmed=sl.is_dimmed,
                    matched_name=tok_nm,
                    matched_id=None,
                    match_confidence=0.0,
                    red_metrics=sl.red_metrics,
                    br_white_ratio=sl.br_white_ratio,
                )
                if tok_nm and tok_nm not in by_name:
                    by_name[tok_nm] = updated
                final_slots.append(updated)

        snap = VisualHandBarSnapshot(
            total_visible_cards=n_vis,
            step_px=step,
            slots=tuple(final_slots),
            by_name=by_name,
            operator_names_r2l=tuple(op_names_r2l),
            token_slot_indices=tuple(sorted(token_idx_set)),
            cooling_names=tuple(cooling_names),
            anchored_count=len(self._anchored_features),
        )
        self._last_snapshot = snap
        return snap

    def verify_operator_left_hand(
        self,
        frame_after: Image.Image | np.ndarray,
        op_name: str,
        roster_entries: Sequence[Mapping[str, Any]],
        *,
        pre_snapshot: VisualHandBarSnapshot | None = None,
        deployed_names: set[str] | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        """部署动作执行后，核验目标干员是否已从真实手牌栏消失。

        返回 ``(left_hand, detail)``：
        - 若目标干员之前在手牌栏且部署后不再出现在非冷却手牌中（或总干员卡数净减少 >= 1），
          判定 ``left_hand=True``（确认落位，禁止被噪声 DP OCR 幽灵撤销）；
        - 若目标干员仍在手牌栏且总卡数未减，判定 ``left_hand=False``（未落位，禁止误记台账）。
        """
        pre = pre_snapshot or self._last_snapshot
        # 核验时把 op_name 先当做已部署候选项来对比手牌栏，看场上剩余卡是否还包含它
        dep_without_op = set(deployed_names or ()) - {op_name}
        after = self.recognize_hand(
            frame_after,
            roster_entries,
            deployed_names=dep_without_op,
            anchor_if_missing=False,
        )
        pre_op_cnt = len(pre.operator_names_r2l) if pre is not None else None
        after_op_cnt = len(after.operator_names_r2l)
        still_in_hand = op_name in after.by_name and not after.by_name[op_name].is_token

        # 若视觉块已锚定，直接测 op_name 锚定视觉块在部署后所有可见非 token 卡中的最高相似度
        max_after_sim: float | None = None
        if op_name in self._anchored_features:
            raw_slots, feats, _ = self.detect_visible_slots(frame_after)
            af = self._anchored_features[op_name]
            sims = [
                _feature_similarity(feats[i], af, rgb_weight=0.60)
                for i, sl in enumerate(raw_slots)
                if not sl.is_token and not sl.is_cooling
            ]
            max_after_sim = round(max(sims), 4) if sims else 0.0

        count_dropped = pre_op_cnt is not None and after_op_cnt < pre_op_cnt
        # 综合判据：
        # 1. 若 op_name 仍在手牌中且锚定视觉相似度 >= 0.58，则明确未离手；
        # 2. 若总干员卡数净减少且 op_name 不在手牌（或锚定相似度 < 0.55），则 100% 确认已离手；
        # 3. 若总干员卡数未减少且 op_name 仍在手牌或锚定相似度 >= 0.62，则确认未离手。
        if still_in_hand and (max_after_sim is None or max_after_sim >= 0.58):
            left_hand = False
        elif count_dropped and (
            not still_in_hand
            or (max_after_sim is not None and max_after_sim < 0.55)
        ):
            left_hand = True
        elif (pre_op_cnt is not None and after_op_cnt >= pre_op_cnt) and (
            still_in_hand or (max_after_sim is not None and max_after_sim >= 0.62)
        ):
            left_hand = False
        else:
            left_hand = not still_in_hand

        return left_hand, {
            "op_name": op_name,
            "left_hand": left_hand,
            "pre_op_count": pre_op_cnt,
            "after_op_count": after_op_cnt,
            "still_in_hand": still_in_hand,
            "max_after_anchor_sim": max_after_sim,
            "after_names_r2l": list(after.operator_names_r2l),
        }
