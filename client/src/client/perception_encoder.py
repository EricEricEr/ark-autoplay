"""阶段 5 客户端纯视觉状态编码器（``FrameToV10_4ContextEncoder``）。

严格零 ``bridge`` / ``torch`` / ``cv2`` / ``pyarrow`` / ``MaaCore`` 依赖：
1. 消费 ``client.bootstrap.data_init`` 在用户 ``data_dir/features`` 下生成的干员 23 维特征、
   敌人 15 维属性摘要与关卡地形网格（缺失时安全退化为几何网格 + 纯视觉感知）；
2. 结合 ``ark_core.perception.enemy_det.CoarseEnemyGridDetector`` 实时提取格级敌情四档存在度、
   敌方红橙横向血条、前景运动能量、距蓝门临门告警以及在场友方粗粒度血条；
3. 当调用方未注入外部 ``hand`` 列表时，使用 ``ark_core.perception.hand_bar`` 的冷却红罩与
   召唤物角标检测函数扫描 720p 底部手牌栏可见槽位；
4. 输出与 38 路无因果倒置 ``retrain_v10_4`` ONNX 契约对齐的张量字典（含 ``action_type=-1``、
   ``chosen_slot=-1``、``roster_skill_range_id`` 与 ``ally_skill_active``）。
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from ark_core.perception.enemy_det import (
    CoarseEnemyGridDetector,
    CoarseEnemyGridObservation,
)
from ark_core.perception.hand_bar import (
    STANDARD_CARD_STEP_720P,
    detect_card_cooling,
    detect_card_token_badge,
)
from ark_core.perception.hud import HudObservation, normalize_frame_720p

from client.bootstrap.data_init import TILE_KEY_VOCAB

_ID_TO_TILE_KEY: dict[int, str] = {int(v): str(k) for k, v in TILE_KEY_VOCAB.items()}
_NON_DEPLOY_TILES: frozenset[str] = frozenset(
    {"tile_forbidden", "tile_start", "tile_end", "tile_hole", "tile_flystart"}
)
_HIGHLAND_TILES: frozenset[str] = frozenset(
    {"tile_wall", "tile_healing", "tile_telin", "tile_telout", "tile_volcano"}
)
_WALKABLE_GROUND_TILES: frozenset[str] = frozenset(
    {"tile_road", "tile_floor", "tile_start", "tile_end", "tile_grass", "tile_infection"}
)


@dataclass(frozen=True)
class EncodedPolicyInputs:
    """送入 ``OnnxUnifiedPolicyRunner.infer()`` 的完整张量与合法性掩码包。"""

    state_tensors: Mapping[str, Any]
    legal_action_mask: np.ndarray | None = None
    legal_slot_mask: np.ndarray | None = None
    legal_cell_mask: np.ndarray | None = None
    grid_hw: tuple[int, int] = (8, 12)
    total_hand_cards: int | None = None
    highland_cells: frozenset[int] = field(default_factory=frozenset)


@dataclass(frozen=True)
class LoadedStageFeatures:
    """从本机 ``data_dir/features`` 加载的单关静态地形与基础规则参数。"""

    stage_id: str
    code: str
    grid_hw: tuple[int, int]
    tile_id_grid: np.ndarray
    tile_keys: tuple[tuple[str, ...], ...]
    legal_cells: np.ndarray
    highland_cells: frozenset[int]
    goal_cells: tuple[tuple[int, int], ...]
    spawn_cells: tuple[tuple[int, int], ...]
    character_limit: int
    max_life: int
    initial_cost: int
    max_cost: int
    melee_tiles: int
    ranged_tiles: int


class PublicGameDataBundle:
    """轻量读取 ``initialize_public_game_data()`` 产出的干员/敌人/关卡静态特征。"""

    def __init__(self, data_dir: Path | str | None) -> None:
        self.data_dir: Path | None = Path(data_dir) if data_dir is not None else None
        self._op_features: np.ndarray | None = None
        self._op_meta_by_key: dict[str, dict[str, Any]] = {}
        self._enemy_features: np.ndarray | None = None
        self._enemy_index: dict[str, dict[str, Any]] = {}
        self._enemy_global_summary: np.ndarray = np.zeros((15,), dtype=np.float32)
        self._stages_index: dict[str, dict[str, Any]] = {}
        self._stage_code_map: dict[str, str] = {}
        self._stage_grids_path: Path | None = None
        if self.data_dir is not None:
            self._load(self.data_dir / "features")

    def _load(self, feat_dir: Path) -> None:
        if not feat_dir.is_dir():
            return
        op_npz = feat_dir / "operators_feat.npz"
        op_idx = feat_dir / "operators_index.json"
        if op_npz.is_file() and op_idx.is_file():
            with np.load(op_npz, allow_pickle=False) as zf:
                if "features" in zf:
                    self._op_features = np.asarray(zf["features"], dtype=np.float32)
            raw_ops = json.loads(op_idx.read_text(encoding="utf-8"))
            if isinstance(raw_ops, dict):
                for cid, meta in raw_ops.items():
                    if not isinstance(meta, dict):
                        continue
                    self._op_meta_by_key[str(cid).strip().lower()] = meta
                    nm = str(meta.get("name") or "").strip().lower()
                    if nm:
                        self._op_meta_by_key[nm] = meta

        en_npz = feat_dir / "enemies_feat.npz"
        en_idx = feat_dir / "enemies_index.json"
        if en_npz.is_file() and en_idx.is_file():
            with np.load(en_npz, allow_pickle=False) as zf:
                if "features" in zf:
                    mat = np.asarray(zf["features"], dtype=np.float32)
                    self._enemy_features = mat
                    if mat.ndim == 2 and mat.shape[0] > 0:
                        mean_vec = mat.mean(axis=0)
                        n_copy = min(15, int(mean_vec.shape[0]))
                        self._enemy_global_summary[:n_copy] = mean_vec[:n_copy]
            raw_en = json.loads(en_idx.read_text(encoding="utf-8"))
            if isinstance(raw_en, dict):
                self._enemy_index = {str(k).strip().lower(): v for k, v in raw_en.items()}

        st_idx = feat_dir / "stages_index.json"
        st_npz = feat_dir / "stage_grids.npz"
        if st_idx.is_file() and st_npz.is_file():
            raw_st = json.loads(st_idx.read_text(encoding="utf-8"))
            if isinstance(raw_st, dict):
                for sid, meta in raw_st.items():
                    if not isinstance(meta, dict):
                        continue
                    self._stages_index[str(sid)] = meta
                    self._stage_code_map[str(sid).strip().lower()] = str(sid)
                    code = str(meta.get("code") or "").strip().lower()
                    if code and code not in self._stage_code_map:
                        self._stage_code_map[code] = str(sid)
                self._stage_grids_path = st_npz

    @property
    def is_loaded(self) -> bool:
        return bool(self._op_features is not None or self._stages_index)

    @property
    def operator_count(self) -> int:
        return 0 if self._op_features is None else int(self._op_features.shape[0])

    @property
    def enemy_count(self) -> int:
        return 0 if self._enemy_features is None else int(self._enemy_features.shape[0])

    @property
    def stage_count(self) -> int:
        return len(self._stages_index)

    def lookup_operator(self, key: str) -> tuple[np.ndarray, dict[str, Any]] | None:
        if self._op_features is None or not key:
            return None
        meta = self._op_meta_by_key.get(str(key).strip().lower())
        if meta is None:
            return None
        row_idx = int(meta.get("row_index", -1))
        if 0 <= row_idx < self._op_features.shape[0]:
            return self._op_features[row_idx], meta
        return None

    def summarize_enemies(self, enemy_keys: Sequence[str] = ()) -> np.ndarray:
        if self._enemy_features is None or self._enemy_features.size == 0:
            return np.zeros((15,), dtype=np.float32)
        if not enemy_keys:
            return self._enemy_global_summary.copy()
        rows: list[np.ndarray] = []
        for ek in enemy_keys:
            meta = self._enemy_index.get(str(ek).strip().lower())
            if meta is None:
                continue
            r_idx = int(meta.get("row_index", -1))
            if 0 <= r_idx < self._enemy_features.shape[0]:
                rows.append(self._enemy_features[r_idx])
        if not rows:
            return self._enemy_global_summary.copy()
        mean_vec = np.stack(rows, axis=0).mean(axis=0)
        out = np.zeros((15,), dtype=np.float32)
        n_copy = min(15, int(mean_vec.shape[0]))
        out[:n_copy] = mean_vec[:n_copy]
        return out

    def load_stage(self, stage_code_or_id: str) -> LoadedStageFeatures | None:
        norm = str(stage_code_or_id or "").strip().lower()
        if not norm or self._stage_grids_path is None:
            return None
        sid = self._stage_code_map.get(norm)
        if sid is None:
            return None
        meta = self._stages_index[sid]
        gkey = str(meta.get("grid_key") or sid)
        with np.load(self._stage_grids_path, allow_pickle=False) as zf:
            if gkey not in zf:
                return None
            grid_arr = np.asarray(zf[gkey], dtype=np.int16)
        if grid_arr.ndim != 2 or grid_arr.shape[0] <= 0 or grid_arr.shape[1] <= 0:
            return None
        rows, cols = int(grid_arr.shape[0]), int(grid_arr.shape[1])
        tile_keys_rows: list[tuple[str, ...]] = []
        legal = np.zeros((rows * cols,), dtype=bool)
        highlands: set[int] = set()
        goals: list[tuple[int, int]] = []
        spawns: list[tuple[int, int]] = []
        for r in range(rows):
            row_names: list[str] = []
            for c in range(cols):
                tid = int(grid_arr[r, c])
                tkey = _ID_TO_TILE_KEY.get(tid, "tile_unknown")
                row_names.append(tkey)
                c_idx = r * cols + c
                if tkey not in _NON_DEPLOY_TILES:
                    legal[c_idx] = True
                if tkey in _HIGHLAND_TILES or "wall" in tkey:
                    highlands.add(c_idx)
                if "end" in tkey:
                    goals.append((r, c))
                if "start" in tkey:
                    spawns.append((r, c))
            tile_keys_rows.append(tuple(row_names))
        if not legal.any():
            legal[:] = True
        return LoadedStageFeatures(
            stage_id=sid,
            code=str(meta.get("code") or sid),
            grid_hw=(rows, cols),
            tile_id_grid=grid_arr,
            tile_keys=tuple(tile_keys_rows),
            legal_cells=legal,
            highland_cells=frozenset(highlands),
            goal_cells=tuple(goals),
            spawn_cells=tuple(spawns),
            character_limit=max(1, int(meta.get("character_limit") or 8)),
            max_life=max(1, int(meta.get("max_life") or 3)),
            initial_cost=max(0, int(meta.get("initial_cost") or 10)),
            max_cost=max(1, int(meta.get("max_cost") or 99)),
            melee_tiles=max(0, int(meta.get("melee_tiles") or 0)),
            ranged_tiles=max(0, int(meta.get("ranged_tiles") or 0)),
        )


def _scan_bottom_hand_bar_slots(
    frame_720p: np.ndarray,
    max_slots: int = 10,
) -> list[dict[str, Any]]:
    """无显式手牌元数据时，扫描 720p 底部右对齐手牌栏中的可见卡片槽位。"""
    fh, fw = frame_720p.shape[:2]
    if fh < 640 or fw < 800:
        return []
    slots: list[dict[str, Any]] = []
    y1, y2 = 602, min(fh, 716)
    limit = max(1, min(10, int(max_slots)))
    for idx in range(limit):
        x2 = int(round(fw - idx * STANDARD_CARD_STEP_720P))
        x1 = int(round(x2 - STANDARD_CARD_STEP_720P + 4.0))
        if x1 < 0 or x2 - x1 < 48:
            break
        crop = frame_720p[y1:y2, x1:x2]
        if crop.size == 0:
            break
        mean_lum = float(crop.mean())
        std_val = float(crop.std())
        # 全黑空槽或低纹理均匀底栏视为右对齐手牌栏左边界，立即终止避免误扫左下地图
        if mean_lum < 22.0 or std_val < 14.0:
            break
        cool_flag, _ = detect_card_cooling(crop)
        token_flag, _ = detect_card_token_badge(crop)
        slots.append(
            {
                "slot_index": idx,
                "visual_present": True,
                "is_cooling": bool(cool_flag),
                "is_token": bool(token_flag),
                "cost": 0.0,
            }
        )
    return slots


def _build_static_cell_features(
    grid_hw: tuple[int, int],
    stage: LoadedStageFeatures | None,
) -> np.ndarray:
    rows, cols = grid_hw
    c_len = rows * cols
    cells = np.zeros((c_len, 37), dtype=np.float32)
    denom_r = float(max(1, rows - 1))
    denom_c = float(max(1, cols - 1))
    max_dist = float(max(1, rows + cols - 2))
    vocab_span = float(max(1, len(TILE_KEY_VOCAB)))
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            cells[idx, 0] = float(r) / denom_r
            cells[idx, 1] = float(c) / denom_c
            if stage is not None:
                tkey = stage.tile_keys[r][c]
                tid = int(stage.tile_id_grid[r, c])
                cells[idx, 2] = 1.0 if stage.legal_cells[idx] else 0.0
                cells[idx, 3] = 1.0 if idx in stage.highland_cells else 0.0
                cells[idx, 4] = 1.0 if tkey in _WALKABLE_GROUND_TILES else 0.0
                cells[idx, 5] = 1.0 if "start" in tkey else 0.0
                cells[idx, 6] = 1.0 if "end" in tkey else 0.0
                cells[idx, 7] = 1.0 if tkey == "tile_hole" else 0.0
                cells[idx, 8] = 1.0 if tkey == "tile_forbidden" else 0.0
                cells[idx, 9] = min(1.0, float(max(0, tid)) / vocab_span)
                if stage.goal_cells:
                    gd = min(abs(r - gr) + abs(c - gc) for gr, gc in stage.goal_cells)
                    cells[idx, 10] = float(gd) / max_dist
                if stage.spawn_cells:
                    sd = min(abs(r - sr) + abs(c - sc) for sr, sc in stage.spawn_cells)
                    cells[idx, 11] = float(sd) / max_dist
            else:
                cells[idx, 2] = 1.0
                cells[idx, 4] = 1.0
    return cells


class FrameToV10_4ContextEncoder:
    """将 720p RGB 帧、HUD 观测与本机公开数据特征编码为 38 路因果 ``v10_4`` 张量包。"""

    def __init__(
        self,
        *,
        grid_hw: tuple[int, int] | None = None,
        squad_size: int = 12,
        stage_code: str = "",
        data_dir: Path | str | None = None,
        data_bundle: PublicGameDataBundle | None = None,
        squad: Sequence[str] = (),
        stage_enemy_keys: Sequence[str] = (),
        camera: Any | None = None,
        enemy_detector: CoarseEnemyGridDetector | None = None,
        legal_cells: np.ndarray | None = None,
        highland_cells: frozenset[int] = frozenset(),
        include_legacy_keys: bool = False,
    ) -> None:
        self.data_bundle = (
            data_bundle if data_bundle is not None else PublicGameDataBundle(data_dir)
        )
        self.stage_features = self.data_bundle.load_stage(stage_code) if stage_code else None
        resolved_hw = (
            (int(grid_hw[0]), int(grid_hw[1]))
            if grid_hw is not None
            else (self.stage_features.grid_hw if self.stage_features is not None else (8, 12))
        )
        h, w = resolved_hw
        if h <= 0 or w <= 0:
            raise ValueError(f"grid_hw 必须为正整数二元组，收到 {resolved_hw}")
        self.grid_hw = (h, w)
        self.c_len = h * w
        self.squad_size = max(1, int(squad_size))
        self.default_squad = tuple(str(s).strip() for s in squad if str(s).strip())
        self.stage_enemy_keys = tuple(str(e).strip() for e in stage_enemy_keys if str(e).strip())
        self.include_legacy_keys = bool(include_legacy_keys)

        stage_matches_hw = (
            self.stage_features is not None and self.stage_features.grid_hw == self.grid_hw
        )
        matched_stage = self.stage_features if stage_matches_hw else None
        self.highland_cells = (
            frozenset(int(c) for c in highland_cells)
            if highland_cells
            else (matched_stage.highland_cells if matched_stage is not None else frozenset())
        )
        goal_cells = matched_stage.goal_cells if matched_stage is not None else ()

        if legal_cells is not None:
            lc = np.asarray(legal_cells, dtype=bool).reshape(-1)
            if lc.shape[0] != self.c_len:
                raise ValueError(f"legal_cells 长度应为 {self.c_len}，实际为 {lc.shape[0]}")
            self._default_legal = lc
        elif matched_stage is not None:
            self._default_legal = matched_stage.legal_cells.copy()
        else:
            self._default_legal = np.ones((self.c_len,), dtype=bool)

        self._base_cells = _build_static_cell_features(self.grid_hw, matched_stage)
        self._enemy_summary = self.data_bundle.summarize_enemies(self.stage_enemy_keys)

        rr = np.arange(self.c_len, dtype=np.int64) // w
        cc = np.arange(self.c_len, dtype=np.int64) % w
        self._grid_index = np.arange(self.c_len, dtype=np.int64)[None, :]
        self._cell_rc = np.stack((rr, cc), axis=-1)[None, :, :]
        ray = np.full((1, self.c_len, 4, 3), self.c_len, dtype=np.int64)
        for d_idx, (dr, dc) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
            for step in range(1, 4):
                nr = rr + dr * step
                nc = cc + dc * step
                ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
                ray[0, :, d_idx, step - 1] = np.where(ok, nr * w + nc, self.c_len)
        self._ray_neighbors = ray

        self.enemy_detector = (
            enemy_detector
            if enemy_detector is not None
            else CoarseEnemyGridDetector(self.grid_hw, camera=camera, goal_cells=goal_cells)
        )
        self.last_visual_observation: CoarseEnemyGridObservation | None = None
        self.last_detected_hand_count: int = 0
        self._history: deque[np.ndarray] = deque(maxlen=16)

    @property
    def loaded_stage_id(self) -> str | None:
        return None if self.stage_features is None else self.stage_features.stage_id

    @property
    def has_public_features(self) -> bool:
        return self.data_bundle.is_loaded

    def reset(self) -> None:
        """重置跨帧视觉底图与短程情景记忆环形缓存。"""
        self.enemy_detector.reset()
        self.last_visual_observation = None
        self.last_detected_hand_count = 0
        self._history.clear()

    def _fill_roster_static(
        self,
        squad_names: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_len = self.squad_size
        roster = np.zeros((1, s_len, 205), dtype=np.float32)
        squad_pos = np.zeros((1, s_len, 3), dtype=np.float32)
        roster_ids = np.arange(1, s_len + 1, dtype=np.int64)[None, :, None]
        for idx, name in enumerate(squad_names[:s_len]):
            found = self.data_bundle.lookup_operator(name)
            if found is None:
                continue
            vec, meta = found
            n_copy = min(205, int(vec.shape[0]))
            roster[0, idx, :n_copy] = vec[:n_copy]
            pos = str(meta.get("position") or "").upper()
            if pos == "MELEE":
                squad_pos[0, idx, 0] = 1.0
            elif pos == "RANGED":
                squad_pos[0, idx, 1] = 1.0
            elif pos:
                squad_pos[0, idx, 2] = 1.0
            roster_ids[0, idx, 0] = max(1, (int(meta.get("row_index", idx)) + 1) % 512)
        return roster, squad_pos, roster_ids

    def encode(
        self,
        frame_rgb: np.ndarray,
        hud_observation: HudObservation,
        dynamic_raw: Mapping[str, Any],
    ) -> EncodedPolicyInputs:
        """面向对象风格编码入口，兼容 ``BattleStateProvider`` 协议。"""
        return self(frame_rgb, hud_observation, dynamic_raw)

    def __call__(
        self,
        frame_rgb: np.ndarray,
        hud_observation: HudObservation,
        dynamic_raw: Mapping[str, Any],
    ) -> EncodedPolicyInputs:
        frame_720p = normalize_frame_720p(frame_rgb)
        c_len = self.c_len
        s_len = self.squad_size
        st_meta = self.stage_features

        default_max_dp = float(st_meta.max_cost) if st_meta is not None else 99.0
        default_limit = float(st_meta.character_limit) if st_meta is not None else 8.0
        costs = float(dynamic_raw.get("costs", 0.0) or 0.0)
        max_dp = max(1.0, float(dynamic_raw.get("max_dp", default_max_dp) or default_max_dp))
        life = float(dynamic_raw.get("life", 0.0) or 0.0)
        battle_seconds = float(dynamic_raw.get("battle_seconds", 0.0) or 0.0)
        unit_limit = max(1.0, float(dynamic_raw.get("unit_limit", default_limit) or default_limit))
        remaining_slots = float(dynamic_raw.get("remaining_slots", unit_limit) or 0.0)
        in_battle = bool(dynamic_raw.get("in_battle", hud_observation.in_battle))
        leak_detected = bool(dynamic_raw.get("leak_detected", hud_observation.leak_detected))

        raw_hand = list(dynamic_raw.get("hand") or ())
        visual_hand = raw_hand if raw_hand else _scan_bottom_hand_bar_slots(frame_720p, s_len)
        self.last_detected_hand_count = len(visual_hand)
        deployed_list = list(dynamic_raw.get("deployed") or ())

        slot_cell = np.full((1, s_len), -1, dtype=np.int64)
        slot_dir = np.full((1, s_len), -1, dtype=np.int64)
        slot_dyn = np.zeros((1, s_len, 8), dtype=np.float32)
        ally_skill_active = np.zeros((1, s_len, 1), dtype=np.float32)
        deployed_cells: list[int] = []
        cell_to_slot: dict[int, int] = {}

        for idx, dep in enumerate(deployed_list[:s_len]):
            if not isinstance(dep, Mapping):
                continue
            cell_v = int(dep.get("cell_index", dep.get("cell", -1)))
            dir_v = int(dep.get("direction_index", dep.get("dir", 0)))
            if 0 <= cell_v < c_len:
                slot_cell[0, idx] = cell_v
                slot_dir[0, idx] = dir_v if 0 <= dir_v < 4 else 0
                deployed_cells.append(cell_v)
                cell_to_slot[cell_v] = idx
            slot_dyn[0, idx, 0] = 1.0
            if dep.get("skill_ready"):
                slot_dyn[0, idx, 1] = 1.0
                slot_dyn[0, idx, 6] = 1.0
            if dep.get("skill_active"):
                ally_skill_active[0, idx, 0] = 1.0

        vis_obs = self.enemy_detector.observe(frame_720p, deployed_cells=deployed_cells)
        self.last_visual_observation = vis_obs

        coarse_vis_grid = vis_obs.coarse_vis_grid[None, :, :]
        active_ratio = float(vis_obs.active_cell_count) / float(max(1, c_len))
        hp_bar_ratio = float(np.count_nonzero(vis_obs.hp_bar_grid > 0.0)) / float(max(1, c_len))
        mean_motion = float(vis_obs.motion_grid.mean()) if vis_obs.motion_grid.size else 0.0
        max_alert = float(vis_obs.max_near_goal_alert)

        coarse_ally_hp = np.zeros((1, s_len, 2), dtype=np.float32)
        coarse_ally_hp[..., 0] = 1.0
        for cell_idx, hp_hit in vis_obs.ally_hp_by_cell.items():
            s_idx = cell_to_slot.get(cell_idx)
            if s_idx is not None and 0 <= s_idx < s_len:
                coarse_ally_hp[0, s_idx, 0] = float(hp_hit.hp_ratio_coarse)
                coarse_ally_hp[0, s_idx, 1] = float(hp_hit.under_pressure)

        cells = self._base_cells[None, :, :].copy()
        cells[0, :, 12:16] = vis_obs.coarse_vis_grid
        for cell_idx in deployed_cells:
            cells[0, cell_idx, 16] = 1.0

        squad_names: list[str] = []
        raw_squad = dynamic_raw.get("squad")
        if isinstance(raw_squad, Sequence) and not isinstance(raw_squad, (str, bytes)):
            squad_names = [str(item).strip() for item in raw_squad if str(item).strip()]
        elif self.default_squad:
            squad_names = list(self.default_squad)
        else:
            for item in visual_hand[:s_len]:
                if isinstance(item, Mapping):
                    nm = str(item.get("char_id") or item.get("name") or "").strip()
                    if nm:
                        squad_names.append(nm)
        roster, squad_position, roster_ids = self._fill_roster_static(squad_names)

        roster_mask = np.zeros((1, s_len), dtype=bool)
        if visual_hand or deployed_list or squad_names:
            active_slots = min(s_len, max(len(visual_hand), len(deployed_list), len(squad_names)))
            roster_mask[0, :active_slots] = True
        else:
            roster_mask[0, : min(s_len, 4)] = True

        ready_hand_mask = np.zeros((s_len,), dtype=bool)
        for idx, card in enumerate(visual_hand[:s_len]):
            if not isinstance(card, Mapping):
                continue
            card_cost = float(card.get("cost", 0.0) or 0.0)
            is_cooling = bool(card.get("is_cooling", False))
            is_token = bool(card.get("is_token", False))
            affordable = (not is_cooling) and (costs >= card_cost)
            slot_dyn[0, idx, 2] = np.clip(card_cost / max_dp, 0.0, 1.0)
            slot_dyn[0, idx, 3] = 1.0 if affordable else 0.0
            slot_dyn[0, idx, 4] = 1.0 if is_cooling else 0.0
            slot_dyn[0, idx, 5] = 1.0 if is_token else 0.0
            if affordable and not is_token:
                ready_hand_mask[idx] = True

        state = np.zeros((1, 36), dtype=np.float32)
        state[0, 0] = np.clip(costs / max_dp, 0.0, 2.0)
        state[0, 1] = np.clip(life / 30.0, 0.0, 2.0)
        state[0, 2] = np.clip(battle_seconds / 300.0, 0.0, 2.0)
        state[0, 3] = np.clip(remaining_slots / unit_limit, 0.0, 1.0)
        state[0, 4] = 1.0 if in_battle else 0.0
        state[0, 5] = 1.0 if leak_detected else 0.0
        state[0, 6] = np.clip(active_ratio * 4.0, 0.0, 1.0)
        state[0, 7] = np.clip(hp_bar_ratio * 6.0, 0.0, 1.0)
        state[0, 8] = np.clip(mean_motion * 4.0, 0.0, 1.0)
        state[0, 9] = np.clip(max_alert, 0.0, 1.0)
        state[0, 10] = float(len(visual_hand)) / float(max(1, s_len))
        state[0, 11] = float(len(deployed_cells)) / unit_limit

        dyn_state = np.zeros((1, 12), dtype=np.float32)
        dyn_state[0, :12] = state[0, :12]

        v8_stage_vec = np.zeros((1, 18), dtype=np.float32)
        v9_stage_vec = np.zeros((1, 12), dtype=np.float32)
        if st_meta is not None:
            v8_stage_vec[0, 0] = float(st_meta.melee_tiles) / float(max(1, c_len))
            v8_stage_vec[0, 1] = float(st_meta.ranged_tiles) / float(max(1, c_len))
            v8_stage_vec[0, 2] = float(st_meta.character_limit) / 12.0
        v8_stage_vec[0, 3:18] = self._enemy_summary[:15]
        v9_stage_vec[0, :8] = self._enemy_summary[:8]
        v9_stage_vec[0, 8] = active_ratio
        v9_stage_vec[0, 9] = hp_bar_ratio
        v9_stage_vec[0, 10] = mean_motion
        v9_stage_vec[0, 11] = max_alert

        frame_luma = float(frame_720p.mean()) / 255.0
        ep_tok = np.zeros((16,), dtype=np.float32)
        ep_tok[0:12] = state[0, :12]
        ep_tok[12] = frame_luma
        ep_tok[13] = 1.0 if vis_obs.flash_suppressed else 0.0
        ep_tok[14] = float(hud_observation.cost_confidence)
        ep_tok[15] = float(hud_observation.life_confidence)
        self._history.append(ep_tok)

        episodic_tokens = np.zeros((1, 16, 16), dtype=np.float32)
        episodic_mask = np.zeros((1, 16), dtype=bool)
        for h_idx, tok in enumerate(self._history):
            episodic_tokens[0, h_idx] = tok
            episodic_mask[0, h_idx] = True

        recent_summary = np.zeros((1, 8), dtype=np.float32)
        recent_summary[0, 0] = active_ratio
        recent_summary[0, 1] = hp_bar_ratio
        recent_summary[0, 2] = mean_motion
        recent_summary[0, 3] = max_alert
        recent_summary[0, 4] = float(len(deployed_cells)) / unit_limit
        recent_summary[0, 5] = float(len(visual_hand)) / float(max(1, s_len))
        recent_summary[0, 6] = min(1.0, math.log1p(len(self._history)) / math.log1p(16.0))
        recent_summary[0, 7] = 1.0

        legal_mask_1d = self._default_legal.copy()
        for cell_idx in deployed_cells:
            legal_mask_1d[cell_idx] = False
        if not legal_mask_1d.any():
            legal_mask_1d = self._default_legal.copy()

        state_tensors: dict[str, Any] = {
            "cells": cells,
            "cell_mask": np.ones((1, c_len), dtype=bool),
            "roster": roster,
            "roster_mask": roster_mask,
            "squad_position": squad_position,
            "state": state,
            "pair": np.zeros((1, c_len, 10), dtype=np.float32),
            "legal": legal_mask_1d[None, :],
            "grid_index": self._grid_index,
            "cell_rc": self._cell_rc,
            "ray_neighbors": self._ray_neighbors,
            "slot_cell": slot_cell,
            "slot_dir": slot_dir,
            "deploy_recency": np.zeros((1, c_len), dtype=np.float32),
            "roster_ids": roster_ids,
            "roster_range_id": np.zeros((1, s_len), dtype=np.int64),
            "chirality": np.zeros((1,), dtype=np.int64),
            "dyn_state": dyn_state,
            "slot_dyn": slot_dyn,
            "roster_loadout": np.zeros((1, s_len, 293), dtype=np.float32),
            "roster_skill_range_id": np.zeros((1, s_len), dtype=np.int64),
            "roster_combat_flags": np.zeros((1, s_len, 6), dtype=np.float32),
            "v8_cell_extras": np.zeros((1, c_len, 20), dtype=np.float32),
            "v8_stage_vec": v8_stage_vec,
            "roster_v8_mech": np.zeros((1, s_len, 16), dtype=np.float32),
            "roster_v8_matchup": np.zeros((1, s_len, 14), dtype=np.float32),
            "v9_cell_extras": np.zeros((1, c_len, 14), dtype=np.float32),
            "v9_stage_vec": v9_stage_vec,
            "roster_v9_slot": np.zeros((1, s_len, 36), dtype=np.float32),
            "coarse_vis_grid": coarse_vis_grid,
            "coarse_ally_hp": coarse_ally_hp,
            "ally_skill_active": ally_skill_active,
            "episodic_tokens": episodic_tokens,
            "episodic_mask": episodic_mask,
            "recent_summary": recent_summary,
            "has_stage_crates": np.zeros((1,), dtype=bool),
            "action_type": np.full((1,), -1, dtype=np.int64),
            "chosen_slot": np.full((1,), -1, dtype=np.int64),
        }

        if self.include_legacy_keys:
            first_op = roster[:, 0, :].copy()
            state_tensors.update(
                {
                    "operator": first_op,
                    "chosen_operator": first_op,
                    "timing_operator": np.zeros((1, 205), dtype=np.float32),
                    "timing_ids": np.zeros((1, 1), dtype=np.int64),
                    "range_id": np.zeros((1,), dtype=np.int64),
                    "op_loadout": np.zeros((1, 293), dtype=np.float32),
                    "timing_loadout": np.zeros((1, 293), dtype=np.float32),
                    "skill_range_id": np.zeros((1,), dtype=np.int64),
                    "combat_flags": np.zeros((1, 6), dtype=np.float32),
                    "op_v8_mech": np.zeros((1, 16), dtype=np.float32),
                    "timing_v8_mech": np.zeros((1, 16), dtype=np.float32),
                    "op_v8_matchup": np.zeros((1, 14), dtype=np.float32),
                    "timing_v8_matchup": np.zeros((1, 14), dtype=np.float32),
                    "op_v9_slot": np.zeros((1, 36), dtype=np.float32),
                    "timing_v9_slot": np.zeros((1, 36), dtype=np.float32),
                    "op_coarse_ally_hp": coarse_ally_hp[:, 0, :].copy(),
                    "op_skill_active": ally_skill_active[:, 0, :].copy(),
                }
            )

        has_deployed = bool((slot_cell >= 0).any())
        has_legal_cells = bool(legal_mask_1d.any())
        has_ready_hand = bool(ready_hand_mask.any()) if visual_hand else True
        can_deploy = in_battle and has_legal_cells and remaining_slots > 0 and has_ready_hand
        legal_action_mask = np.array(
            [
                can_deploy,
                in_battle and has_deployed,
                in_battle and has_deployed,
                True,
            ],
            dtype=bool,
        )
        legal_slot_mask = roster_mask[0].copy()
        if visual_hand and ready_hand_mask.any() and not has_deployed:
            legal_slot_mask = ready_hand_mask.copy()
        total_cards = len(visual_hand) if visual_hand else int(legal_slot_mask.sum())
        return EncodedPolicyInputs(
            state_tensors=state_tensors,
            legal_action_mask=legal_action_mask,
            legal_slot_mask=legal_slot_mask,
            legal_cell_mask=legal_mask_1d,
            grid_hw=self.grid_hw,
            total_hand_cards=max(1, total_cards),
            highland_cells=self.highland_cells,
        )


__all__ = [
    "EncodedPolicyInputs",
    "FrameToV10_4ContextEncoder",
    "LoadedStageFeatures",
    "PublicGameDataBundle",
]
