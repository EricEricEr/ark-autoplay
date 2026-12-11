"""perception_encoder：M1 统一客户端纯视觉上下文编码器。

包含 ``FrameToV11ContextEncoder`` 与 ``FrameToV10_4ContextEncoder``，
严格零 ``bridge`` / ``torch`` / ``cv2`` / ``pyarrow`` / ``MaaCore`` 依赖：
1. 消费 ``client.bootstrap.data_init`` 静态特征与 ``UnifiedFeatureBuilder``，
   消灭旧版 23 维干员向量、4500 缩放偏差与 L651–664 全零张量；
2. 结合 ``ark_core.perception.enemy_det.CoarseEnemyGridDetector`` 实时提取格级敌情四档存在度、
   敌方红橙横向血条、前景运动能量、距蓝门临门告警以及在场友方粗粒度血条；
3. 支持 ``compat_mode="v10_4"``（与现役 38 路 ``retrain_v10_4_int8.onnx`` 契约精确同构）与
   ``compat_mode="v11"``（输出完整 45 维格级 / 269 维干员 / 368 维配置 / 21 维状态 / 32 维格级机制 /
   64 维槽位耦合 / ``range_route_cov [1, S, C, 4]``）。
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
from ark_core.features.mechanics_registry import (
    encode_roster_mech_matchup_64,
    pack_v8_cell_extras_from_v11,
)
from ark_core.features.operator_stats import RANGE_COORDS
from ark_core.features.stage_geometry import compute_range_route_coverage_4
from ark_core.features.text_pack import ContrastiveSubPack, TextSemPack
from ark_core.features.unified_builder import (
    RosterSlotRequest,
    UnifiedFeatureBuilder,
)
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
    static_cells_45: np.ndarray | None = None
    stage_opts_6: np.ndarray | None = None
    stage_global_prior_16: np.ndarray | None = None
    route_must_pass: np.ndarray | None = None
    chokepoint_score: np.ndarray | None = None
    highland_coverage: np.ndarray | None = None
    walkable_grid: np.ndarray | None = None
    cell_mech_extras_32: np.ndarray | None = None
    has_stage_crates: bool = False
    v8_stage_18: np.ndarray | None = None
    v9_stage_12: np.ndarray | None = None
    main_def: float = 0.0
    elite_def: float = 0.0


class PublicGameDataBundle:
    """轻量读取 ``initialize_public_game_data()`` 产出的干员/敌人/关卡统一静态特征与语义包。"""

    def __init__(self, data_dir: Path | str | None) -> None:
        self.data_dir: Path | None = Path(data_dir) if data_dir is not None else None
        self._op_features: np.ndarray | None = None
        self._op_meta_by_key: dict[str, dict[str, Any]] = {}
        self._loadout_features: np.ndarray | None = None
        self._loadout_roles_16: np.ndarray | None = None
        self._loadout_combat_flags_6: np.ndarray | None = None
        self._loadout_penetration_6: np.ndarray | None = None
        self._loadout_range_ids: np.ndarray | None = None
        self._loadout_idx: dict[str, int] = {}
        self._range_masks_70: np.ndarray | None = None
        self._range_pts_cache: dict[int, frozenset[tuple[int, int]]] = {}

        self._enemy_features: np.ndarray | None = None
        self._enemy_index: dict[str, dict[str, Any]] = {}
        self._enemy_global_summary: np.ndarray = np.zeros((15,), dtype=np.float32)

        self._stages_index: dict[str, dict[str, Any]] = {}
        self._stage_code_map: dict[str, str] = {}
        self._stage_grids_path: Path | None = None
        self._stage_priors_path: Path | None = None

        self.text_pack: TextSemPack = TextSemPack.empty()
        self.contrastive_pack: ContrastiveSubPack = ContrastiveSubPack.empty()
        self.unified_builder: UnifiedFeatureBuilder | None = None

        if self.data_dir is not None:
            self._load(self.data_dir / "features")
            if (self.data_dir / "raw" / "character_table.json").is_file():
                self.unified_builder = UnifiedFeatureBuilder.from_client_data_dir(self.data_dir)

    def _load(self, feat_dir: Path) -> None:
        if not feat_dir.is_dir():
            return
        tp_path = feat_dir / "text_sem_pack.npz"
        if tp_path.is_file():
            self.text_pack = TextSemPack.load(tp_path)
        cp_path = feat_dir / "m1_contrastive_pack.npz"
        if cp_path.is_file():
            self.contrastive_pack = ContrastiveSubPack.load(cp_path)

        op_npz = feat_dir / "operators_feat.npz"
        op_idx = feat_dir / "operators_index.json"
        if op_npz.is_file() and op_idx.is_file():
            with np.load(op_npz, allow_pickle=False) as zf:
                if "features" in zf:
                    self._op_features = np.asarray(zf["features"], dtype=np.float32)
                if "loadout_features" in zf:
                    self._loadout_features = np.asarray(zf["loadout_features"], dtype=np.float32)
                if "loadout_roles_16" in zf:
                    self._loadout_roles_16 = np.asarray(zf["loadout_roles_16"], dtype=np.float32)
                if "loadout_combat_flags_6" in zf:
                    self._loadout_combat_flags_6 = np.asarray(
                        zf["loadout_combat_flags_6"], dtype=np.float32
                    )
                if "loadout_penetration_6" in zf:
                    self._loadout_penetration_6 = np.asarray(
                        zf["loadout_penetration_6"], dtype=np.float32
                    )
                if "loadout_range_ids" in zf:
                    self._loadout_range_ids = np.asarray(zf["loadout_range_ids"], dtype=np.int64)
                if "loadout_keys" in zf:
                    self._loadout_idx = {
                        str(k): i for i, k in enumerate(zf["loadout_keys"].tolist())
                    }
                if "range_masks_70" in zf:
                    self._range_masks_70 = np.asarray(zf["range_masks_70"], dtype=np.uint8)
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
        sp_npz = feat_dir / "stage_priors.npz"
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
                if sp_npz.is_file():
                    self._stage_priors_path = sp_npz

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

    def get_range_points(self, range_idx: int) -> frozenset[tuple[int, int]]:
        if (
            range_idx <= 0
            or self._range_masks_70 is None
            or range_idx >= self._range_masks_70.shape[0]
        ):
            return frozenset()
        hit = self._range_pts_cache.get(range_idx)
        if hit is not None:
            return hit
        mask_row = self._range_masks_70[range_idx]
        pts = frozenset(RANGE_COORDS[i] for i in np.flatnonzero(mask_row > 0).tolist())
        self._range_pts_cache[range_idx] = pts
        return pts

    def lookup_loadout(
        self,
        char_id_or_name: str,
        *,
        skill_index: int = 1,
        module_id: str = "",
        module_stage: int = 0,
    ) -> dict[str, Any] | None:
        """从 ``operators_feat.npz`` 检索配置级静态特征（供无 ``raw/`` 退化分支直接复用）。"""
        op_hit = self.lookup_operator(char_id_or_name)
        meta: dict[str, Any] = op_hit[1] if op_hit is not None else {}
        op_205 = op_hit[0] if op_hit is not None else np.zeros((205,), dtype=np.float32)
        cid = str(meta.get("char_id") or char_id_or_name or "").strip()
        if not cid or self._loadout_features is None or not self._loadout_idx:
            return None

        mod_clean = str(module_id or "").strip() or "none"
        sk_i = max(0, int(skill_index))
        ms_i = max(0, int(module_stage))
        cands = [
            f"{cid}#s{sk_i}#m{mod_clean}#lv{ms_i}",
            f"{cid}#s{sk_i}#mnone#lv0",
            f"{cid}#s1#mnone#lv0",
            f"{cid}#s0#mnone#lv0",
        ]
        row_idx: int | None = None
        matched_key = ""
        for ck in cands:
            if ck in self._loadout_idx:
                row_idx = self._loadout_idx[ck]
                matched_key = ck
                break
        if row_idx is None:
            prefix = f"{cid}#"
            for lk, lidx in self._loadout_idx.items():
                if lk.startswith(prefix):
                    row_idx = lidx
                    matched_key = lk
                    break
        if row_idx is None or row_idx < 0 or row_idx >= self._loadout_features.shape[0]:
            return None

        b_rid = (
            int(self._loadout_range_ids[row_idx, 0])
            if self._loadout_range_ids is not None
            else 0
        )
        s_rid = (
            int(self._loadout_range_ids[row_idx, 1])
            if self._loadout_range_ids is not None
            else b_rid
        )
        return {
            "char_id": cid,
            "loadout_key": matched_key,
            "meta": meta,
            "op_205": op_205,
            "loadout_304": self._loadout_features[row_idx],
            "roles_16": (
                self._loadout_roles_16[row_idx]
                if self._loadout_roles_16 is not None
                else np.zeros((16,), dtype=np.float32)
            ),
            "combat_flags_6": (
                self._loadout_combat_flags_6[row_idx]
                if self._loadout_combat_flags_6 is not None
                else np.zeros((6,), dtype=np.float32)
            ),
            "penetration_6": (
                self._loadout_penetration_6[row_idx]
                if self._loadout_penetration_6 is not None
                else np.zeros((6,), dtype=np.float32)
            ),
            "base_range_idx": b_rid,
            "skill_range_idx": s_rid,
            "base_range_pts": self.get_range_points(b_rid),
        }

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

        cells45: np.ndarray | None = None
        legal_override: np.ndarray | None = None
        opts6: np.ndarray | None = None
        global16: np.ndarray | None = None
        must_pass: np.ndarray | None = None
        chokepoint: np.ndarray | None = None
        highland_cov: np.ndarray | None = None
        walkable: np.ndarray | None = None
        cell_mech32: np.ndarray | None = None
        has_crates = False
        v8_stage18: np.ndarray | None = None
        v9_stage12: np.ndarray | None = None
        main_def = 0.0
        elite_def = 0.0
        if self._stage_priors_path is not None and self._stage_priors_path.is_file():
            with np.load(self._stage_priors_path, allow_pickle=False) as pzf:
                if f"{gkey}__cells45" in pzf:
                    cells45 = np.asarray(pzf[f"{gkey}__cells45"], dtype=np.float32)
                if f"{gkey}__legal" in pzf:
                    legal_override = np.asarray(pzf[f"{gkey}__legal"], dtype=bool)
                if f"{gkey}__opts6" in pzf:
                    opts6 = np.asarray(pzf[f"{gkey}__opts6"], dtype=np.float32)
                if f"{gkey}__global16" in pzf:
                    global16 = np.asarray(pzf[f"{gkey}__global16"], dtype=np.float32)
                if f"{gkey}__must_pass" in pzf:
                    must_pass = np.asarray(pzf[f"{gkey}__must_pass"], dtype=np.float32)
                if f"{gkey}__chokepoint" in pzf:
                    chokepoint = np.asarray(pzf[f"{gkey}__chokepoint"], dtype=np.float32)
                if f"{gkey}__highland_cov" in pzf:
                    highland_cov = np.asarray(pzf[f"{gkey}__highland_cov"], dtype=np.float32)
                if f"{gkey}__walkable" in pzf:
                    walkable = np.asarray(pzf[f"{gkey}__walkable"], dtype=bool)
                if f"{gkey}__cell_mech32" in pzf:
                    cell_mech32 = np.asarray(pzf[f"{gkey}__cell_mech32"], dtype=np.float32)
                if f"{gkey}__has_crates" in pzf:
                    has_crates = bool(int(pzf[f"{gkey}__has_crates"][0]) > 0)
                if f"{gkey}__v8_stage18" in pzf:
                    v8_stage18 = np.asarray(pzf[f"{gkey}__v8_stage18"], dtype=np.float32)
                if f"{gkey}__v9_stage12" in pzf:
                    v9_stage12 = np.asarray(pzf[f"{gkey}__v9_stage12"], dtype=np.float32)
                if f"{gkey}__def_anchors" in pzf:
                    defs = np.asarray(pzf[f"{gkey}__def_anchors"], dtype=np.float32)
                    if defs.size >= 2:
                        main_def = float(defs[0])
                        elite_def = float(defs[1])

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
                if "end" in tkey or tkey == "tile_enemygoal":
                    goals.append((r, c))
                if "start" in tkey:
                    spawns.append((r, c))
            tile_keys_rows.append(tuple(row_names))
        if legal_override is not None and legal_override.shape[0] == rows * cols:
            legal = legal_override.copy()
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
            static_cells_45=cells45,
            stage_opts_6=opts6,
            stage_global_prior_16=global16,
            route_must_pass=must_pass,
            chokepoint_score=chokepoint,
            highland_coverage=highland_cov,
            walkable_grid=walkable,
            cell_mech_extras_32=cell_mech32,
            has_stage_crates=has_crates,
            v8_stage_18=v8_stage18,
            v9_stage_12=v9_stage12,
            main_def=main_def,
            elite_def=elite_def,
        )


def _scan_bottom_hand_bar_slots(
    frame_720p: np.ndarray,
    max_slots: int = 10,
) -> list[dict[str, Any]]:
    """无显式手牌元数据时，扫描 720p 底部右对齐手牌栏中的可见卡片槽位。"""
    fh, fw = frame_720p.shape[:2]
    if fh < 640 or fw < 800:
        return []
    gray = frame_720p.astype(np.float32).mean(axis=2)
    gx_arr = np.abs(gray[605:715, 2:] - gray[605:715, :-2]).mean(axis=0)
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
        # 全黑空槽、低纹理均匀底栏或平滑亮地板视为右对齐手牌栏左边界，立即终止避免误扫左下地图
        if mean_lum < 22.0 or std_val < 14.0:
            break
        diff_y = np.abs(np.diff(crop.astype(np.int16), axis=0))
        edge_energy = float(diff_y.mean())
        if edge_energy < 1.2 or (edge_energy < 3.0 and int(diff_y.max()) < 25):
            break
        cool_flag, _ = detect_card_cooling(crop)
        token_flag, _ = detect_card_token_badge(crop)
        if not cool_flag and not token_flag:
            top_gy = float(
                np.abs(gray[595:614, x1 + 6 : x2 - 6] - gray[593:612, x1 + 6 : x2 - 6])
                .mean(axis=1)
                .max()
            )
            lo_x = max(0, x1 - 8)
            hi_x = min(len(gx_arr), x1 + 14)
            seam_x = float(gx_arr[lo_x:hi_x].max()) if hi_x > lo_x else 0.0
            if top_gy < 15.0 or seam_x < 16.0:
                break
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
    if (
        stage is not None
        and stage.static_cells_45 is not None
        and stage.static_cells_45.shape[0] == grid_hw[0] * grid_hw[1]
    ):
        return stage.static_cells_45.copy()
    rows, cols = grid_hw
    c_len = rows * cols
    cells = np.zeros((c_len, 45), dtype=np.float32)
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
                cells[idx, 6] = 1.0 if ("end" in tkey or tkey == "tile_enemygoal") else 0.0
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


def _parse_roster_requests(
    squad_items: Sequence[Any],
) -> list[RosterSlotRequest | str]:
    out: list[RosterSlotRequest | str] = []
    for item in squad_items:
        if isinstance(item, RosterSlotRequest):
            out.append(item)
        elif isinstance(item, Mapping):
            cid = str(item.get("char_id") or item.get("id") or item.get("name") or "").strip()
            if not cid:
                continue
            out.append(
                RosterSlotRequest(
                    char_id=cid,
                    elite=int(item.get("elite", 2)),
                    level=int(item.get("level", 90)),
                    skill_index=int(item.get("skill_index", item.get("skill", 1))),
                    skill_level=int(item.get("skill_level", 7)),
                    module_id=str(item.get("module_id") or ""),
                    module_stage=int(item.get("module_stage", 0)),
                    trust=float(item.get("trust", 100.0)),
                    potential=int(item.get("potential", 1)),
                    is_support=bool(item.get("is_support", False)),
                )
            )
        else:
            s = str(item).strip()
            if s:
                out.append(s)
    return out


class FrameToV11ContextEncoder:
    """将 720p RGB 帧、HUD 观测与 M1 统一公开数据特征编码为 ``v11`` 或 ``v10_4`` 张量包。"""

    def __init__(
        self,
        *,
        grid_hw: tuple[int, int] | None = None,
        squad_size: int = 12,
        stage_code: str = "",
        data_dir: Path | str | None = None,
        data_bundle: PublicGameDataBundle | None = None,
        unified_builder: UnifiedFeatureBuilder | None = None,
        squad: Sequence[Any] = (),
        stage_enemy_keys: Sequence[str] = (),
        camera: Any | None = None,
        enemy_detector: CoarseEnemyGridDetector | None = None,
        legal_cells: np.ndarray | None = None,
        highland_cells: frozenset[int] = frozenset(),
        include_legacy_keys: bool = False,
        compat_mode: str = "v11",
    ) -> None:
        self.compat_mode = str(compat_mode or "v11").strip().lower()
        self.data_bundle = (
            data_bundle if data_bundle is not None else PublicGameDataBundle(data_dir)
        )
        self.unified_builder = (
            unified_builder if unified_builder is not None else self.data_bundle.unified_builder
        )
        self.stage_features = self.data_bundle.load_stage(stage_code) if stage_code else None
        self.stage_code_or_id = str(stage_code or "")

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
        self.default_squad = tuple(squad)
        self.stage_enemy_keys = tuple(str(e).strip() for e in stage_enemy_keys if str(e).strip())
        self.include_legacy_keys = bool(include_legacy_keys)

        stage_matches_hw = (
            self.stage_features is not None and self.stage_features.grid_hw == self.grid_hw
        )
        self._stage_matches_hw = stage_matches_hw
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

        self._base_cells_45 = _build_static_cell_features(self.grid_hw, matched_stage)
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
        if self.stage_features is not None:
            return self.stage_features.stage_id
        if self.unified_builder is not None and self.stage_code_or_id:
            return self.unified_builder.resolve_stage_id(self.stage_code_or_id)
        return None

    @property
    def has_public_features(self) -> bool:
        return self.data_bundle.is_loaded or (self.unified_builder is not None)

    def reset(self) -> None:
        """重置跨帧视觉底图与短程情景记忆环形缓存。"""
        self.enemy_detector.reset()
        self.last_visual_observation = None
        self.last_detected_hand_count = 0
        self._history.clear()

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

        deployed_cells: list[int] = []
        cell_to_slot: dict[int, int] = {}
        for idx, dep in enumerate(deployed_list[:s_len]):
            if not isinstance(dep, Mapping):
                continue
            cell_v = int(dep.get("cell_index", dep.get("cell", -1)))
            if 0 <= cell_v < c_len:
                deployed_cells.append(cell_v)
                cell_to_slot[cell_v] = idx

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

        # 构造情景记忆环与 recent_summary
        frame_luma = float(frame_720p.mean()) / 255.0
        ep_tok = np.zeros((16,), dtype=np.float32)
        ep_tok[0] = float(np.clip(costs / max_dp, 0.0, 2.0))
        ep_tok[1] = float(np.clip(life / 30.0, 0.0, 2.0))
        ep_tok[2] = float(np.clip(battle_seconds / 300.0, 0.0, 2.0))
        ep_tok[3] = float(np.clip(remaining_slots / unit_limit, 0.0, 1.0))
        ep_tok[4] = 1.0 if in_battle else 0.0
        ep_tok[5] = 1.0 if leak_detected else 0.0
        ep_tok[6] = float(np.clip(active_ratio * 4.0, 0.0, 1.0))
        ep_tok[7] = float(np.clip(hp_bar_ratio * 6.0, 0.0, 1.0))
        ep_tok[8] = float(np.clip(mean_motion * 4.0, 0.0, 1.0))
        ep_tok[9] = float(np.clip(max_alert, 0.0, 1.0))
        ep_tok[10] = float(len(visual_hand)) / float(max(1, s_len))
        ep_tok[11] = float(len(deployed_cells)) / unit_limit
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

        # 解析编队请求
        raw_squad = dynamic_raw.get("squad")
        if isinstance(raw_squad, Sequence) and not isinstance(raw_squad, (str, bytes)):
            squad_reqs = _parse_roster_requests(raw_squad)
        elif self.default_squad:
            squad_reqs = _parse_roster_requests(self.default_squad)
        else:
            hand_items = [
                item.get("char_id") or item.get("name") or ""
                for item in visual_hand[:s_len]
                if isinstance(item, Mapping)
            ]
            squad_reqs = _parse_roster_requests(hand_items)

        # 如果加载了统一特征构建器，走 100% 训推同构张量生成并注入实时视觉通道
        if self.unified_builder is not None:
            dyn_payload = dict(dynamic_raw)
            dyn_payload.update(
                {
                    "grid_hw": self.grid_hw,
                    "costs": costs,
                    "max_dp": max_dp,
                    "life": life,
                    "battle_seconds": battle_seconds,
                    "unit_limit": unit_limit,
                    "remaining_slots": remaining_slots,
                    "in_battle": in_battle,
                    "leak_detected": leak_detected,
                    "stage_enemy_keys": self.stage_enemy_keys,
                    "coarse_vis_grid": coarse_vis_grid,
                    "coarse_ally_hp": coarse_ally_hp,
                    "episodic_tokens": episodic_tokens,
                    "episodic_mask": episodic_mask,
                    "recent_summary": recent_summary,
                }
            )
            target_stage_id = (
                (self.loaded_stage_id or self.stage_code_or_id or "unknown")
                if (self.stage_features is None or self._stage_matches_hw)
                else "__grid_override__"
            )
            state_tensors = self.unified_builder.build_frame_tensors(
                stage_id=target_stage_id,
                roster_requests=squad_reqs,
                dynamic_raw=dyn_payload,
                squad_size=s_len,
                output_format=self.compat_mode,
            )
            c_eff = int(state_tensors["cells"].shape[1])
            # deployed_cells 写入 history[0] (col 23)，绝不覆盖静态 placement_23 (cols 12..22)
            for c_v in deployed_cells:
                if 0 <= c_v < c_eff:
                    state_tensors["cells"][0, c_v, 23] = 1.0
            state_tensors["grid_index"] = self._grid_index
            state_tensors["cell_rc"] = self._cell_rc
            state_tensors["ray_neighbors"] = self._ray_neighbors
            if "state" in state_tensors and state_tensors["state"].shape[-1] == 36:
                state_tensors["state"][0, 2] = ep_tok[2]
                state_tensors["state"][0, 9] = ep_tok[9]
                state_tensors["state"][0, 11] = ep_tok[11]
                state_tensors["dyn_state"][0, :12] = state_tensors["state"][0, :12]
        else:
            state_tensors = self._build_fallback_tensors(
                squad_reqs=squad_reqs,
                deployed_list=deployed_list,
                deployed_cells=deployed_cells,
                coarse_vis_grid=coarse_vis_grid,
                coarse_ally_hp=coarse_ally_hp,
                ep_tok=ep_tok,
                episodic_tokens=episodic_tokens,
                episodic_mask=episodic_mask,
                recent_summary=recent_summary,
                active_ratio=active_ratio,
                hp_bar_ratio=hp_bar_ratio,
                mean_motion=mean_motion,
                max_alert=max_alert,
            )

        ready_hand_mask = np.zeros((s_len,), dtype=bool)
        slot_dyn = state_tensors["slot_dyn"]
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

        roster_mask = state_tensors["roster_mask"]
        if visual_hand or deployed_list or squad_reqs:
            active_slots = min(s_len, max(len(visual_hand), len(deployed_list), len(squad_reqs)))
            roster_mask[0, :active_slots] = True

        legal_mask_1d = self._default_legal.copy()
        for cell_idx in deployed_cells:
            if 0 <= cell_idx < c_len:
                legal_mask_1d[cell_idx] = False
        if not legal_mask_1d.any():
            legal_mask_1d = self._default_legal.copy()
        state_tensors["legal"] = legal_mask_1d[None, :]

        if self.include_legacy_keys and self.compat_mode == "v10_4":
            first_op = state_tensors["roster"][:, 0, :].copy()
            state_tensors.update(
                {
                    "operator": first_op,
                    "chosen_operator": first_op,
                    "timing_operator": np.zeros((1, 205), dtype=np.float32),
                    "timing_ids": np.zeros((1, 1), dtype=np.int64),
                    "range_id": state_tensors["roster_range_id"][:, 0].copy(),
                    "op_loadout": state_tensors["roster_loadout"][:, 0, :].copy(),
                    "timing_loadout": state_tensors["roster_loadout"][:, 0, :].copy(),
                    "skill_range_id": state_tensors["roster_skill_range_id"][:, 0].copy(),
                    "combat_flags": state_tensors["roster_combat_flags"][:, 0, :].copy(),
                    "op_v8_mech": state_tensors["roster_v8_mech"][:, 0, :].copy(),
                    "timing_v8_mech": state_tensors["roster_v8_mech"][:, 0, :].copy(),
                    "op_v8_matchup": state_tensors["roster_v8_matchup"][:, 0, :].copy(),
                    "timing_v8_matchup": state_tensors["roster_v8_matchup"][:, 0, :].copy(),
                    "op_v9_slot": state_tensors["roster_v9_slot"][:, 0, :].copy(),
                    "timing_v9_slot": state_tensors["roster_v9_slot"][:, 0, :].copy(),
                    "op_coarse_ally_hp": coarse_ally_hp[:, 0, :].copy(),
                    "op_skill_active": state_tensors["ally_skill_active"][:, 0, :].copy(),
                }
            )

        has_deployed = bool((state_tensors["slot_cell"] >= 0).any())
        has_legal_cells = bool(legal_mask_1d.any())
        has_ready_hand = bool(ready_hand_mask.any())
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
        total_cards = len(visual_hand)
        return EncodedPolicyInputs(
            state_tensors=state_tensors,
            legal_action_mask=legal_action_mask,
            legal_slot_mask=legal_slot_mask,
            legal_cell_mask=legal_mask_1d,
            grid_hw=self.grid_hw,
            total_hand_cards=int(total_cards),
            highland_cells=self.highland_cells,
        )

    def _build_fallback_tensors(
        self,
        *,
        squad_reqs: Sequence[RosterSlotRequest | str],
        deployed_list: Sequence[Any],
        deployed_cells: Sequence[int],
        coarse_vis_grid: np.ndarray,
        coarse_ally_hp: np.ndarray,
        ep_tok: np.ndarray,
        episodic_tokens: np.ndarray,
        episodic_mask: np.ndarray,
        recent_summary: np.ndarray,
        active_ratio: float,
        hp_bar_ratio: float,
        mean_motion: float,
        max_alert: float,
    ) -> dict[str, Any]:
        """无原始 raw JSON（仅 features/*.npz 或无 data_dir 退化模式）时的纯 NumPy 对齐构建。"""
        c_len = self.c_len
        s_len = self.squad_size
        rows, cols = self.grid_hw
        st_meta = self.stage_features if self._stage_matches_hw else None

        cells_45 = self._base_cells_45[None, :, :].copy()
        deploy_recency = np.zeros((1, c_len), dtype=np.float32)
        for cell_idx in deployed_cells:
            if 0 <= cell_idx < c_len:
                cells_45[0, cell_idx, 23] = 1.0
        if deployed_cells:
            k_len = len(deployed_cells)
            for idx, c_v in enumerate(deployed_cells):
                deploy_recency[0, c_v] = 1.0 / float(max(1, k_len - idx))
            last_rc = cells_45[0, deployed_cells[-1], :2]
            diff = cells_45[0, :, :2] - last_rc[None, :]
            cells_45[0, :, 24:26] = diff
            cells_45[0, :, 26] = np.abs(diff).sum(axis=-1)
            dep_rc = cells_45[0, deployed_cells, :2].mean(axis=0, keepdims=True)
            cells_45[0, :, 27:29] = cells_45[0, :, :2] - dep_rc

        slot_cell = np.full((1, s_len), -1, dtype=np.int64)
        slot_dir = np.full((1, s_len), -1, dtype=np.int64)
        slot_dyn = np.zeros((1, s_len, 8), dtype=np.float32)
        ally_skill_active = np.zeros((1, s_len, 1), dtype=np.float32)
        for idx, dep in enumerate(deployed_list[:s_len]):
            if not isinstance(dep, Mapping):
                continue
            cell_v = int(dep.get("cell_index", dep.get("cell", -1)))
            dir_v = int(dep.get("direction_index", dep.get("dir", 0)))
            if 0 <= cell_v < c_len:
                slot_cell[0, idx] = cell_v
                slot_dir[0, idx] = dir_v if 0 <= dir_v < 4 else 0
            slot_dyn[0, idx, 0] = 1.0
            if dep.get("skill_ready"):
                slot_dyn[0, idx, 1] = 1.0
                slot_dyn[0, idx, 6] = 1.0
            if dep.get("skill_active"):
                ally_skill_active[0, idx, 0] = 1.0

        roster_205 = np.zeros((1, s_len, 205), dtype=np.float32)
        roster_269 = np.zeros((1, s_len, 269), dtype=np.float32)
        roster_loadout_368 = np.zeros((1, s_len, 368), dtype=np.float32)
        roster_range_id = np.zeros((1, s_len), dtype=np.int64)
        roster_skill_range_id = np.zeros((1, s_len), dtype=np.int64)
        roster_combat_flags = np.zeros((1, s_len, 6), dtype=np.float32)
        roster_v8_mech = np.zeros((1, s_len, 16), dtype=np.float32)
        roster_v8_matchup = np.zeros((1, s_len, 14), dtype=np.float32)
        roster_v9_slot = np.zeros((1, s_len, 36), dtype=np.float32)
        roster_mech_64 = np.zeros((1, s_len, 64), dtype=np.float32)
        range_route_cov = np.zeros((1, s_len, c_len, 4), dtype=np.float32)
        pair_10 = np.zeros((1, c_len, 10), dtype=np.float32)
        squad_pos = np.zeros((1, s_len, 3), dtype=np.float32)
        roster_ids = np.arange(1, s_len + 1, dtype=np.int64)[None, :, None]
        roster_mask = np.zeros((1, s_len), dtype=bool)

        m_def = max(50.0, float(st_meta.main_def) if st_meta is not None else 0.0)
        e_def = max(50.0, float(st_meta.elite_def) if st_meta is not None else 0.0)
        must_pass = (
            st_meta.route_must_pass
            if (st_meta is not None and st_meta.route_must_pass is not None)
            else np.zeros((c_len,), dtype=np.float32)
        )
        chokepoint = (
            st_meta.chokepoint_score
            if (st_meta is not None and st_meta.chokepoint_score is not None)
            else np.zeros((c_len,), dtype=np.float32)
        )
        highland_cov = (
            st_meta.highland_coverage
            if (st_meta is not None and st_meta.highland_coverage is not None)
            else np.zeros((c_len,), dtype=np.float32)
        )
        walkable = (
            st_meta.walkable_grid
            if (st_meta is not None and st_meta.walkable_grid is not None)
            else np.ones((rows, cols), dtype=bool)
        )

        for idx, req in enumerate(squad_reqs[:s_len]):
            if isinstance(req, RosterSlotRequest):
                key = req.char_id
                sk_i = req.skill_index
                mod_id = req.module_id
                mod_st = req.module_stage
            else:
                key = str(req)
                sk_i = 1
                mod_id = ""
                mod_st = 0

            lo = self.data_bundle.lookup_loadout(
                key, skill_index=sk_i, module_id=mod_id, module_stage=mod_st
            )
            found = (
                self.data_bundle.lookup_operator(key)
                if lo is None
                else (lo["op_205"], lo["meta"])
            )
            if found is None and lo is None:
                continue
            roster_mask[0, idx] = True
            vec, meta = found  # type: ignore[misc]
            n_copy = min(205, int(vec.shape[0]))
            roster_205[0, idx, :n_copy] = vec[:n_copy]
            roster_269[0, idx, :n_copy] = vec[:n_copy]
            pos = str(meta.get("position") or "").upper()
            if pos == "MELEE":
                squad_pos[0, idx, 0] = 1.0
            elif pos == "RANGED":
                squad_pos[0, idx, 1] = 1.0
            elif pos:
                squad_pos[0, idx, 2] = 1.0
            roster_ids[0, idx, 0] = max(1, (int(meta.get("row_index", idx)) + 1) % 512)

            if lo is None:
                continue
            cid = str(lo["char_id"])
            loadout_304 = np.asarray(lo["loadout_304"], dtype=np.float32)
            text_64 = self.data_bundle.text_pack.lookup_operator_loadout(cid, sk_i, mod_id)
            loadout_368 = np.concatenate((loadout_304, text_64), axis=0).astype(np.float32)
            lkey = self.data_bundle.text_pack.make_loadout_key(cid, sk_i, mod_id)
            z_sub_64, role_probs_16 = self.data_bundle.contrastive_pack.lookup_or_infer(
                lkey, x_fallback=loadout_368
            )
            if float(role_probs_16.sum()) <= 0.0:
                role_probs_16 = np.asarray(lo["roles_16"], dtype=np.float32).copy()

            roster_269[0, idx, 205:269] = z_sub_64
            roster_loadout_368[0, idx] = loadout_368
            roster_range_id[0, idx] = int(lo["base_range_idx"])
            roster_skill_range_id[0, idx] = int(lo["skill_range_idx"])
            c_flags = np.asarray(lo["combat_flags_6"], dtype=np.float32)
            roster_combat_flags[0, idx] = c_flags

            b_pts = lo["base_range_pts"]
            if b_pts:
                range_route_cov[0, idx] = compute_range_route_coverage_4(
                    b_pts,
                    rows=rows,
                    cols=cols,
                    route_must_pass=must_pass,
                    chokepoint_score=chokepoint,
                    highland_coverage=highland_cov,
                    walkable_grid=walkable,
                )
                if idx == 0:
                    pair_10[0, :, 1:5] = range_route_cov[0, 0, :, :]
                    pair_10[0, :, 5:9] = np.log1p(range_route_cov[0, 0, :, :])
                    pair_10[0, :, 9] = 1.0

            cyc_11 = loadout_304[293:304]
            base_dph = max(0.0, math.expm1(float(cyc_11[0])) * 100.0)
            skill_dph = max(0.0, math.expm1(float(cyc_11[1])) * 100.0)
            dmg_type_5 = cyc_11[6:11]
            v8_m = role_probs_16.copy()
            if float(np.abs(v8_m).sum()) <= 0.0:
                v8_m[:5] = dmg_type_5
                v8_m[5:11] = c_flags
                v8_m[11] = float(np.clip(base_dph / 1000.0, 0.0, 2.0))
                v8_m[12] = float(np.clip(skill_dph / 2000.0, 0.0, 2.0))
            v8_mu = np.zeros((14,), dtype=np.float32)
            v8_mu[0] = float(np.clip(skill_dph / max(1.0, skill_dph + m_def), 0.0, 1.0))
            v8_mu[1] = float(np.clip(skill_dph / max(1.0, skill_dph + e_def), 0.0, 1.0))
            v8_mu[2] = float(dmg_type_5[1])
            v8_mu[3] = float(dmg_type_5[2])
            v8_mu[4] = float(c_flags[1])
            v8_mu[5] = float(c_flags[2])
            v8_mu[6] = float(role_probs_16[10])
            v8_mu[7] = float(role_probs_16[11])
            v8_mu[8] = float(role_probs_16[12])
            v8_mu[9] = float(role_probs_16[2])
            v8_mu[10] = float(role_probs_16[1])
            v8_mu[11] = float(role_probs_16[0])
            v8_mu[12] = float(role_probs_16[5] or role_probs_16[6])
            v8_mu[13] = float(cyc_11[4])

            v9_sl = np.zeros((36,), dtype=np.float32)
            v9_sl[24] = float(role_probs_16[12])
            v9_sl[25] = 1.0 if str(meta.get("sub_profession") or "") == "dollkeeper" else 0.0
            v9_sl[26] = float(role_probs_16[2])
            v9_sl[28] = float(role_probs_16[7])
            v9_sl[29] = float(role_probs_16[9])
            v9_sl[33] = float(role_probs_16[8])
            v9_sl[35] = float(role_probs_16[10])

            pen_6 = np.asarray(lo["penetration_6"], dtype=np.float32)
            pen_def_3 = (float(pen_6[0]), float(pen_6[1]), float(pen_6[2]))
            pen_res_3 = (float(pen_6[3]), float(pen_6[4]), float(pen_6[5]))

            roster_v8_mech[0, idx] = v8_m
            roster_v8_matchup[0, idx] = v8_mu
            roster_v9_slot[0, idx] = v9_sl
            roster_mech_64[0, idx] = encode_roster_mech_matchup_64(
                role_probs_16=role_probs_16,
                combat_flags_6=c_flags,
                penetration_def_3=pen_def_3,
                penetration_res_3=pen_res_3,
                v8_mech_16=v8_m,
                v8_matchup_14=v8_mu,
                v9_slot_36=v9_sl,
            )

        state_36 = np.zeros((1, 36), dtype=np.float32)
        state_36[0, :12] = ep_tok[:12]
        if st_meta is not None and st_meta.stage_opts_6 is not None:
            state_36[0, 30:36] = st_meta.stage_opts_6
        dyn_state = state_36[:, :12].copy()

        if st_meta is not None and st_meta.v8_stage_18 is not None:
            v8_stage_vec = st_meta.v8_stage_18[None, :].copy()
        else:
            v8_stage_vec = np.zeros((1, 18), dtype=np.float32)
            v8_stage_vec[0, 3:18] = self._enemy_summary[:15]

        if st_meta is not None and st_meta.v9_stage_12 is not None:
            v9_stage_vec = st_meta.v9_stage_12[None, :].copy()
        else:
            v9_stage_vec = np.zeros((1, 12), dtype=np.float32)
            v9_stage_vec[0, :8] = self._enemy_summary[:8]
            v9_stage_vec[0, 8:12] = np.asarray(
                [active_ratio, hp_bar_ratio, mean_motion, max_alert], dtype=np.float32
            )

        if (
            st_meta is not None
            and st_meta.cell_mech_extras_32 is not None
            and st_meta.cell_mech_extras_32.shape[0] == c_len
        ):
            cell_mech_32 = st_meta.cell_mech_extras_32[None, :, :].copy()
        else:
            cell_mech_32 = np.zeros((1, c_len, 32), dtype=np.float32)
        has_crates_arr = np.asarray(
            [bool(st_meta.has_stage_crates if st_meta is not None else False)], dtype=bool
        )

        if self.compat_mode == "v10_4":
            v8_cell_20 = pack_v8_cell_extras_from_v11(
                cell_mech_32[0],
                tile_keys_grid=st_meta.tile_keys if st_meta is not None else None,
                rows=rows,
                cols=cols,
            )
            v9_cell_14 = np.zeros((c_len, 14), dtype=np.float32)
            v9_cell_14[:, 0] = cell_mech_32[0, :, 26]
            v9_cell_14[:, 3] = cell_mech_32[0, :, 27]
            v9_cell_14[:, 6] = cell_mech_32[0, :, 28]
            v9_cell_14[:, 7] = cell_mech_32[0, :, 29]
            v9_cell_14[:, 10] = cell_mech_32[0, :, 30]
            v9_cell_14[:, 11] = cell_mech_32[0, :, 31]
            return {
                "cells": np.ascontiguousarray(cells_45[:, :, :37]),
                "cell_mask": np.ones((1, c_len), dtype=bool),
                "roster": roster_205,
                "roster_mask": roster_mask,
                "squad_position": squad_pos,
                "state": state_36,
                "pair": pair_10,
                "legal": np.ones((1, c_len), dtype=bool),
                "grid_index": self._grid_index,
                "cell_rc": self._cell_rc,
                "ray_neighbors": self._ray_neighbors,
                "slot_cell": slot_cell,
                "slot_dir": slot_dir,
                "deploy_recency": deploy_recency,
                "roster_ids": roster_ids,
                "roster_range_id": roster_range_id,
                "chirality": np.zeros((1,), dtype=np.int64),
                "dyn_state": dyn_state,
                "slot_dyn": slot_dyn,
                "roster_loadout": np.ascontiguousarray(roster_loadout_368[:, :, :293]),
                "roster_skill_range_id": roster_skill_range_id,
                "roster_combat_flags": roster_combat_flags,
                "v8_cell_extras": v8_cell_20[None, :, :],
                "v8_stage_vec": v8_stage_vec,
                "roster_v8_mech": roster_v8_mech,
                "roster_v8_matchup": roster_v8_matchup,
                "v9_cell_extras": v9_cell_14[None, :, :],
                "v9_stage_vec": v9_stage_vec,
                "roster_v9_slot": roster_v9_slot,
                "coarse_vis_grid": coarse_vis_grid,
                "coarse_ally_hp": coarse_ally_hp,
                "ally_skill_active": ally_skill_active,
                "episodic_tokens": episodic_tokens,
                "episodic_mask": episodic_mask,
                "recent_summary": recent_summary,
                "has_stage_crates": has_crates_arr,
                "action_type": np.full((1,), -1, dtype=np.int64),
                "chosen_slot": np.full((1,), -1, dtype=np.int64),
            }

        from ark_core.features.unified_builder import STATE36_ACTIVE_COLS

        return {
            "cells": cells_45,
            "cell_mask": np.ones((1, c_len), dtype=bool),
            "roster": roster_269,
            "roster_mask": roster_mask,
            "squad_position": squad_pos,
            "state": state_36[:, STATE36_ACTIVE_COLS].copy(),
            "pair": pair_10,
            "legal": np.ones((1, c_len), dtype=bool),
            "grid_index": self._grid_index,
            "cell_rc": self._cell_rc,
            "ray_neighbors": self._ray_neighbors,
            "slot_cell": slot_cell,
            "slot_dir": slot_dir,
            "deploy_recency": deploy_recency,
            "roster_ids": roster_ids,
            "roster_range_id": roster_range_id,
            "chirality": np.zeros((1,), dtype=np.int64),
            "dyn_state": dyn_state,
            "slot_dyn": slot_dyn,
            "roster_loadout": roster_loadout_368,
            "roster_skill_range_id": roster_skill_range_id,
            "roster_combat_flags": roster_combat_flags,
            "cell_mech_extras": cell_mech_32,
            "roster_mech_matchup": roster_mech_64,
            "range_route_cov": range_route_cov,
            "v8_stage_vec": v8_stage_vec,
            "v9_stage_vec": v9_stage_vec,
            "coarse_vis_grid": coarse_vis_grid,
            "coarse_ally_hp": coarse_ally_hp,
            "ally_skill_active": ally_skill_active,
            "episodic_tokens": episodic_tokens,
            "episodic_mask": episodic_mask,
            "recent_summary": recent_summary,
            "has_stage_crates": has_crates_arr,
            "action_type": np.full((1,), -1, dtype=np.int64),
            "chosen_slot": np.full((1,), -1, dtype=np.int64),
        }


class FrameToV10_4ContextEncoder(FrameToV11ContextEncoder):
    """兼容现役 38 路 ``retrain_v10_4`` ONNX 契约的编码器（委托 ``compat_mode='v10_4'``）。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("compat_mode", "v10_4")
        super().__init__(*args, **kwargs)


__all__ = [
    "EncodedPolicyInputs",
    "FrameToV10_4ContextEncoder",
    "FrameToV11ContextEncoder",
    "LoadedStageFeatures",
    "PublicGameDataBundle",
]
