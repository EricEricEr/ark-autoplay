"""unified_builder：训推同构的共享统一特征构建器 ``UnifiedFeatureBuilder``（纯标准库 + NumPy）。

职责：
1. 作为客户端（``client/``）与私有训练端（``ark-private/``）的唯一特征真源入口；
2. 消费官方 JSON 目录或标准化的 ``.npz`` + ``.json`` 静态特征表，输出 ``v11`` 精确张量契约；
3. 提供 ``to_v10_4_compat()`` 无偏差适配器，
   确保 M1–M3 期间现役 38 路 ``retrain_v10_4_int8.onnx`` 零报错运行；
4. 严禁导入 ``torch``/``transformers``/``pyarrow``/``polars``/``bridge``/``MaaCore``/``cv2``。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .mechanics_registry import (
    V11_ROSTER_MECH_MATCHUP_DIM,
    MechanicsRegistry,
    encode_cell_mech_extras_32,
    encode_roster_mech_matchup_64,
    pack_v8_cell_extras_from_v11,
    parse_enemy_mechanics_flags,
    parse_runes_and_blackboard,
)
from .operator_stats import (
    DEFAULT_OP_STAT_SCALES,
    DEFAULT_SKILL_KEYWORDS,
    DEFAULT_SUB_PROFESSIONS,
    PLAY_PROFESSIONS,
    OperatorLoadoutStats,
    compute_operator_loadout_stats,
)
from .stage_geometry import (
    V10_4_CELL_DIM,
    StageGeometryPrior,
    compute_operator_pair_features_10,
    compute_range_route_coverage_4,
    compute_stage_geometry_priors,
)
from .text_pack import (
    CONTRASTIVE_EMB_DIM,
    TEXT_SEM_DIM,
    ContrastiveSubPack,
    TextSemPack,
)

UNIFIED_SCHEMA_VERSION = "v11.1.0"

# ---- state 36 -> 21 裁剪契约（与 train_v10_4_cloud.py 严格一致） ----
STATE36_COMPAT_DIM = 36
STATE36_DEAD_CONST_COLS: tuple[int, ...] = (
    2,
    9,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
)
STATE36_ACTIVE_COLS: tuple[int, ...] = tuple(
    idx for idx in range(STATE36_COMPAT_DIM) if idx not in STATE36_DEAD_CONST_COLS
)
STATE36_COMPACT_DIM = len(STATE36_ACTIVE_COLS)  # 21

V11_ROSTER_DIM = 205 + CONTRASTIVE_EMB_DIM  # 269
V11_LOADOUT_DIM = 265 + 28 + 11 + TEXT_SEM_DIM  # 368
V10_4_ROSTER_DIM = 205
V10_4_LOADOUT_DIM = 293

ENEMY_STAT_KEYS: tuple[str, ...] = (
    "maxHp",
    "atk",
    "def",
    "magicResistance",
    "moveSpeed",
    "attackSpeed",
    "baseAttackTime",
    "massLevel",
    "rangeRadius",
    "lifePointReduce",
)
DEFAULT_ENEMY_STAT_SCALES: dict[str, float] = {
    "maxHp": 40000.0,
    "atk": 1500.0,
    "def": 1500.0,
    "magicResistance": 80.0,
    "moveSpeed": 1.5,
    "attackSpeed": 100.0,
    "baseAttackTime": 4.0,
    "massLevel": 5.0,
    "rangeRadius": 4.0,
    "lifePointReduce": 30.0,
}

_CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _unwrap_m(node: Any) -> Any:
    if isinstance(node, Mapping) and ("m_value" in node or "m_defined" in node):
        return node.get("m_value")
    return node


def _is_m_defined(node: Any) -> bool:
    if not isinstance(node, Mapping):
        return node is not None
    if "m_defined" in node:
        return bool(node["m_defined"])
    return node.get("m_value") is not None


@dataclass(frozen=True)
class RosterSlotRequest:
    """单个编队槽位的统一配置请求（兼容名册与社区作业缺省配置）。"""

    char_id: str
    elite: int = 2
    level: int = 90
    skill_index: int = 1
    skill_level: int = 7
    module_id: str = ""
    module_stage: int = 0
    trust: float = 100.0
    potential: int = 1
    is_support: bool = False


@dataclass(frozen=True)
class StageEnemySummary:
    """单关敌情物理/法抗/机制汇总（用于 v8_stage_vec / v9_stage_vec / matchup）。"""

    stage_id: str
    enemy_ids: tuple[str, ...]
    main_hp: float
    main_atk: float
    main_def: float
    main_res: float
    elite_hp: float
    elite_atk: float
    elite_def: float
    elite_res: float
    has_unblockable: bool
    has_stealth: bool
    has_rebirth: bool
    has_cold_or_stun: bool
    has_explode_or_elem: bool
    has_air: bool
    summary_15: np.ndarray  # [15] float32（对齐 ENEMY_STAT_KEYS + 类型）
    v8_stage_vec_18: np.ndarray  # [18] float32
    v9_stage_flags_4: tuple[float, float, float, float]


def build_contrastive_input_vector(
    op_stats: OperatorLoadoutStats,
    text_emb_64: np.ndarray,
) -> np.ndarray:
    """构造输入 M1 对比学习 MLP 的统一干员向量（总长 368 维）。"""
    t64 = np.asarray(text_emb_64, dtype=np.float32).reshape(-1)
    if t64.shape[0] != TEXT_SEM_DIM:
        padded = np.zeros((TEXT_SEM_DIM,), dtype=np.float32)
        n = min(TEXT_SEM_DIM, t64.shape[0])
        padded[:n] = t64[:n]
        t64 = padded
    return np.concatenate(
        (
            op_stats.loadout_base_265,
            op_stats.combat_attrs_28,
            op_stats.cycle_damage_11,
            t64,
        ),
        axis=0,
    ).astype(np.float32)


class UnifiedFeatureBuilder:
    """``v11`` 客户端与训练端零偏差共享特征构建器（纯标准库 + NumPy）。"""

    def __init__(
        self,
        *,
        character_table: Mapping[str, Any] | None = None,
        skill_table: Mapping[str, Any] | None = None,
        uniequip_table: Mapping[str, Any] | None = None,
        battle_equip_table: Mapping[str, Any] | None = None,
        range_table: Mapping[str, Any] | None = None,
        gamedata_const: Mapping[str, Any] | None = None,
        enemy_database: Mapping[str, Any] | Sequence[Any] | None = None,
        enemy_handbook_table: Mapping[str, Any] | None = None,
        stages_by_id: Mapping[str, Mapping[str, Any]] | None = None,
        stage_table: Mapping[str, Any] | None = None,
        text_pack: TextSemPack | None = None,
        contrastive_pack: ContrastiveSubPack | None = None,
        sub_professions: Sequence[str] = DEFAULT_SUB_PROFESSIONS,
        op_stat_scales: Mapping[str, float] = DEFAULT_OP_STAT_SCALES,
        skill_keywords: Sequence[str] = DEFAULT_SKILL_KEYWORDS,
    ) -> None:
        raw_ct = dict(character_table or {})
        if "data" in raw_ct and isinstance(raw_ct["data"], Mapping):
            raw_ct = dict(raw_ct["data"])
        self.character_table: dict[str, Any] = raw_ct
        self.skill_table: dict[str, Any] = dict(skill_table or {})
        self.uniequip_table: dict[str, Any] = dict(uniequip_table or {})
        self.battle_equip_table: dict[str, Any] = dict(battle_equip_table or {})
        self.range_table: dict[str, Any] = dict(range_table or {})
        self.gamedata_const: dict[str, Any] = dict(gamedata_const or {})
        self.sub_professions = tuple(sub_professions)
        self.op_stat_scales = dict(op_stat_scales)
        self.skill_keywords = tuple(skill_keywords)

        self.text_pack = text_pack if text_pack is not None else TextSemPack.empty()
        self.contrastive_pack = (
            contrastive_pack if contrastive_pack is not None else ContrastiveSubPack.empty()
        )
        self.mechanics_registry = MechanicsRegistry.from_tables(
            self.character_table, self.skill_table, self.range_table
        )

        # 确定性 rangeId -> int 索引表（0=none, 1..R 按名排序）
        sorted_rids = sorted(str(k) for k in self.range_table)
        self.range_id_to_idx: dict[str, int] = {rid: i + 1 for i, rid in enumerate(sorted_rids)}

        # 名称 / ID 快速反查干员（仅限玩家可编队职业）
        self.char_by_name: dict[str, str] = {}
        self.playable_char_ids: tuple[str, ...] = tuple(
            sorted(
                cid
                for cid, c in self.character_table.items()
                if isinstance(c, Mapping)
                and str(c.get("profession") or "").upper() in PLAY_PROFESSIONS
            )
        )
        for cid in self.playable_char_ids:
            nm = str(self.character_table[cid].get("name") or "").strip()
            if nm and nm not in self.char_by_name:
                self.char_by_name[nm] = cid

        # 解析 enemy_database + enemy_handbook_table（支持 level 级联继承）
        self.enemies_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        self.enemy_base_by_id: dict[str, dict[str, Any]] = {}
        self._init_enemies(enemy_database, enemy_handbook_table)

        # 解析 stage_table 与 stages_by_id（含 code/alias 映射）
        raw_st = dict(stage_table or {})
        if "stages" in raw_st and isinstance(raw_st["stages"], Mapping):
            raw_st = dict(raw_st["stages"])
        self.stage_table: dict[str, Any] = raw_st
        self.stages_by_id: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (stages_by_id or {}).items()
        }
        self.stage_alias_to_id: dict[str, str] = {}
        for sid, s_obj in self.stages_by_id.items():
            self.stage_alias_to_id[sid.lower()] = sid
            code = str(s_obj.get("code") or "").strip().lower()
            if code and code not in self.stage_alias_to_id:
                self.stage_alias_to_id[code] = sid

        self._op_cache: dict[tuple[Any, ...], OperatorLoadoutStats] = {}
        self._geom_cache: dict[str, StageGeometryPrior] = {}

    def _init_enemies(
        self,
        enemy_database: Mapping[str, Any] | Sequence[Any] | None,
        enemy_handbook_table: Mapping[str, Any] | None,
    ) -> None:
        hb = dict(enemy_handbook_table or {})
        if "enemyData" in hb and isinstance(hb["enemyData"], Mapping):
            hb = dict(hb["enemyData"])

        if isinstance(enemy_database, Mapping):
            entries = enemy_database.get("enemies")
            if entries is None:
                entries = [{"Key": k, "Value": v} for k, v in enemy_database.items()]
        elif isinstance(enemy_database, Sequence):
            entries = list(enemy_database)
        else:
            entries = []

        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            eid = str(entry.get("Key") or entry.get("enemyId") or "").strip()
            variants = entry.get("Value") or ()
            if not eid or not isinstance(variants, Sequence):
                continue
            cur_top: dict[str, Any] = {}
            cur_attrs: dict[str, Any] = {}
            for var in sorted(
                (v for v in variants if isinstance(v, Mapping)),
                key=lambda x: int(x.get("level") or 0),
            ):
                lvl = int(var.get("level") or 0)
                ed = var.get("enemyData") or {}
                attrs = ed.get("attributes") or {}
                for k, node in ed.items():
                    if k != "attributes" and (_is_m_defined(node) or k not in cur_top):
                        cur_top[k] = _unwrap_m(node)
                for k, node in attrs.items():
                    if _is_m_defined(node) or k not in cur_attrs:
                        cur_attrs[k] = _unwrap_m(node)

                merged = dict(cur_top)
                merged["attributes"] = dict(cur_attrs)
                parsed_mech = parse_enemy_mechanics_flags(eid, merged, hb.get(eid))
                merged["_parsed_mech"] = parsed_mech
                self.enemies_by_key[(eid, lvl)] = merged
                if lvl == 0 or eid not in self.enemy_base_by_id:
                    self.enemy_base_by_id[eid] = merged

    @classmethod
    def from_official_dir(
        cls,
        excel_dir: Path | str,
        *,
        stages_jsonl: Path | str | None = None,
        enemy_database_path: Path | str | None = None,
        text_pack_path: Path | str | None = None,
        contrastive_pack_path: Path | str | None = None,
    ) -> UnifiedFeatureBuilder:
        ex = Path(excel_dir)

        def _opt_json(p: Path) -> Any:
            return _read_json(p) if p.is_file() else {}

        ct = _opt_json(ex / "character_table.json")
        st = _opt_json(ex / "skill_table.json")
        ut = _opt_json(ex / "uniequip_table.json")
        bet = _opt_json(ex / "battle_equip_table.json")
        rt = _opt_json(ex / "range_table.json")
        gc = _opt_json(ex / "gamedata_const.json")
        hb = _opt_json(ex / "enemy_handbook_table.json")
        st_tbl = _opt_json(ex / "stage_table.json")

        edb_p: Path | None = None
        if enemy_database_path is not None:
            cand_explicit = Path(enemy_database_path)
            if cand_explicit.is_file():
                edb_p = cand_explicit
        if edb_p is None:
            for cand in (
                ex / "enemy_database.json",
                ex.parent / "levels" / "enemydata" / "enemy_database.json",
                ex.parent / "enemy_database.json",
                ex.parent.parent / "levels" / "enemydata" / "enemy_database.json",
            ):
                if cand.is_file():
                    edb_p = cand
                    break
        edb = _opt_json(edb_p) if edb_p is not None else {}

        stages_by_id: dict[str, dict[str, Any]] = {}
        if stages_jsonl is not None and Path(stages_jsonl).is_file():
            with Path(stages_jsonl).open("r", encoding="utf-8-sig") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    sid = str(obj.get("stage_id") or "")
                    if sid:
                        stages_by_id[sid] = obj

        tp = (
            TextSemPack.load(text_pack_path)
            if text_pack_path and Path(text_pack_path).is_file()
            else TextSemPack.empty()
        )
        cp = (
            ContrastiveSubPack.load(contrastive_pack_path)
            if contrastive_pack_path and Path(contrastive_pack_path).is_file()
            else ContrastiveSubPack.empty()
        )
        return cls(
            character_table=ct,
            skill_table=st,
            uniequip_table=ut,
            battle_equip_table=bet,
            range_table=rt,
            gamedata_const=gc,
            enemy_database=edb,
            enemy_handbook_table=hb,
            stages_by_id=stages_by_id,
            stage_table=st_tbl,
            text_pack=tp,
            contrastive_pack=cp,
        )

    @classmethod
    def from_client_data_dir(
        cls,
        data_dir: Path | str,
        *,
        text_pack_path: Path | str | None = None,
        contrastive_pack_path: Path | str | None = None,
    ) -> UnifiedFeatureBuilder:
        """从客户端 ``data_dir``（含 ``raw/`` 与 ``features/``）初始化，保证与训练端完全同构。"""
        dd = Path(data_dir)
        raw_dir = dd / "raw"
        feat_dir = dd / "features"
        tp_cand = (
            Path(text_pack_path)
            if text_pack_path is not None
            else (
                feat_dir / "text_sem_pack.npz"
                if (feat_dir / "text_sem_pack.npz").is_file()
                else (dd / "text_sem_pack.npz")
            )
        )
        cp_cand = (
            Path(contrastive_pack_path)
            if contrastive_pack_path is not None
            else (
                feat_dir / "m1_contrastive_pack.npz"
                if (feat_dir / "m1_contrastive_pack.npz").is_file()
                else (dd / "m1_contrastive_pack.npz")
            )
        )
        stages_cand = raw_dir / "stages_enriched.jsonl"
        if not stages_cand.is_file():
            stages_cand = raw_dir / "stages.jsonl"
        return cls.from_official_dir(
            raw_dir,
            stages_jsonl=stages_cand if stages_cand.is_file() else None,
            enemy_database_path=raw_dir / "enemy_database.json",
            text_pack_path=tp_cand if tp_cand.is_file() else None,
            contrastive_pack_path=cp_cand if cp_cand.is_file() else None,
        )

    def resolve_char_id(self, key: str) -> str | None:
        k = str(key or "").strip()
        if not k:
            return None
        if k in self.character_table:
            return k
        return self.char_by_name.get(k)

    def resolve_stage_id(self, stage_code_or_id: str) -> str | None:
        k = str(stage_code_or_id or "").strip()
        if not k:
            return None
        if k in self.stages_by_id:
            return k
        return self.stage_alias_to_id.get(k.lower())

    def get_operator_stats(self, req: RosterSlotRequest | str) -> OperatorLoadoutStats:
        if isinstance(req, str):
            cid = self.resolve_char_id(req) or req
            r_obj = RosterSlotRequest(char_id=cid)
        else:
            cid = self.resolve_char_id(req.char_id) or req.char_id
            r_obj = RosterSlotRequest(
                char_id=cid,
                elite=req.elite,
                level=req.level,
                skill_index=req.skill_index,
                skill_level=req.skill_level,
                module_id=req.module_id,
                module_stage=req.module_stage,
                trust=req.trust,
                potential=req.potential,
                is_support=req.is_support,
            )
        key = (
            r_obj.char_id,
            r_obj.elite,
            r_obj.level,
            r_obj.skill_index,
            r_obj.skill_level,
            r_obj.module_id,
            r_obj.module_stage,
            round(r_obj.trust, 2),
            r_obj.potential,
        )
        hit = self._op_cache.get(key)
        if hit is not None:
            return hit
        res = compute_operator_loadout_stats(
            r_obj.char_id,
            elite=r_obj.elite,
            level=r_obj.level,
            skill_index=r_obj.skill_index,
            skill_level=r_obj.skill_level,
            module_id=r_obj.module_id,
            module_stage=r_obj.module_stage,
            trust=r_obj.trust,
            potential=r_obj.potential,
            character_table=self.character_table,
            skill_table=self.skill_table,
            uniequip_table=self.uniequip_table,
            battle_equip_table=self.battle_equip_table,
            range_table=self.range_table,
            gamedata_const=self.gamedata_const,
            sub_professions=self.sub_professions,
            stat_scales=self.op_stat_scales,
            skill_keywords=self.skill_keywords,
        )
        self._op_cache[key] = res
        return res

    def get_operator_v11_vectors(self, req: RosterSlotRequest | str) -> dict[str, Any]:
        """计算单个干员配置的全部 M1 向量（roster_269 / loadout_368 / role_probs_16）。"""
        op = self.get_operator_stats(req)
        text_64 = self.text_pack.lookup_operator_loadout(op.char_id, op.skill_index, op.module_id)
        loadout_368 = build_contrastive_input_vector(op, text_64)
        lkey = self.text_pack.make_loadout_key(op.char_id, op.skill_index, op.module_id)
        z_sub_64, role_probs_16 = self.contrastive_pack.lookup_or_infer(
            lkey, x_fallback=loadout_368
        )
        if float(role_probs_16.sum()) <= 0.0:
            role_probs_16 = op.tactical_role_labels_16.copy()
        roster_269 = np.concatenate((op.roster_vec_205, z_sub_64), axis=0).astype(np.float32)

        base_rid_idx = self.range_id_to_idx.get(op.base_range_id or "", 0)
        skill_rid_idx = self.range_id_to_idx.get(op.skill_range_id or "", base_rid_idx)
        return {
            "stats": op,
            "roster_269": roster_269,
            "loadout_368": loadout_368,
            "z_sub_64": z_sub_64,
            "role_probs_16": role_probs_16.astype(np.float32),
            "text_64": text_64,
            "base_range_idx": int(base_rid_idx),
            "skill_range_idx": int(skill_rid_idx),
            "combat_flags_6": op.combat_flags_6,
        }

    def summarize_stage_enemies(
        self,
        stage_id: str,
        *,
        enemy_keys: Sequence[str] = (),
        runes_info: Mapping[str, Any] | None = None,
    ) -> StageEnemySummary:
        """汇总单关敌方白值/抗性/词条，生成 15 维摘要与 v8/v9 敌情向量。"""
        resolved_sid = self.resolve_stage_id(stage_id) or stage_id
        st_obj = self.stages_by_id.get(resolved_sid) or {}
        st_tbl_entry = self.stage_table.get(resolved_sid) or {}

        eids: list[str] = [str(e) for e in enemy_keys if str(e)]
        if not eids:
            for sp in st_obj.get("spawns") or ():
                if isinstance(sp, Mapping):
                    eid = str(sp.get("enemy_id") or sp.get("enemy") or "")
                    if eid:
                        eids.append(eid)

        hp_mul = float((runes_info or {}).get("hp_mul", 1.0))
        atk_mul = float((runes_info or {}).get("atk_mul", 1.0))
        def_mul = float((runes_info or {}).get("def_mul", 1.0))
        res_add = float((runes_info or {}).get("res_add", 0.0))

        matched: list[dict[str, Any]] = []
        for eid in eids:
            entry = self.enemy_base_by_id.get(eid)
            if entry is None:
                # 回退基类 ID
                parts = eid.split("_")
                if len(parts) >= 3:
                    entry = self.enemy_base_by_id.get("_".join(parts[:3]))
            if entry is not None:
                matched.append(entry)

        if not matched and self.enemy_base_by_id:
            matched = list(self.enemy_base_by_id.values())[:64]

        if not matched:
            return StageEnemySummary(
                stage_id=resolved_sid,
                enemy_ids=tuple(dict.fromkeys(eids)),
                main_hp=0.0,
                main_atk=0.0,
                main_def=0.0,
                main_res=0.0,
                elite_hp=0.0,
                elite_atk=0.0,
                elite_def=0.0,
                elite_res=0.0,
                has_unblockable=False,
                has_stealth=False,
                has_rebirth=False,
                has_cold_or_stun=False,
                has_explode_or_elem=False,
                has_air=False,
                summary_15=np.zeros((15,), dtype=np.float32),
                v8_stage_vec_18=np.zeros((18,), dtype=np.float32),
                v9_stage_flags_4=(0.0, 0.0, 0.0, 0.0),
            )

        normal_list = [
            e for e in matched if str(e.get("levelType") or "NORMAL") == "NORMAL"
        ] or matched
        elite_list = [
            e for e in matched if str(e.get("levelType") or "") in ("ELITE", "BOSS")
        ] or matched

        def _attr(e: Mapping[str, Any], k: str) -> float:
            v = (e.get("attributes") or {}).get(k)
            if v is None:
                v = e.get(k)
            return float(v) if isinstance(v, (int, float)) else 0.0

        m_hp = sum(_attr(e, "maxHp") for e in normal_list) / len(normal_list) * hp_mul
        m_atk = sum(_attr(e, "atk") for e in normal_list) / len(normal_list) * atk_mul
        m_def = sum(_attr(e, "def") for e in normal_list) / len(normal_list) * def_mul
        m_res = min(
            100.0,
            sum(_attr(e, "magicResistance") for e in normal_list) / len(normal_list) + res_add,
        )

        e_hp = max(_attr(e, "maxHp") for e in elite_list) * hp_mul
        e_atk = max(_attr(e, "atk") for e in elite_list) * atk_mul
        e_def = max(_attr(e, "def") for e in elite_list) * def_mul
        e_res = min(100.0, max(_attr(e, "magicResistance") for e in elite_list) + res_add)

        flags_mat = np.stack([e["_parsed_mech"]["flags_9"] for e in matched], axis=0)
        has_unblk = bool((flags_mat[:, 0] > 0.5).any())
        has_stl = bool((flags_mat[:, 1] > 0.5).any())
        has_reb = bool((flags_mat[:, 2] > 0.5).any())
        has_cold_stun = bool(((flags_mat[:, 3] > 0.5) | (flags_mat[:, 4] > 0.5)).any())
        has_exp_elem = bool(((flags_mat[:, 5] > 0.5) | (flags_mat[:, 7] > 0.5)).any())
        has_air = bool((flags_mat[:, 8] > 0.5).any())

        # 15 维摘要
        s15 = np.zeros((15,), dtype=np.float32)
        for i_e, e in enumerate(matched):
            ltype = str(e.get("levelType") or "NORMAL").upper()
            mot = str(e.get("motion") or "WALK").upper()
            if ltype == "NORMAL":
                s15[0] += 1.0
            elif ltype == "ELITE":
                s15[1] += 1.0
            elif ltype == "BOSS":
                s15[2] += 1.0
            s15[3 if mot == "WALK" else 4] += 1.0
            for j, ek in enumerate(ENEMY_STAT_KEYS):
                sc = DEFAULT_ENEMY_STAT_SCALES.get(ek, 1.0)
                s15[5 + j] += float(np.clip(_attr(e, ek) / sc, 0.0, 10.0))
            if i_e == len(matched) - 1:
                s15 /= float(len(matched))

        is_chal = ("#" in resolved_sid) or resolved_sid.lower().startswith(("tough_", "hard_"))
        has_predef = bool(
            st_obj.get("passive_stage_devices")
            or st_obj.get("predefines")
            or st_tbl_entry.get("extraCondition")
        )
        v8_vec = np.asarray(
            [
                1.0 if is_chal else 0.0,
                float(np.clip(atk_mul - 1.0, -0.5, 2.0)),
                float(np.clip(def_mul - 1.0, -0.5, 2.0)),
                float(np.clip(hp_mul - 1.0, -0.5, 2.0)),
                float((runes_info or {}).get("ally_penalty", 0.0)),
                1.0 if ((runes_info or {}).get("has_env") or has_predef) else 0.0,
                math.log1p(m_def / 100.0),
                math.log1p(e_def / 100.0),
                min(1.0, m_res / 100.0),
                min(1.0, e_res / 100.0),
                math.log1p(e_atk / 100.0),
                math.log1p(e_hp / 1000.0),
                float(has_unblk),
                float(has_stl),
                float(has_reb),
                float(has_cold_stun),
                float(has_exp_elem),
                float(has_air),
            ],
            dtype=np.float32,
        )

        # v9_stage_flags: (group_synergy, refraction, hover_fall, silenceable)
        full_texts = " ".join(e["_parsed_mech"]["clean_text"] for e in matched)
        has_group_syn = float("聚集" in full_texts or "周围每有" in full_texts)
        has_refract = float("折射" in full_texts or "法术抗性提高" in full_texts)
        has_hover = float("悬浮" in full_texts or "低空" in full_texts)
        has_silence = float("特殊能力" in full_texts or has_exp_elem or has_stl)

        return StageEnemySummary(
            stage_id=resolved_sid,
            enemy_ids=tuple(dict.fromkeys(eids)),
            main_hp=m_hp,
            main_atk=m_atk,
            main_def=m_def,
            main_res=m_res,
            elite_hp=e_hp,
            elite_atk=e_atk,
            elite_def=e_def,
            elite_res=e_res,
            has_unblockable=has_unblk,
            has_stealth=has_stl,
            has_rebirth=has_reb,
            has_cold_or_stun=has_cold_stun,
            has_explode_or_elem=has_exp_elem,
            has_air=has_air,
            summary_15=s15,
            v8_stage_vec_18=v8_vec,
            v9_stage_flags_4=(has_group_syn, has_refract, has_hover, has_silence),
        )

    def get_stage_geometry(self, stage_id: str) -> StageGeometryPrior | None:
        resolved_sid = self.resolve_stage_id(stage_id) or stage_id
        if resolved_sid in self._geom_cache:
            return self._geom_cache[resolved_sid]
        st_obj = self.stages_by_id.get(resolved_sid)
        if st_obj is None:
            return None
        grid_rows = st_obj.get("grid") or ()
        rows = int(st_obj.get("rows") or len(grid_rows) or 1)
        cols = int(st_obj.get("cols") or (len(grid_rows[0]) if grid_rows else 1))
        is_chal = ("#" in resolved_sid) or resolved_sid.lower().startswith(("tough_", "hard_"))
        st_tbl_entry = self.stage_table.get(resolved_sid) or {}
        st_diff = str(
            st_obj.get("difficulty") or st_tbl_entry.get("difficulty") or "NORMAL"
        ).upper()
        is_easy_st = resolved_sid.lower().startswith("easy_") or st_diff == "EASY"
        runes_info = parse_runes_and_blackboard(
            st_obj.get("runes"),
            is_challenge=is_chal,
            difficulty="EASY" if is_easy_st else st_diff,
            is_easy=is_easy_st,
            rows=rows,
            cols=cols,
            extra_condition=st_tbl_entry.get("extraCondition"),
        )
        devices = st_obj.get("passive_stage_devices") or st_obj.get("devices") or ()
        elite_ids = {
            eid
            for eid, eobj in self.enemy_base_by_id.items()
            if str(eobj.get("levelType") or "") in ("ELITE", "BOSS")
        }
        ranged_ids = {
            eid
            for eid, eobj in self.enemy_base_by_id.items()
            if str(eobj.get("applyWay") or "") in ("RANGED", "ALL")
        }
        geom = compute_stage_geometry_priors(
            st_obj,
            devices=devices,
            forbid_rc=runes_info["forbid_rc"],
            elite_enemy_ids=elite_ids,
            ranged_enemy_ids=ranged_ids,
            routes_bottom_up=True,
        )
        self._geom_cache[resolved_sid] = geom
        return geom

    def build_slot_pair_10(
        self,
        geom: StageGeometryPrior,
        op_req_or_stats: RosterSlotRequest | OperatorLoadoutStats | str,
    ) -> np.ndarray:
        """为指定关卡与干员配置计算精确 10 维空间阻挡与敌军路线流量先验 ``[H*W, 10]``。"""
        op = (
            op_req_or_stats
            if isinstance(op_req_or_stats, OperatorLoadoutStats)
            else self.get_operator_stats(op_req_or_stats)
        )
        rows, cols = int(geom.rows), int(geom.cols)
        if geom.walking_grid is not None:
            walk_2d = geom.walking_grid
        else:
            walk_2d = np.expm1(
                np.maximum(0.0, geom.static_cells_45[:, 10].reshape(rows, cols))
            ).astype(np.float32)
        if geom.traffic_grid is not None:
            traf_2d = geom.traffic_grid
        else:
            traf_2d = np.expm1(
                np.maximum(0.0, geom.static_cells_45[:, 11].reshape(rows, cols))
            ).astype(np.float32)
        op_blocks = bool(
            op.position in ("MELEE", "ALL")
            and float(op.stats.get("blockCnt", 0.0) or 0.0) > 0.0
            and op.sub_profession != "librator"
        )
        return compute_operator_pair_features_10(
            op.base_range_pts,
            rows=rows,
            cols=cols,
            build_grid=geom.build_grid,
            walking_grid=walk_2d,
            traffic_grid=traf_2d,
            position=op.position,
            op_blocks=op_blocks,
        )

    def build_frame_tensors(
        self,
        *,
        stage_id: str,
        roster_requests: Sequence[RosterSlotRequest | str],
        dynamic_raw: Mapping[str, Any] | None = None,
        squad_size: int = 12,
        output_format: str = "v11",
        target_slot: int = 0,
    ) -> dict[str, np.ndarray]:
        """构建客户端与训练端 100% 同构的单帧张量字典（支持 ``v11`` 与 ``v10_4`` 兼容输出）。"""
        dyn = dynamic_raw or {}
        s_len = max(1, int(squad_size))
        geom = self.get_stage_geometry(stage_id)
        if geom is None:
            # 退化空地图（未知关卡）
            hw = dyn.get("grid_hw") or (8, 12)
            rows, cols = int(hw[0]), int(hw[1])
            geom = compute_stage_geometry_priors(
                {
                    "stage_id": stage_id,
                    "rows": rows,
                    "cols": cols,
                    "grid": [
                        [{"key": "tile_road", "build": "ALL", "h": "LOWLAND"} for _ in range(cols)]
                        for _ in range(rows)
                    ],
                }
            )
        rows, cols = geom.rows, geom.cols
        c_len = rows * cols

        resolved_sid = geom.stage_id or stage_id
        st_obj = self.stages_by_id.get(resolved_sid) or {}
        is_chal = ("#" in resolved_sid) or resolved_sid.lower().startswith(("tough_", "hard_"))
        st_tbl_entry = self.stage_table.get(resolved_sid) or {}
        st_diff = str(
            st_obj.get("difficulty") or st_tbl_entry.get("difficulty") or "NORMAL"
        ).upper()
        is_easy_st = resolved_sid.lower().startswith("easy_") or st_diff == "EASY"
        runes_info = parse_runes_and_blackboard(
            st_obj.get("runes"),
            is_challenge=is_chal,
            difficulty="EASY" if is_easy_st else st_diff,
            is_easy=is_easy_st,
            rows=rows,
            cols=cols,
            extra_condition=st_tbl_entry.get("extraCondition"),
        )
        enemy_sum = self.summarize_stage_enemies(
            resolved_sid,
            enemy_keys=dyn.get("stage_enemy_keys") or (),
            runes_info=runes_info,
        )

        # ---- 1. 干员编队张量 ----
        roster_269 = np.zeros((1, s_len, V11_ROSTER_DIM), dtype=np.float32)
        roster_loadout_368 = np.zeros((1, s_len, V11_LOADOUT_DIM), dtype=np.float32)
        roster_mech_64 = np.zeros((1, s_len, V11_ROSTER_MECH_MATCHUP_DIM), dtype=np.float32)
        squad_position = np.zeros((1, s_len, 3), dtype=np.float32)
        roster_ids = np.arange(1, s_len + 1, dtype=np.int64)[None, :, None]
        roster_range_id = np.zeros((1, s_len), dtype=np.int64)
        roster_skill_range_id = np.zeros((1, s_len), dtype=np.int64)
        roster_combat_flags = np.zeros((1, s_len, 6), dtype=np.float32)
        range_route_cov = np.zeros((1, s_len, c_len, 4), dtype=np.float32)
        roster_mask = np.zeros((1, s_len), dtype=bool)

        # 同时保留兼容切片所需的 v8/v9 细粒度缓冲
        roster_v8_mech = np.zeros((1, s_len, 16), dtype=np.float32)
        roster_v8_matchup = np.zeros((1, s_len, 14), dtype=np.float32)
        roster_v9_slot = np.zeros((1, s_len, 36), dtype=np.float32)

        n_active_ops = min(s_len, len(roster_requests))
        op_base_costs = np.zeros((s_len,), dtype=np.float32)
        op_char_ids: list[str] = [""] * s_len
        op_names: list[str] = [""] * s_len
        slot_op_stats: list[OperatorLoadoutStats | None] = [None] * s_len
        for idx in range(n_active_ops):
            req = roster_requests[idx]
            op_vec = self.get_operator_v11_vectors(req)
            op: OperatorLoadoutStats = op_vec["stats"]
            op_base_costs[idx] = float(op.stats.get("cost", 0.0) or 0.0)
            op_char_ids[idx] = str(op.char_id or "")
            op_names[idx] = str(op.name or "")
            slot_op_stats[idx] = op
            roster_mask[0, idx] = True
            roster_269[0, idx] = op_vec["roster_269"]
            roster_loadout_368[0, idx] = op_vec["loadout_368"]
            roster_range_id[0, idx] = op_vec["base_range_idx"]
            roster_skill_range_id[0, idx] = op_vec["skill_range_idx"]
            roster_combat_flags[0, idx] = op_vec["combat_flags_6"]

            if op.position == "MELEE":
                squad_position[0, idx, 0] = 1.0
            elif op.position == "RANGED":
                squad_position[0, idx, 1] = 1.0
            elif op.position:
                squad_position[0, idx, 2] = 1.0

            # 攻击范围 × 路径覆盖 [C, 4]
            range_route_cov[0, idx] = compute_range_route_coverage_4(
                op.base_range_pts,
                rows=rows,
                cols=cols,
                route_must_pass=geom.route_must_pass,
                chokepoint_score=geom.critical_chokepoint_score,
                highland_coverage=geom.highland_coverage_prior,
                walkable_grid=geom.walkable_grid,
            )

            # 构造非零 matchup & v8_mech & v9_slot
            # v8_mech [16]: role_probs_16 对齐；无激活特殊职能时保留基础伤害/战斗锚点避免全零退化
            v8_m = op_vec["role_probs_16"].copy()
            if float(np.abs(v8_m).sum()) <= 0.0:
                v8_m[:5] = op.damage_type_5[:5]
                v8_m[5:11] = op.combat_flags_6[:6]
                v8_m[11] = float(np.clip(op.base_dph / 1000.0, 0.0, 2.0))
                v8_m[12] = float(np.clip(op.skill_dph / 2000.0, 0.0, 2.0))
            # v8_matchup [14]: 干员破甲/破抗 vs 本关主/精英怪比值
            v8_mu = np.zeros((14,), dtype=np.float32)
            m_def = max(50.0, enemy_sum.main_def)
            e_def = max(50.0, enemy_sum.elite_def)
            v8_mu[0] = float(np.clip(op.skill_dph / max(1.0, op.skill_dph + m_def), 0.0, 1.0))
            v8_mu[1] = float(np.clip(op.skill_dph / max(1.0, op.skill_dph + e_def), 0.0, 1.0))
            v8_mu[2] = float(op.damage_type_5[1])  # arts vs high def
            v8_mu[3] = float(op.damage_type_5[2])  # true dmg
            v8_mu[4] = float(op.combat_flags_6[1])  # anti-air base
            v8_mu[5] = float(op.combat_flags_6[2])  # anti-air skill
            v8_mu[6] = float(op_vec["role_probs_16"][10])  # silence
            v8_mu[7] = float(op_vec["role_probs_16"][11])  # hard cc
            v8_mu[8] = float(op_vec["role_probs_16"][12])  # push/pull
            v8_mu[9] = float(op_vec["role_probs_16"][2])  # fast redeploy
            v8_mu[10] = float(op_vec["role_probs_16"][1])  # dp vanguard
            v8_mu[11] = float(op_vec["role_probs_16"][0])  # blocker
            v8_mu[12] = float(op_vec["role_probs_16"][5] or op_vec["role_probs_16"][6])  # medic
            v8_mu[13] = float(op.cycle_damage_11[4])  # log1p cycle_dps

            v9_sl = np.zeros((36,), dtype=np.float32)
            v9_sl[24] = float(op_vec["role_probs_16"][12])  # pusher/hook
            v9_sl[25] = 1.0 if op.sub_profession == "dollkeeper" else 0.0
            v9_sl[26] = float(op_vec["role_probs_16"][2])  # fast redeploy
            v9_sl[28] = float(op_vec["role_probs_16"][7])  # shelter
            v9_sl[29] = float(op_vec["role_probs_16"][9])  # inspire
            v9_sl[33] = float(op_vec["role_probs_16"][8])  # fragile
            v9_sl[35] = float(op_vec["role_probs_16"][10])  # silence

            roster_v8_mech[0, idx] = v8_m
            roster_v8_matchup[0, idx] = v8_mu
            roster_v9_slot[0, idx] = v9_sl
            roster_mech_64[0, idx] = encode_roster_mech_matchup_64(
                role_probs_16=op_vec["role_probs_16"],
                combat_flags_6=op.combat_flags_6,
                penetration_def_3=op.penetration_curve_def,
                penetration_res_3=op.penetration_curve_res,
                v8_mech_16=v8_m,
                v8_matchup_14=v8_mu,
                v9_slot_36=v9_sl,
            )

        # ---- 2. 格级张量与动态历史 ----
        costs_present = dyn.get("costs") is not None
        costs = float(dyn.get("costs", 0.0) or 0.0)
        cells_45 = geom.static_cells_45[None, :, :].copy()
        deployed_list = list(dyn.get("deployed") or ())
        slot_cell = np.full((1, s_len), -1, dtype=np.int64)
        slot_dir = np.full((1, s_len), -1, dtype=np.int64)
        # slot_dyn[1, S, 8] 通道（保留 [0,1,6] 兼容热启，激活 [2..5,7] 手牌通道）：
        # [0]=deployed, [1]=skill_ready, [2]=cooling, [3]=clip(cost/40, 0, 2),
        # [4]=affordable, [5]=clip((costs-cost)/30, -1, 1), [6]=skill_ready, [7]=in_hand
        slot_dyn = np.zeros((1, s_len, 8), dtype=np.float32)
        ally_skill_active = np.zeros((1, s_len, 1), dtype=np.float32)
        deploy_recency = np.zeros((1, c_len), dtype=np.float32)
        deployed_cells: list[int] = []

        for idx, dep in enumerate(deployed_list[:s_len]):
            if not isinstance(dep, Mapping):
                continue
            cell_v = int(dep.get("cell_index", dep.get("cell", -1)))
            if cell_v < 0 and "row" in dep and "col" in dep:
                cell_v = int(dep["row"]) * cols + int(dep["col"])
            raw_dir = dep.get("direction_index", dep.get("dir", dep.get("direction", 0)))
            if isinstance(raw_dir, int) and not isinstance(raw_dir, bool):
                dir_v = raw_dir if 0 <= raw_dir < 4 else 0
            else:
                dir_v = {"RIGHT": 0, "DOWN": 1, "LEFT": 2, "UP": 3}.get(
                    str(raw_dir or "RIGHT").strip().upper(), 0
                )
            slot_v = int(dep.get("slot_index", idx))
            if not (0 <= slot_v < s_len):
                slot_v = idx
            if 0 <= cell_v < c_len:
                slot_cell[0, slot_v] = cell_v
                slot_dir[0, slot_v] = dir_v
                deployed_cells.append(cell_v)
                cells_45[0, cell_v, 23] = 1.0  # history[0] = occ
            slot_dyn[0, slot_v, 0] = 1.0
            if dep.get("skill_ready"):
                slot_dyn[0, slot_v, 1] = 1.0
                slot_dyn[0, slot_v, 6] = 1.0
            if dep.get("skill_active"):
                ally_skill_active[0, slot_v, 0] = 1.0

        skill_ready_cnt = int(np.count_nonzero(slot_dyn[0, :, 1] > 0.5))
        avail_aff_cnt = 0
        raw_hand = dyn.get("hand")
        if raw_hand is not None:
            cid_to_slot = {cid: i for i, cid in enumerate(op_char_ids) if cid}
            name_to_slot = {nm: i for i, nm in enumerate(op_names) if nm}
            hand_by_slot: dict[int, Mapping[str, Any]] = {}
            for card in raw_hand:
                if not isinstance(card, Mapping):
                    continue
                s_idx_h: int | None = None
                if card.get("slot_index") is not None:
                    cand_i = int(card["slot_index"])
                    if 0 <= cand_i < s_len:
                        s_idx_h = cand_i
                if s_idx_h is None:
                    cid_h = str(card.get("id") or card.get("char_id") or "")
                    nm_h = str(card.get("name") or "")
                    if cid_h in cid_to_slot:
                        s_idx_h = cid_to_slot[cid_h]
                    elif nm_h in name_to_slot:
                        s_idx_h = name_to_slot[nm_h]
                if s_idx_h is not None and slot_dyn[0, s_idx_h, 0] < 0.5:
                    hand_by_slot[s_idx_h] = card
            for s_idx_h, card in hand_by_slot.items():
                is_cool = bool(card.get("cooling") or card.get("is_cooling"))
                is_avail = (card.get("available") is not False) and (not is_cool)
                raw_c = card.get("cost")
                c_val = (
                    float(raw_c)
                    if isinstance(raw_c, (int, float)) and not isinstance(raw_c, bool)
                    else float(op_base_costs[s_idx_h])
                )
                aff = 1.0 if (is_avail and costs >= c_val) else 0.0
                gap = float(np.clip((costs - c_val) / 30.0, -1.0, 1.0)) if not is_cool else 0.0
                slot_dyn[0, s_idx_h, 2] = 1.0 if is_cool else 0.0
                slot_dyn[0, s_idx_h, 3] = float(np.clip(c_val / 40.0, 0.0, 2.0))
                slot_dyn[0, s_idx_h, 4] = aff
                slot_dyn[0, s_idx_h, 5] = gap
                slot_dyn[0, s_idx_h, 7] = 1.0
                if aff > 0.5:
                    avail_aff_cnt += 1
        elif costs_present:
            # 未提供显式 hand 列表但具备实时费用时，按静态干员部署费用推导手牌可部署通道
            for idx_h in range(n_active_ops):
                if slot_dyn[0, idx_h, 0] >= 0.5:
                    continue
                c_val = float(op_base_costs[idx_h])
                aff = 1.0 if costs >= c_val else 0.0
                gap = float(np.clip((costs - c_val) / 30.0, -1.0, 1.0))
                slot_dyn[0, idx_h, 2] = 0.0
                slot_dyn[0, idx_h, 3] = float(np.clip(c_val / 40.0, 0.0, 2.0))
                slot_dyn[0, idx_h, 4] = aff
                slot_dyn[0, idx_h, 5] = gap
                slot_dyn[0, idx_h, 7] = 1.0
                if aff > 0.5:
                    avail_aff_cnt += 1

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

        # pair [1, C, 10]（[block, log1p(cov_4), log1p(flow_4), has_range]）
        pair_10 = np.zeros((1, c_len, 10), dtype=np.float32)
        t_slot_i = int(target_slot)
        target_op_stats = (
            slot_op_stats[t_slot_i]
            if 0 <= t_slot_i < n_active_ops
            else (slot_op_stats[0] if n_active_ops > 0 else None)
        )
        if target_op_stats is not None:
            pair_10[0] = self.build_slot_pair_10(geom, target_op_stats)

        # ---- 3. 格级机制通道 cell_mech_extras [1, C, 32] ----
        devices = st_obj.get("passive_stage_devices") or st_obj.get("devices") or ()
        v8_cell_20 = np.zeros((c_len, 20), dtype=np.float32)
        v8_cell_20[:, 18] = np.clip(geom.route_must_pass * 2.0, 0.0, 1.0)
        v9_cell_14 = np.zeros((c_len, 14), dtype=np.float32)
        v9_cell_14[:, 6] = geom.critical_chokepoint_score
        cell_mech_32 = encode_cell_mech_extras_32(
            rows=rows,
            cols=cols,
            tile_keys_grid=geom.tile_keys_grid,
            forbid_rc=runes_info["forbid_rc"],
            devices=devices,
            route_must_pass=geom.route_must_pass,
            chokepoint_score=geom.critical_chokepoint_score,
            highland_coverage=geom.highland_coverage_prior,
            v8_cell_extras_20=v8_cell_20,
            v9_cell_extras_14=v9_cell_14,
        )[None, :, :]

        # ---- 4. 世界状态向量 state [1, 21] 与兼容 state_36 [1, 36] ----
        raw_opts = st_obj.get("options")
        options: Mapping[str, Any] = raw_opts if isinstance(raw_opts, Mapping) else {}
        max_dp = max(1.0, float(dyn.get("max_dp") or options.get("maxCost") or 99.0))
        unit_limit = max(1.0, float(dyn.get("unit_limit") or options.get("characterLimit") or 8.0))
        life = float(dyn.get("life", 0.0) or 0.0)
        battle_seconds = float(dyn.get("battle_seconds", 0.0) or 0.0)
        remaining_slots = float(dyn.get("remaining_slots", unit_limit) or 0.0)
        in_battle = bool(dyn.get("in_battle", True))
        leak_detected = bool(dyn.get("leak_detected", False))

        coarse_vis_grid = np.asarray(
            dyn.get("coarse_vis_grid")
            if dyn.get("coarse_vis_grid") is not None
            else np.zeros((1, c_len, 4), dtype=np.float32),
            dtype=np.float32,
        )
        if coarse_vis_grid.ndim == 2:
            coarse_vis_grid = coarse_vis_grid[None, :, :]
        active_ratio = float(np.count_nonzero(coarse_vis_grid[0, :, 0] > 0.0)) / float(
            max(1, c_len)
        )
        hp_bar_ratio = float(np.count_nonzero(coarse_vis_grid[0, :, 1] > 0.0)) / float(
            max(1, c_len)
        )
        mean_motion = float(coarse_vis_grid[0, :, 2].mean()) if coarse_vis_grid.size else 0.0
        max_alert = float(coarse_vis_grid[0, :, 3].max()) if coarse_vis_grid.size else 0.0
        del max_alert

        state_36 = np.zeros((1, STATE36_COMPAT_DIM), dtype=np.float32)
        state_36[0, 0] = float(np.clip(costs / max_dp, 0.0, 2.0))
        state_36[0, 1] = float(np.clip(life / 30.0, 0.0, 2.0))
        state_36[0, 3] = float(np.clip(remaining_slots / unit_limit, 0.0, 1.0))
        state_36[0, 4] = 1.0 if in_battle else 0.0
        state_36[0, 5] = 1.0 if leak_detected else 0.0
        state_36[0, 6] = float(np.clip(active_ratio * 4.0, 0.0, 1.0))
        state_36[0, 7] = float(np.clip(hp_bar_ratio * 6.0, 0.0, 1.0))
        state_36[0, 8] = float(np.clip(mean_motion * 4.0, 0.0, 1.0))
        state_36[0, 10] = float(n_active_ops) / float(max(1, s_len))
        # 24..28: 上一步动作类型与步数
        prev_act_idx = int(dyn.get("prev_action_idx", 4))
        if 0 <= prev_act_idx < 5:
            state_36[0, 24 + prev_act_idx] = 1.0
        state_36[0, 29] = math.log1p(max(0.0, float(dyn.get("step_count", 0))))
        # 30..35: stage_opts_6
        state_36[0, 30:36] = geom.stage_opts_6
        state_21 = state_36[:, STATE36_ACTIVE_COLS].copy()

        dyn_state = np.zeros((1, 12), dtype=np.float32)
        dyn_state[0, :12] = state_36[0, :12]
        dyn_state[0, 2] = float(np.clip(battle_seconds / 300.0, 0.0, 2.0))
        dyn_state[0, 9] = float(np.clip(avail_aff_cnt / 8.0, 0.0, 1.5))
        dyn_state[0, 11] = float(np.clip(skill_ready_cnt / 8.0, 0.0, 1.5))

        # 其余标准拓扑/手牌字段
        rr = np.arange(c_len, dtype=np.int64) // cols
        cc = np.arange(c_len, dtype=np.int64) % cols
        grid_index = np.arange(c_len, dtype=np.int64)[None, :]
        cell_rc = np.stack((rr, cc), axis=-1)[None, :, :]
        ray = np.full((1, c_len, 4, 3), c_len, dtype=np.int64)
        for d_idx, (dr, dc) in enumerate(_CARDINAL_DIRS):
            for step in range(1, 4):
                nr = rr + dr * step
                nc = cc + dc * step
                ok = (nr >= 0) & (nr < rows) & (nc >= 0) & (nc < cols)
                ray[0, :, d_idx, step - 1] = np.where(ok, nr * cols + nc, c_len)

        legal_1d = geom.legal_cells.copy()
        for c_v in deployed_cells:
            legal_1d[c_v] = False
        if not legal_1d.any():
            legal_1d = geom.legal_cells.copy()

        coarse_ally_hp = np.asarray(
            dyn.get("coarse_ally_hp")
            if dyn.get("coarse_ally_hp") is not None
            else np.zeros((1, s_len, 2), dtype=np.float32),
            dtype=np.float32,
        )
        if dyn.get("coarse_ally_hp") is None:
            coarse_ally_hp[..., 0] = 1.0

        episodic_tokens = np.asarray(
            dyn.get("episodic_tokens")
            if dyn.get("episodic_tokens") is not None
            else np.zeros((1, 16, 16), dtype=np.float32),
            dtype=np.float32,
        )
        episodic_mask = np.asarray(
            dyn.get("episodic_mask")
            if dyn.get("episodic_mask") is not None
            else np.zeros((1, 16), dtype=bool),
            dtype=bool,
        )
        recent_summary = np.asarray(
            dyn.get("recent_summary")
            if dyn.get("recent_summary") is not None
            else np.zeros((1, 8), dtype=np.float32),
            dtype=np.float32,
        )
        if dyn.get("recent_summary") is None:
            recent_summary[0, 7] = 1.0

        has_crates = bool(
            dyn.get("has_stage_crates")
            or any(
                self.mechanics_registry.is_route_obstacle(d)
                for d in devices
                if isinstance(d, Mapping)
            )
            or any(
                self.mechanics_registry.is_route_obstacle({"id": str(t)})
                for t in (st_obj.get("stage_tokens") or ())
            )
        )

        v8_stage_vec = enemy_sum.v8_stage_vec_18[None, :].copy()
        v9_stage_vec = np.zeros((1, 12), dtype=np.float32)
        v9_stage_vec[0, :8] = enemy_sum.summary_15[:8]
        v9_stage_vec[0, 8:12] = np.asarray(enemy_sum.v9_stage_flags_4, dtype=np.float32)

        v11_out: dict[str, np.ndarray] = {
            "cells": cells_45,
            "cell_mask": np.ones((1, c_len), dtype=bool),
            "roster": roster_269,
            "roster_mask": roster_mask,
            "squad_position": squad_position,
            "state": state_21,
            "pair": pair_10,
            "legal": legal_1d[None, :],
            "grid_index": grid_index,
            "cell_rc": cell_rc,
            "ray_neighbors": ray,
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
            "has_stage_crates": np.asarray([has_crates], dtype=bool),
            "action_type": np.full((1,), -1, dtype=np.int64),
            "chosen_slot": np.full((1,), -1, dtype=np.int64),
            # 供无偏差回退 v10_4 的精确辅助切片（不增加冗余计算）
            "_compat_state_36": state_36,
            "_compat_v8_mech": roster_v8_mech,
            "_compat_v8_matchup": roster_v8_matchup,
            "_compat_v9_slot": roster_v9_slot,
            "_compat_v8_cell_extras": pack_v8_cell_extras_from_v11(
                cell_mech_32[0], tile_keys_grid=geom.tile_keys_grid, rows=rows, cols=cols
            )[None, :, :],
            "_compat_v9_cell_extras": v9_cell_14[None, :, :],
        }
        if str(output_format).lower() == "v10_4":
            return self.to_v10_4_compat(v11_out)
        # 返回纯 v11 契约张量（剔除内部 _compat_ 键）
        return {k: v for k, v in v11_out.items() if not k.startswith("_compat_")}

    @staticmethod
    def to_v10_4_compat(v11_tensors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """将 ``v11`` 统一特征包无偏差转换回现役 38 路 ``retrain_v10_4_int8.onnx`` 契约。"""
        out: dict[str, np.ndarray] = {}
        cells = v11_tensors["cells"]
        out["cells"] = np.ascontiguousarray(cells[..., :V10_4_CELL_DIM])
        out["cell_mask"] = v11_tensors["cell_mask"]
        out["roster"] = np.ascontiguousarray(v11_tensors["roster"][..., :V10_4_ROSTER_DIM])
        out["roster_mask"] = v11_tensors["roster_mask"]
        out["squad_position"] = v11_tensors["squad_position"]

        if "_compat_state_36" in v11_tensors:
            out["state"] = v11_tensors["_compat_state_36"]
        else:
            s21 = v11_tensors["state"]
            s36 = np.zeros((s21.shape[0], STATE36_COMPAT_DIM), dtype=np.float32)
            s36[:, STATE36_ACTIVE_COLS] = s21[:, :STATE36_COMPACT_DIM]
            out["state"] = s36

        out["pair"] = v11_tensors["pair"]
        out["legal"] = v11_tensors["legal"]
        out["grid_index"] = v11_tensors["grid_index"]
        out["cell_rc"] = v11_tensors["cell_rc"]
        out["ray_neighbors"] = v11_tensors["ray_neighbors"]
        out["slot_cell"] = v11_tensors["slot_cell"]
        out["slot_dir"] = v11_tensors["slot_dir"]
        out["deploy_recency"] = v11_tensors["deploy_recency"]
        out["roster_ids"] = v11_tensors["roster_ids"]
        out["roster_range_id"] = v11_tensors["roster_range_id"]
        out["chirality"] = v11_tensors["chirality"]
        out["dyn_state"] = v11_tensors["dyn_state"]
        out["slot_dyn"] = v11_tensors["slot_dyn"]
        out["roster_loadout"] = np.ascontiguousarray(
            v11_tensors["roster_loadout"][..., :V10_4_LOADOUT_DIM]
        )
        out["roster_skill_range_id"] = v11_tensors["roster_skill_range_id"]
        out["roster_combat_flags"] = v11_tensors["roster_combat_flags"]

        b_sz = cells.shape[0]
        c_len = cells.shape[1]
        s_len = v11_tensors["roster"].shape[1]
        if "_compat_v8_cell_extras" in v11_tensors:
            out["v8_cell_extras"] = v11_tensors["_compat_v8_cell_extras"]
        else:
            c32 = v11_tensors["cell_mech_extras"]
            out["v8_cell_extras"] = np.stack(
                [pack_v8_cell_extras_from_v11(c32[b]) for b in range(b_sz)], axis=0
            )
        out["v8_stage_vec"] = v11_tensors["v8_stage_vec"]

        rmm = v11_tensors["roster_mech_matchup"]
        out["roster_v8_mech"] = (
            v11_tensors["_compat_v8_mech"]
            if "_compat_v8_mech" in v11_tensors
            else np.ascontiguousarray(rmm[..., :16])
        )
        out["roster_v8_matchup"] = (
            v11_tensors["_compat_v8_matchup"]
            if "_compat_v8_matchup" in v11_tensors
            else np.ascontiguousarray(rmm[..., 28:42])
        )
        if "_compat_v9_cell_extras" in v11_tensors:
            out["v9_cell_extras"] = v11_tensors["_compat_v9_cell_extras"]
        else:
            c32 = v11_tensors["cell_mech_extras"]
            v9_c = np.zeros((b_sz, c_len, 14), dtype=np.float32)
            v9_c[..., 0] = c32[..., 26]
            v9_c[..., 3] = c32[..., 27]
            v9_c[..., 6] = c32[..., 28]
            v9_c[..., 7] = c32[..., 29]
            v9_c[..., 10] = c32[..., 30]
            v9_c[..., 11] = c32[..., 31]
            out["v9_cell_extras"] = v9_c

        out["v9_stage_vec"] = v11_tensors["v9_stage_vec"]
        if "_compat_v9_slot" in v11_tensors:
            out["roster_v9_slot"] = v11_tensors["_compat_v9_slot"]
        else:
            v9_s = np.zeros((b_sz, s_len, 36), dtype=np.float32)
            sel = (0, 18, 19, 24, 25, 26, 27, 28, 29, 33)
            for j, s_idx in enumerate(sel):
                v9_s[..., s_idx] = rmm[..., 54 + j]
            out["roster_v9_slot"] = v9_s

        out["coarse_vis_grid"] = v11_tensors["coarse_vis_grid"]
        out["coarse_ally_hp"] = v11_tensors["coarse_ally_hp"]
        out["ally_skill_active"] = v11_tensors["ally_skill_active"]
        out["episodic_tokens"] = v11_tensors["episodic_tokens"]
        out["episodic_mask"] = v11_tensors["episodic_mask"]
        out["recent_summary"] = v11_tensors["recent_summary"]
        out["has_stage_crates"] = v11_tensors["has_stage_crates"]
        out["action_type"] = v11_tensors["action_type"]
        out["chosen_slot"] = v11_tensors["chosen_slot"]
        return out
