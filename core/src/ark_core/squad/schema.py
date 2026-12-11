"""schema：M2 关卡自适应配队器 ``SquadBuilder v1`` 统一输入输出契约与名册展开适配器。

严格约束：
- 仅使用 Python 标准库 + NumPy + ``ark_core.features`` + ``ark_core.stage45.ref_pack``；
- 严禁导入 ``torch`` / ``transformers`` / ``pyarrow`` /
  ``polars`` / ``bridge`` / ``MaaCore`` / ``cv2``。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ark_core.features import (
    PLAY_PROFESSIONS,
    TEXT_SEM_DIM,
    OperatorLoadoutStats,
    RosterSlotRequest,
    StageEnemySummary,
    StageGeometryPrior,
    UnifiedFeatureBuilder,
)
from ark_core.stage45.ref_pack import NormalizedRosterOp

SQUAD_SCHEMA_VERSION = "squad_builder/1.0"
MAX_SQUAD_SLOTS = 12

# StageSquadProfile 拼接向量维度：
# stage_opts_6 (6) + stage_global_prior_16 (16) + enemy_summary_15 (15)
# + v8_stage_vec_18 (18) + v9_stage_flags_4 (4)
# + stage_text_64 (64) + enemy_text_64 (64) + stage_extra_5 (5) = 192
STAGE_PROFILE_DIM = 192

# SquadCandidateLoadout 拼接向量维度：
# loadout_368 (368) + z_sub_64 (64) + role_probs_16 (16) + combat_flags_6 (6)
# + pen_def_3 (3) + pen_res_3 (3) + meta_6 (6) = 466
CANDIDATE_LOADOUT_DIM = 466

DIVERSITY_ROLE_NAMES: tuple[str, ...] = (
    "阻挡",
    "产费",
    "对空",
    "法伤",
    "物伤",
    "治疗",
    "反隐",
    "机制对策",
)

# 与 Arkpedia / stage_table 职业禁选位掩码对齐
PROFESSION_BITS: dict[str, int] = {
    "PIONEER": 1,
    "WARRIOR": 2,
    "TANK": 4,
    "SNIPER": 8,
    "CASTER": 16,
    "MEDIC": 32,
    "SUPPORT": 64,
    "SPECIAL": 128,
}

_ANTI_STEALTH_KEYWORDS: tuple[str, ...] = (
    "隐匿",
    "反隐",
    "侦测",
    "显形",
    "失去隐匿",
    "取消隐匿",
)


def _phase_to_int(raw: Any) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    s = str(raw or "").strip().upper()
    if s.startswith("PHASE_"):
        try:
            return int(s[6:])
        except ValueError:
            return 0
    try:
        return int(s)
    except ValueError:
        return 0


def default_fallback_skill_level(elite: int) -> int:
    """当 ``NormalizedRosterOp.skill_level is None`` 时的统一兜底等级（严禁伪造专精）。"""
    return min(7, 4 if int(elite) == 0 else 7)


def resolve_effective_skill_level(elite: int, skill_level: int | None) -> int:
    """将玩家技能等级规整到当前精英化阶段合法上限内（精0<=4, 精1<=7, 精2<=10）。"""
    el = max(0, int(elite))
    cap = 4 if el == 0 else (7 if el == 1 else 10)
    if skill_level is None or int(skill_level) <= 0:
        return default_fallback_skill_level(el)
    return min(cap, max(1, int(skill_level)))


@dataclass(frozen=True)
class StageSquadProfile:
    """单关配队需求输入画像（纯 NumPy 特征，零泄漏）。"""

    stage_id: str
    stage_code: str = ""
    stage_max_slot: int = MAX_SQUAD_SLOTS
    unit_limit: int = 8
    stage_opts_6: np.ndarray = field(
        default_factory=lambda: np.zeros((6,), dtype=np.float32)
    )
    stage_global_prior_16: np.ndarray = field(
        default_factory=lambda: np.zeros((16,), dtype=np.float32)
    )
    enemy_summary_15: np.ndarray = field(
        default_factory=lambda: np.zeros((15,), dtype=np.float32)
    )
    v8_stage_vec_18: np.ndarray = field(
        default_factory=lambda: np.zeros((18,), dtype=np.float32)
    )
    v9_stage_flags_4: np.ndarray = field(
        default_factory=lambda: np.zeros((4,), dtype=np.float32)
    )
    stage_text_64: np.ndarray = field(
        default_factory=lambda: np.zeros((TEXT_SEM_DIM,), dtype=np.float32)
    )
    enemy_text_64: np.ndarray = field(
        default_factory=lambda: np.zeros((TEXT_SEM_DIM,), dtype=np.float32)
    )
    stage_extra_5: np.ndarray = field(
        default_factory=lambda: np.zeros((5,), dtype=np.float32)
    )
    excluded_char_ids: tuple[str, ...] = ()
    excluded_profession_mask: int = 0
    has_stealth: bool = False
    has_air: bool = False
    has_cold_or_stun: bool = False
    has_explode_or_elem: bool = False
    has_unblockable: bool = False
    melee_tiles: int = 0
    ranged_tiles: int = 0
    both_tiles: int = 0

    @property
    def effective_max_slots(self) -> int:
        return max(1, min(MAX_SQUAD_SLOTS, int(self.stage_max_slot)))

    @property
    def stage_profile_vec(self) -> np.ndarray:
        """拼接为模型输入定长向量 ``[STAGE_PROFILE_DIM]`` (192 维)。"""
        vec = np.concatenate(
            (
                np.asarray(self.stage_opts_6, dtype=np.float32).reshape(6),
                np.asarray(self.stage_global_prior_16, dtype=np.float32).reshape(16),
                np.asarray(self.enemy_summary_15, dtype=np.float32).reshape(15),
                np.asarray(self.v8_stage_vec_18, dtype=np.float32).reshape(18),
                np.asarray(self.v9_stage_flags_4, dtype=np.float32).reshape(4),
                np.asarray(self.stage_text_64, dtype=np.float32).reshape(TEXT_SEM_DIM),
                np.asarray(self.enemy_text_64, dtype=np.float32).reshape(TEXT_SEM_DIM),
                np.asarray(self.stage_extra_5, dtype=np.float32).reshape(5),
            ),
            axis=0,
        ).astype(np.float32)
        if vec.shape[0] != STAGE_PROFILE_DIM:
            raise ValueError(f"stage_profile_vec 维度异常: {vec.shape[0]} != {STAGE_PROFILE_DIM}")
        return vec


@dataclass(frozen=True)
class SquadCandidateLoadout:
    """单个干员合法配置候选（同干员不同技能/模组展开为多个互斥候选）。"""

    char_id: str
    name: str
    profession: str
    sub_profession: str
    position: str
    rarity_tier: int
    elite: int
    level: int
    potential: int
    trust: float
    skill_index: int
    skill_id: str
    skill_level: int
    module_id: str
    module_stage: int
    is_support: bool
    cost: float
    block_cnt: float
    can_anti_stealth: bool
    loadout_vec: np.ndarray  # [CANDIDATE_LOADOUT_DIM] = [466]
    role_probs_16: np.ndarray  # [16]
    combat_flags_6: np.ndarray  # [6]
    damage_type_5: np.ndarray  # [5]
    identity: str = ""

    def __post_init__(self) -> None:
        if not self.identity:
            object.__setattr__(self, "identity", self.char_id)


@dataclass(frozen=True)
class SquadMemberChoice:
    """配队器选出的单名成员及其配置与诊断打分。"""

    char_id: str
    name: str
    skill_index: int
    skill_id: str
    skill_level: int
    module_id: str
    module_stage: int
    is_support: bool
    role_score: float
    predicted_compatibility: float
    elite: int = 2
    level: int = 90
    potential: int = 1
    trust: float = 100.0


@dataclass(frozen=True)
class SquadRecommendation:
    """``SquadBuilderRunner`` 完整输出契约。"""

    stage_id: str
    selected_members: tuple[SquadMemberChoice, ...]
    diversity_coverage: dict[str, float]
    predicted_tolerance_score: float
    candidate_count: int
    stopped_by_model: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SQUAD_SCHEMA_VERSION,
            "stage_id": self.stage_id,
            "candidate_count": self.candidate_count,
            "predicted_tolerance_score": float(self.predicted_tolerance_score),
            "stopped_by_model": bool(self.stopped_by_model),
            "diversity_coverage": {k: float(v) for k, v in self.diversity_coverage.items()},
            "selected_members": [
                {
                    "char_id": m.char_id,
                    "name": m.name,
                    "skill_index": m.skill_index,
                    "skill_id": m.skill_id,
                    "skill_level": m.skill_level,
                    "module_id": m.module_id,
                    "module_stage": m.module_stage,
                    "is_support": m.is_support,
                    "role_score": float(m.role_score),
                    "predicted_compatibility": float(m.predicted_compatibility),
                    "elite": m.elite,
                    "level": m.level,
                    "potential": m.potential,
                    "trust": m.trust,
                }
                for m in self.selected_members
            ],
        }


def build_candidate_feature_vector(
    op_vec: Mapping[str, Any],
    *,
    is_support: bool = False,
) -> np.ndarray:
    """从 ``UnifiedFeatureBuilder.get_operator_v11_vectors`` 构建 466 维候选向量。"""
    stats: OperatorLoadoutStats = op_vec["stats"]
    loadout_368 = np.asarray(op_vec["loadout_368"], dtype=np.float32).reshape(368)
    z_sub_64 = np.asarray(op_vec["z_sub_64"], dtype=np.float32).reshape(64)
    role_probs_16 = np.asarray(op_vec["role_probs_16"], dtype=np.float32).reshape(16)
    combat_flags_6 = np.asarray(stats.combat_flags_6, dtype=np.float32).reshape(6)
    pen_def_3 = (
        np.log1p(np.maximum(0.0, np.asarray(stats.penetration_curve_def, dtype=np.float32)))
        / 10.0
    ).reshape(3)
    pen_res_3 = (
        np.log1p(np.maximum(0.0, np.asarray(stats.penetration_curve_res, dtype=np.float32)))
        / 10.0
    ).reshape(3)

    cost_v = float(stats.stats.get("cost", 15.0))
    blk_v = float(stats.stats.get("blockCnt", 1.0))
    pos = str(stats.position or "").upper()
    meta_6 = np.asarray(
        [
            1.0 if is_support else 0.0,
            float(np.clip(cost_v / 35.0, 0.0, 2.0)),
            float(np.clip(blk_v / 4.0, 0.0, 2.0)),
            1.0 if pos == "MELEE" else 0.0,
            1.0 if pos == "RANGED" else 0.0,
            float(np.clip(float(stats.rarity_tier) / 6.0, 0.0, 1.5)),
        ],
        dtype=np.float32,
    )
    vec = np.concatenate(
        (loadout_368, z_sub_64, role_probs_16, combat_flags_6, pen_def_3, pen_res_3, meta_6),
        axis=0,
    ).astype(np.float32)
    if vec.shape[0] != CANDIDATE_LOADOUT_DIM:
        raise ValueError(
            f"candidate loadout_vec 维度异常: {vec.shape[0]} != {CANDIDATE_LOADOUT_DIM}"
        )
    return vec


def build_stage_squad_profile(
    builder: UnifiedFeatureBuilder,
    stage_id: str,
    *,
    stage_max_slot: int | None = None,
    unit_limit: int | None = None,
    excluded_char_ids: Iterable[str] = (),
    excluded_profession_mask: int = 0,
    enemy_keys: Sequence[str] = (),
) -> StageSquadProfile:
    """使用 M1 ``UnifiedFeatureBuilder`` 构造关卡配队输入画像 ``StageSquadProfile``。"""
    resolved_sid = builder.resolve_stage_id(stage_id) or stage_id
    st_obj = builder.stages_by_id.get(resolved_sid) or {}
    st_tbl = builder.stage_table.get(resolved_sid) or {}
    geom: StageGeometryPrior | None = builder.get_stage_geometry(resolved_sid)

    if geom is None:
        geom = StageGeometryPrior(
            stage_id=resolved_sid,
            rows=8,
            cols=12,
            tile_keys_grid=(),
            walkable_grid=np.ones((8, 12), dtype=bool),
            build_grid=np.full((96,), 3, dtype=np.int32),
            legal_cells=np.ones((96,), dtype=bool),
            highland_cells=frozenset(),
            route_must_pass=np.zeros((96,), dtype=np.float32),
            critical_chokepoint_score=np.zeros((96,), dtype=np.float32),
            highland_coverage_prior=np.zeros((96,), dtype=np.float32),
            highland_route_intersection=np.zeros((96,), dtype=np.float32),
            static_cells_37=np.zeros((96, 37), dtype=np.float32),
            static_cells_45=np.zeros((96, 45), dtype=np.float32),
            stage_opts_6=np.asarray(
                [10.0 / 30.0, 1.0, 1.0, 8.0 / 12.0, 0.0, 0.0], dtype=np.float32
            ),
            stage_global_prior_16=np.zeros((16,), dtype=np.float32),
        )

    enemy_sum: StageEnemySummary = builder.summarize_stage_enemies(
        resolved_sid,
        enemy_keys=enemy_keys,
    )

    stage_text_64 = builder.text_pack.lookup_stage(resolved_sid).astype(np.float32)
    e_vecs: list[np.ndarray] = []
    for eid in enemy_sum.enemy_ids:
        ev = builder.text_pack.lookup_enemy(eid)
        if float(np.abs(ev).sum()) > 0.0:
            e_vecs.append(ev)
    if e_vecs:
        enemy_text_64 = np.mean(np.stack(e_vecs, axis=0), axis=0).astype(np.float32)
    else:
        enemy_text_64 = np.zeros((TEXT_SEM_DIM,), dtype=np.float32)

    opts_obj = st_obj.get("options")
    raw_opts: Mapping[str, Any] = opts_obj if isinstance(opts_obj, Mapping) else {}
    tbl_opts_obj = st_tbl.get("options")
    raw_tbl_opts: Mapping[str, Any] = tbl_opts_obj if isinstance(tbl_opts_obj, Mapping) else {}
    inferred_unit_lim = int(
        unit_limit
        if unit_limit is not None
        else (
            raw_opts.get("characterLimit")
            or raw_tbl_opts.get("characterLimit")
            or st_obj.get("opt_character_limit")
            or 8
        )
    )
    inferred_max_slot = int(
        stage_max_slot
        if stage_max_slot is not None
        else (st_obj.get("squad_limit") or MAX_SQUAD_SLOTS)
    )
    inferred_max_slot = max(1, min(MAX_SQUAD_SLOTS, inferred_max_slot))

    melee_tiles = int(np.sum(geom.build_grid == 1))
    ranged_tiles = int(np.sum(geom.build_grid == 2))
    both_tiles = int(np.sum(geom.build_grid == 3))
    stage_extra_5 = np.asarray(
        [
            float(inferred_max_slot) / float(MAX_SQUAD_SLOTS),
            float(np.clip(inferred_unit_lim / float(MAX_SQUAD_SLOTS), 0.0, 2.0)),
            math.log1p(melee_tiles) / 4.0,
            math.log1p(ranged_tiles) / 4.0,
            math.log1p(both_tiles) / 4.0,
        ],
        dtype=np.float32,
    )

    return StageSquadProfile(
        stage_id=resolved_sid,
        stage_code=str(st_obj.get("code") or st_tbl.get("code") or ""),
        stage_max_slot=inferred_max_slot,
        unit_limit=max(1, inferred_unit_lim),
        stage_opts_6=geom.stage_opts_6.astype(np.float32),
        stage_global_prior_16=geom.stage_global_prior_16.astype(np.float32),
        enemy_summary_15=enemy_sum.summary_15.astype(np.float32),
        v8_stage_vec_18=enemy_sum.v8_stage_vec_18.astype(np.float32),
        v9_stage_flags_4=np.asarray(enemy_sum.v9_stage_flags_4, dtype=np.float32),
        stage_text_64=stage_text_64,
        enemy_text_64=enemy_text_64,
        stage_extra_5=stage_extra_5,
        excluded_char_ids=tuple(str(x) for x in excluded_char_ids if str(x)),
        excluded_profession_mask=int(excluded_profession_mask),
        has_stealth=bool(enemy_sum.has_stealth),
        has_air=bool(enemy_sum.has_air),
        has_cold_or_stun=bool(enemy_sum.has_cold_or_stun),
        has_explode_or_elem=bool(enemy_sum.has_explode_or_elem),
        has_unblockable=bool(enemy_sum.has_unblockable),
        melee_tiles=melee_tiles,
        ranged_tiles=ranged_tiles,
        both_tiles=both_tiles,
    )


def _extract_non_original_modules(
    builder: UnifiedFeatureBuilder,
    char_id: str,
) -> list[tuple[str, int]]:
    char_equip = builder.uniequip_table.get("charEquip") or {}
    equip_dict = builder.uniequip_table.get("equipDict") or {}
    raw_ids = char_equip.get(char_id) or ()
    out: list[tuple[str, int]] = []
    for mid in raw_ids:
        mid_s = str(mid or "").strip()
        if not mid_s:
            continue
        eq = equip_dict.get(mid_s) or {}
        if str(eq.get("typeName1") or "").upper() == "ORIGINAL":
            continue
        be = builder.battle_equip_table.get(mid_s) or {}
        phases = be.get("phases") or ()
        max_st = 1
        for ph in phases:
            if isinstance(ph, Mapping):
                max_st = max(max_st, int(ph.get("equipLevel") or 1))
        out.append((mid_s, min(3, max_st)))
    return out


def _is_profession_allowed(profession: str, excluded_mask: int) -> bool:
    if excluded_mask == 0:
        return True
    bit = PROFESSION_BITS.get(str(profession or "").upper(), 0)
    return (int(excluded_mask) & bit) == 0


def expand_roster_to_candidates(
    roster: Sequence[NormalizedRosterOp] | Mapping[str, NormalizedRosterOp],
    builder: UnifiedFeatureBuilder,
    *,
    support_roster: Sequence[NormalizedRosterOp] | Mapping[str, NormalizedRosterOp] | None = None,
    stage_profile: StageSquadProfile | None = None,
    available_modules: Mapping[str, Mapping[str, int]] | None = None,
    include_no_module: bool = True,
    expand_all_modules: bool = True,
    trust_default: float = 100.0,
) -> list[SquadCandidateLoadout]:
    """将 ``NormalizedRosterOp`` 展开为合法 ``(skill_index, module_id, module_stage)`` 候选池。

    遵循 SPEC §2.1 诚实与展开约束：
    - 当 ``op.skill_level is None`` 时统一兜底 ``min(7, 4 if elite == 0 else 7)``（严禁伪造专精）；
    - ``elite < 2`` 绝不展开模组；
    - ``elite >= 2`` 时按官方 ``uniequip_table``（过滤 ``ORIGINAL``）展开合法模组配置。
    """
    excluded_ids = set(stage_profile.excluded_char_ids) if stage_profile is not None else set()
    excl_mask = stage_profile.excluded_profession_mask if stage_profile is not None else 0

    can_melee = True
    can_ranged = True
    if stage_profile is not None and (
        stage_profile.melee_tiles + stage_profile.ranged_tiles + stage_profile.both_tiles
    ) > 0:
        can_melee = (stage_profile.melee_tiles + stage_profile.both_tiles) > 0
        can_ranged = (stage_profile.ranged_tiles + stage_profile.both_tiles) > 0

    def _to_list(
        src: Sequence[NormalizedRosterOp] | Mapping[str, NormalizedRosterOp] | None,
    ) -> list[NormalizedRosterOp]:
        if src is None:
            return []
        if isinstance(src, Mapping):
            return list(src.values())
        return list(src)

    entries: list[tuple[NormalizedRosterOp, bool]] = [
        (op, False) for op in _to_list(roster)
    ] + [(op, True) for op in _to_list(support_roster)]

    out: list[SquadCandidateLoadout] = []
    seen_keys: set[tuple[str, int, str, int, bool]] = set()

    for op, is_sup in entries:
        cid = builder.resolve_char_id(op.char_id) or builder.resolve_char_id(op.name)
        if not cid or cid in excluded_ids:
            continue
        c_entry = builder.character_table.get(cid)
        if not isinstance(c_entry, Mapping):
            continue
        prof = str(c_entry.get("profession") or "").upper()
        if prof not in PLAY_PROFESSIONS:
            continue
        if not _is_profession_allowed(prof, excl_mask):
            continue
        pos = str(c_entry.get("position") or "MELEE").upper()
        if pos == "MELEE" and not can_melee:
            continue
        if pos == "RANGED" and not can_ranged:
            continue

        phases = [ph for ph in (c_entry.get("phases") or ()) if isinstance(ph, Mapping)]
        eff_elite = min(max(0, int(op.elite)), max(0, len(phases) - 1)) if phases else 0
        max_lvl = 1
        if phases:
            kfs = phases[eff_elite].get("attributesKeyFrames") or ()
            if kfs and isinstance(kfs[-1], Mapping):
                max_lvl = max(1, int(kfs[-1].get("level") or 1))
        eff_level = min(max(1, int(op.level)), max_lvl)
        eff_skill_lvl = resolve_effective_skill_level(eff_elite, op.skill_level)
        eff_pot = max(1, int(op.potential))

        # 1. 按当前精英化与等级展开合法已解锁技能
        unlocked_skills: list[tuple[int, str]] = []
        for idx, sk in enumerate(c_entry.get("skills") or (), start=1):
            if not isinstance(sk, Mapping):
                continue
            sk_id = str(sk.get("skillId") or "")
            if not sk_id:
                continue
            cond = sk.get("unlockCondition") or {}
            if isinstance(cond, Mapping):
                req_el = _phase_to_int(cond.get("phase", 0))
                req_lv = int(cond.get("level") or 1)
                if eff_elite < req_el or (eff_elite == req_el and eff_level < req_lv):
                    continue
            unlocked_skills.append((idx, sk_id))
        if not unlocked_skills:
            unlocked_skills = [(0, "")]

        # 2. 模组展开：elite < 2 严禁展开模组
        mod_variants: list[tuple[str, int]] = []
        if eff_elite >= 2:
            if available_modules is not None and cid in available_modules:
                equip_dict = builder.uniequip_table.get("equipDict") or {}
                for mid, mst in sorted(available_modules[cid].items()):
                    mid_s = str(mid or "").strip()
                    if not mid_s or int(mst) <= 0:
                        continue
                    eq_type = str((equip_dict.get(mid_s) or {}).get("typeName1") or "").upper()
                    if eq_type == "ORIGINAL":
                        continue
                    mod_variants.append((mid_s, min(3, max(1, int(mst)))))
            elif expand_all_modules:
                mod_variants.extend(_extract_non_original_modules(builder, cid))
        if include_no_module or not mod_variants:
            if ("", 0) not in mod_variants:
                mod_variants.insert(0, ("", 0))

        for sk_idx, sk_id in unlocked_skills:
            for mod_id, mod_stage in mod_variants:
                dedup_k = (cid, sk_idx, mod_id, mod_stage, is_sup)
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)

                req = RosterSlotRequest(
                    char_id=cid,
                    elite=eff_elite,
                    level=eff_level,
                    skill_index=sk_idx,
                    skill_level=eff_skill_lvl,
                    module_id=mod_id,
                    module_stage=mod_stage,
                    trust=trust_default,
                    potential=eff_pot,
                    is_support=is_sup,
                )
                op_vec = builder.get_operator_v11_vectors(req)
                stats: OperatorLoadoutStats = op_vec["stats"]
                loadout_vec = build_candidate_feature_vector(op_vec, is_support=is_sup)
                clean_txt = stats.clean_description_text
                can_anti_stealth = any(kw in clean_txt for kw in _ANTI_STEALTH_KEYWORDS)

                out.append(
                    SquadCandidateLoadout(
                        char_id=cid,
                        name=stats.name,
                        profession=stats.profession,
                        sub_profession=stats.sub_profession,
                        position=stats.position,
                        rarity_tier=stats.rarity_tier,
                        elite=stats.elite,
                        level=stats.level,
                        potential=stats.potential,
                        trust=stats.trust,
                        skill_index=stats.skill_index,
                        skill_id=sk_id or stats.skill_id,
                        skill_level=stats.skill_level,
                        module_id=mod_id,
                        module_stage=mod_stage,
                        is_support=is_sup,
                        cost=float(stats.stats.get("cost", 15.0)),
                        block_cnt=float(stats.stats.get("blockCnt", 1.0)),
                        can_anti_stealth=can_anti_stealth,
                        loadout_vec=loadout_vec,
                        role_probs_16=np.asarray(op_vec["role_probs_16"], dtype=np.float32).copy(),
                        combat_flags_6=stats.combat_flags_6.copy(),
                        damage_type_5=stats.damage_type_5.copy(),
                        identity=cid,
                    )
                )

    return out


def compute_diversity_coverage(
    selected: Sequence[SquadCandidateLoadout],
    stage_profile: StageSquadProfile | None = None,
) -> dict[str, float]:
    """计算所选阵容的 8 维职能覆盖诊断（阻挡/产费/对空/法伤/物伤/治疗/反隐/机制对策）。"""
    if not selected:
        return {name: 0.0 for name in DIVERSITY_ROLE_NAMES}

    blocker_score = 0.0
    dp_score = 0.0
    air_score = 0.0
    arts_score = 0.0
    phys_score = 0.0
    heal_score = 0.0
    anti_stealth_score = 0.0
    mech_score = 0.0

    for c in selected:
        rp = c.role_probs_16
        cf = c.combat_flags_6
        dt = c.damage_type_5

        # 阻挡：地面且 block_cnt >= 2 或 role_probs[0]
        if c.position == "MELEE" and c.block_cnt >= 2.0:
            blocker_score += 0.55
        elif rp[0] > 0.4:
            blocker_score += 0.45 * float(rp[0])

        # 产费
        if c.profession == "PIONEER" or rp[1] > 0.45:
            dp_score += max(0.55 if c.profession == "PIONEER" else 0.0, float(rp[1]) * 0.6)

        # 对空
        if cf[1] > 0.5 or cf[2] > 0.5 or rp[3] > 0.45:
            air_score += 0.5 if (c.profession == "SNIPER" or cf[1] > 0.5) else 0.35

        # 法伤（含真伤）
        if dt[1] > 0.5 or dt[2] > 0.5 or rp[4] > 0.45:
            arts_score += 0.55 if (dt[1] > 0.5 or dt[2] > 0.5) else 0.35

        # 物伤
        if dt[0] > 0.5 and c.profession in ("SNIPER", "WARRIOR", "SPECIAL", "PIONEER"):
            phys_score += 0.5

        # 治疗
        if dt[4] > 0.5 or rp[5] > 0.45 or rp[6] > 0.45:
            heal_score += 0.6 if c.profession == "MEDIC" else 0.4

        # 反隐
        if c.can_anti_stealth:
            anti_stealth_score += 1.0

        # 机制对策（快活/庇护/脆弱/沉默/硬控/推拉/元素）
        mech_bits = max(
            float(rp[2]),
            float(rp[7]),
            float(rp[8]),
            float(rp[10]),
            float(rp[11]),
            float(rp[12]),
            float(rp[15]),
        )
        if mech_bits > 0.4:
            mech_score += 0.45 * mech_bits

    has_stealth = stage_profile.has_stealth if stage_profile is not None else False
    has_air = stage_profile.has_air if stage_profile is not None else False

    air_val = air_score if has_air else max(air_score, 0.5 if air_score > 0 else 0.0)
    anti_stl_val = anti_stealth_score if has_stealth else max(anti_stealth_score, 1.0)
    return {
        "阻挡": float(min(1.0, blocker_score)),
        "产费": float(min(1.0, dp_score)),
        "对空": float(min(1.0, air_val)),
        "法伤": float(min(1.0, arts_score)),
        "物伤": float(min(1.0, phys_score)),
        "治疗": float(min(1.0, heal_score)),
        "反隐": float(min(1.0, anti_stl_val)),
        "机制对策": float(min(1.0, mech_score)),
    }


__all__ = [
    "CANDIDATE_LOADOUT_DIM",
    "DIVERSITY_ROLE_NAMES",
    "MAX_SQUAD_SLOTS",
    "PROFESSION_BITS",
    "SQUAD_SCHEMA_VERSION",
    "STAGE_PROFILE_DIM",
    "SquadCandidateLoadout",
    "SquadMemberChoice",
    "SquadRecommendation",
    "StageSquadProfile",
    "build_candidate_feature_vector",
    "build_stage_squad_profile",
    "compute_diversity_coverage",
    "default_fallback_skill_level",
    "expand_roster_to_candidates",
    "resolve_effective_skill_level",
]
