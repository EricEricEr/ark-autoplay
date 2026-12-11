"""operator_stats：M1 官方解包表精确干员面板、技能周期、破甲曲线与伤害锚点（纯标准库 + NumPy）。

严禁导入 torch / transformers / pyarrow / polars / bridge / MaaCore / cv2。
所有公式与常量均作为客户端与私有训练端的单一真源（Single Source of Truth）。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---- 技力回复单一真源接敌常量（SPEC §1.3） ----
SP_AUTO_RATE: float = 1.0
SP_ATTACK_CONTACT_FACTOR: float = 0.75
SP_TAKEN_HIT_RATE_HZ: float = 0.50

# ---- 攻击范围统一网格边界（覆盖官方 75 种范围：row ∈ [-3,3], col ∈ [-3,6]） ----
RANGE_ROW_MIN = -3
RANGE_ROW_MAX = 3
RANGE_COL_MIN = -3
RANGE_COL_MAX = 6
RANGE_COORDS: tuple[tuple[int, int], ...] = tuple(
    (r, c)
    for r in range(RANGE_ROW_MIN, RANGE_ROW_MAX + 1)
    for c in range(RANGE_COL_MIN, RANGE_COL_MAX + 1)
)
RANGE_GRID_DIM = len(RANGE_COORDS)  # 70

PLAY_PROFESSIONS: tuple[str, ...] = (
    "PIONEER",
    "WARRIOR",
    "TANK",
    "SNIPER",
    "CASTER",
    "MEDIC",
    "SUPPORT",
    "SPECIAL",
)

# 与官方 character_table.json 2.7.91 对齐的标准 72 个子职业（保证跨环境固定 205/265 维对齐）
DEFAULT_SUB_PROFESSIONS: tuple[str, ...] = (
    "agent",
    "alchemist",
    "aoesniper",
    "artsfghter",
    "artsprotector",
    "bard",
    "bearer",
    "blastcaster",
    "blessing",
    "bombarder",
    "centurion",
    "chain",
    "chainhealer",
    "charger",
    "closerange",
    "corecaster",
    "counsellor",
    "craftsman",
    "crusher",
    "dollkeeper",
    "duelist",
    "executor",
    "fastshot",
    "fearless",
    "fighter",
    "fortress",
    "funnel",
    "geek",
    "guardian",
    "hammer",
    "healer",
    "hookmaster",
    "hunter",
    "incantationmedic",
    "instructor",
    "librator",
    "longrange",
    "loopshooter",
    "lord",
    "mercenary",
    "merchant",
    "musha",
    "mystic",
    "phalanx",
    "physician",
    "pioneer",
    "primcaster",
    "primguard",
    "primprotector",
    "protector",
    "pusher",
    "reaper",
    "reaperrange",
    "ringhealer",
    "ritualist",
    "shotprotector",
    "siegesniper",
    "skybreaker",
    "skywalker",
    "slower",
    "soulcaster",
    "splashcaster",
    "stalker",
    "summoner",
    "supportiveranger",
    "sword",
    "tactician",
    "traper",
    "underminer",
    "unyield",
    "wandermedic",
    "watchman",
)

OP_STAT_KEYS: tuple[str, ...] = (
    "maxHp",
    "atk",
    "def",
    "magicResistance",
    "cost",
    "blockCnt",
    "baseAttackTime",
    "attackSpeed",
    "respawnTime",
)

# 与 core/configs/data.yaml featvec.op_stat_scales 单一真源对齐
DEFAULT_OP_STAT_SCALES: dict[str, float] = {
    "maxHp": 3000.0,
    "atk": 800.0,
    "def": 600.0,
    "magicResistance": 30.0,
    "cost": 25.0,
    "blockCnt": 3.0,
    "baseAttackTime": 2.0,
    "attackSpeed": 100.0,
    "respawnTime": 70.0,
    "rarityTier": 6.0,
}

DEFAULT_SKILL_KEYWORDS: tuple[str, ...] = (
    "攻击",
    "防御",
    "生命",
    "治疗",
    "回复",
    "费用",
    "眩晕",
    "冻结",
    "睡眠",
    "减速",
    "束缚",
    "沉默",
    "浮空",
    "寒冷",
    "燃烧",
    "元素",
    "脆弱",
    "鼓舞",
    "庇护",
    "抵抗",
    "护盾",
    "迷彩",
    "隐匿",
    "闪避",
    "召唤",
    "阻挡",
    "溅射",
    "位移",
    "推力",
    "拉力",
)

MODULE_ATTR_MAP: dict[str, str] = {
    "max_hp": "maxHp",
    "atk": "atk",
    "def": "def",
    "magic_resistance": "magicResistance",
    "cost": "cost",
    "block_cnt": "blockCnt",
    "base_attack_time": "baseAttackTime",
    "attack_speed": "attackSpeed",
    "respawn_time": "respawnTime",
}

_POTENTIAL_ATTR_MAP: dict[str, str] = {
    "MAX_HP": "maxHp",
    "ATK": "atk",
    "DEF": "def",
    "MAGIC_RESISTANCE": "magicResistance",
    "COST": "cost",
    "BLOCK_CNT": "blockCnt",
    "BASE_ATTACK_TIME": "baseAttackTime",
    "ATTACK_SPEED": "attackSpeed",
    "RESPAWN_TIME": "respawnTime",
}

DAMAGE_TYPE_NAMES: tuple[str, ...] = ("phys", "arts", "true", "elem", "heal")
PENETRATION_DEF_ANCHORS: tuple[float, ...] = (0.0, 500.0, 1200.0)
PENETRATION_RES_ANCHORS: tuple[float, ...] = (0.0, 30.0, 60.0)

# 16 维通用战术职能标签（与 SPEC §1.5 对齐）
TACTICAL_ROLE_NAMES: tuple[str, ...] = (
    "地面阻挡",
    "产费先锋",
    "速切快活",
    "对空狙击",
    "群体法伤",
    "高台单奶",
    "群奶",
    "庇护减伤",
    "脆弱拐",
    "鼓舞拐",
    "沉默",
    "硬控晕冻",
    "推拉位移",
    "召唤物",
    "绝食自回",
    "元素损伤",
)

_DMG_TYPES_LEGACY: tuple[str, ...] = ("phys", "arts", "heal", "none")
_SKILL_TYPES_LEGACY: tuple[str, ...] = ("AUTO", "MANUAL", "PASSIVE", "NONE")
_SP_TYPE_IDX_LEGACY: dict[str, int] = {
    "INCREASE_WITH_TIME": 0,
    "INCREASE_WHEN_ATTACK": 1,
    "INCREASE_WHEN_TAKEN_DAMAGE": 2,
    "8": 3,
    "PASSIVE": 3,
}
_AIR_SKILL_KEYWORDS: tuple[str, ...] = ("空中", "飞行", "对空", "地面与空中")
_EXEMPT_SUBPROFS: frozenset[str] = frozenset(
    {"bearer", "traper", "summoner", "craftsman", "phalanx"}
)
_ZERO_BLOCK_SUBPROFS: frozenset[str] = frozenset({"bearer", "stalker", "traper"})

_RICH_TAG_RE = re.compile(r"<[^>]+>")


def clean_rich_text(raw: str | None) -> str:
    """清洗官方 XML / 富文本标记（`<@ba.*>`、`<$ba.*>`、`</>`），保留纯净中文语义。"""
    if not raw:
        return ""
    text = str(raw).replace("\\n", "\n")
    text = _RICH_TAG_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
        return fv if math.isfinite(fv) else default
    return default


def extract_module_bonuses(
    battle_equip_entry: Mapping[str, Any] | None,
    module_stage: int,
) -> tuple[dict[str, float], str | None]:
    """提取指定模组及阶段（1..3）的 ``attributeBlackboard`` 加成与 ``rangeId`` 覆盖。"""
    if not isinstance(battle_equip_entry, Mapping) or int(module_stage) <= 0:
        return {}, None
    phases = battle_equip_entry.get("phases") or ()
    if not phases:
        return {}, None
    st_i = int(module_stage)
    phase_obj = next(
        (ph for ph in phases if isinstance(ph, Mapping) and int(ph.get("equipLevel") or 0) == st_i),
        phases[min(st_i - 1, len(phases) - 1)],
    )
    if not isinstance(phase_obj, Mapping):
        return {}, None
    deltas: dict[str, float] = {}
    for kv in phase_obj.get("attributeBlackboard") or ():
        if not isinstance(kv, Mapping):
            continue
        mapped = MODULE_ATTR_MAP.get(str(kv.get("key") or ""))
        v = kv.get("value")
        if mapped is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
            deltas[mapped] = deltas.get(mapped, 0.0) + float(v)

    override_range_id: str | None = None
    for part in phase_obj.get("parts") or ():
        if not isinstance(part, Mapping):
            continue
        for bkey in ("overrideTraitDataBundle", "addOrOverrideTalentDataBundle"):
            bundle = part.get(bkey) or {}
            if not isinstance(bundle, Mapping):
                continue
            for cand in bundle.get("candidates") or ():
                if isinstance(cand, Mapping) and cand.get("rangeId"):
                    override_range_id = str(cand["rangeId"])
    return deltas, override_range_id


def infer_combat_roles(profession: str, sub_profession: str) -> dict[str, Any]:
    """依据官方 ``character_table`` 职业与子职业推算权威职能/对空/医疗/伤害基类。"""
    prof = str(profession or "").upper()
    sub = str(sub_profession or "")
    is_pure_medic = prof == "MEDIC" and sub != "incantationmedic"
    is_bard = sub == "bard"
    is_wandermedic = sub == "wandermedic"
    ground_only = sub in ("bombarder", "fortress")
    no_attack = is_bard

    if is_pure_medic or no_attack or ground_only:
        can_hit_air_base = False
    elif prof == "SNIPER":
        can_hit_air_base = sub != "bombarder"
    elif prof == "CASTER":
        can_hit_air_base = True
    elif prof == "MEDIC":
        can_hit_air_base = sub == "incantationmedic"
    elif prof == "SUPPORT":
        can_hit_air_base = sub not in ("craftsman", "bard")
    elif prof == "TANK":
        can_hit_air_base = sub == "shotprotector"
    elif prof == "WARRIOR":
        can_hit_air_base = sub == "lord"
    elif prof == "PIONEER":
        can_hit_air_base = sub in ("agent", "tactician")
    elif prof == "SPECIAL":
        can_hit_air_base = sub in ("alchemist", "hookmaster", "skywalker", "geek")
    else:
        can_hit_air_base = False

    if is_pure_medic:
        dmg_type = "heal"
    elif no_attack:
        dmg_type = "none"
    elif (
        prof == "CASTER"
        or (prof == "SUPPORT" and sub not in ("craftsman", "bard"))
        or sub in ("incantationmedic", "artsfghter", "artsprotector", "primprotector", "primguard")
    ):
        dmg_type = "arts"
    else:
        dmg_type = "phys"

    return {
        "is_pure_medic": is_pure_medic,
        "is_bard": is_bard,
        "is_wandermedic": is_wandermedic,
        "ground_only": ground_only,
        "no_attack": no_attack,
        "can_hit_air_base": can_hit_air_base,
        "dmg_type": dmg_type,
        "is_guardian": sub == "guardian",
    }


def _interpolate_attributes_keyframes(
    keyframes: Sequence[Mapping[str, Any]],
    level: int,
) -> dict[str, float]:
    """对 ``phases[elite].attributesKeyFrames`` 执行线性插值。"""
    if not keyframes:
        return {}
    sorted_kf = sorted(
        (kf for kf in keyframes if isinstance(kf, Mapping) and isinstance(kf.get("data"), Mapping)),
        key=lambda x: int(x.get("level") or 1),
    )
    if not sorted_kf:
        return {}
    if len(sorted_kf) == 1:
        return {k: _safe_float(v) for k, v in (sorted_kf[0]["data"] or {}).items()}

    lvl = int(level)
    if lvl <= int(sorted_kf[0].get("level") or 1):
        return {k: _safe_float(v) for k, v in (sorted_kf[0]["data"] or {}).items()}
    if lvl >= int(sorted_kf[-1].get("level") or 1):
        return {k: _safe_float(v) for k, v in (sorted_kf[-1]["data"] or {}).items()}

    lo_kf = sorted_kf[0]
    hi_kf = sorted_kf[-1]
    for i in range(len(sorted_kf) - 1):
        l0 = int(sorted_kf[i].get("level") or 1)
        l1 = int(sorted_kf[i + 1].get("level") or 1)
        if l0 <= lvl <= l1:
            lo_kf = sorted_kf[i]
            hi_kf = sorted_kf[i + 1]
            break

    l0 = int(lo_kf.get("level") or 1)
    l1 = int(hi_kf.get("level") or 1)
    alpha = float(lvl - l0) / float(max(1, l1 - l0))
    d0 = lo_kf.get("data") or {}
    d1 = hi_kf.get("data") or {}
    out: dict[str, float] = {}
    for k in set(d0.keys()) | set(d1.keys()):
        v0 = _safe_float(d0.get(k))
        v1 = _safe_float(d1.get(k))
        out[k] = v0 + alpha * (v1 - v0)
    return out


def _apply_favor_and_potential(
    stats: dict[str, float],
    char_data: Mapping[str, Any],
    *,
    trust: float = 100.0,
    potential: int = 1,
) -> dict[str, float]:
    """叠加信赖插值（上限 100%）与 1-based → 0-based 潜能加成。"""
    out = dict(stats)
    # 1. 信赖插值（favorKeyFrames level 0..50，游戏内 100 信赖满属性）
    favor_kfs = [
        kf
        for kf in (char_data.get("favorKeyFrames") or ())
        if isinstance(kf, Mapping) and isinstance(kf.get("data"), Mapping)
    ]
    if favor_kfs:
        favor_kfs.sort(key=lambda x: int(x.get("level") or 0))
        favor_ratio = min(100.0, max(0.0, float(trust))) / 100.0
        f0 = favor_kfs[0].get("data") or {}
        f1 = favor_kfs[-1].get("data") or {}
        for k in OP_STAT_KEYS:
            v0 = _safe_float(f0.get(k))
            v1 = _safe_float(f1.get(k))
            out[k] = out.get(k, 0.0) + (v0 + favor_ratio * (v1 - v0))

    # 2. 潜能：1 潜无增益；2..6 潜对应 potentialRanks[0 : potential - 1]
    pot_stage = min(5, max(0, int(potential) - 1))
    pot_ranks = char_data.get("potentialRanks") or ()
    for pr in pot_ranks[:pot_stage]:
        if not isinstance(pr, Mapping):
            continue
        buff = pr.get("buff") or {}
        if not isinstance(buff, Mapping):
            continue
        attrs = buff.get("attributes") or {}
        if not isinstance(attrs, Mapping):
            continue
        for mod in attrs.get("attributeModifiers") or ():
            if not isinstance(mod, Mapping):
                continue
            atype = str(mod.get("attributeType") or "").upper()
            mapped = _POTENTIAL_ATTR_MAP.get(atype)
            if mapped is None:
                continue
            val = _safe_float(mod.get("value"))
            formula = str(mod.get("formulaItem") or "ADDITION").upper()
            if formula == "MULTIPLIER":
                out[mapped] = out.get(mapped, 0.0) * (1.0 + val)
            else:
                out[mapped] = out.get(mapped, 0.0) + val

    return out


def _range_points_of(
    range_id: str | None,
    range_table: Mapping[str, Any] | None,
) -> set[tuple[int, int]]:
    if not range_id or not isinstance(range_table, Mapping):
        return set()
    entry = range_table.get(str(range_id))
    if not isinstance(entry, Mapping):
        return set()
    pts: set[tuple[int, int]] = set()
    for g in entry.get("grids") or ():
        if isinstance(g, Mapping) and "row" in g and "col" in g:
            pts.add((int(g["row"]), int(g["col"])))
    return pts


def _parse_blackboard(bb_list: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(bb_list, Sequence) or isinstance(bb_list, (str, bytes)):
        return out
    for kv in bb_list:
        if isinstance(kv, Mapping):
            k = str(kv.get("key") or "")
            v = kv.get("value")
            if k and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = float(v)
    return out


_SECONDARY_ATK_SCALE_TOKENS: tuple[str, ...] = (
    "fake",
    "max_atk_scale",
    "atk_scale_max",
    "delta_atk_scale",
    "atk_scale_delta",
    "atk_scale_per_interval",
    "atk_scale_up",
    "atk_scale_now",
    "atk_scale_add",
    "atk_scale_light",
    "when_fly_finish",
    "comeback",
    "current",
    "splash",
    "dot",
    "burn",
    "element_atk_scale",
    "chain.atk_scale",
    "ex_atk_scale",
    "extra_atk_scale",
    "atk_scale_extra",
    "atk_scale_ex",
)


def _is_primary_atk_scale_key(key: str) -> bool:
    low = key.lower()
    return "atk_scale" in low and not any(tok in low for tok in _SECONDARY_ATK_SCALE_TOKENS)


def _resolve_skill_atk_scale(bb: Mapping[str, float]) -> float:
    """按主攻击倍率优先级解析技能黑板中的有效 ``atk_scale``，避免附伤覆盖主倍率。"""
    exact_attack = float(bb.get("attack@atk_scale") or 0.0)
    if exact_attack > 0.0:
        return exact_attack

    attack_primary_cands = [
        float(v)
        for k, v in bb.items()
        if str(k).startswith("attack@") and _is_primary_atk_scale_key(str(k)) and float(v) > 0.0
    ]
    if attack_primary_cands:
        return max(attack_primary_cands)

    exact_plain = float(bb.get("atk_scale") or 0.0)
    if exact_plain > 0.0:
        return exact_plain

    other_primary_cands = [
        float(v)
        for k, v in bb.items()
        if _is_primary_atk_scale_key(str(k)) and float(v) > 0.0
    ]
    if other_primary_cands:
        return max(other_primary_cands)

    fallback_cands = [
        float(v)
        for k, v in bb.items()
        if "atk_scale" in str(k).lower()
        and "fake" not in str(k).lower()
        and "max" not in str(k).lower()
        and float(v) > 0.0
    ]
    return max(fallback_cands) if fallback_cands else 0.0


def _resolve_skill_base_attack_time(
    base_bat: float, sk_bat_delta: float, sk_desc_raw: str
) -> float:
    """按官方 ``skill_table`` 口径解析技能 ``base_attack_time`` 修正（乘法缩短 vs 加法增大）。"""
    if sk_bat_delta > 0.0:
        desc_clean = sk_desc_raw or ""
        is_shorten_mul = (
            "缩短" in desc_clean or "减小" in desc_clean or "base_attack_time:0%" in desc_clean
        ) and (0.0 < sk_bat_delta < 1.0)
        is_explicit_lengthen = any(w in desc_clean for w in ("增大", "延长"))
        is_explicit_add = is_explicit_lengthen or any(w in desc_clean for w in ("停止攻击", "治疗"))
        if is_shorten_mul and not is_explicit_lengthen:
            return base_bat * sk_bat_delta
        if is_explicit_add:
            return base_bat + sk_bat_delta
        # 无描述合成黑板兜底：< 0.5 视为缩短系数，>= 0.5 视为间隔增量
        return (
            (base_bat * sk_bat_delta)
            if (0.0 < sk_bat_delta < 0.5)
            else (base_bat + sk_bat_delta)
        )
    if sk_bat_delta < 0.0:
        return (
            (base_bat + sk_bat_delta)
            if (base_bat + sk_bat_delta) >= 0.12
            else base_bat * max(0.1, 1.0 + sk_bat_delta)
        )
    return base_bat


def _extract_trait_atk_bonus(
    c_entry: Mapping[str, Any],
    *,
    eff_elite: int,
    eff_level: int,
) -> tuple[float, float]:
    """提取特性黑板攻击力加成（如解放者 ``trait.atk=2.0, max_stack_cnt=40``）。"""
    trait_obj = c_entry.get("trait")
    if not isinstance(trait_obj, Mapping):
        return 0.0, 40.0
    matched_bb: dict[str, float] = {}
    for cand in trait_obj.get("candidates") or ():
        if not isinstance(cand, Mapping):
            continue
        cond = cand.get("unlockCondition") or {}
        if isinstance(cond, Mapping):
            ph_raw = str(cond.get("phase") or "PHASE_0").upper()
            try:
                req_el = int(ph_raw.split("_")[-1]) if "_" in ph_raw else 0
            except ValueError:
                req_el = 0
            req_lv = int(cond.get("level") or 1)
            if eff_elite < req_el or (eff_elite == req_el and eff_level < req_lv):
                continue
        bb_c = _parse_blackboard(cand.get("blackboard"))
        if bb_c:
            matched_bb = bb_c
    return max(0.0, float(matched_bb.get("atk", 0.0))), max(
        1.0, float(matched_bb.get("max_stack_cnt", 40.0))
    )


def _infer_damage_type_5(
    profession: str,
    sub_profession: str,
    roles: Mapping[str, Any],
    skill_raw_desc: str,
    trait_talent_raw: str,
    bb: Mapping[str, float],
    gamedata_const: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """推算 5 维伤害类型分布 ``[is_phys, is_arts, is_true, is_elem, is_heal]``。"""
    vec = np.zeros((5,), dtype=np.float32)
    base_dt = str(roles.get("dmg_type") or "phys")
    if base_dt == "phys":
        vec[0] = 1.0
    elif base_dt == "arts":
        vec[1] = 1.0
    elif base_dt == "heal":
        vec[4] = 1.0

    # 参考 gamedata_const.subProfessionDamageTypePairs
    if isinstance(gamedata_const, Mapping):
        pairs = gamedata_const.get("subProfessionDamageTypePairs") or {}
        if isinstance(pairs, Mapping) and sub_profession in pairs:
            p_val = str(pairs[sub_profession]).upper()
            if "MAGICAL" in p_val or "ARTS" in p_val:
                vec[1] = 1.0
            elif "PHYSICAL" in p_val:
                vec[0] = 1.0
            elif "HEAL" in p_val:
                vec[4] = 1.0

    full_raw = f"{trait_talent_raw}\n{skill_raw_desc}"
    clean_all = clean_rich_text(full_raw)

    if "真实伤害" in clean_all:
        vec[2] = 1.0
    if "法术伤害" in clean_all:
        vec[1] = 1.0
    if "物理伤害" in clean_all:
        vec[0] = 1.0
    if (
        "元素损伤" in clean_all
        or "神经损伤" in clean_all
        or "侵蚀损伤" in clean_all
        or "灼燃损伤" in clean_all
        or "凋亡损伤" in clean_all
        or "ba.ep" in full_raw
        or any(k.startswith("ep_") or "element" in k for k in bb)
        or sub_profession
        in ("ritualist", "primcaster", "primguard", "primprotector", "wandermedic")
    ):
        vec[3] = 1.0
    if (
        profession == "MEDIC"
        or sub_profession in ("guardian", "bard", "blessing")
        or "治疗" in clean_all
        or "恢复" in clean_all
        or "heal_scale" in bb
    ):
        if "治疗" in clean_all or "heal_scale" in bb or bool(roles.get("is_pure_medic")):
            vec[4] = 1.0

    if vec.sum() <= 0.0:
        vec[0] = 1.0
    return vec


def infer_tactical_role_labels_16(
    *,
    char_id: str,
    char_data: Mapping[str, Any],
    stats: Mapping[str, float],
    roles: Mapping[str, Any],
    dmg_type_5: np.ndarray,
    base_range_pts: set[tuple[int, int]],
    skill_desc_raw: str,
    skill_desc_clean: str,
    trait_talent_raw: str,
    trait_talent_clean: str,
) -> np.ndarray:
    """基于官方表属性与文本词条生成 16 维多标签战术职能真值向量（供对比学习与职能诊断）。"""
    y = np.zeros((len(TACTICAL_ROLE_NAMES),), dtype=np.float32)
    prof = str(char_data.get("profession") or "").upper()
    sub = str(char_data.get("subProfessionId") or "")
    pos = str(char_data.get("position") or "").upper()
    blk = float(stats.get("blockCnt", 0.0))
    respawn = float(stats.get("respawnTime", 70.0))
    raw_all = f"{trait_talent_raw}\n{skill_desc_raw}"
    clean_all = f"{trait_talent_clean}\n{skill_desc_clean}"

    # 0. 地面阻挡
    if pos == "MELEE" and blk >= 2.0 and sub not in ("stalker", "librator", "bearer"):
        y[0] = 1.0
    # 1. 产费先锋
    if prof == "PIONEER" or (
        "部署费用" in clean_all and ("回复" in clean_all or "获得" in clean_all)
    ):
        y[1] = 1.0
    # 2. 速切快活
    if sub == "executor" or respawn <= 35.0 or "再部署时间大幅减少" in clean_all:
        y[2] = 1.0
    # 3. 对空狙击
    if (prof == "SNIPER" and sub != "bombarder") or (
        bool(roles.get("can_hit_air_base")) and ("空中" in clean_all or "对空" in clean_all)
    ):
        y[3] = 1.0
    # 4. 群体法伤
    if float(dmg_type_5[1]) > 0.5 and (
        sub in ("splashcaster", "blastcaster", "chain", "primcaster", "soulcaster")
        or any(
            k in clean_all
            for k in ("群体", "所有敌人", "范围内所有", "多名敌人", "数个目标", "溅射")
        )
        or len(base_range_pts) >= 9
    ):
        y[4] = 1.0
    # 5. 高台单奶
    if (pos == "RANGED" and bool(roles.get("is_pure_medic")) and sub != "ringhealer") or (
        sub in ("physician", "healer", "wandermedic", "chainhealer")
    ):
        y[5] = 1.0
    # 6. 群奶
    if sub in ("ringhealer", "chainhealer", "guardian", "bard") and float(dmg_type_5[4]) > 0.5:
        y[6] = 1.0
    elif "同时恢复" in clean_all or "范围内所有友方" in clean_all and "生命" in clean_all:
        y[6] = 1.0
    # 7. 庇护减伤
    if (
        "ba.protect" in raw_all
        or "庇护" in clean_all
        or "物理和法术伤害降低" in clean_all
        or "减伤" in clean_all
    ):
        y[7] = 1.0
    # 8. 脆弱拐
    if "ba.fragile" in raw_all or "脆弱" in clean_all or "受到的物理和法术伤害提升" in clean_all:
        y[8] = 1.0
    # 9. 鼓舞拐
    if sub == "bard" or "ba.inspire" in raw_all or "鼓舞" in clean_all:
        y[9] = 1.0
    # 10. 沉默
    if "ba.silence" in raw_all or "失去特殊能力" in clean_all or "特殊能力失效" in clean_all:
        y[10] = 1.0
    # 11. 硬控晕冻
    if any(
        t in raw_all for t in ("ba.stun", "ba.frozen", "ba.root", "ba.sleep", "ba.levitate")
    ) or any(k in clean_all for k in ("晕眩", "眩晕", "冻结", "束缚", "沉睡", "浮空")):
        y[11] = 1.0
    # 12. 推拉位移
    if sub in ("pusher", "hookmaster") or any(
        k in clean_all for k in ("推开", "拉近", "推动", "拖拽", "位移")
    ):
        y[12] = 1.0
    # 13. 召唤物
    if (
        sub in ("summoner", "tactician", "traper", "dollkeeper", "craftsman")
        or bool(char_data.get("displayTokenDict"))
        or "召唤" in clean_all
    ):
        y[13] = 1.0
    # 14. 绝食自回
    if (
        sub in ("musha", "reaper", "unyield")
        or "不成为其他角色治疗目标" in clean_all
        or "无法被友方角色治疗" in clean_all
    ):
        y[14] = 1.0
    # 15. 元素损伤
    if float(dmg_type_5[3]) > 0.5:
        y[15] = 1.0
    del char_id
    return y


@dataclass(frozen=True)
class OperatorLoadoutStats:
    """干员精确配置级数值、技能周期、破甲曲线与对齐张量输出。"""

    char_id: str
    name: str
    profession: str
    sub_profession: str
    position: str
    rarity_tier: int
    elite: int
    level: int
    trust: float
    potential: int
    skill_index: int
    skill_id: str
    skill_level: int
    module_id: str
    module_stage: int
    has_active_module: bool

    # 精确面板
    stats: dict[str, float]
    base_interval: float
    skill_interval: float
    sp_type: str
    sp_cost: float
    init_sp: float
    max_charge: int
    duration: float
    duration_type: str
    skill_type: str
    sp_regen_rate: float
    cycle_period_s: float

    # 伤害与输出锚点
    hits: int
    max_target: int
    atk_pct: float
    atk_scale: float
    def_penetrate: float
    def_penetrate_fixed: float
    base_dph: float
    skill_dph: float
    base_dps: float
    skill_dps: float
    cycle_dps: float
    base_hps: float
    skill_hps: float
    cycle_hps: float
    penetration_curve_def: tuple[float, float, float]  # DEF = 0, 500, 1200 单击有效期望伤害
    penetration_curve_res: tuple[float, float, float]  # RES = 0, 30, 60 单击有效期望伤害
    damage_type_5: np.ndarray  # [5]: phys, arts, true, elem, heal

    # 范围与文本
    base_range_id: str | None
    skill_range_id: str | None
    base_range_pts: frozenset[tuple[int, int]]
    skill_range_pts: frozenset[tuple[int, int]]
    clean_description_text: str
    tactical_role_labels_16: np.ndarray  # [16] float32

    # 模型对齐向量
    roster_vec_205: np.ndarray  # [205] float32（对齐旧版 v10_4 roster）
    loadout_base_265: np.ndarray  # [265] float32（对齐 featvec_operator_loadouts）
    combat_attrs_28: np.ndarray  # [28] float32
    combat_flags_6: np.ndarray  # [6] float32
    cycle_damage_11: (
        np.ndarray
    )  # [11] float32（SPEC §1.2 roster_loadout 新增精确周期输出与伤害类型）


def compute_operator_loadout_stats(
    char_id: str,
    elite: int = 2,
    level: int = 90,
    skill_index: int = 0,
    skill_level: int = 10,
    module_id: str = "",
    module_stage: int = 0,
    *,
    trust: float = 100.0,
    potential: int = 1,
    character_table: Mapping[str, Any] | None = None,
    skill_table: Mapping[str, Any] | None = None,
    uniequip_table: Mapping[str, Any] | None = None,
    battle_equip_table: Mapping[str, Any] | None = None,
    range_table: Mapping[str, Any] | None = None,
    gamedata_const: Mapping[str, Any] | None = None,
    char_data: Mapping[str, Any] | None = None,
    sub_professions: Sequence[str] = DEFAULT_SUB_PROFESSIONS,
    stat_scales: Mapping[str, float] = DEFAULT_OP_STAT_SCALES,
    skill_keywords: Sequence[str] = DEFAULT_SKILL_KEYWORDS,
) -> OperatorLoadoutStats:
    """按官方解包表精确计算干员配置全量面板、技能周期与输出锚点。"""
    c_entry = char_data if char_data is not None else (character_table or {}).get(char_id)
    if not isinstance(c_entry, Mapping):
        c_entry = {}

    name = str(c_entry.get("name") or char_id)
    prof = str(c_entry.get("profession") or "").upper()
    sub = str(c_entry.get("subProfessionId") or "none")
    pos = str(c_entry.get("position") or "MELEE").upper()
    rarity_raw = str(c_entry.get("rarity") or "TIER_1")
    if rarity_raw.startswith("TIER_"):
        try:
            tier = int(rarity_raw.split("_", 1)[1])
        except ValueError:
            tier = 1
    else:
        tier = int(c_entry.get("rarity") or 1) if isinstance(c_entry.get("rarity"), int) else 1

    phases = [ph for ph in (c_entry.get("phases") or ()) if isinstance(ph, Mapping)]
    eff_elite = min(max(0, int(elite)), max(0, len(phases) - 1)) if phases else 0
    phase_obj = phases[eff_elite] if phases else {}
    keyframes = phase_obj.get("attributesKeyFrames") or ()
    max_phase_lvl = int((keyframes[-1].get("level") or 1) if keyframes else 1)
    eff_level = min(max(1, int(level)), max_phase_lvl) if keyframes else max(1, int(level))

    base_stats = _interpolate_attributes_keyframes(keyframes, eff_level)
    stats = _apply_favor_and_potential(
        base_stats,
        c_entry,
        trust=trust,
        potential=potential,
    )

    equip_dict = (uniequip_table or {}).get("equipDict") or {}
    char_equip = (uniequip_table or {}).get("charEquip") or {}
    mod_id_clean = str(module_id or "")
    mod_stage_clean = max(0, int(module_stage))
    mod_type = str((equip_dict.get(mod_id_clean) or {}).get("typeName1", "")).upper()
    has_active_module = bool(
        eff_elite >= 2 and mod_id_clean and mod_type != "ORIGINAL" and mod_stage_clean > 0
    )
    mod_deltas, mod_range_override = (
        extract_module_bonuses((battle_equip_table or {}).get(mod_id_clean), mod_stage_clean)
        if has_active_module
        else ({}, None)
    )
    for k, dv in mod_deltas.items():
        stats[k] = stats.get(k, 0.0) + float(dv)

    for k in OP_STAT_KEYS:
        stats.setdefault(k, 0.0)

    # 基础攻速与攻击间隔
    base_bat = max(0.08, float(stats.get("baseAttackTime") or 1.0))
    base_aspd = max(10.0, float(stats.get("attackSpeed") or 100.0))
    base_interval = max(0.08, base_bat / (base_aspd / 100.0))

    # 技能解析
    skills_list = [sk for sk in (c_entry.get("skills") or ()) if isinstance(sk, Mapping)]
    sk_idx_clean = int(skill_index)
    skill_id = ""
    if 1 <= sk_idx_clean <= len(skills_list):
        skill_id = str(skills_list[sk_idx_clean - 1].get("skillId") or "")
    else:
        sk_idx_clean = 0

    sk_entry = (skill_table or {}).get(skill_id) if skill_id else None
    sk_levels = (
        [lv for lv in (sk_entry.get("levels") or ()) if isinstance(lv, Mapping)]
        if isinstance(sk_entry, Mapping)
        else []
    )
    eff_sk_lvl = (
        min(max(1, int(skill_level)), max(1, len(sk_levels)))
        if sk_levels
        else max(1, int(skill_level))
    )
    lv_obj = sk_levels[eff_sk_lvl - 1] if sk_levels else {}

    bb = _parse_blackboard(lv_obj.get("blackboard"))
    sk_bat_delta = bb.get("base_attack_time", 0.0)
    sk_desc_raw = str(lv_obj.get("description") or "")
    sk_bat = _resolve_skill_base_attack_time(base_bat, sk_bat_delta, sk_desc_raw)
    sk_aspd = max(10.0, base_aspd + bb.get("attack_speed", 0.0))
    skill_interval = max(0.08, sk_bat / (sk_aspd / 100.0))

    raw_sp = lv_obj.get("spData")
    sp_data: Mapping[str, Any] = raw_sp if isinstance(raw_sp, Mapping) else {}
    sp_type = (
        str(sp_data.get("spType") if sp_data.get("spType") is not None else "NONE").strip().upper()
    )
    sp_cost = max(0.0, _safe_float(sp_data.get("spCost"), 0.0))
    init_sp = max(0.0, _safe_float(sp_data.get("initSp"), 0.0))
    max_charge = max(0, int(_safe_float(sp_data.get("maxChargeTime"), 0.0)))
    duration = _safe_float(lv_obj.get("duration"), 0.0) if lv_obj else 0.0
    duration_type = str(lv_obj.get("durationType") or "NONE").strip().upper()
    skill_type = str(lv_obj.get("skillType") or "NONE").strip().upper()
    if skill_type not in _SKILL_TYPES_LEGACY:
        skill_type = "NONE"

    # 攻击范围（基础含模组覆盖；技能含技能覆盖）
    base_range_id = mod_range_override or (
        str(phase_obj.get("rangeId")) if phase_obj.get("rangeId") else None
    )
    skill_range_id = (
        str(lv_obj.get("rangeId")) if lv_obj.get("rangeId") else None
    ) or base_range_id
    base_range_pts = frozenset(_range_points_of(base_range_id, range_table))
    skill_range_pts = (
        frozenset(_range_points_of(skill_range_id, range_table))
        if skill_range_id != base_range_id
        else base_range_pts
    )

    roles = infer_combat_roles(prof, sub)
    is_pure_medic = bool(roles["is_pure_medic"])
    is_bard = bool(roles["is_bard"])
    no_attack = bool(roles["no_attack"])
    is_guardian = bool(roles["is_guardian"])

    # 文本汇总
    trait_raw = str(c_entry.get("description") or "")
    talent_parts: list[str] = []
    for tl in c_entry.get("talents") or ():
        if not isinstance(tl, Mapping):
            continue
        cands = [cd for cd in (tl.get("candidates") or ()) if isinstance(cd, Mapping)]
        if cands:
            best_c = cands[-1]
            talent_parts.append(f"{best_c.get('name', '')}: {best_c.get('description', '')}")
    mod_parts: list[str] = []
    if has_active_module and isinstance(battle_equip_table, Mapping):
        be = battle_equip_table.get(mod_id_clean) or {}
        for ph in be.get("phases") or ():
            if isinstance(ph, Mapping) and int(ph.get("equipLevel") or 0) == mod_stage_clean:
                for pt in ph.get("parts") or ():
                    if not isinstance(pt, Mapping):
                        continue
                    for bk in ("overrideTraitDataBundle", "addOrOverrideTalentDataBundle"):
                        for cd in (pt.get(bk) or {}).get("candidates") or ():
                            if isinstance(cd, Mapping) and cd.get("upgradeDescription"):
                                mod_parts.append(str(cd["upgradeDescription"]))

    sk_name = str(lv_obj.get("name") or "")
    trait_talent_raw = "\n".join([trait_raw, *talent_parts, *mod_parts])
    clean_desc_text = " | ".join(
        p
        for p in (
            name,
            sub,
            clean_rich_text(trait_raw),
            clean_rich_text(" ".join(talent_parts)),
            clean_rich_text(" ".join(mod_parts)),
            clean_rich_text(f"{sk_name} {sk_desc_raw}"),
        )
        if p
    )

    dmg_type_5 = _infer_damage_type_5(
        prof,
        sub,
        roles,
        sk_desc_raw,
        trait_talent_raw,
        bb,
        gamedata_const=gamedata_const,
    )

    # 技力恢复速率与技能周期参数（提前解析以供解放者特性蓄力比例使用）
    if sp_type == "INCREASE_WITH_TIME":
        sp_regen_rate = SP_AUTO_RATE
    elif sp_type == "INCREASE_WHEN_ATTACK":
        sp_regen_rate = SP_ATTACK_CONTACT_FACTOR / base_interval
    elif sp_type == "INCREASE_WHEN_TAKEN_DAMAGE":
        sp_regen_rate = SP_TAKEN_HIT_RATE_HZ
    else:
        sp_regen_rate = 0.0

    # 技能倍率、特性加成、击打次数、目标数与周期输出
    atk_val = max(0.0, float(stats.get("atk") or 0.0))
    trait_atk, trait_max_stack = _extract_trait_atk_bonus(
        c_entry, eff_elite=eff_elite, eff_level=eff_level
    )
    trait_up = max(1.0, float(bb.get("trait_up", 1.0)))
    trait_atk_bonus = 0.0
    if trait_atk > 0.0 and skill_id and skill_type != "PASSIVE":
        if sp_regen_rate > 0.0 and sp_cost > 0.0:
            charge_ratio = min(1.0, (sp_cost / sp_regen_rate) / trait_max_stack)
        else:
            charge_ratio = 1.0
        trait_atk_bonus = trait_atk * trait_up * charge_ratio
    atk_pct = float(bb.get("atk", 0.0)) + trait_atk_bonus
    raw_atk_scale = _resolve_skill_atk_scale(bb)
    raw_heal_scale = bb.get("heal_scale", 0.0)
    atk_scale = (
        float(raw_atk_scale)
        if raw_atk_scale > 0.0
        else (float(raw_heal_scale) if (is_pure_medic and raw_heal_scale > 0.0) else 1.0)
    )
    hits = max(1, int(round(bb.get("times", bb.get("attack@times", 1.0)) or 1.0)))
    max_target = max(1, int(round(bb.get("attack@max_target", bb.get("max_target", 1.0)) or 1.0)))
    def_pen = float(np.clip(bb.get("def_penetrate", 0.0), 0.0, 1.0))
    def_pen_fixed = max(0.0, float(bb.get("def_penetrate_fixed", 0.0)))

    if sub == "librator" or no_attack:
        base_dph = 0.0
    else:
        base_dph = atk_val
    skill_dph = (
        0.0
        if (no_attack and raw_heal_scale <= 0.0 and raw_atk_scale <= 0.0)
        else atk_val * max(0.0, 1.0 + atk_pct) * max(0.0, atk_scale)
    )

    base_dps = 0.0 if (is_pure_medic or no_attack) else (base_dph / base_interval)
    base_hps = (atk_val / base_interval) if (is_pure_medic or is_guardian) else 0.0

    skill_active_dps = (
        0.0
        if (is_pure_medic and float(dmg_type_5[0] + dmg_type_5[1] + dmg_type_5[2]) <= 0.0)
        else ((skill_dph * hits) / skill_interval)
    )
    skill_active_hps = (
        (
            (atk_val * max(0.0, 1.0 + atk_pct) * max(0.0, raw_heal_scale or atk_scale))
            / skill_interval
        )
        if (float(dmg_type_5[4]) > 0.5)
        else 0.0
    )

    if not skill_id or skill_type == "PASSIVE":
        cycle_period = 1.0
        cycle_dps = (
            skill_active_dps
            if (skill_id and skill_type == "PASSIVE" and (atk_pct != 0.0 or atk_scale != 1.0))
            else base_dps
        )
        cycle_hps = (
            skill_active_hps
            if (skill_id and skill_type == "PASSIVE" and raw_heal_scale > 0.0)
            else base_hps
        )
    elif duration < 0.0:
        # 永续 / 切换姿态（预热后按常驻技能态估值）
        cycle_period = max(1.0, (sp_cost / sp_regen_rate) if sp_regen_rate > 0.0 else 1.0)
        cycle_dps = skill_active_dps
        cycle_hps = skill_active_hps
    else:
        sp_time = (sp_cost / sp_regen_rate) if (sp_regen_rate > 0.0 and sp_cost > 0.0) else 0.0
        eff_dur = max(0.0, duration)
        cycle_period = max(1.0, sp_time + eff_dur)
        if eff_dur <= 0.0 and sp_time > 0.0:
            # 强力击类瞬发技能
            cycle_dps = (
                skill_dph * hits + base_dps * max(0.0, sp_time - base_interval)
            ) / cycle_period
            cycle_hps = (
                skill_active_hps * base_interval + base_hps * max(0.0, sp_time - base_interval)
            ) / cycle_period
        else:
            cycle_dps = (skill_active_dps * eff_dur + base_dps * sp_time) / cycle_period
            cycle_hps = (skill_active_hps * eff_dur + base_hps * sp_time) / cycle_period

    # 破甲 / 破抗曲线（以技能态 DPH 为锚点，计入 5% 抛光保底）
    is_true_dom = float(dmg_type_5[2]) > 0.5
    is_arts_dom = float(dmg_type_5[1]) > 0.5 and float(dmg_type_5[0]) <= 0.5
    eff_dph = skill_dph * hits
    pen_def: list[float] = []
    for d_anchor in PENETRATION_DEF_ANCHORS:
        if eff_dph <= 0.0 or is_pure_medic:
            pen_def.append(0.0)
        elif is_true_dom:
            pen_def.append(eff_dph)
        elif is_arts_dom:
            pen_def.append(eff_dph)
        else:
            eff_def = max(0.0, d_anchor * (1.0 - def_pen) - def_pen_fixed)
            pen_def.append(max(0.05 * eff_dph, eff_dph - eff_def))

    pen_res: list[float] = []
    for r_anchor in PENETRATION_RES_ANCHORS:
        if eff_dph <= 0.0 or is_pure_medic:
            pen_res.append(0.0)
        elif is_true_dom or (not is_arts_dom and float(dmg_type_5[1]) <= 0.5):
            pen_res.append(eff_dph)
        else:
            pen_res.append(max(0.05 * eff_dph, eff_dph * (1.0 - r_anchor / 100.0)))

    # 构建对齐向量：
    # 1) loadout_base_265
    #    (8 prof + 72 sub + 2 pos + 10 stats+tier + 3 mod/sk + 70 base_range + 70 sk_range + 30 kw)
    subs_list = list(sub_professions)
    kw_list = list(skill_keywords)
    n_base_265 = (
        8 + len(subs_list) + 2 + len(OP_STAT_KEYS) + 1 + 3 + RANGE_GRID_DIM * 2 + len(kw_list)
    )
    loadout_base = np.zeros((n_base_265,), dtype=np.float32)
    idx = 0
    for p in PLAY_PROFESSIONS:
        loadout_base[idx] = 1.0 if prof == p else 0.0
        idx += 1
    for s in subs_list:
        loadout_base[idx] = 1.0 if sub == s else 0.0
        idx += 1
    loadout_base[idx] = 1.0 if pos == "MELEE" else 0.0
    loadout_base[idx + 1] = 1.0 if pos == "RANGED" else 0.0
    idx += 2
    for k in OP_STAT_KEYS:
        sc = float(stat_scales.get(k, 1.0)) or 1.0
        loadout_base[idx] = float(stats.get(k, 0.0)) / sc
        idx += 1
    loadout_base[idx] = float(tier) / float(stat_scales.get("rarityTier", 6.0) or 6.0)
    idx += 1
    loadout_base[idx] = 1.0 if has_active_module else 0.0
    loadout_base[idx + 1] = (float(mod_stage_clean) / 3.0) if has_active_module else 0.0
    loadout_base[idx + 2] = float(sk_idx_clean) / 3.0
    idx += 3
    for rc in RANGE_COORDS:
        loadout_base[idx] = 1.0 if rc in base_range_pts else 0.0
        idx += 1
    for rc in RANGE_COORDS:
        loadout_base[idx] = 1.0 if rc in skill_range_pts else 0.0
        idx += 1
    sk_search_text = f"{sk_name}\n{sk_desc_raw}"
    for kw in kw_list:
        loadout_base[idx] = 1.0 if kw in sk_search_text else 0.0
        idx += 1

    # 2) roster_vec_205 = 8 prof + 2 pos + 1 has_range + 1 blocks + 193 featvec_op
    #    其中 193 featvec_op 与 loadout_base 共享前部，仅缺 module_stage/skill_index/skill_range
    equips_for_char = char_equip.get(char_id) or ()
    op_has_any_mod = (
        any(
            str((equip_dict.get(eid) or {}).get("typeName1", "")).upper() != "ORIGINAL"
            for eid in equips_for_char
        )
        or has_active_module
    )
    n_fv_op = 8 + len(subs_list) + 2 + len(OP_STAT_KEYS) + 1 + 1 + RANGE_GRID_DIM + len(kw_list)
    fv_op = np.zeros((n_fv_op,), dtype=np.float32)
    f_idx = 0
    for p in PLAY_PROFESSIONS:
        fv_op[f_idx] = 1.0 if prof == p else 0.0
        f_idx += 1
    for s in subs_list:
        fv_op[f_idx] = 1.0 if sub == s else 0.0
        f_idx += 1
    fv_op[f_idx] = 1.0 if pos == "MELEE" else 0.0
    fv_op[f_idx + 1] = 1.0 if pos == "RANGED" else 0.0
    f_idx += 2
    for k in OP_STAT_KEYS:
        sc = float(stat_scales.get(k, 1.0)) or 1.0
        fv_op[f_idx] = float(stats.get(k, 0.0)) / sc
        f_idx += 1
    fv_op[f_idx] = float(tier) / float(stat_scales.get("rarityTier", 6.0) or 6.0)
    fv_op[f_idx + 1] = 1.0 if op_has_any_mod else 0.0
    f_idx += 2
    for rc in RANGE_COORDS:
        fv_op[f_idx] = 1.0 if rc in base_range_pts else 0.0
        f_idx += 1
    all_sk_parts: list[str] = []
    if isinstance(skill_table, Mapping):
        for sk_item in skills_list:
            sid_item = str(sk_item.get("skillId") or "")
            se = skill_table.get(sid_item) if sid_item else None
            if isinstance(se, Mapping):
                lvs_item = se.get("levels") or ()
                if lvs_item and isinstance(lvs_item[-1], Mapping):
                    all_sk_parts.append(str(lvs_item[-1].get("name") or ""))
                    all_sk_parts.append(str(lvs_item[-1].get("description") or ""))
    all_sk_search_text = "\n".join(all_sk_parts) if all_sk_parts else sk_search_text
    for kw in kw_list:
        fv_op[f_idx] = 1.0 if kw in all_sk_search_text else 0.0
        f_idx += 1

    roster_prefix = np.zeros((12,), dtype=np.float32)
    for p_i, p in enumerate(PLAY_PROFESSIONS):
        if prof == p:
            roster_prefix[p_i] = 1.0
    roster_prefix[8] = 1.0 if pos == "MELEE" else 0.0
    roster_prefix[9] = 1.0 if pos == "RANGED" else 0.0
    roster_prefix[10] = 1.0 if bool(base_range_pts) else 0.0
    roster_prefix[11] = 1.0 if (pos == "MELEE" and float(stats.get("blockCnt", 0.0)) > 0.0) else 0.0
    roster_vec_205 = np.concatenate((roster_prefix, fv_op)).astype(np.float32)

    # 3) combat_attrs_28 & combat_flags_6（与 loadout_features.py 完全同构）
    attrs = np.zeros((28,), dtype=np.float32)
    flags = np.zeros((6,), dtype=np.float32)
    can_hit_air_base = bool(roles["can_hit_air_base"])
    can_hit_air_skill = can_hit_air_base or (
        (not is_pure_medic) and any(kw in sk_desc_raw for kw in _AIR_SKILL_KEYWORDS)
    )
    ground_only = bool(roles["ground_only"])
    is_combat_or_blocker = (
        (not is_pure_medic)
        and (not is_bard)
        and (not (no_attack and float(stats.get("blockCnt", 0.0)) <= 0.0))
    )
    is_exempt_special = (sub in _EXEMPT_SUBPROFS) or (
        (not is_pure_medic) and (not is_bard) and (not is_combat_or_blocker)
    )
    sp_idx = _SP_TYPE_IDX_LEGACY.get(sp_type, 4)
    blk_delta = bb.get("block_cnt", bb.get("attack@block_cnt", 0.0))
    legacy_dmg = str(roles["dmg_type"])

    attrs[0] = 1.0 if can_hit_air_base else 0.0
    attrs[1] = 1.0 if can_hit_air_skill else 0.0
    attrs[2] = 1.0 if ground_only else 0.0
    attrs[3] = 1.0 if is_pure_medic else 0.0
    attrs[4] = 1.0 if is_combat_or_blocker else 0.0
    attrs[5 + _DMG_TYPES_LEGACY.index(legacy_dmg)] = 1.0
    attrs[9 + _SKILL_TYPES_LEGACY.index(skill_type)] = 1.0
    attrs[13 + sp_idx] = 1.0
    attrs[18] = float(np.clip(init_sp / 50.0, 0.0, 2.0))
    attrs[19] = float(np.clip(sp_cost / 60.0, 0.0, 2.0))
    attrs[20] = float(np.clip(float(max_charge) / 3.0, 0.0, 2.0))
    attrs[21] = float(np.clip(max(duration, 0.0) / 30.0, 0.0, 2.5))
    attrs[22] = 1.0 if duration < 0.0 else 0.0
    attrs[23] = 1.0 if duration_type == "AMMO" else 0.0
    attrs[24] = float(np.clip(blk_delta / 3.0, -2.0, 2.0))
    attrs[25] = 1.0 if sub == "librator" else 0.0
    base_blk = float(stats.get("blockCnt", 0.0))
    zero_block = (
        sub in _ZERO_BLOCK_SUBPROFS
        or char_id == "char_376_therex"
        or base_blk <= 0.0
        or (base_blk + blk_delta <= 0.0)
    )
    attrs[26] = 1.0 if zero_block else 0.0
    attrs[27] = 1.0 if (skill_range_id != base_range_id and skill_range_id is not None) else 0.0

    flags[0] = 1.0 if is_pure_medic else 0.0
    flags[1] = 1.0 if can_hit_air_base else 0.0
    flags[2] = 1.0 if can_hit_air_skill else 0.0
    flags[3] = 1.0 if is_combat_or_blocker else 0.0
    flags[4] = 1.0 if is_exempt_special else 0.0
    flags[5] = 1.0 if is_guardian else 0.0

    # 4) cycle_damage_11（SPEC §1.2 新增 11 维精确周期 DPS/DPH/HPS 与 5 类伤害）
    cycle_damage_11 = np.asarray(
        [
            math.log1p(max(0.0, base_dph) / 100.0),
            math.log1p(max(0.0, skill_dph) / 100.0),
            math.log1p(max(0.0, base_dps) / 100.0),
            math.log1p(max(0.0, skill_active_dps) / 100.0),
            math.log1p(max(0.0, cycle_dps) / 100.0),
            math.log1p(max(0.0, cycle_hps) / 100.0),
            float(dmg_type_5[0]),
            float(dmg_type_5[1]),
            float(dmg_type_5[2]),
            float(dmg_type_5[3]),
            float(dmg_type_5[4]),
        ],
        dtype=np.float32,
    )

    role_labels_16 = infer_tactical_role_labels_16(
        char_id=char_id,
        char_data=c_entry,
        stats=stats,
        roles=roles,
        dmg_type_5=dmg_type_5,
        base_range_pts=set(base_range_pts),
        skill_desc_raw=sk_desc_raw,
        skill_desc_clean=clean_rich_text(sk_desc_raw),
        trait_talent_raw=trait_talent_raw,
        trait_talent_clean=clean_rich_text(trait_talent_raw),
    )

    return OperatorLoadoutStats(
        char_id=char_id,
        name=name,
        profession=prof,
        sub_profession=sub,
        position=pos,
        rarity_tier=tier,
        elite=eff_elite,
        level=eff_level,
        trust=float(trust),
        potential=int(potential),
        skill_index=sk_idx_clean,
        skill_id=skill_id,
        skill_level=eff_sk_lvl,
        module_id=mod_id_clean,
        module_stage=mod_stage_clean,
        has_active_module=has_active_module,
        stats=stats,
        base_interval=base_interval,
        skill_interval=skill_interval,
        sp_type=sp_type,
        sp_cost=sp_cost,
        init_sp=init_sp,
        max_charge=max_charge,
        duration=duration,
        duration_type=duration_type,
        skill_type=skill_type,
        sp_regen_rate=sp_regen_rate,
        cycle_period_s=cycle_period,
        hits=hits,
        max_target=max_target,
        atk_pct=atk_pct,
        atk_scale=atk_scale,
        def_penetrate=def_pen,
        def_penetrate_fixed=def_pen_fixed,
        base_dph=base_dph,
        skill_dph=skill_dph,
        base_dps=base_dps,
        skill_dps=skill_active_dps,
        cycle_dps=cycle_dps,
        base_hps=base_hps,
        skill_hps=skill_active_hps,
        cycle_hps=cycle_hps,
        penetration_curve_def=(pen_def[0], pen_def[1], pen_def[2]),
        penetration_curve_res=(pen_res[0], pen_res[1], pen_res[2]),
        damage_type_5=dmg_type_5,
        base_range_id=base_range_id,
        skill_range_id=skill_range_id,
        base_range_pts=base_range_pts,
        skill_range_pts=skill_range_pts,
        clean_description_text=clean_desc_text,
        tactical_role_labels_16=role_labels_16,
        roster_vec_205=roster_vec_205,
        loadout_base_265=loadout_base,
        combat_attrs_28=attrs,
        combat_flags_6=flags,
        cycle_damage_11=cycle_damage_11,
    )
