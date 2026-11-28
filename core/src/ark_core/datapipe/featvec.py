"""数值特征向量（featvec）：官方数值表 → 干员 / 敌人 parquet + 版本化 schema JSON。

设计要点（与设计文档 §6.1 对齐：干员 / 敌人以数值特征向量标识，不用身份 embedding）：
- 干员：character_table 过滤出玩家干员（8 大职业 + TIER_1..6），取最后精英化阶段满级
  白值；profession / subProfessionId / position one-hot + 归一化数值 + 展开攻击范围掩码
  + 技能关键词标签（skill_table 技能名 + 描述的子串启发式）+ 是否拥有非 ORIGINAL 模组
  （uniequip_table），并导出 `op_has_module` 至向量列；同时生成按
  `(char_id, skill_index, module_id, module_stage)` 编码的干员配置表
  `featvec_operator_loadouts.parquet`（含模组属性加成、模组/技能攻击范围掩码与对应技能标签）。
- 敌人：enemy_database 每个 (enemy_id, level) 变体一行（levelType NORMAL/ELITE/BOSS），
  高阶变体（level > 0）对 `m_defined == False` 字段按前序 level 继承（解决属性归零与
  motion 退化为 WALK 的问题）；motion / applyWay / levelType one-hot + 归一化数值；
  name / tags 作元信息列。
- 归一化尺度全部来自 configs/data.yaml 的 featvec.*_stat_scales（超参不入代码）。
- 随 parquet 写 featvec_schema.json：featvec_version + 列清单（角色 / dtype），
  下游按 version 消费，列变更必须升 FEATVEC_VERSION。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .sources import DataConfig, ResolvedSources, out_path

FEATVEC_VERSION = "0.2.0"

# 攻击范围统一网格边界（覆盖 range_table 全量 73 种官方范围：row∈[-3,3], col∈[-3,6]）
RANGE_ROW_MIN = -3
RANGE_ROW_MAX = 3
RANGE_COL_MIN = -3
RANGE_COL_MAX = 6
RANGE_COORDS: tuple[tuple[int, int], ...] = tuple(
    (r, c)
    for r in range(RANGE_ROW_MIN, RANGE_ROW_MAX + 1)
    for c in range(RANGE_COL_MIN, RANGE_COL_MAX + 1)
)

# battle_equip_table.attributeBlackboard 键名 → character_table 属性键名映射
_MODULE_ATTR_MAP: dict[str, str] = {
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

# 8 个玩家职业（character_table 里大量 TRAP/TOKEN 非干员条目按此过滤）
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

# 干员版块的数值属性（character_table attributesKeyFrames.data 里的键）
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

# 敌人版块的数值属性（enemy_database attributes 里的键）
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

_ENEMY_LEVEL_TYPES = ("NORMAL", "ELITE", "BOSS")
_ENEMY_MOTIONS = ("WALK", "FLY")
_ENEMY_APPLY_WAYS = ("MELEE", "RANGED", "ALL", "NONE")


@dataclass(frozen=True)
class FeatvecBuildResult:
    """featvec 构建统计（进 build_report）。"""

    n_operators: int
    n_enemy_rows: int
    op_vector_columns: list[str] = field(repr=False)
    enemy_vector_columns: list[str] = field(repr=False)
    op_out: Path
    enemy_out: Path
    schema_out: Path
    n_operator_loadouts: int = 0
    loadout_vector_columns: list[str] = field(repr=False, default_factory=list)
    loadout_out: Path | None = None


def _m(node: dict[str, Any] | None) -> Any:
    """enemy_database 的 {m_defined, m_value} 包装取值。"""
    if not isinstance(node, dict):
        return None
    return node.get("m_value")


def _is_defined(node: Any) -> bool:
    """判断 enemy_database 包装节点是否显式定义了字段值。"""
    if not isinstance(node, dict):
        return False
    if "m_defined" in node:
        return bool(node["m_defined"])
    return node.get("m_value") is not None


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _range_col_names(prefix: str = "op_range") -> list[str]:
    """生成固定网格 [-3..3]×[-3..6] 攻击范围掩码列名（70 格）。"""
    return [f"{prefix}_r{r}_c{c}" for r, c in RANGE_COORDS]


def _range_points_of(range_id: str | None, range_table: dict[str, Any]) -> set[tuple[int, int]]:
    """根据 rangeId 从 range_table 提取相对坐标集合 {(row, col)}。"""
    if not range_id:
        return set()
    entry = range_table.get(str(range_id))
    if not isinstance(entry, dict):
        return set()
    pts: set[tuple[int, int]] = set()
    for g in entry.get("grids") or ():
        if isinstance(g, dict) and "row" in g and "col" in g:
            pts.add((int(g["row"]), int(g["col"])))
    return pts


def _expand_range_mask(
    points: set[tuple[int, int]],
    cols: list[str],
) -> dict[str, int]:
    """将相对坐标集合展开为固定顺序的 0/1 掩码字典。"""
    return {col: int(coord in points) for coord, col in zip(RANGE_COORDS, cols, strict=True)}


def _load_range_table(
    cfg: DataConfig,
    resolved: ResolvedSources,
    character_table: dict[str, Any],
) -> dict[str, Any]:
    """加载 range_table：优先配置/同目录 range_table.json，缺失时回退 operators.jsonl 推断。"""
    candidates: list[Path] = []
    rt_raw = cfg.sources.get("range_table")
    if rt_raw:
        p = Path(rt_raw).expanduser()
        if not p.is_absolute() and cfg.data_root is not None:
            p = cfg.data_root / p
        candidates.append(p.resolve())
    char_path = resolved.paths.get("character_table")
    if char_path is not None:
        candidates.append(char_path.parent / "range_table.json")
    for cand in candidates:
        if cand.is_file():
            raw = _load_json(cand)
            if isinstance(raw, dict):
                return raw

    # 从 operators.jsonl + character_table 推断已有 rangeId 映射
    inferred: dict[str, Any] = {}
    ops_path = resolved.optional("operators_jsonl")
    if ops_path is not None and ops_path.is_file():
        with ops_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                op = json.loads(line)
                cid = str(op.get("id") or "")
                c = character_table.get(cid)
                if not c:
                    continue
                phases = c.get("phases") or []
                rid = phases[-1].get("rangeId") if phases else None
                if rid and rid not in inferred:
                    grids = [
                        {"row": int(p[0]), "col": int(p[1])} for p in (op.get("range") or ())
                    ]
                    inferred[str(rid)] = {"id": str(rid), "grids": grids}
    return inferred


def _extract_module_bonuses(
    battle_equip_entry: dict[str, Any] | None,
    module_stage: int,
) -> tuple[dict[str, float], str | None]:
    """提取指定模组及阶段（1..3）的属性加成与攻击范围覆盖 rangeId。"""
    if not isinstance(battle_equip_entry, dict) or module_stage <= 0:
        return {}, None
    phases = battle_equip_entry.get("phases") or []
    if not phases:
        return {}, None
    phase_obj = next(
        (ph for ph in phases if int(ph.get("equipLevel") or 0) == module_stage),
        phases[min(module_stage - 1, len(phases) - 1)],
    )
    deltas: dict[str, float] = {}
    for kv in phase_obj.get("attributeBlackboard") or ():
        k = str(kv.get("key") or "")
        mapped = _MODULE_ATTR_MAP.get(k)
        if mapped is not None and isinstance(kv.get("value"), (int, float)):
            deltas[mapped] = deltas.get(mapped, 0.0) + float(kv["value"])

    override_range_id: str | None = None
    for part in phase_obj.get("parts") or ():
        for bundle_key in ("overrideTraitDataBundle", "addOrOverrideTalentDataBundle"):
            bundle = part.get(bundle_key) or {}
            for cand in bundle.get("candidates") or ():
                rid = cand.get("rangeId")
                if rid:
                    override_range_id = str(rid)
    return deltas, override_range_id


def _skill_tag_columns(
    skills: list[dict[str, Any]],
    skill_table: dict[str, Any],
    keywords: list[str],
) -> dict[str, int]:
    """对给定技能列表：扫最后一级的名称 + 描述，做关键词子串打标。"""
    tags = dict.fromkeys(keywords, 0)
    for sk in skills:
        sid = sk.get("skillId")
        entry = skill_table.get(str(sid)) if sid else None
        if not entry:
            continue
        levels = entry.get("levels") or []
        if not levels:
            continue
        last = levels[-1]
        text = str(last.get("name", "")) + "\n" + str(last.get("description", ""))
        for kw in keywords:
            if kw in text:
                tags[kw] = 1
    return tags


def encode_operator_loadout(
    *,
    char_id: str,
    char_data: dict[str, Any],
    skill_index: int,
    module_id: str,
    module_stage: int,
    subs: list[str],
    skill_table: dict[str, Any],
    char_equip: dict[str, Any],
    equip_dict: dict[str, Any],
    battle_equip_table: dict[str, Any],
    range_table: dict[str, Any],
    scales: dict[str, float],
    keywords: list[str],
) -> dict[str, Any] | None:
    """按 (char_id, skill_index, module_id, module_stage) 编码单个干员配置特征。

    包含模组属性加成、干员/模组攻击范围掩码展开、技能范围掩码展开、对应技能关键词与
    `op_has_module` 字段。
    """
    if char_data.get("profession") not in PLAY_PROFESSIONS:
        return None
    rarity = str(char_data.get("rarity", ""))
    if not rarity.startswith("TIER_"):
        return None
    tier = int(rarity.split("_", 1)[1])
    phases = char_data.get("phases") or []
    if not phases:
        return None
    frames = phases[-1].get("attributesKeyFrames") or []
    if not frames:
        return None
    data = frames[-1].get("data") or {}

    prof_cols = [f"op_prof_{p.lower()}" for p in PLAY_PROFESSIONS]
    sub_cols = [f"op_sub_{s}" for s in subs]
    stat_cols = [f"op_stat_{k}" for k in OP_STAT_KEYS]
    range_cols = _range_col_names("op_range")
    skill_range_cols = _range_col_names("op_skill_range")
    tag_cols = [f"op_tag_{kw}" for kw in keywords]

    skills_list = list(char_data.get("skills") or [])
    selected_skills: list[dict[str, Any]] = []
    skill_id = ""
    if 1 <= skill_index <= len(skills_list):
        selected_skills = [skills_list[skill_index - 1]]
        skill_id = str(selected_skills[0].get("skillId") or "")

    mod_id_clean = str(module_id or "")
    mod_type = str((equip_dict.get(mod_id_clean) or {}).get("typeName1", "")).upper()
    has_active_module = bool(mod_id_clean and mod_type != "ORIGINAL" and module_stage > 0)
    mod_deltas, mod_range_override = (
        _extract_module_bonuses(battle_equip_table.get(mod_id_clean), module_stage)
        if has_active_module
        else ({}, None)
    )

    # 基础攻击范围（含模组范围覆盖）与技能攻击范围
    base_range_id = mod_range_override or phases[-1].get("rangeId")
    base_range_pts = _range_points_of(base_range_id, range_table)

    skill_range_id: str | None = None
    if skill_id and skill_id in skill_table:
        s_levels = skill_table[skill_id].get("levels") or []
        if s_levels:
            skill_range_id = s_levels[-1].get("rangeId")
    skill_range_pts = (
        _range_points_of(skill_range_id, range_table) if skill_range_id else base_range_pts
    )

    row: dict[str, Any] = {
        "loadout_id": f"{char_id}#s{skill_index}#m{mod_id_clean or 'none'}#lv{module_stage}",
        "char_id": char_id,
        "name": str(char_data.get("name", "")),
        "rarity_tier": tier,
        "sub_profession": str(char_data.get("subProfessionId") or "none"),
        "skill_index": int(skill_index),
        "skill_id": skill_id,
        "module_id": mod_id_clean,
        "module_stage": int(module_stage),
    }
    for p, col in zip(PLAY_PROFESSIONS, prof_cols, strict=True):
        row[col] = int(char_data.get("profession") == p)
    for s, col in zip(subs, sub_cols, strict=True):
        row[col] = int(row["sub_profession"] == s)
    row["op_pos_melee"] = int(char_data.get("position") == "MELEE")
    row["op_pos_ranged"] = int(char_data.get("position") == "RANGED")
    for k, col in zip(OP_STAT_KEYS, stat_cols, strict=True):
        scale = float(scales.get(k, 1.0)) or 1.0
        base_val = float(data.get(k, 0.0) or 0.0)
        bonus_val = float(mod_deltas.get(k, 0.0))
        row[col] = (base_val + bonus_val) / scale
    row["op_stat_rarity_tier"] = tier / float(scales.get("rarityTier") or 6.0)
    row["op_has_module"] = int(has_active_module)
    row["op_module_stage"] = (float(module_stage) / 3.0) if has_active_module else 0.0
    row["op_skill_index"] = float(skill_index) / 3.0
    row.update(_expand_range_mask(base_range_pts, range_cols))
    row.update(_expand_range_mask(skill_range_pts, skill_range_cols))
    tags = _skill_tag_columns(selected_skills, skill_table, keywords)
    for kw, col in zip(keywords, tag_cols, strict=True):
        row[col] = tags[kw]
    return row


def _build_operator_rows(
    character_table: dict[str, Any],
    skill_table: dict[str, Any],
    char_equip: dict[str, Any],
    equip_dict: dict[str, Any],
    range_table: dict[str, Any],
    scales: dict[str, float],
    keywords: list[str],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """生成干员基础表行与列清单（每 char_id 一行，向量列含 op_has_module 与攻击范围掩码）。"""
    subs = sorted(
        {
            str(c.get("subProfessionId") or "none")
            for c in character_table.values()
            if c.get("profession") in PLAY_PROFESSIONS
        }
    )
    prof_cols = [f"op_prof_{p.lower()}" for p in PLAY_PROFESSIONS]
    sub_cols = [f"op_sub_{s}" for s in subs]
    pos_cols = ["op_pos_melee", "op_pos_ranged"]
    stat_cols = [f"op_stat_{k}" for k in OP_STAT_KEYS] + ["op_stat_rarity_tier"]
    range_cols = _range_col_names("op_range")
    tag_cols = [f"op_tag_{kw}" for kw in keywords]
    vector_columns = (
        prof_cols + sub_cols + pos_cols + stat_cols + ["op_has_module"] + range_cols + tag_cols
    )

    rows: list[dict[str, Any]] = []
    for char_id, c in character_table.items():
        if c.get("profession") not in PLAY_PROFESSIONS:
            continue
        rarity = str(c.get("rarity", ""))
        if not rarity.startswith("TIER_"):
            continue
        tier = int(rarity.split("_", 1)[1])
        phases = c.get("phases") or []
        if not phases:
            continue
        frames = phases[-1].get("attributesKeyFrames") or []
        if not frames:
            continue
        data = frames[-1].get("data") or {}

        row: dict[str, Any] = {
            "char_id": char_id,
            "name": str(c.get("name", "")),
            "rarity_tier": tier,
            "sub_profession": str(c.get("subProfessionId") or "none"),
        }
        for p, col in zip(PLAY_PROFESSIONS, prof_cols, strict=True):
            row[col] = int(c.get("profession") == p)
        for s, col in zip(subs, sub_cols, strict=True):
            row[col] = int(row["sub_profession"] == s)
        row["op_pos_melee"] = int(c.get("position") == "MELEE")
        row["op_pos_ranged"] = int(c.get("position") == "RANGED")
        for k, col in zip(OP_STAT_KEYS, stat_cols[: len(OP_STAT_KEYS)], strict=True):
            scale = float(scales.get(k, 1.0)) or 1.0
            row[col] = float(data.get(k, 0.0) or 0.0) / scale
        row["op_stat_rarity_tier"] = tier / float(scales.get("rarityTier") or 6.0)

        equips = char_equip.get(char_id) or []
        equip_types = (str(equip_dict.get(e, {}).get("typeName1", "")).upper() for e in equips)
        row["op_has_module"] = int(any(t != "ORIGINAL" for t in equip_types))

        range_pts = _range_points_of(phases[-1].get("rangeId"), range_table)
        row.update(_expand_range_mask(range_pts, range_cols))

        tags = _skill_tag_columns(c.get("skills") or [], skill_table, keywords)
        for kw, col in zip(keywords, tag_cols, strict=True):
            row[col] = tags[kw]
        rows.append(row)
    meta_columns = ["char_id", "name", "rarity_tier", "sub_profession"]
    return rows, vector_columns, meta_columns


def _build_operator_loadout_rows(
    character_table: dict[str, Any],
    skill_table: dict[str, Any],
    char_equip: dict[str, Any],
    equip_dict: dict[str, Any],
    battle_equip_table: dict[str, Any],
    range_table: dict[str, Any],
    scales: dict[str, float],
    keywords: list[str],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """生成按 (char_id, skill_index, module_id, module_stage) 编码的干员配置表。"""
    subs = sorted(
        {
            str(c.get("subProfessionId") or "none")
            for c in character_table.values()
            if c.get("profession") in PLAY_PROFESSIONS
        }
    )
    prof_cols = [f"op_prof_{p.lower()}" for p in PLAY_PROFESSIONS]
    sub_cols = [f"op_sub_{s}" for s in subs]
    pos_cols = ["op_pos_melee", "op_pos_ranged"]
    stat_cols = [f"op_stat_{k}" for k in OP_STAT_KEYS] + ["op_stat_rarity_tier"]
    mod_cols = ["op_has_module", "op_module_stage", "op_skill_index"]
    range_cols = _range_col_names("op_range")
    skill_range_cols = _range_col_names("op_skill_range")
    tag_cols = [f"op_tag_{kw}" for kw in keywords]
    vector_columns = (
        prof_cols
        + sub_cols
        + pos_cols
        + stat_cols
        + mod_cols
        + range_cols
        + skill_range_cols
        + tag_cols
    )
    meta_columns = [
        "loadout_id",
        "char_id",
        "name",
        "rarity_tier",
        "sub_profession",
        "skill_index",
        "skill_id",
        "module_id",
        "module_stage",
    ]

    rows: list[dict[str, Any]] = []
    for char_id, c in character_table.items():
        if c.get("profession") not in PLAY_PROFESSIONS:
            continue
        rarity = str(c.get("rarity", ""))
        if not rarity.startswith("TIER_"):
            continue
        skills = c.get("skills") or []
        skill_indices = list(range(1, len(skills) + 1)) if skills else [0]

        module_combos: list[tuple[str, int]] = [("", 0)]
        for eid in char_equip.get(char_id) or []:
            etype = str((equip_dict.get(eid) or {}).get("typeName1", "")).upper()
            if etype == "ORIGINAL":
                continue
            phases = (battle_equip_table.get(eid) or {}).get("phases") or []
            stages = [int(ph.get("equipLevel") or (idx + 1)) for idx, ph in enumerate(phases)]
            if not stages:
                continue
            for st in stages:
                module_combos.append((str(eid), st))

        for s_idx in skill_indices:
            for mod_id, mod_stage in module_combos:
                row = encode_operator_loadout(
                    char_id=char_id,
                    char_data=c,
                    skill_index=s_idx,
                    module_id=mod_id,
                    module_stage=mod_stage,
                    subs=subs,
                    skill_table=skill_table,
                    char_equip=char_equip,
                    equip_dict=equip_dict,
                    battle_equip_table=battle_equip_table,
                    range_table=range_table,
                    scales=scales,
                    keywords=keywords,
                )
                if row is not None:
                    rows.append(row)
    return rows, vector_columns, meta_columns


def _build_enemy_rows(
    enemies: list[dict[str, Any]],
    scales: dict[str, float],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """生成敌人行：每个 (enemy_id, level) 变体一行。

    对 level > 0 中 m_defined == False 的字段，逐阶继承前序 level（或同源低阶敌人）的值，
    避免高阶变体属性归零、名称置空与飞行 motion 退化为 WALK。
    """
    lvl_cols = [f"en_lvl_{t.lower()}" for t in _ENEMY_LEVEL_TYPES]
    motion_cols = [f"en_motion_{m.lower()}" for m in _ENEMY_MOTIONS]
    way_cols = [f"en_way_{w.lower()}" for w in _ENEMY_APPLY_WAYS]
    stat_cols = [f"en_stat_{k}" for k in ENEMY_STAT_KEYS]
    vector_columns = lvl_cols + motion_cols + way_cols + stat_cols

    rows: list[dict[str, Any]] = []
    # 先索引各敌人 level=0 的继承基线（供极少数缺 level=0 时按同名/去后缀回退）
    base_top_by_id: dict[str, dict[str, Any]] = {}
    base_attrs_by_id: dict[str, dict[str, Any]] = {}
    base_by_name: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    for e in enemies:
        eid = str(e.get("Key", ""))
        variants = sorted(e.get("Value") or [], key=lambda v: int(v.get("level") or 0))
        if not variants:
            continue
        v0 = variants[0]
        if int(v0.get("level") or 0) == 0:
            d0 = v0.get("enemyData") or {}
            top0 = {
                k: _m(node)
                for k, node in d0.items()
                if k != "attributes" and isinstance(node, dict)
            }
            attrs0 = {
                k: _m(node)
                for k, node in (d0.get("attributes") or {}).items()
                if isinstance(node, dict)
            }
            base_top_by_id[eid] = top0
            base_attrs_by_id[eid] = attrs0
            name0 = str(top0.get("name") or "")
            if name0 and name0 not in base_by_name:
                base_by_name[name0] = (top0, attrs0)

    for e in enemies:
        enemy_id = str(e.get("Key", ""))
        variants = sorted(e.get("Value") or [], key=lambda v: int(v.get("level") or 0))
        cur_top: dict[str, Any] = {}
        cur_attrs: dict[str, Any] = {}

        # 若缺少 level=0，从同基础 id（剥去 _2/_3 后缀）或同名低阶敌人预置基线
        if variants and int(variants[0].get("level") or 0) > 0:
            d_first = variants[0].get("enemyData") or {}
            cand_name = str(_m(d_first.get("name")) or "")
            base_id = enemy_id.rsplit("_", 1)[0] if "_" in enemy_id else enemy_id
            if base_id in base_top_by_id:
                cur_top.update(base_top_by_id[base_id])
                cur_attrs.update(base_attrs_by_id[base_id])
            elif cand_name and cand_name in base_by_name:
                t_b, a_b = base_by_name[cand_name]
                cur_top.update(t_b)
                cur_attrs.update(a_b)

        for variant in variants:
            d = variant.get("enemyData") or {}
            attrs = d.get("attributes") or {}

            for k, node in d.items():
                if k == "attributes" or not isinstance(node, dict):
                    continue
                if _is_defined(node) or k not in cur_top:
                    cur_top[k] = _m(node)

            for k, node in attrs.items():
                if not isinstance(node, dict):
                    continue
                if _is_defined(node) or k not in cur_attrs:
                    cur_attrs[k] = _m(node)

            def attr(key: str) -> float:
                v = cur_attrs.get(key)
                if v is None:
                    v = cur_top.get(key)
                return float(v) if isinstance(v, (int, float)) else 0.0

            level_type = str(cur_top.get("levelType") or "NORMAL")
            motion = str(cur_top.get("motion") or "WALK")
            apply_way = str(cur_top.get("applyWay") or "NONE")
            tags = cur_top.get("enemyTags") or []
            row: dict[str, Any] = {
                "enemy_id": enemy_id,
                "level_index": int(variant.get("level") or 0),
                "row_id": f"{enemy_id}#{int(variant.get('level') or 0)}",
                "name": str(cur_top.get("name") or ""),
                "level_type": level_type,
                "motion": motion,
                "apply_way": apply_way,
                "life_point_reduce": int(cur_top.get("lifePointReduce") or 0),
                "not_count_in_total": bool(cur_top.get("notCountInTotal") or False),
                "tags": json.dumps(tags, ensure_ascii=False),
            }
            for t, col in zip(_ENEMY_LEVEL_TYPES, lvl_cols, strict=True):
                row[col] = int(level_type == t)
            for mo, col in zip(_ENEMY_MOTIONS, motion_cols, strict=True):
                row[col] = int(motion == mo)
            for w, col in zip(_ENEMY_APPLY_WAYS, way_cols, strict=True):
                row[col] = int(apply_way == w)
            for k, col in zip(ENEMY_STAT_KEYS, stat_cols, strict=True):
                scale = float(scales.get(k, 1.0)) or 1.0
                row[col] = attr(k) / scale
            rows.append(row)
    meta_columns = [
        "enemy_id",
        "level_index",
        "row_id",
        "name",
        "level_type",
        "motion",
        "apply_way",
        "life_point_reduce",
        "not_count_in_total",
        "tags",
    ]
    return rows, vector_columns, meta_columns


def build_featvec(
    cfg: DataConfig,
    resolved: ResolvedSources,
    out_dir: Path,
    *,
    range_table: dict[str, Any] | None = None,
) -> FeatvecBuildResult:
    """构建 featvec parquet × 3（干员基础 / 干员配置 / 敌人）+ schema JSON 并落盘。"""
    character_table = _load_json(resolved.require("character_table"))
    skill_table = _load_json(resolved.require("skill_table"))
    uniequip = _load_json(resolved.require("uniequip_table"))
    enemy_db = _load_json(resolved.require("enemy_database"))
    battle_equip_table = _load_json(resolved.require("battle_equip_table"))
    rt = (
        range_table
        if range_table is not None
        else _load_range_table(cfg, resolved, character_table)
    )

    keywords = [str(k) for k in (cfg.featvec.get("skill_keywords") or [])]
    scales = dict(cfg.featvec.get("op_stat_scales") or {})
    char_equip = uniequip.get("charEquip") or {}
    equip_dict = uniequip.get("equipDict") or {}

    op_rows, op_vec, op_meta = _build_operator_rows(
        character_table=character_table,
        skill_table=skill_table,
        char_equip=char_equip,
        equip_dict=equip_dict,
        range_table=rt,
        scales=scales,
        keywords=keywords,
    )
    loadout_rows, loadout_vec, loadout_meta = _build_operator_loadout_rows(
        character_table=character_table,
        skill_table=skill_table,
        char_equip=char_equip,
        equip_dict=equip_dict,
        battle_equip_table=battle_equip_table,
        range_table=rt,
        scales=scales,
        keywords=keywords,
    )
    en_rows, en_vec, en_meta = _build_enemy_rows(
        enemies=enemy_db.get("enemies") or [],
        scales=dict(cfg.featvec.get("enemy_stat_scales") or {}),
    )

    op_out = out_path(resolved, "featvec_operators_parquet")
    en_out = out_path(resolved, "featvec_enemies_parquet")
    schema_out = out_path(resolved, "featvec_schema_json")
    loadout_out = (
        out_path(resolved, "featvec_operator_loadouts_parquet")
        if "featvec_operator_loadouts_parquet" in resolved.config.outputs
        else op_out.with_name("featvec_operator_loadouts.parquet")
    )
    pq.write_table(pa.Table.from_pylist(op_rows), op_out)
    pq.write_table(pa.Table.from_pylist(loadout_rows), loadout_out)
    pq.write_table(pa.Table.from_pylist(en_rows), en_out)

    schema_doc = {
        "featvec_version": FEATVEC_VERSION,
        "data_version": cfg.data_version,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "干员/敌人以数值特征向量标识（无身份 embedding）；列变更必须升 featvec_version。",
        "operators": {
            "row_count": len(op_rows),
            "meta_columns": op_meta,
            "vector_columns": op_vec,
        },
        "operator_loadouts": {
            "row_count": len(loadout_rows),
            "meta_columns": loadout_meta,
            "vector_columns": loadout_vec,
        },
        "enemies": {
            "row_count": len(en_rows),
            "meta_columns": en_meta,
            "vector_columns": en_vec,
        },
        "normalization": {
            "op_stat_scales": scales,
            "enemy_stat_scales": dict(cfg.featvec.get("enemy_stat_scales") or {}),
        },
        "skill_keywords": keywords,
    }
    with schema_out.open("w", encoding="utf-8") as f:
        json.dump(schema_doc, f, ensure_ascii=False, indent=2)
    return FeatvecBuildResult(
        n_operators=len(op_rows),
        n_enemy_rows=len(en_rows),
        op_vector_columns=op_vec,
        enemy_vector_columns=en_vec,
        op_out=op_out,
        enemy_out=en_out,
        schema_out=schema_out,
        n_operator_loadouts=len(loadout_rows),
        loadout_vector_columns=loadout_vec,
        loadout_out=loadout_out,
    )
