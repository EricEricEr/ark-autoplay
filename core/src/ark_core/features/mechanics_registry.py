"""mechanics_registry：通用机制映射注册表（废除硬编码 trap_id，纯标准库 + NumPy）。

统一消费并映射：
1. ``special_tiles``：全量 ``tileKey`` → 8 维正交语义通道
   (hazard/cold/buff/stealth/pit/tunnel/deploy_mod/forbid_override)；
2. ``passive_stage_devices`` / ``referenced_official_traps`` / ``stage_tokens`` / ``summons``：
   从官方 ``character_table["trap_*"]`` / ``token_*``、``skill_table``、``range_table`` 与运行时属性
   自动派生全部行为集合与机制特征（绝不依赖孤立硬编码 ID 列表）；
3. ``runes`` / ``blackboard``：从 ``stage_table`` 与关卡 JSON 提取 ``extraCondition``、
   ``advancedRuneIdList``、全局属性乘区、费率惩罚与禁格坐标；
4. ``enemy_handbook_table`` & ``enemy_database``：逐级继承解析 ``enemyTags``、``abilityList``、
   ``damageType``、``invisibleDetail``、``motion``、``applyWay``、``notCountInTotal``。
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .operator_stats import clean_rich_text

# ---- 8 维正交特殊地块语义通道（SPEC §1.6） ----
SPECIAL_TILE_CHANNEL_NAMES: tuple[str, ...] = (
    "hazard_damage",
    "cold_ice",
    "buff_ally",
    "stealth_brush",
    "pit_water",
    "tunnel_in_out",
    "deploy_mod_rcm",
    "forbid_override",
)
SPECIAL_TILE_DIM = len(SPECIAL_TILE_CHANNEL_NAMES)  # 8

# ---- v11 合并机制张量维度（SPEC §1.2） ----
V11_CELL_MECH_DIM = 32
V11_ROSTER_MECH_MATCHUP_DIM = 64

_HAZARD_EXACT: frozenset[str] = frozenset(
    {
        "tile_infection",
        "tile_volcano",
        "tile_volspread",
        "tile_lava",
        "tile_burn",
        "tile_toxic",
        "tile_toxicroad",
        "tile_toxicwall",
        "tile_toxichill",
        "tile_pollution_roadf",
        "tile_creep",
        "tile_creepf",
    }
)
_COLD_EXACT: frozenset[str] = frozenset(
    {
        "tile_icestr",
        "tile_icetur_lb",
        "tile_icetur_lt",
        "tile_icetur_rb",
        "tile_icetur_rt",
    }
)
_BUFF_EXACT: frozenset[str] = frozenset(
    {
        "tile_defup",
        "tile_atkup",
        "tile_gazebo",
        "tile_healing",
        "tile_bigforce",
        "tile_defbreak",
        "tile_corrosion",
        "tile_yinyang_road",
        "tile_yinyang_wall",
        "tile_yinyang_switch",
        "tile_ristar_road",
        "tile_grvtybtn",
    }
)
_STEALTH_EXACT: frozenset[str] = frozenset(
    {"tile_grass", "tile_reed", "tile_reedw", "tile_reedf", "tile_smog"}
)
_PIT_WATER_EXACT: frozenset[str] = frozenset(
    {"tile_hole", "tile_deepwater", "tile_deepsea", "tile_mire", "tile_quicksand", "tile_water"}
)
_TUNNEL_EXACT: frozenset[str] = frozenset(
    {
        "tile_telin",
        "tile_telout",
        "tile_rabbithole_in_1",
        "tile_rabbithole_out_1",
        "tile_rabbithole_out_2",
        "tile_passable_wall",
    }
)
_RCM_EXACT: frozenset[str] = frozenset({"tile_rcm_crate", "tile_rcm_operator"})
_FORBID_EXACT: frozenset[str] = frozenset(
    {"tile_forbidden", "tile_empty", "tile_fence", "tile_fence_bound"}
)

_NON_WALKABLE_KEYS: frozenset[str] = frozenset(
    {
        "tile_forbidden",
        "tile_wall",
        "tile_hole",
        "tile_deepwater",
        "tile_deepsea",
        "tile_fence_bound",
        "tile_toxichill",
        "tile_toxicwall",
        "tile_reedw",
        "tile_smog",
        "tile_yinyang_wall",
        "tile_flystart",
        "tile_empty",
    }
)

_DIRECTIONAL_TEXT_HINTS: tuple[str, ...] = (
    "前方",
    "身前",
    "面前",
    "弩炮",
    "弩台",
    "炮台",
    "发射台",
)
_EXPLICIT_TURRET_PREFIXES: tuple[str, ...] = (
    "ballis",
    "crsbow",
    "fcanon",
    "spblls",
    "amblls",
    "bqrnge",
    "fxdtwr",
    "almytw",
    "bondtw",
    "gasbot",
    "lhbot",
    "akbowf",
    "xbspgun",
    "xb2als",
)
_FREE_SLOT_BEHAVIORS: frozenset[str] = frozenset(
    {
        "roadblock",
        "interference-mine",
        "demolition",
        "stun-pulse",
        "prison",
        "blast",
        "barrier",
        "platform",
        "range-supply",
        "electric-coil",
        "mushroom-worker",
        "withered-altar",
        "reveal",
        "terminal",
    }
)

_LOC_PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def encode_special_tile(tile_key: str) -> tuple[float, ...]:
    """将任意 ``tileKey`` 映射为 8 维正交特殊地块语义向量（支持未知活动地块泛化）。"""
    k = str(tile_key or "").strip().lower()
    hazard = (
        1.0
        if (
            k in _HAZARD_EXACT
            or any(w in k for w in ("lava", "toxic", "burn", "volcan", "creep", "infect"))
        )
        else 0.0
    )
    cold = 1.0 if (k in _COLD_EXACT or "ice" in k or "frost" in k) else 0.0
    buff = (
        1.0
        if (
            k in _BUFF_EXACT
            or any(
                w in k for w in ("atkup", "defup", "heal", "yinyang", "gazebo", "ristar", "grvty")
            )
        )
        else 0.0
    )
    stealth = (
        1.0
        if (k in _STEALTH_EXACT or any(w in k for w in ("grass", "reed", "smog", "bush")))
        else 0.0
    )
    pit = (
        1.0
        if (
            k in _PIT_WATER_EXACT
            or any(w in k for w in ("hole", "water", "deepsea", "dpsea", "mire", "quicksand"))
        )
        else 0.0
    )
    tunnel = (
        1.0
        if (
            k in _TUNNEL_EXACT
            or any(w in k for w in ("telin", "telout", "rabbithole", "passable_wall"))
        )
        else 0.0
    )
    rcm = 1.0 if (k in _RCM_EXACT or "rcm" in k) else 0.0
    forbid = (
        1.0
        if (k in _FORBID_EXACT or "forbid" in k or "fence" in k or "_fbd" in k or k.endswith("fbd"))
        else 0.0
    )
    return (hazard, cold, buff, stealth, pit, tunnel, rcm, forbid)


def is_tile_ground_walkable(tile_key: str, height_type: str = "") -> bool:
    """判定地形格对地面敌军是否可通行。"""
    k = str(tile_key or "").strip().lower()
    h = str(height_type or "").strip().upper()
    if k in _NON_WALKABLE_KEYS:
        return False
    if h in ("HIGHLAND", "1") and k != "tile_passable_wall":
        return False
    return True


def is_range_rot90_symmetric(
    range_id: str | None,
    range_table: Mapping[str, Any],
) -> bool:
    """判断 ``range_id`` 攻击范围是否为空、仅自身 ``(0,0)`` 或 90° 四向旋转对称。"""
    if not range_id:
        return True
    r_entry = range_table.get(str(range_id))
    if not isinstance(r_entry, Mapping):
        return False
    raw_grids = r_entry.get("grids")
    if not isinstance(raw_grids, Sequence) or isinstance(raw_grids, (str, bytes)) or not raw_grids:
        return True
    grids: set[tuple[int, int]] = set()
    for g in raw_grids:
        if isinstance(g, Mapping):
            gr = g.get("row")
            gc = g.get("col")
            if (
                isinstance(gr, numbers.Integral)
                and not isinstance(gr, bool)
                and isinstance(gc, numbers.Integral)
                and not isinstance(gc, bool)
            ):
                grids.add((int(gr), int(gc)))
    if not grids or grids == {(0, 0)}:
        return True
    rot1 = {(-c, r) for (r, c) in grids}
    rot2 = {(-r, -c) for (r, c) in grids}
    rot3 = {(c, -r) for (r, c) in grids}
    return grids == rot1 == rot2 == rot3


@dataclass(frozen=True)
class TokenMechanicsSpec:
    """单个关卡装置（TRAP）或召唤物（TOKEN）的属性驱动机制画像。"""

    unit_id: str
    name: str
    profession: str  # "TRAP" | "TOKEN"
    position: str
    block_cnt: int
    max_hp: float
    range_id: str | None
    is_rot90_symmetric: bool
    is_free_slot: bool
    choose_facing: bool
    is_water_platform: bool
    is_route_obstacle: bool
    is_instant_consume: bool
    is_retreatable: bool
    targets_ally: bool
    is_dynamic_grant: bool
    can_hit_air: bool
    is_pure_medic: bool
    # "roadblock" | "mine_or_bomb" | "emp_or_control" |
    # "shield_or_platform" | "battery_or_utility" | "combat_summon"
    category: str
    clean_text: str


# 离线最小内置属性描述符：仅用于无官方 Excel 时向后兼容导出一致集合；
# 一旦传入官方表，则完全由官方 character_table + skill_table + range_table 属性动态派生。
_OFFLINE_UNIT_ATTRS: tuple[tuple[str, str, int, bool, tuple[str, ...]], ...] = (
    # (unit_id, profession, block_cnt, sym_range, tags)
    ("trap_001_crate", "TRAP", 3, True, ("roadblock", "free_slot", "retreatable")),
    ("trap_002_emp", "TRAP", 0, True, ("emp", "free_slot")),
    ("trap_005_sensor", "TRAP", 3, True, ("utility", "reveal", "free_slot")),
    ("trap_006_antidr", "TRAP", 3, True, ("emp", "air", "free_slot", "dynamic_grant")),
    ("trap_007_ballis", "TRAP", 0, False, ("directional", "turret")),
    ("trap_008_farm", "TRAP", 0, True, ("utility", "free_slot")),
    ("trap_009_battery", "TRAP", 0, False, ("directional", "utility", "free_slot")),
    ("trap_012_mine", "TRAP", 0, True, ("mine", "free_slot", "non_retreatable", "dynamic_grant")),
    ("trap_013_blower", "TRAP", 0, False, ("directional", "free_slot")),
    ("trap_015_tree", "TRAP", 3, True, ("roadblock",)),
    ("trap_016_peon", "TRAP", 0, False, ("directional", "utility", "free_slot")),
    ("trap_018_bomb", "TRAP", 0, True, ("mine", "instant", "free_slot", "dynamic_grant")),
    ("trap_019_electric", "TRAP", 0, True, ("utility", "free_slot", "dynamic_grant")),
    ("trap_020_roadblock", "TRAP", 3, True, ("roadblock", "free_slot")),
    ("trap_025_prison", "TRAP", 0, False, ("directional", "emp", "free_slot", "non_retreatable")),
    ("trap_031_sleep", "TRAP", 0, False, ("directional",)),
    ("trap_032_mound", "TRAP", 0, True, ("free_slot",)),
    ("trap_034_machst", "TRAP", 0, False, ("directional", "free_slot")),
    ("trap_037_airsup", "TRAP", 0, True, ("non_retreatable",)),
    ("trap_040_canoe", "TRAP", 0, True, ("platform", "free_slot", "non_retreatable")),
    ("trap_041_fcanon", "TRAP", 0, False, ("directional", "turret")),
    (
        "trap_043_dupilr",
        "TRAP",
        0,
        False,
        ("directional", "roadblock", "free_slot", "non_retreatable"),
    ),
    ("trap_044_duruin", "TRAP", 3, True, ("roadblock", "free_slot", "non_retreatable")),
    (
        "trap_045_dublst",
        "TRAP",
        0,
        False,
        ("directional", "mine", "instant", "free_slot", "non_retreatable"),
    ),
    ("trap_046_oxygen", "TRAP", 0, False, ("directional", "free_slot")),
    ("trap_069_buffcard", "TRAP", 0, False, ("directional", "instant", "free_slot")),
    ("trap_071_recyclecard", "TRAP", 0, False, ("directional", "instant", "free_slot")),
    ("trap_084_aidkit", "TRAP", 0, False, ("directional", "instant", "free_slot")),
    (
        "trap_087_allady",
        "TRAP",
        0,
        False,
        (
            "directional",
            "shield",
            "instant",
            "free_slot",
            "non_retreatable",
            "targets_ally",
            "dynamic_grant",
        ),
    ),
    ("trap_099_mhflsb", "TRAP", 0, False, ("directional", "instant", "free_slot")),
    ("trap_112_crsbow", "TRAP", 0, False, ("directional", "turret")),
    ("trap_143_rnfcar", "TRAP", 0, False, ("directional", "instant", "free_slot")),
    ("trap_145_edd", "TRAP", 0, False, ("directional", "free_slot")),
    ("trap_147_spblls", "TRAP", 0, False, ("directional", "turret")),
    ("trap_148_amblls", "TRAP", 0, False, ("directional", "turret")),
    ("trap_161_lrcage", "TRAP", 0, True, ("utility", "free_slot", "non_retreatable")),
    ("trap_163_foolcrate", "TRAP", 3, True, ("roadblock",)),
    ("trap_166_muwork", "TRAP", 0, False, ("directional",)),
    ("trap_202_muworkg", "TRAP", 0, False, ("directional",)),
    ("trap_214_dqballis", "TRAP", 0, False, ("directional", "turret")),
    ("trap_215_dqcrsbow", "TRAP", 0, False, ("directional", "turret")),
    ("trap_338_almytw", "TRAP", 0, False, ("directional", "turret")),
    ("trap_417_shielder", "TRAP", 0, False, ("directional", "free_slot")),
    ("trap_419_enhancer", "TRAP", 0, False, ("directional", "instant", "free_slot")),
    ("trap_421_repairman", "TRAP", 0, False, ("directional", "free_slot")),
    ("trap_423_bondtw", "TRAP", 0, False, ("directional", "turret")),
    ("trap_440_xbalis", "TRAP", 0, False, ("directional", "turret")),
    ("trap_449_xbspgun", "TRAP", 0, False, ("directional", "turret")),
    ("trap_478_xbcanoe", "TRAP", 0, True, ("platform", "free_slot", "non_retreatable")),
    ("trap_630_xb2als", "TRAP", 0, False, ("directional", "turret")),
    ("trap_742_gasbot", "TRAP", 0, False, ("directional", "turret")),
    ("trap_743_gasbota", "TRAP", 0, False, ("directional", "turret")),
    ("trap_744_gasbotb", "TRAP", 0, False, ("directional", "turret")),
    ("trap_771_bqrnge", "TRAP", 0, False, ("directional", "turret")),
    ("trap_772_bqrngea", "TRAP", 0, False, ("directional", "turret")),
    ("trap_773_bqrngeb", "TRAP", 0, False, ("directional", "turret")),
    ("trap_786_fxdtwr", "TRAP", 0, False, ("directional", "turret")),
    ("trap_1105_accrate", "TRAP", 3, True, ("roadblock",)),
    ("trap_1508_lhmine", "TRAP", 0, True, ("mine", "non_retreatable")),
    ("trap_1509_lhbot", "TRAP", 0, False, ("directional", "turret")),
    ("trap_1644_akbowf", "TRAP", 0, False, ("directional", "turret")),
    ("token_10000_silent_healrb", "TOKEN", 0, True, ("shield", "medic")),
    ("token_10001_deepcl_tentac", "TOKEN", 1, True, ()),
    ("token_10003_cgbird_bird", "TOKEN", 0, True, ("shield",)),
    ("token_10004_otter_motter", "TOKEN", 1, True, ()),
    ("token_10005_mgllan_drone1", "TOKEN", 0, True, ("air",)),
    ("token_10005_mgllan_drone2", "TOKEN", 1, True, ()),
    ("token_10005_mgllan_drone3", "TOKEN", 0, False, ("air",)),
    ("token_10006_vodfox_doll", "TOKEN", 0, True, ("emp", "free_slot")),
    ("token_10008_cqbw_box", "TOKEN", 0, True, ()),
    ("token_10009_weedy_cannon", "TOKEN", 0, False, ("air",)),
    ("token_10011_beewax_oblisk", "TOKEN", 1, True, ()),
    ("token_10012_rosmon_shield", "TOKEN", 2, True, ()),
    ("token_10013_robin_mine", "TOKEN", 0, True, ("mine", "free_slot")),
    ("token_10014_bstalk_crab", "TOKEN", 1, True, ()),
    ("token_10015_dusk_drgn", "TOKEN", 1, True, ()),
    ("token_10016_rfrost_mine", "TOKEN", 0, True, ("emp", "free_slot")),
    ("token_10017_skadi2_dedant", "TOKEN", 0, True, ("shield", "medic")),
    ("token_10018_robrta_mach", "TOKEN", 0, False, ("shield", "free_slot")),
    ("token_10019_nearl2_sword", "TOKEN", 1, True, ()),
    ("token_10020_ling_soul2", "TOKEN", 1, False, ("air",)),
    ("token_10021_blkngt_hypnos", "TOKEN", 1, True, ()),
    ("token_10022_kazema_shadow", "TOKEN", 1, True, ()),
    ("token_10024_ebnhlz_rcube", "TOKEN", 0, True, ()),
    ("token_10025_doroth_recttp", "TOKEN", 0, True, ("mine", "free_slot")),
    ("token_10028_vigil_wolf", "TOKEN", 2, True, ()),
    ("token_10029_slent2_protrb", "TOKEN", 0, True, ()),
    ("token_10030_mlyss_wtrman", "TOKEN", 1, True, ()),
    ("token_10031_swire2_gdtrap", "TOKEN", 0, True, ()),
    ("token_10032_jesca2_jckshd", "TOKEN", 1, True, ()),
    ("token_10033_ela_grzmot", "TOKEN", 0, True, ("mine", "free_slot", "air")),
    ("token_10034_ray_sndbst", "TOKEN", 0, True, ()),
    ("token_10035_wisdel_wward", "TOKEN", 0, True, ("shield",)),
    ("token_10037_mitm_trshrb", "TOKEN", 0, True, ()),
    ("token_10039_ulpia_block", "TOKEN", 1, True, ()),
    ("token_10040_siege2_vlion", "TOKEN", 0, True, ()),
    ("token_10042_tecno_puppet", "TOKEN", 1, True, ()),
    ("token_10043_necras_skeltn", "TOKEN", 1, False, ("directional",)),
    ("token_10044_wulfen_mine", "TOKEN", 0, True, ("mine", "free_slot")),
    ("token_10050_monstr_prosts", "TOKEN", 0, True, ()),
    ("token_10051_radian_tower1", "TOKEN", 0, True, ()),
    ("token_10054_phatm2_encdool", "TOKEN", 0, True, ()),
    ("token_10055_phatm2_mndclv", "TOKEN", 0, True, ()),
    ("token_10056_angel2_target", "TOKEN", 0, True, ()),
    ("token_10057_svash2_eagle1", "TOKEN", 0, True, ("emp",)),
    ("token_10057_svash2_eagle2", "TOKEN", 0, True, ("emp",)),
    ("token_10057_svash2_eagle3", "TOKEN", 0, False, ("emp",)),
    ("token_10058_sbell2_icetgt", "TOKEN", 0, True, ()),
    ("token_10063_buddy_bddg", "TOKEN", 1, True, ()),
    ("token_10064_wang_stone1", "TOKEN", 0, True, ()),
    ("token_10065_demetr_dmtpos", "TOKEN", 0, True, ()),
    ("token_10066_closur_ourbase", "TOKEN", 0, True, ()),
    ("token_10067_toledo_tldptm", "TOKEN", 0, True, ()),
    ("token_10068_kalts2_mtship", "TOKEN", 1, False, ("air",)),
    ("token_10069_mcnist_mcgraf", "TOKEN", 0, False, ("directional",)),
    ("token_10070_aphris_pc", "TOKEN", 0, True, ()),
    ("token_10071_aglna2_agairp", "TOKEN", 0, True, ()),
)

_COMPAT_SETS_CACHE: dict[str, frozenset[str]] | None = None


def get_compat_token_sets() -> dict[str, frozenset[str]]:
    """从属性描述符表派生向后兼容集合（无硬编码离散集合，供 bridge/v9_mechanics 对齐引用）。"""
    global _COMPAT_SETS_CACHE
    if _COMPAT_SETS_CACHE is not None:
        return _COMPAT_SETS_CACHE

    free_slot: set[str] = set()
    directional: set[str] = set()
    non_facing: set[str] = set()
    instant: set[str] = set()
    non_retreatable: set[str] = set()
    water_plat: set[str] = set()
    dyn_grant: set[str] = set()
    route_obs: set[str] = set()
    mine_bomb: set[str] = set()
    emp_ctrl: set[str] = set()
    shield_plat: set[str] = set()
    battery_util: set[str] = set()
    can_hit_air: set[str] = set()
    pure_medic: set[str] = set()
    targets_ally: set[str] = set()
    explicit_dir_turrets: set[str] = set()

    for uid, prof, _blk, sym_range, tags in _OFFLINE_UNIT_ATTRS:
        tset = set(tags)
        if "free_slot" in tset:
            free_slot.add(uid)
        if "directional" in tset:
            directional.add(uid)
            if "turret" in tset or prof == "TOKEN":
                explicit_dir_turrets.add(uid)
        if sym_range and "directional" not in tset and "turret" not in tset:
            non_facing.add(uid)
        if "instant" in tset:
            instant.add(uid)
        if "non_retreatable" in tset or (prof == "TRAP" and "instant" in tset):
            non_retreatable.add(uid)
        if "platform" in tset:
            water_plat.add(uid)
            shield_plat.add(uid)
        if "dynamic_grant" in tset:
            dyn_grant.add(uid)
        if "roadblock" in tset:
            route_obs.add(uid)
        if "mine" in tset:
            mine_bomb.add(uid)
        if "emp" in tset:
            emp_ctrl.add(uid)
        if "shield" in tset:
            shield_plat.add(uid)
        if "utility" in tset:
            battery_util.add(uid)
        if "air" in tset:
            can_hit_air.add(uid)
        if "medic" in tset:
            pure_medic.add(uid)
        if "targets_ally" in tset:
            targets_ally.add(uid)

    _COMPAT_SETS_CACHE = {
        "FREE_SLOT_TOKEN_IDS": frozenset(free_slot),
        "DIRECTIONAL_TOKEN_IDS": frozenset(directional - explicit_dir_turrets)
        | frozenset(
            uid
            for uid, prof, _b, _s, tags in _OFFLINE_UNIT_ATTRS
            if prof == "TRAP" and "directional" in tags and "turret" not in tags
        ),
        "EXPLICIT_DIRECTIONAL_SKILL_OR_TURRET_IDS": frozenset(directional | explicit_dir_turrets),
        "NON_FACING_SUMMON_TOKEN_IDS": frozenset(non_facing),
        "INSTANT_CONSUME_TOKEN_IDS": frozenset(instant),
        "NON_RETREATABLE_TOKEN_IDS": frozenset(non_retreatable),
        "WATER_PLATFORM_TOKEN_IDS": frozenset(water_plat),
        "DYNAMIC_GRANT_TOKEN_IDS": frozenset(dyn_grant),
        "ROUTE_OBSTACLE_TOKEN_IDS": frozenset(route_obs),
        "MINE_OR_BOMB_TOKEN_IDS": frozenset(mine_bomb),
        "EMP_OR_CONTROL_TOKEN_IDS": frozenset(emp_ctrl),
        "SHIELD_OR_PLATFORM_TOKEN_IDS": frozenset(shield_plat),
        "BATTERY_OR_UTILITY_TOKEN_IDS": frozenset(battery_util),
        "CAN_HIT_AIR_VIRTUAL_IDS": frozenset(can_hit_air),
        "PURE_MEDIC_VIRTUAL_IDS": frozenset(pure_medic),
        "TARGETS_ALLY_TOKEN_IDS": frozenset(targets_ally),
    }
    return _COMPAT_SETS_CACHE


def classify_unit_from_official_data(
    unit_id: str,
    char_entry: Mapping[str, Any],
    skill_table: Mapping[str, Any],
    range_table: Mapping[str, Any],
) -> TokenMechanicsSpec:
    """纯粹基于官方解包表属性与描述文本推导任意 ``TRAP`` / ``TOKEN`` 机制画像。"""
    uid = str(unit_id).strip()
    prof = str(char_entry.get("profession") or "TRAP").strip().upper()
    name = str(char_entry.get("name") or uid)
    pos = str(char_entry.get("position") or "NONE").strip().upper()
    phases = [ph for ph in (char_entry.get("phases") or ()) if isinstance(ph, Mapping)]
    ph_last = phases[-1] if phases else {}
    kfs = ph_last.get("attributesKeyFrames") or ()
    kf_data = (kfs[-1].get("data") or {}) if kfs and isinstance(kfs[-1], Mapping) else {}
    block_cnt = int(kf_data.get("blockCnt") or 0)
    max_hp = float(kf_data.get("maxHp") or 0.0)
    range_id = str(ph_last.get("rangeId")) if ph_last.get("rangeId") else None

    desc_raw = str(char_entry.get("description") or "")
    sk_descs: list[str] = []
    sk_names: list[str] = []
    for sk in char_entry.get("skills") or ():
        if not isinstance(sk, Mapping):
            continue
        sid = str(sk.get("skillId") or "")
        s_entry = skill_table.get(sid) if sid else None
        if isinstance(s_entry, Mapping):
            lvs = s_entry.get("levels") or ()
            if lvs and isinstance(lvs[-1], Mapping):
                sk_names.append(str(lvs[-1].get("name") or ""))
                sk_descs.append(str(lvs[-1].get("description") or ""))

    full_raw = "\n".join([name, desc_raw, *sk_names, *sk_descs])
    clean_text = clean_rich_text(full_raw)

    all_sym = (
        all(
            is_range_rot90_symmetric(
                str(ph["rangeId"]) if ph.get("rangeId") else None,
                range_table,
            )
            for ph in phases
        )
        if phases
        else True
    )
    has_dir_hint = any(kw in clean_text for kw in _DIRECTIONAL_TEXT_HINTS) or any(
        tag in uid.lower() for tag in _EXPLICIT_TURRET_PREFIXES
    )
    is_rot90_sym = all_sym and not has_dir_hint

    # 属性驱动判定
    is_water_plat = ("水上" in clean_text and "平台" in clean_text) or (
        "water" in uid.lower() and "platform" in clean_text
    )
    is_route_obs = (
        "改变敌人的行进路线" in clean_text
        or "改变敌人行进路线" in clean_text
        or "阻挡路线" in clean_text
        or (
            prof == "TRAP"
            and (
                "障碍" in name
                or "废墟" in name
                or "封阻" in name
                or block_cnt >= 3
                and "侦测" not in name
                and "干扰" not in name
            )
        )
    )
    is_instant = (
        ("部署后" in clean_text and ("立即" in clean_text or "触发后自身消失" in clean_text))
        or "触发后自身消失" in clean_text
        or "投掷后爆炸" in clean_text
        or "立即爆炸" in clean_text
    )
    targets_ally = any(
        k in clean_text
        for k in (
            "为目标及其周围的我方",
            "面前的干员",
            "面前干员",
            "身前一名干员",
            "攻击范围内一名友方",
        )
    )
    is_free_slot = (
        prof == "TRAP"
        or ("不会受到攻击" in clean_text and block_cnt == 0)
        or "不计入部署" in clean_text
        or "不消耗部署" in clean_text
    )
    is_retreatable = not (
        is_water_plat
        or ("不可撤退" in clean_text)
        or ("仅可被相邻的我方单位攻击" in clean_text)
        or ("废墟" in name)
        or ("支柱" in name)
        or (is_instant and prof == "TRAP")
        or "地雷" in name
    )
    can_hit_air = pos == "ALL" or any(
        k in clean_text for k in ("空中", "飞行", "无人机", "击落", "对空")
    )
    is_pure_medic = (
        ("医疗" in name or "治疗" in clean_text) and ("伤害" not in clean_text) and prof == "TOKEN"
    )
    is_dyn_grant = is_instant or "地雷" in name or "干扰装置" in name

    # 类别归因
    if is_route_obs:
        cat = "roadblock"
    elif any(k in clean_text for k in ("地雷", "引爆", "炸", "爆炸")):
        cat = "mine_or_bomb"
    elif any(k in clean_text for k in ("晕眩", "眩晕", "束缚", "禁锢", "脆弱", "干扰", "隐匿")):
        cat = "emp_or_control"
    elif is_water_plat or any(k in clean_text for k in ("屏障", "护盾", "庇护", "治疗")):
        cat = "shield_or_platform"
    elif prof == "TRAP":
        cat = "battery_or_utility"
    else:
        cat = "combat_summon"

    return TokenMechanicsSpec(
        unit_id=uid,
        name=name,
        profession=prof,
        position=pos,
        block_cnt=block_cnt,
        max_hp=max_hp,
        range_id=range_id,
        is_rot90_symmetric=is_rot90_sym,
        is_free_slot=is_free_slot,
        choose_facing=not is_rot90_sym,
        is_water_platform=is_water_plat,
        is_route_obstacle=is_route_obs,
        is_instant_consume=is_instant,
        is_retreatable=is_retreatable,
        targets_ally=targets_ally,
        is_dynamic_grant=is_dyn_grant,
        can_hit_air=can_hit_air,
        is_pure_medic=is_pure_medic,
        category=cat,
        clean_text=clean_text,
    )


def derive_non_facing_token_ids(
    character_table: Mapping[str, Any],
    range_table: Mapping[str, Any],
    *,
    skill_table: Mapping[str, Any] | None = None,
) -> frozenset[str]:
    """从官方 ``character_table`` 与 ``range_table`` 纯属性驱动推导全向/免朝向召唤物与装置集合。"""
    compat = get_compat_token_sets()
    explicit_dir = compat["EXPLICIT_DIRECTIONAL_SKILL_OR_TURRET_IDS"]
    sk_tbl = skill_table or {}
    derived: set[str] = set()
    for cid_raw, info in character_table.items():
        if not isinstance(info, Mapping):
            continue
        cid = str(cid_raw).strip()
        if not cid or cid in explicit_dir:
            continue
        prof = str(info.get("profession") or "").strip().upper()
        if prof not in ("TOKEN", "TRAP"):
            continue
        spec = classify_unit_from_official_data(cid, info, sk_tbl, range_table)
        if spec.is_rot90_symmetric:
            derived.add(cid)
    return frozenset(derived)


class MechanicsRegistry:
    """通用机制注册表：统一属性驱动解析装置、卡牌、地形、Rune 黑板与敌方词条。"""

    def __init__(
        self,
        specs_by_id: Mapping[str, TokenMechanicsSpec] | None = None,
    ) -> None:
        self.specs_by_id: dict[str, TokenMechanicsSpec] = dict(specs_by_id or {})
        self._compat = get_compat_token_sets()

    @classmethod
    def from_tables(
        cls,
        character_table: Mapping[str, Any],
        skill_table: Mapping[str, Any],
        range_table: Mapping[str, Any],
    ) -> MechanicsRegistry:
        specs: dict[str, TokenMechanicsSpec] = {}
        for uid, c_entry in character_table.items():
            if not isinstance(c_entry, Mapping):
                continue
            prof = str(c_entry.get("profession") or "").strip().upper()
            if prof in ("TRAP", "TOKEN"):
                specs[str(uid)] = classify_unit_from_official_data(
                    str(uid), c_entry, skill_table, range_table
                )
        return cls(specs)

    def lookup_unit(self, unit_id: str) -> TokenMechanicsSpec | None:
        return self.specs_by_id.get(str(unit_id or "").strip())

    def is_water_platform(self, entry: Mapping[str, Any]) -> bool:
        if entry.get("is_water_platform") is not None:
            return bool(entry["is_water_platform"])
        if entry.get("water_only") is not None:
            return bool(entry["water_only"])
        if str(entry.get("behavior") or "").strip().lower() == "platform":
            return True
        uid = str(
            entry.get("token_id")
            or entry.get("unitId")
            or entry.get("unit_id")
            or entry.get("id")
            or ""
        ).strip()
        spec = self.specs_by_id.get(uid)
        if spec is not None:
            return spec.is_water_platform
        return uid in self._compat["WATER_PLATFORM_TOKEN_IDS"]

    def is_route_obstacle(self, entry: Mapping[str, Any]) -> bool:
        if entry.get("obstacle") is not None:
            return bool(entry["obstacle"])
        beh = str(entry.get("behavior") or "").strip().lower()
        if beh == "roadblock":
            return True
        uid = str(
            entry.get("token_id")
            or entry.get("unitId")
            or entry.get("unit_id")
            or entry.get("id")
            or ""
        ).strip()
        spec = self.specs_by_id.get(uid)
        if spec is not None:
            return spec.is_route_obstacle
        if uid in self._compat["ROUTE_OBSTACLE_TOKEN_IDS"]:
            return True
        nm = str(entry.get("name") or "")
        return any(k in nm for k in ("障碍物", "战场废墟", "破碎支柱", "封阻"))

    def is_free_slot(self, entry: Mapping[str, Any], *, default_for_operator: int = 1) -> int:
        for key in ("slot_cost", "deployment_slot_cost"):
            v = entry.get(key)
            if isinstance(v, numbers.Integral) and not isinstance(v, bool) and int(v) >= 0:
                return int(v)
        v9_kind = str(entry.get("v9_kind") or "").strip().lower()
        if v9_kind in ("token", "stage_token"):
            return 0
        uid = str(
            entry.get("token_id")
            or entry.get("unitId")
            or entry.get("unit_id")
            or entry.get("id")
            or ""
        ).strip()
        beh = str(entry.get("behavior") or "").strip().lower()
        nm = str(entry.get("name") or "").strip().lower()
        spec = self.specs_by_id.get(uid)
        if spec is not None and spec.is_free_slot:
            return 0
        if (
            uid in self._compat["FREE_SLOT_TOKEN_IDS"]
            or uid.startswith("trap_")
            or beh in _FREE_SLOT_BEHAVIORS
            or nm in ("roadblock", "障碍物")
        ):
            return 0
        return int(default_for_operator)

    def infer_choose_facing(
        self, entry: Mapping[str, Any], *, is_stage_token: bool = False
    ) -> bool:
        raw_cf = entry.get("choose_facing")
        if isinstance(raw_cf, bool):
            return raw_cf
        if raw_cf is not None:
            return bool(raw_cf)
        v9_kind = str(entry.get("v9_kind") or "").strip().lower()
        uid = str(
            entry.get("token_id")
            or entry.get("unitId")
            or entry.get("unit_id")
            or entry.get("id")
            or ""
        ).strip()
        beh = str(entry.get("behavior") or "").strip().lower()
        nm = str(entry.get("name") or "").strip().lower()
        spec = self.specs_by_id.get(uid)
        if spec is not None:
            return spec.choose_facing
        if is_stage_token or v9_kind in ("token", "stage_token") or uid.startswith("trap_"):
            return uid in self._compat["DIRECTIONAL_TOKEN_IDS"]
        if v9_kind == "summon" or uid.startswith("token_"):
            return uid not in self._compat["NON_FACING_SUMMON_TOKEN_IDS"]
        if nm in ("roadblock", "障碍物") or beh in _FREE_SLOT_BEHAVIORS:
            return uid in self._compat["DIRECTIONAL_TOKEN_IDS"]
        return True

    def is_manual_interactive_device(self, dev: Mapping[str, Any]) -> bool:
        """通用判定关卡静态预置装置是否为可交互/主动触发装置（替代硬编码 4 个 ID）。"""
        dkey = str(dev.get("key") or dev.get("id") or "").strip()
        if not dkey:
            return False
        if bool(dev.get("interactive") or dev.get("manual_id") or dev.get("skill")):
            return True
        spec = self.specs_by_id.get(dkey)
        if spec is not None:
            return (
                spec.profession == "TRAP"
                and (not spec.is_route_obstacle)
                and (
                    spec.category in ("emp_or_control", "battery_or_utility", "mine_or_bomb")
                    or "消耗" in spec.clean_text
                    or "开启" in spec.clean_text
                    or "触发" in spec.clean_text
                )
            )
        return (
            dkey in self._compat["EMP_OR_CONTROL_TOKEN_IDS"]
            or dkey in self._compat["BATTERY_OR_UTILITY_TOKEN_IDS"]
        )

    def classify_category(self, entry: Mapping[str, Any]) -> str:
        uid = str(
            entry.get("token_id")
            or entry.get("unitId")
            or entry.get("unit_id")
            or entry.get("id")
            or ""
        ).strip()
        beh = str(entry.get("behavior") or "").strip().lower()
        spec = self.specs_by_id.get(uid)
        if spec is not None:
            return spec.category
        if self.is_route_obstacle(entry):
            return "roadblock"
        if uid in self._compat["MINE_OR_BOMB_TOKEN_IDS"] or beh in ("blast", "interference-mine"):
            return "mine_or_bomb"
        if uid in self._compat["EMP_OR_CONTROL_TOKEN_IDS"] or beh in (
            "stun-pulse",
            "prison",
            "reveal",
        ):
            return "emp_or_control"
        if (
            self.is_water_platform(entry)
            or uid in self._compat["SHIELD_OR_PLATFORM_TOKEN_IDS"]
            or beh == "barrier"
        ):
            return "shield_or_platform"
        if uid in self._compat["BATTERY_OR_UTILITY_TOKEN_IDS"] or beh in (
            "range-supply",
            "electric-coil",
            "terminal",
        ):
            return "battery_or_utility"
        return "combat_summon"


def parse_runes_and_blackboard(
    runes: Sequence[Mapping[str, Any]] | None,
    *,
    is_challenge: bool = False,
    difficulty: str = "NORMAL",
    is_easy: bool = False,
    rows: int = 0,
    cols: int = 0,
    extra_condition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """统一解析关卡 ``runes`` / ``blackboard`` / ``extraCondition``（纯标准库）。"""
    hp_mul = 1.0
    atk_mul = 1.0
    def_mul = 1.0
    res_add = 0.0
    cost_rate_mul = 1.0
    init_cost_delta = 0.0
    ally_penalty = 0.0
    has_env = bool(extra_condition)
    forbid_rc: set[tuple[int, int]] = set()
    rune_keys: list[str] = []
    eff_easy = bool(is_easy or str(difficulty or "").strip().upper() == "EASY")

    def _active(mask: Any) -> bool:
        if mask in (None, "ALL", 3, "3"):
            return True
        if is_challenge:
            return mask in ("FOUR_STAR", "SIX_STAR", 2, "2")
        if eff_easy:
            return mask in ("EASY", "NORMAL", 1, "1")
        return mask in ("NORMAL", 1, "1")

    for rn in runes or ():
        if not isinstance(rn, Mapping) or not _active(rn.get("difficultyMask")):
            continue
        rkey = str(rn.get("key") or "")
        if rkey:
            rune_keys.append(rkey)
        bb = {
            str(kv.get("key") or ""): kv
            for kv in (rn.get("blackboard") or ())
            if isinstance(kv, Mapping)
        }
        if rkey in ("ebuff_attribute", "enemy_attribute_mul", "enemy_attribute_add"):
            if "max_hp" in bb:
                v = float(bb["max_hp"].get("value") or 1.0)
                hp_mul *= v if "mul" in rkey or rkey == "ebuff_attribute" else 1.0
            if "atk" in bb:
                v = float(bb["atk"].get("value") or 1.0)
                atk_mul *= v if "mul" in rkey or rkey == "ebuff_attribute" else 1.0
            if "def" in bb:
                v = float(bb["def"].get("value") or 1.0)
                def_mul *= v if "mul" in rkey or rkey == "ebuff_attribute" else 1.0
            if "magic_resistance" in bb:
                res_add += float(bb["magic_resistance"].get("value") or 0.0)
        elif rkey == "global_forbid_location" and "location" in bb and rows > 0 and cols > 0:
            loc_str = str(bb["location"].get("valueStr") or "")
            for rb_s, cb_s in _LOC_PAIR_RE.findall(loc_str):
                rt, ct = rows - 1 - int(rb_s), int(cb_s)
                if 0 <= rt < rows and 0 <= ct < cols:
                    forbid_rc.add((rt, ct))
        elif rkey in ("global_cost_recovery_mul", "gbuff_cost"):
            scale_v = float(bb["scale"].get("value") or 1.0) if "scale" in bb else 1.0
            if "scale" in bb:
                cost_rate_mul *= max(0.1, scale_v)
            if scale_v < 1.0:
                ally_penalty = min(2.0, ally_penalty + 0.5)
        elif rkey == "global_initial_cost_add":
            cost_kv = bb.get("cost") if "cost" in bb else bb.get("value")
            if cost_kv is not None:
                delta_c = float(cost_kv.get("value") or 0.0)
                init_cost_delta += delta_c
                if delta_c < 0.0:
                    ally_penalty = min(2.0, ally_penalty + 0.5)
        elif rkey == "char_attribute_mul":
            is_nerf = any(
                float(bb[ak].get("value") or 1.0) < 1.0
                for ak in ("max_hp", "atk", "def", "attack_speed", "block_cnt")
                if ak in bb
            )
            if is_nerf:
                ally_penalty = min(2.0, ally_penalty + 0.5)
        elif rkey == "char_respawntime_mul":
            scale_v = float(bb["scale"].get("value") or 1.0) if "scale" in bb else 1.0
            if scale_v > 1.0:
                ally_penalty = min(2.0, ally_penalty + 0.5)
        elif rkey == "char_cost_add":
            cost_kv = bb.get("cost") if "cost" in bb else bb.get("value")
            delta_c = float(cost_kv.get("value") or 0.0) if cost_kv is not None else 1.0
            if delta_c > 0.0:
                ally_penalty = min(2.0, ally_penalty + 0.5)
        elif rkey == "char_exclude":
            ally_penalty = min(2.0, ally_penalty + 0.5)
        elif rkey in ("env_system_new", "env_gbuff_new", "enemy_dynamic_ability_new"):
            has_env = True

    return {
        "hp_mul": hp_mul,
        "atk_mul": atk_mul,
        "def_mul": def_mul,
        "res_add": res_add,
        "cost_rate_mul": cost_rate_mul,
        "init_cost_delta": init_cost_delta,
        "ally_penalty": ally_penalty,
        "has_env": has_env,
        "forbid_rc": forbid_rc,
        "rune_keys": tuple(rune_keys),
    }


def parse_enemy_mechanics_flags(
    enemy_id: str,
    enemy_db_entry: Mapping[str, Any] | None,
    handbook_entry: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """统一解析 ``enemy_database`` 与 ``enemy_handbook_table``（9 维机制词条 + 属性摘要）。"""
    del enemy_id
    hb = handbook_entry or {}
    db = enemy_db_entry or {}
    tags = [str(t) for t in (hb.get("enemyTags") or db.get("enemyTags") or ())]
    ab_texts = [
        clean_rich_text(str(ab.get("text") or ""))
        for ab in (hb.get("abilityList") or ())
        if isinstance(ab, Mapping)
    ]
    full_text = " ".join(
        [
            str(hb.get("name") or db.get("name") or ""),
            clean_rich_text(str(hb.get("ability") or "")),
            clean_rich_text(str(hb.get("description") or "")),
            *ab_texts,
            *tags,
        ]
    )

    unblockable = float("无法被阻挡" in full_text or "不被阻挡" in full_text)
    stealth = float("隐匿" in full_text or "迷彩" in full_text or "invisible" in full_text.lower())
    rebirth = float(any(k in full_text for k in ("重生", "复活", "第二形态", "无敌")))
    cold = float(any(k in full_text for k in ("寒冷", "冻结")))
    stun = float(any(k in full_text for k in ("晕眩", "眩晕", "束缚", "麻痹", "沉睡")))
    explode = float(any(k in full_text for k in ("自爆", "死亡时", "爆裂", "溅射")))
    shield = float(any(k in full_text for k in ("护盾", "屏障", "减伤", "物理闪避")))
    elem = float(
        any(k in full_text for k in ("元素损伤", "神经损伤", "侵蚀损伤", "灼燃损伤", "凋亡损伤"))
    )
    flying = float(
        str(db.get("motion") or "").upper() == "FLY"
        or "飞行" in full_text
        or "低空悬浮" in full_text
    )

    flags_9 = np.asarray(
        [unblockable, stealth, rebirth, cold, stun, explode, shield, elem, flying],
        dtype=np.float32,
    )
    return {
        "flags_9": flags_9,
        "tags": tuple(tags),
        "clean_text": full_text.strip(),
        "not_count_in_total": bool(db.get("notCountInTotal") or False),
        "damage_type": str(hb.get("damageType") or ""),
        "motion": str(db.get("motion") or "WALK"),
        "apply_way": str(db.get("applyWay") or "NONE"),
    }


def encode_cell_mech_extras_32(
    *,
    rows: int,
    cols: int,
    tile_keys_grid: Sequence[Sequence[str]],
    forbid_rc: Iterable[tuple[int, int]] = (),
    devices: Sequence[Mapping[str, Any]] = (),
    route_must_pass: np.ndarray | None = None,
    chokepoint_score: np.ndarray | None = None,
    highland_coverage: np.ndarray | None = None,
    v8_cell_extras_20: np.ndarray | None = None,
    v9_cell_extras_14: np.ndarray | None = None,
) -> np.ndarray:
    """生成 ``v11`` 统一格级机制通道 ``cell_mech_extras [H*W, 32]``。"""
    n_cells = max(1, int(rows) * int(cols))
    out = np.zeros((n_cells, V11_CELL_MECH_DIM), dtype=np.float32)

    # 0..7: 8 维通用特殊地块正交通道
    for r in range(min(rows, len(tile_keys_grid))):
        row_keys = tile_keys_grid[r]
        for c in range(min(cols, len(row_keys))):
            vec8 = encode_special_tile(row_keys[c])
            idx = r * cols + c
            out[idx, 0:8] = vec8

    # 8: 突袭/规则禁格
    for fr, fc in forbid_rc:
        if 0 <= fr < rows and 0 <= fc < cols:
            out[fr * cols + fc, 8] = 1.0

    # 9..11: 被动/预设装置占据与类型投影
    for dev in devices:
        if not isinstance(dev, Mapping):
            continue
        dr = dev.get("row")
        dc = dev.get("col")
        if isinstance(dr, numbers.Integral) and isinstance(dc, numbers.Integral):
            ri, ci = int(dr), int(dc)
            if 0 <= ri < rows and 0 <= ci < cols:
                idx = ri * cols + ci
                out[idx, 9] = 1.0
                if dev.get("skill_ready"):
                    out[idx, 10] = 1.0
                if dev.get("obstacle"):
                    out[idx, 11] = 1.0

    # 12..14: 路径必经度、咽喉分数、高台覆盖度
    if route_must_pass is not None and route_must_pass.shape[0] == n_cells:
        out[:, 12] = np.clip(route_must_pass, 0.0, 5.0)
    if chokepoint_score is not None and chokepoint_score.shape[0] == n_cells:
        out[:, 13] = np.clip(chokepoint_score, 0.0, 5.0)
    if highland_coverage is not None and highland_coverage.shape[0] == n_cells:
        out[:, 14] = np.clip(highland_coverage, 0.0, 5.0)

    # 15..25: 对齐 v8 格级敌情/防阻挡偏移通道 (v8 cols 9..19)
    if v8_cell_extras_20 is not None and v8_cell_extras_20.shape == (n_cells, 20):
        out[:, 15:26] = v8_cell_extras_20[:, 9:20]

    # 26..31: 对齐 v9 格级装置/改道/落穴/协作通道摘要
    if v9_cell_extras_14 is not None and v9_cell_extras_14.shape == (n_cells, 14):
        out[:, 26] = v9_cell_extras_14[:, 0]  # deployed_crate_here
        out[:, 27] = v9_cell_extras_14[:, 3]  # stage_device_here
        out[:, 28] = v9_cell_extras_14[:, 6]  # chokepoint_divert_potential
        out[:, 29] = v9_cell_extras_14[:, 7]  # route_anti_seal_safe
        out[:, 30] = v9_cell_extras_14[:, 10]  # canoe_platform_here
        out[:, 31] = v9_cell_extras_14[:, 11]  # pit_push_pull_gain

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def encode_roster_mech_matchup_64(
    *,
    role_probs_16: np.ndarray,
    combat_flags_6: np.ndarray,
    penetration_def_3: Sequence[float] = (0.0, 0.0, 0.0),
    penetration_res_3: Sequence[float] = (0.0, 0.0, 0.0),
    v8_mech_16: np.ndarray | None = None,
    v8_matchup_14: np.ndarray | None = None,
    v9_slot_36: np.ndarray | None = None,
) -> np.ndarray:
    """生成 ``v11`` 槽位机制耦合向量 ``roster_mech_matchup [64]``（消灭全零占位）。"""
    out = np.zeros((V11_ROSTER_MECH_MATCHUP_DIM,), dtype=np.float32)
    # 0..15: 16 维职能概率 / 真值标签
    n_r = min(16, int(role_probs_16.shape[0]))
    out[:n_r] = role_probs_16[:n_r]
    # 16..21: 6 维基础战斗标志
    n_f = min(6, int(combat_flags_6.shape[0]))
    out[16 : 16 + n_f] = combat_flags_6[:n_f]
    # 22..27: 破甲 / 破抗对数锚点（DEF=0/500/1200, RES=0/30/60）
    for i in range(min(3, len(penetration_def_3))):
        out[22 + i] = math.log1p(max(0.0, float(penetration_def_3[i])) / 100.0)
    for i in range(min(3, len(penetration_res_3))):
        out[25 + i] = math.log1p(max(0.0, float(penetration_res_3[i])) / 100.0)
    # 28..41: v8_matchup (14)
    if v8_matchup_14 is not None and v8_matchup_14.shape[0] >= 14:
        out[28:42] = v8_matchup_14[:14]
    # 42..53: v8_mech 摘要 (12)
    if v8_mech_16 is not None and v8_mech_16.shape[0] >= 12:
        out[42:54] = v8_mech_16[:12]
    # 54..63: v9_slot 特种/团队拐/再部署关键特征 (10)
    if v9_slot_36 is not None and v9_slot_36.shape[0] >= 36:
        # [is_virtual, skill_ready, is_obstacle, pusher_hook,
        #  dollkeeper, fast_redeploy, redeploy_cd, shelter, inspire, fragile]
        sel = (0, 18, 19, 24, 25, 26, 27, 28, 29, 33)
        for j, s_idx in enumerate(sel):
            out[54 + j] = float(v9_slot_36[s_idx])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def pack_v8_cell_extras_from_v11(
    cell_mech_32: np.ndarray,
    *,
    tile_keys_grid: Sequence[Sequence[str]] | None = None,
    rows: int = 0,
    cols: int = 0,
) -> np.ndarray:
    """从 ``cell_mech_extras [C, 32]`` 兼容映射回 ``v8_cell_extras [C, 20]``。"""
    n_cells = int(cell_mech_32.shape[0])
    out = np.zeros((n_cells, 20), dtype=np.float32)
    out[:, 0:6] = cell_mech_32[:, 0:6]
    # col 6: tunnel_out (from tile_keys if available else col 5)
    out[:, 6] = cell_mech_32[:, 5]
    if tile_keys_grid is not None and rows > 0 and cols > 0:
        for r in range(min(rows, len(tile_keys_grid))):
            for c in range(min(cols, len(tile_keys_grid[r]))):
                tk = str(tile_keys_grid[r][c] or "").lower()
                if "telout" in tk or "rabbithole_out" in tk:
                    out[r * cols + c, 6] = 1.0
    out[:, 7] = cell_mech_32[:, 9]  # predefine_device_tile
    out[:, 8] = cell_mech_32[:, 8]  # challenge_forbid_tile
    out[:, 9:20] = cell_mech_32[:, 15:26]
    return out
