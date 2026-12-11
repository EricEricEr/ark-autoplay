"""战场状态转换：MaaCore 的 ``BattleState`` 回调 / 视觉合成帧 → 协议化状态序列。

背景
----
MaaCore 内部**本就维护**战场数值状态（费用/击杀/待部署栏/已部署干员），但官方
发行版**不通过 asst 接口暴露**。本项目以
``patches/0001-battle-state-callback.patch`` 打补丁后，它会在每个作业动作执行前
发出 ``SubTaskExtraInfo`` + ``what="BattleState"`` 的回调；纯视觉路径（零 MAA 依赖）
同样按同一协议字典结构消费与落盘。

本模块把该状态体转换成**稳定、可版本化**的落盘格式（``battle_states.jsonl``），
供 core 与 unified_policy 侧训练/推理消费。转换职责有三：

1. **字段白名单与规范化**：保留常规字段及 ``v9`` 机制字段（``stage_tokens``、
   ``deployed_tokens``、``summon_cards``、``deployed_summons``、``stage_devices``、
   ``map_obstacles``），规范化手牌 ``slot_cost``、``choose_facing``、可选 ``rect`` /
   ``slot_index``，剔除未知内部细节；
2. **坐标系归一**：上游 ``deployed[].row/col`` 已是**格子坐标**，与 core 的
   ``protocol.State`` 一致，**不做翻转**；
3. **精度标注**：缺失字段绝不伪造 ``0`` 或空列表。

坐标序（**关键，勿改**）
------------------------
- MaaCore 的 ``Point`` 在战场语境下是 **(col, row)**：``loc.y`` → ``row``、
  ``loc.x`` → ``col``，落盘字段名自解释，**下游直接按名取用即可**。
- 注意这与 **episodes 里 deploy 动作**的坐标口径不同：后者是 ``location=[col, row]``，
  core 侧消费时转成 ``[row, col]``。两者不要混用同一条转换规则。

版本
----
``STATE_PROTOCOL_VERSION`` 与 core 的 ``protocol.version.PROTOCOL_VERSION`` 语义对齐；
字段变更必须升版本。
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from typing import Any

from ark_core.features.mechanics_registry import (
    MechanicsRegistry as _MechanicsRegistry,
)
from ark_core.features.mechanics_registry import (
    derive_non_facing_token_ids as _derive_non_facing_token_ids,
)
from ark_core.features.mechanics_registry import (
    get_compat_token_sets as _get_compat_token_sets,
)

from bridge.visual_tactical_perception import (
    normalize_coarse_visual_grid,
    quantize_ally_hp_ratio,
)

STATE_PROTOCOL_VERSION = "0.2.0-battlestate-v9"
"""battle_states.jsonl 的结构版本（字段变更必须升版）。"""

# 由 ark_core.features.mechanics_registry 通用属性驱动派生
# （禁止在本文件维护硬编码 trap_id 集合）
_COMPAT_TOKEN_SETS = _get_compat_token_sets()
_DEFAULT_MECH_REGISTRY = _MechanicsRegistry()

FREE_SLOT_TOKEN_IDS: frozenset[str] = _COMPAT_TOKEN_SETS["FREE_SLOT_TOKEN_IDS"]
FREE_SLOT_BEHAVIORS: frozenset[str] = frozenset(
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
DIRECTIONAL_TOKEN_IDS: frozenset[str] = _COMPAT_TOKEN_SETS["DIRECTIONAL_TOKEN_IDS"]
_EXPLICIT_DIRECTIONAL_SKILL_OR_TURRET_IDS: frozenset[str] = _COMPAT_TOKEN_SETS[
    "EXPLICIT_DIRECTIONAL_SKILL_OR_TURRET_IDS"
]
NON_FACING_SUMMON_TOKEN_IDS: frozenset[str] = _COMPAT_TOKEN_SETS[
    "NON_FACING_SUMMON_TOKEN_IDS"
]
INSTANT_CONSUME_TOKEN_IDS: frozenset[str] = _COMPAT_TOKEN_SETS[
    "INSTANT_CONSUME_TOKEN_IDS"
]
NON_RETREATABLE_TOKEN_IDS: frozenset[str] = _COMPAT_TOKEN_SETS[
    "NON_RETREATABLE_TOKEN_IDS"
]
WATER_PLATFORM_TOKEN_IDS: frozenset[str] = _COMPAT_TOKEN_SETS[
    "WATER_PLATFORM_TOKEN_IDS"
]
DYNAMIC_GRANT_TOKEN_IDS: frozenset[str] = _COMPAT_TOKEN_SETS["DYNAMIC_GRANT_TOKEN_IDS"]


def derive_non_facing_token_ids(
    character_table: Mapping[str, Any],
    range_table: Mapping[str, Any],
) -> frozenset[str]:
    """委托 ``mechanics_registry.derive_non_facing_token_ids`` 推导免朝向集合。"""
    return _derive_non_facing_token_ids(character_table, range_table)


# 落盘字段白名单：上游 BattleState.details / 可见状态里保留的标量键
_KEEP_SCALARS = (
    "in_battle",
    "in_speedup",
    "costs",
    "kills",
    "total_kills",
    "camera_count",
    "stage_name",
    "camera_shift",
    "life",
    "max_dp",
    "unit_limit",
    "remaining_slots",
    "deployed_slots",
    "battle_seconds",
    "map_hw",
)

_HAND_FIELDS = (
    "index",
    "slot_index",
    "id",
    "name",
    "role",
    "role_id",
    "cost",
    "available",
    "cooling",
    "cooldown_rem",
    "rect",
    "is_usual_location",
    "slot_cost",
    "choose_facing",
    "v9_kind",
    "card_key",
    "token_id",
)

_DEPLOYED_FIELDS = (
    "id",
    "name",
    "role",
    "role_id",
    "row",
    "col",
    "direction",
    "skill_ready",
    "skill_type",
    "slot_cost",
    "hp_ratio_coarse",
    "under_pressure",
)

_STAGE_TOKEN_FIELDS = (
    "id",
    "token_id",
    "name",
    "cost",
    "count",
    "stock",
    "available",
    "cooling",
    "cooldown_rem",
    "active_count",
    "max_active",
    "behavior",
    "ground_build_only",
    "ranged_build_only",
    "any_build_only",
    "water_only",
    "choose_facing",
    "obstacle",
    "retreatable",
    "targets_ally",
    "valid_cells",
    "adjacent_to_host",
    "limit_by_host_range",
    "instant_consume",
    "is_water_platform",
    "dynamic_grant",
    "max_uses",
    "used_cnt",
    "remaining_uses",
    "slot_cost",
    "rect",
    "index",
    "slot_index",
)

_DEPLOYED_TOKEN_FIELDS = (
    "id",
    "token_id",
    "name",
    "supply_id",
    "runtime_id",
    "row",
    "col",
    "direction",
    "hp",
    "maxHp",
    "obstacle",
    "retreatable",
    "is_water_platform",
    "behavior",
    "slot_cost",
)

_SUMMON_CARD_FIELDS = (
    "key",
    "id",
    "card_key",
    "owner_id",
    "token_id",
    "name",
    "cost",
    "stock",
    "count",
    "deployed",
    "max_deploy_count",
    "available",
    "cooling",
    "cooldown_rem",
    "choose_facing",
    "deployment_slot_cost",
    "slot_cost",
    "position",
    "targets_ally",
    "valid_cells",
    "adjacent_to_host",
    "limit_by_host_range",
    "instant_consume",
    "retreatable",
    "is_water_platform",
    "dynamic_grant",
    "max_uses",
    "used_cnt",
    "remaining_uses",
    "rect",
    "index",
    "slot_index",
)

_DEPLOYED_SUMMON_FIELDS = (
    "id",
    "runtime_id",
    "card_key",
    "token_id",
    "owner_id",
    "name",
    "row",
    "col",
    "direction",
    "hp",
    "maxHp",
    "skill_ready",
    "skill_type",
    "retreatable",
    "slot_cost",
    "hp_ratio_coarse",
    "under_pressure",
)

_STAGE_DEVICE_FIELDS = (
    "id",
    "runtime_id",
    "manual_id",
    "name",
    "row",
    "col",
    "hp",
    "maxHp",
    "cost",
    "charging",
    "skill_ready",
    "skill_type",
    "is_auto_skill",
    "max_uses",
    "used_cnt",
    "remaining_uses",
    "kind",
)

_MAP_OBSTACLE_FIELDS = (
    "id",
    "runtime_id",
    "name",
    "row",
    "col",
    "hp",
    "maxHp",
    "kind",
    "obstacle",
    "destructible",
)


def _pick(src: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """按白名单取字段（缺失即忽略，不补 None——避免下游把缺字段当成 0）。"""
    return {k: src[k] for k in fields if k in src}


def _normalize_rect(val: Any) -> list[int | float] | None:
    """规范化像素框 `rect = [x, y, w, h]`；非法值返回 `None`。"""
    if not isinstance(val, (list, tuple)) or len(val) != 4:
        return None
    out: list[int | float] = []
    for item in val:
        if isinstance(item, bool) or not isinstance(item, numbers.Real):
            return None
        out.append(int(item) if isinstance(item, numbers.Integral) else float(item))
    return out


def _normalize_nonneg_int(val: Any) -> int | None:
    if (
        isinstance(val, numbers.Integral)
        and not isinstance(val, bool)
        and int(val) >= 0
    ):
        return int(val)
    return None


def infer_default_slot_cost(
    entry: dict[str, Any], *, default_for_operator: int = 1
) -> int:
    """推断手牌/实体部署位消耗：委托 ``mechanics_registry`` 属性驱动判定。"""
    return _DEFAULT_MECH_REGISTRY.is_free_slot(
        entry, default_for_operator=default_for_operator
    )


def infer_default_choose_facing(
    entry: dict[str, Any],
    *,
    is_stage_token: bool = False,
) -> bool:
    """推断部署时是否需要二段朝向选择：委托 ``mechanics_registry`` 属性驱动判定。"""
    return _DEFAULT_MECH_REGISTRY.infer_choose_facing(
        entry, is_stage_token=is_stage_token
    )


_VIRTUAL_CARD_BOOL_FIELDS = (
    "available",
    "cooling",
    "targets_ally",
    "adjacent_to_host",
    "limit_by_host_range",
    "instant_consume",
    "retreatable",
    "is_water_platform",
    "dynamic_grant",
)

_VIRTUAL_CARD_NONNEG_INT_FIELDS = (
    "max_uses",
    "used_cnt",
    "remaining_uses",
)


def _sanitize_virtual_card_mechanics(out: dict[str, Any]) -> None:
    """规范化虚拟道具/召唤卡的结构化机制约束字段（保留存在字段，绝不静默丢弃）。"""
    for b_key in _VIRTUAL_CARD_BOOL_FIELDS:
        if b_key in out and out[b_key] is not None:
            out[b_key] = bool(out[b_key])
    for i_key in _VIRTUAL_CARD_NONNEG_INT_FIELDS:
        if i_key in out and out[i_key] is not None:
            norm_v = _normalize_nonneg_int(out[i_key])
            if norm_v is not None:
                out[i_key] = norm_v
            else:
                out.pop(i_key, None)
    if "valid_cells" in out and out["valid_cells"] is not None:
        raw_vc = out["valid_cells"]
        if isinstance(raw_vc, (list, tuple)):
            norm_cells: list[list[int]] = []
            for pair in raw_vc:
                if (
                    isinstance(pair, (list, tuple))
                    and len(pair) == 2
                    and isinstance(pair[0], numbers.Integral)
                    and not isinstance(pair[0], bool)
                    and isinstance(pair[1], numbers.Integral)
                    and not isinstance(pair[1], bool)
                ):
                    norm_cells.append([int(pair[0]), int(pair[1])])
            out["valid_cells"] = norm_cells
        else:
            out.pop("valid_cells", None)


def _sanitize_optional_box_and_slot(out: dict[str, Any], src: dict[str, Any]) -> None:
    if "rect" in src:
        norm_r = _normalize_rect(src.get("rect"))
        if norm_r is not None:
            out["rect"] = norm_r
        else:
            out.pop("rect", None)
    if "slot_index" in src:
        norm_si = _normalize_nonneg_int(src.get("slot_index"))
        if norm_si is not None:
            out["slot_index"] = norm_si
        else:
            out.pop("slot_index", None)
    if "index" in src:
        norm_i = _normalize_nonneg_int(src.get("index"))
        if norm_i is not None:
            out["index"] = norm_i
        else:
            out.pop("index", None)


def normalize_hand_entry(src: dict[str, Any]) -> dict[str, Any]:
    """按白名单提取并规范化单张手牌记录（补齐 `slot_cost` 与 `choose_facing`）。"""
    out = _pick(src, _HAND_FIELDS)
    _sanitize_optional_box_and_slot(out, src)
    out["slot_cost"] = infer_default_slot_cost(src, default_for_operator=1)
    out["choose_facing"] = infer_default_choose_facing(src, is_stage_token=False)
    return out


def normalize_stage_token_entry(src: dict[str, Any]) -> dict[str, Any]:
    """规范化关卡道具卡条目（默认 `slot_cost=0`）。"""
    out = _pick(src, _STAGE_TOKEN_FIELDS)
    _sanitize_optional_box_and_slot(out, src)
    out["slot_cost"] = infer_default_slot_cost(src, default_for_operator=0)
    out["choose_facing"] = infer_default_choose_facing(src, is_stage_token=True)
    _sanitize_virtual_card_mechanics(out)
    return out


def normalize_summon_card_entry(src: dict[str, Any]) -> dict[str, Any]:
    """规范化召唤物手牌条目（对齐 `slot_cost` 与 `deployment_slot_cost`）。"""
    out = _pick(src, _SUMMON_CARD_FIELDS)
    _sanitize_optional_box_and_slot(out, src)
    sc = infer_default_slot_cost(src, default_for_operator=0)
    out["slot_cost"] = sc
    if "deployment_slot_cost" in out:
        out["deployment_slot_cost"] = sc
    out["choose_facing"] = infer_default_choose_facing(src, is_stage_token=False)
    _sanitize_virtual_card_mechanics(out)
    return out


def _normalize_coord_entity(
    src: dict[str, Any],
    fields: tuple[str, ...],
    *,
    default_slot_cost: int | None = None,
) -> dict[str, Any]:
    out = _pick(src, fields)
    for coord_key in ("row", "col"):
        if coord_key in out:
            raw_v = out[coord_key]
            if isinstance(raw_v, numbers.Integral) and not isinstance(raw_v, bool):
                out[coord_key] = int(raw_v)
            else:
                out.pop(coord_key, None)
    if "slot_cost" in out:
        norm_sc = _normalize_nonneg_int(out["slot_cost"])
        if norm_sc is not None:
            out["slot_cost"] = norm_sc
        elif default_slot_cost is not None:
            out["slot_cost"] = default_slot_cost
        else:
            out.pop("slot_cost", None)
    elif default_slot_cost is not None and "slot_cost" in fields:
        out["slot_cost"] = default_slot_cost
    for bool_key in (
        "skill_ready",
        "charging",
        "obstacle",
        "retreatable",
        "destructible",
        "is_water_platform",
        "is_auto_skill",
    ):
        if bool_key in out and out[bool_key] is not None:
            out[bool_key] = bool(out[bool_key])
    for int_key in ("max_uses", "used_cnt", "remaining_uses"):
        if int_key in out and out[int_key] is not None:
            norm_iv = _normalize_nonneg_int(out[int_key])
            if norm_iv is not None:
                out[int_key] = norm_iv
            else:
                out.pop(int_key, None)
    if "hp_ratio_coarse" in out:
        raw_hp = out["hp_ratio_coarse"]
        if (
            isinstance(raw_hp, numbers.Real)
            and not isinstance(raw_hp, bool)
            and math.isfinite(float(raw_hp))
        ):
            f_hp = float(raw_hp)
            out["hp_ratio_coarse"] = (
                0.0 if f_hp <= 0.0 else quantize_ally_hp_ratio(f_hp)
            )
        else:
            out.pop("hp_ratio_coarse", None)
    if "under_pressure" in out:
        raw_up = out["under_pressure"]
        if isinstance(raw_up, bool):
            out["under_pressure"] = 1 if raw_up else 0
        elif isinstance(raw_up, numbers.Real) and math.isfinite(float(raw_up)):
            out["under_pressure"] = 1 if float(raw_up) >= 0.5 else 0
        else:
            out.pop("under_pressure", None)
    return out


def battle_state_to_record(
    details: dict[str, Any],
    t_ms: int,
    *,
    job_id: int | str | None = None,
    stage_code: str | None = None,
) -> dict[str, Any]:
    """``BattleState`` 回调体 / 可见状态帧 → 一条可落盘的状态记录。

    ``t_ms`` 为相对本局开始的毫秒数（由调用方提供，保证与动作事件同一时间轴）；
    ``job_id`` / ``stage_code`` 用于把状态与其来源作业绑定（便于多局混合分析）。
    """
    rec: dict[str, Any] = {
        "protocol_version": STATE_PROTOCOL_VERSION,
        "t_ms": int(t_ms),
    }
    if job_id is not None:
        rec["job_id"] = job_id
    if stage_code is not None:
        rec["stage_code"] = stage_code

    for k in _KEEP_SCALARS:
        if k in details and details[k] is not None:
            rec[k] = details[k]

    hand = details.get("hand")
    if isinstance(hand, list):
        rec["hand"] = [normalize_hand_entry(h) for h in hand if isinstance(h, dict)]

    deployed = details.get("deployed")
    if isinstance(deployed, list):
        rec["deployed"] = [
            _normalize_coord_entity(d, _DEPLOYED_FIELDS, default_slot_cost=None)
            for d in deployed
            if isinstance(d, dict)
        ]

    stage_tokens = details.get("stage_tokens")
    if isinstance(stage_tokens, list):
        rec["stage_tokens"] = [
            normalize_stage_token_entry(t) for t in stage_tokens if isinstance(t, dict)
        ]

    deployed_tokens = details.get("deployed_tokens")
    if isinstance(deployed_tokens, list):
        rec["deployed_tokens"] = [
            _normalize_coord_entity(dt, _DEPLOYED_TOKEN_FIELDS, default_slot_cost=0)
            for dt in deployed_tokens
            if isinstance(dt, dict)
        ]

    summon_cards = details.get("summon_cards")
    if isinstance(summon_cards, list):
        rec["summon_cards"] = [
            normalize_summon_card_entry(sc)
            for sc in summon_cards
            if isinstance(sc, dict)
        ]

    deployed_summons = details.get("deployed_summons")
    if isinstance(deployed_summons, list):
        rec["deployed_summons"] = [
            _normalize_coord_entity(ds, _DEPLOYED_SUMMON_FIELDS, default_slot_cost=None)
            for ds in deployed_summons
            if isinstance(ds, dict)
        ]

    stage_devices = details.get("stage_devices")
    if isinstance(stage_devices, list):
        rec["stage_devices"] = [
            _normalize_coord_entity(sd, _STAGE_DEVICE_FIELDS, default_slot_cost=None)
            for sd in stage_devices
            if isinstance(sd, dict)
        ]

    map_obstacles = details.get("map_obstacles")
    if isinstance(map_obstacles, list):
        rec["map_obstacles"] = [
            _normalize_coord_entity(mo, _MAP_OBSTACLE_FIELDS, default_slot_cost=None)
            for mo in map_obstacles
            if isinstance(mo, dict)
        ]

    if "coarse_visual_grid" in details and details["coarse_visual_grid"] is not None:
        norm_cvg = normalize_coarse_visual_grid(details["coarse_visual_grid"])
        if norm_cvg is not None:
            rec["coarse_visual_grid"] = norm_cvg

    return rec


def summarize_states(records: list[dict[str, Any]]) -> dict[str, Any]:
    """统计一批状态记录（写进 episode.json，便于快速判断这局有没有采到状态）。

    返回：条数、费用/击杀的取值范围、待部署栏规模、覆盖的时间跨度。
    空列表时返回 ``{"n": 0}``——**不伪造 0 值**，让"没采到"与"采到 0"可区分。

    has_costs / has_kills 语义（D10，2026-10-10）：只在**观测到非零值**时为 True。
    """
    if not records:
        return {"n": 0}
    costs = [r["costs"] for r in records if isinstance(r.get("costs"), int)]
    kills = [r["kills"] for r in records if isinstance(r.get("kills"), int)]
    hand_sizes = [len(r.get("hand") or []) for r in records]
    ts = [r["t_ms"] for r in records if isinstance(r.get("t_ms"), int)]
    out: dict[str, Any] = {
        "n": len(records),
        "protocol_version": STATE_PROTOCOL_VERSION,
        "has_costs": any(c != 0 for c in costs),
        "has_kills": any(k != 0 for k in kills),
        "hand_size_max": max(hand_sizes) if hand_sizes else 0,
    }
    if costs:
        out["costs_range"] = [min(costs), max(costs)]
    if kills:
        out["kills_range"] = [min(kills), max(kills)]
    if ts:
        out["t_ms_range"] = [min(ts), max(ts)]
    return out
