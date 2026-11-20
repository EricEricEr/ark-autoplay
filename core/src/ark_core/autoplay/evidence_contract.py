"""统一截图身份、动作效果与结算证据；接口受理不等于游戏状态变化。"""

import math
import re
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, TypeGuard

CONTRACT_VERSION = 3
DIRECTIONS = {"Right", "Down", "Left", "Up"}


def frame_ref(observation: Any) -> dict | None:
    """只接受观察端生成的当前帧引用，不从动作台账构造画面事实。"""
    if not observation.frame_id or type(observation.capture_ns) is not int:
        return None
    return {
        "frame_id": observation.frame_id,
        "capture_ns": observation.capture_ns,
        "account": observation.account,
        "attempt_scope": observation.attempt_scope,
        "auto_deploy_disabled_observed": observed(observation).get("auto_deploy_active") is False,
        "stage_code": getattr(observation, "stage_code", None),
        "operation_type": getattr(observation, "operation_type", None),
        "pixels_sha256": getattr(observation, "pixels_sha256", None),
        "in_battle": observation.in_battle,
    }


def _has_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def frame_matches(
    frame: dict | None, *, account: str, attempt: str, stage_code: str, operation_type: str
) -> TypeGuard[dict]:
    """实际显示的关卡身份须与本次任务预期匹配。"""
    return bool(
        isinstance(frame, dict)
        and isinstance(stage_code, str)
        and stage_code
        and isinstance(operation_type, str)
        and operation_type
        and frame.get("frame_id")
        and type(frame.get("capture_ns")) is int
        and frame["capture_ns"] >= 0
        and _has_digest(frame.get("pixels_sha256"))
        and frame.get("account") == account
        and frame.get("attempt_scope") == attempt
        and frame.get("stage_code") == stage_code
        and frame.get("operation_type") == operation_type
    )


def later_frame(first: dict, last: dict, *, require_change: bool = True) -> bool:
    """同一画面重新取样也不能冒充独立的效果证据。"""
    return (
        type(first.get("capture_ns")) is int
        and type(last.get("capture_ns")) is int
        and last["capture_ns"] > first["capture_ns"]
        and first.get("frame_id") != last.get("frame_id")
        and (not require_change or first.get("pixels_sha256") != last.get("pixels_sha256"))
    )


def execution_snapshot(observation: Any, action: dict) -> dict:
    """持久化与本命令有关的事实，便于重启后只读核对。"""
    raw = observed(observation)
    units = raw.get("deployed", [])
    location = action.get("location") if action.get("type") == "Deploy" else None
    deployed = (
        [
            {
                key: deepcopy(row[key])
                for key in (
                    "name",
                    "row",
                    "col",
                    "location",
                    "direction",
                    "skill_active",
                    "skill_ready",
                    "sp_current",
                )
                if key in row
            }
            for row in units
            if isinstance(row, dict)
            and (
                row.get("name") == action.get("name")
                or location is not None
                and _xy(row) == location
            )
        ]
        if isinstance(units, list)
        else []
    )
    state = {"deployed": deployed, "deployed_complete": _complete(raw, "deployed")}
    if location is not None:
        for field in ("observed_empty_cells", "observed_occupied_cells"):
            if _listed_cell(raw, field, location):
                state[field] = [deepcopy(location)]
        hand = raw.get("hand")
        if isinstance(hand, list):
            fields = (
                "name",
                "cost",
                "available",
                "cooling",
                "field_observed_mask",
                "observed_fields",
                "numeric_value_masks",
            )
            state["hand"] = [
                {key: deepcopy(row[key]) for key in fields if key in row}
                for row in hand
                if isinstance(row, dict) and row.get("name") == action.get("name")
            ]
        if type(raw.get("costs")) is int:
            state["costs"] = raw["costs"]
    for key in ("in_speedup", "bullet_time_active", "auto_deploy_active", "retreat_confirmations"):
        if key in raw:
            state[key] = deepcopy(raw[key])
    return {"frame": frame_ref(observation), "paused": observation.paused, "observed": state}


def snapshot_observation(snapshot: dict) -> Any:
    frame = snapshot["frame"]
    return SimpleNamespace(
        **{
            key: frame.get(key)
            for key in (
                "frame_id",
                "capture_ns",
                "account",
                "attempt_scope",
                "stage_code",
                "operation_type",
                "pixels_sha256",
                "in_battle",
            )
        },
        paused=snapshot.get("paused"),
        features={"observed": snapshot["observed"]},
    )


def observed(observation: Any) -> dict:
    features = observation.features
    value = features.get("observed", {}) if isinstance(features, dict) else {}
    return value if isinstance(value, dict) else {}


def _unit(raw: dict, name: str | None) -> dict | None:
    if not name:
        return None
    values = raw.get("deployed")
    if not isinstance(values, list):
        return None
    rows = [row for row in values if isinstance(row, dict) and row.get("name") == name]
    return rows[0] if len(rows) == 1 else None


def _complete(raw: dict, field: str) -> bool:
    values = raw.get(field)
    flags = raw.get("_list_complete")
    direct = raw.get(field + "_complete")
    nested = flags.get(field) if isinstance(flags, dict) else None
    return (
        isinstance(values, list)
        and all(
            isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"]
            for row in values
        )
        and False not in (direct, nested)
        and True in (direct, nested)
    )


def _xy(unit: dict | None) -> list | None:
    if unit is None:
        return None
    row_col = [unit.get("col"), unit.get("row")]
    coordinates = row_col if _valid_cell(row_col) else None
    location = unit.get("location")
    if _valid_cell(location):
        return location if coordinates in (None, location) else None
    return coordinates


def _valid_cell(location: object) -> TypeGuard[list[int]]:
    return (
        isinstance(location, list)
        and len(location) == 2
        and all(type(axis) is int and axis >= 0 for axis in location)
    )


def _listed_cell(raw: dict, field: str, location: list[int]) -> bool:
    cells = raw.get(field)
    return isinstance(cells, list) and any(_valid_cell(cell) and cell == location for cell in cells)


def _ready_card(raw: dict, name: str | None) -> bool:
    from ark_core.training.observed_units import field_allowed

    cards = raw.get("hand")
    if not name or not isinstance(cards, list):
        return False
    matching = [card for card in cards if isinstance(card, dict) and card.get("name") == name]
    if len(matching) != 1:
        return False
    card = matching[0]
    cost, points = card.get("cost"), raw.get("costs")
    return (
        card.get("available") is True
        and card.get("cooling") is not True
        and field_allowed(card, "available", "available")
        and field_allowed(card, "cost", "cost")
        and type(cost) is int
        and type(points) is int
        and 0 <= cost <= points
    )


def unit_location(raw: dict, name: str | None) -> list | None:
    return _xy(_unit(raw, name))


@dataclass(frozen=True)
class Effect:
    """未知不会被解释成失败，也不会进入已执行历史。"""

    applied: bool | None
    reason: str


def action_effect(action: dict, before: Any, after: Any, *, strict: bool = False) -> Effect:
    """仅用同一账号、同一尝试内的前后独立画面确认可观测变化。"""
    first, last = frame_ref(before), frame_ref(after)
    if not first or not last:
        return Effect(None, "缺少独立截图身份")
    if (
        not first["account"]
        or first["account"] != last["account"]
        or not first["attempt_scope"]
        or first["attempt_scope"] != last["attempt_scope"]
    ):
        return Effect(None, "账号或对局证据范围不一致")
    if first["frame_id"] == last["frame_id"] or last["capture_ns"] <= first["capture_ns"]:
        return Effect(None, "动作后画面不是较新的独立观察")
    if before.in_battle is not True:
        return Effect(None, "动作前未确认正在战斗")
    if strict and (
        after.in_battle is not True
        or not later_frame(first, last)
        or not first["stage_code"]
        or not first["operation_type"]
        or first["stage_code"] != last["stage_code"]
        or first["operation_type"] != last["operation_type"]
    ):
        return Effect(None, "缺少同一关卡内较新的战斗画面")
    old, new = observed(before), observed(after)
    kind, name = action.get("type"), action.get("name")
    prior, current = _unit(old, name), _unit(new, name)
    if kind == "Deploy":
        location = action.get("location")
        if not _valid_cell(location):
            return Effect(None, "部署目标格未指定")
        old_units = old.get("deployed") or []
        already_seen = any(
            row.get("name") == name or _xy(row) == location
            for row in old_units
            if isinstance(row, dict)
        )
        empty = _listed_cell(old, "observed_empty_cells", location)
        occupied = _listed_cell(old, "observed_occupied_cells", location)
        scoped = strict and empty and _ready_card(old, name)
        if (
            not already_seen
            and not occupied
            and (scoped or _complete(old, "deployed"))
            and (
                _xy(current) == location and not _listed_cell(new, "observed_empty_cells", location)
            )
        ):
            facing = action.get("direction")
            if facing in DIRECTIONS and (current is None or current.get("direction") != facing):
                return Effect(None, "目标格已见对应干员，部署朝向与要求不符或未识别")
            if strict and facing not in DIRECTIONS:
                return Effect(None, "部署朝向未指定")
            return Effect(True, "部署前已核实目标可用，部署后在指定格观测到朝向一致的单位")
    elif kind == "Retreat":
        absent = _complete(new, "deployed") and not any(
            r.get("name") == name for r in new.get("deployed", [])
        )
        if prior is not None and absent:
            if strict and name not in (new.get("retreat_confirmations") or []):
                return Effect(None, "单位已离场，缺少主动撤退证据")
            return Effect(True, "撤退前对应单位在场，撤退后完整清单确认已离场")
    elif kind == "Skill" and prior is not None and current is not None:
        if prior.get("skill_active") is False and current.get("skill_active") is True:
            return Effect(True, "同一单位技能状态从未释放变为释放中")
        # 瞬发技能须同时有就绪变化和明确数值消耗，缺一项仍为未知。
        old_sp, new_sp = prior.get("sp_current"), current.get("sp_current")
        if (
            prior.get("skill_ready") is True
            and current.get("skill_ready") is False
            and isinstance(old_sp, (int, float))
            and not isinstance(old_sp, bool)
            and isinstance(new_sp, (int, float))
            and not isinstance(new_sp, bool)
            and math.isfinite(old_sp)
            and math.isfinite(new_sp)
            and old_sp > new_sp >= 0
        ):
            return Effect(True, "技能就绪消失且同一单位技力数值发生消耗")
    elif kind == "SpeedUp":
        a, b = old.get("in_speedup"), new.get("in_speedup")
        if type(a) is bool and type(b) is bool and a != b:
            return Effect(True, "前后画面倍速状态已切换")
    elif kind == "BulletTime":
        if strict:
            a, b = old.get("bullet_time_active"), new.get("bullet_time_active")
            if type(a) is bool and type(b) is bool and a != b:
                return Effect(True, "前后画面子弹时间状态已切换")
            return Effect(None, "子弹时间变化未核实")
        if (
            type(before.paused) is bool
            and type(after.paused) is bool
            and before.paused != after.paused
        ):
            return Effect(True, "前后画面暂停状态已切换")
    return Effect(None, "当前前后画面不足以确认该操作的实际效果")


def execution_receipt(
    operation: str,
    action: dict,
    before: Any,
    after: Any,
    transport_acknowledged: bool | None,
    *,
    version: int = 2,
) -> dict:
    effect = action_effect(action, before, after, strict=version >= CONTRACT_VERSION)
    confirmed = effect.applied is True and transport_acknowledged is True
    return {
        "schema": f"autoplay_execution/{version}",
        "operation": operation,
        "action": deepcopy(action),
        "submitted": True,
        "transport_acknowledged": transport_acknowledged,
        "actual_action_success_verified": confirmed,
        "effect_observed": effect.applied is True,
        "applied": True if confirmed else None,
        "effect_reason": effect.reason,
        "receipt_scope": "observed_game_effect" if confirmed else "pending_observation",
        "before": frame_ref(before),
        "after": frame_ref(after),
    }


def valid_execution(
    receipt: dict | None,
    operation: str,
    action: dict,
    account: str | None = None,
    attempt_scope: str | None = None,
) -> bool:
    if not isinstance(receipt, dict) or receipt.get("schema") not in (
        "autoplay_execution/2",
        "autoplay_execution/3",
    ):
        return False
    first, last = receipt.get("before"), receipt.get("after")
    return bool(
        receipt.get("operation") == operation
        and receipt.get("action") == action
        and receipt.get("actual_action_success_verified") is True
        and receipt.get("transport_acknowledged") is True
        and receipt.get("receipt_scope") == "observed_game_effect"
        and receipt.get("applied") is True
        and first
        and last
        and type(first.get("capture_ns")) is int
        and type(last.get("capture_ns")) is int
        and first.get("frame_id") != last.get("frame_id")
        and last.get("capture_ns", -1) > first.get("capture_ns", -1)
        and first.get("account")
        and first.get("account") == last.get("account")
        and (account is None or first.get("account") == account)
        and first.get("attempt_scope")
        and first.get("attempt_scope") == last.get("attempt_scope")
        and (attempt_scope is None or first.get("attempt_scope") == attempt_scope)
    )


def settlement_verified(
    observation: Any, account: str | None = None, attempt_scope: str | None = None
) -> bool:
    """胜负、星数与当前结算截图关联，未知字段不构成通关证明。"""
    result = observation.result
    reference = frame_ref(observation)
    if not result or not reference or type(result.get("victory")) is not bool:
        return False
    if account is not None and reference["account"] != account:
        return False
    if attempt_scope is not None and reference["attempt_scope"] != attempt_scope:
        return False
    if (
        result["victory"]
        and type(result.get("stars")) is not int
        and type(result.get("kills")) is not int
    ):
        return False
    return settlement_evidence_verified(
        result, observation.evidence, reference["frame_id"], account, attempt_scope
    )


def settlement_evidence_verified(
    result: dict,
    evidence: list[dict],
    frame_id: str | None = None,
    account: str | None = None,
    attempt_scope: str | None = None,
) -> bool:
    """持久化结果也必须同时保留结算判定与对应截图引用。"""
    if type(result.get("victory")) is not bool:
        return False
    if (
        result["victory"]
        and type(result.get("stars")) is not int
        and type(result.get("kills")) is not int
    ):
        return False
    references = {
        row.get("frame_id")
        for row in evidence
        if row.get("kind") == "screenshot_observation"
        and row.get("verified") is True
        and (account is None or row.get("account") == account)
        and (attempt_scope is None or row.get("attempt_scope") == attempt_scope)
        and isinstance(row.get("pixels_sha256"), str)
        and len(row["pixels_sha256"]) == 64
    }
    return any(
        row.get("kind") == "settlement"
        and row.get("verified") is True
        and row.get("frame_id") in references
        and (frame_id is None or row.get("frame_id") == frame_id)
        and row.get("victory") == result["victory"]
        and row.get("stars") == result.get("stars")
        and row.get("kills") == result.get("kills")
        for row in evidence
    )


def settlement_for_attempt(result: dict, evidence: list[dict], entry: dict) -> dict | None:
    """结算必须比本局入场证据更新，OCR字段须与同一张结算帧匹配。"""
    if not entry or entry.get("in_battle") is not True:
        return None
    for frame in evidence:
        if frame.get("kind") != "screenshot_observation" or frame.get("verified") is not True:
            continue
        if (
            not frame_matches(
                frame,
                account=entry["account"],
                attempt=entry["attempt_scope"],
                stage_code=entry["stage_code"],
                operation_type=entry["operation_type"],
            )
            or frame.get("in_battle") is not False
            or not later_frame(entry, frame)
        ):
            continue
        if any(
            row.get("kind") == "settlement"
            and row.get("verified") is True
            and row.get("frame_id") == frame["frame_id"]
            and row.get("victory") is result["victory"]
            and row.get("stars") == result.get("stars")
            and row.get("kills") == result.get("kills")
            and row.get("refund") == result.get("refund")
            for row in evidence
        ):
            return frame
    return None
