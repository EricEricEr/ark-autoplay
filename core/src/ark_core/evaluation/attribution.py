"""4 路正交失败归因器与标准化动作执行日志契约（纯 Python 标准库）。

对齐 ``SPEC.md`` §3.3：
严禁把所有非 ``eye`` 败局一律标为 ``hand``。基于执行层记录的 7 个标准证据字段
（``pre_action_costs``、``post_action_costs``、``blocked_by_cost_or_limit``、
``diamond_detect_reason``、``touch_dispatched``、``touch_error``、
``action_cooldown_suppressed``），将败局正交拆分至 4 个根因模块：
1. ``eye``：导航 / 结算 / OCR / 画面识别异常；
2. ``hand``：仅当 ``touch_dispatched=True`` 且发生真实触控异常或合法格静态坐标偏离；
3. ``brain``：模型决策失误（费用或人口限制、费用/阻挡突变导致合法格菱形未弹出、
   冷却抑制、选人/选格/朝向/撤退时机错误）；
4. ``strategy_deficit``：阵容练度不足、输出/阻挡/对策职能硬缺口。
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AttributionCategory = Literal[
    "eye",
    "hand",
    "brain",
    "strategy_deficit",
    "none",
]

STANDARD_EVIDENCE_FIELDS: tuple[str, ...] = (
    "pre_action_costs",
    "post_action_costs",
    "blocked_by_cost_or_limit",
    "diamond_detect_reason",
    "touch_dispatched",
    "touch_error",
    "action_cooldown_suppressed",
)

_EYE_REASON_TOKENS: tuple[str, ...] = (
    "screencap_failed",
    "capture_unavailable",
    "frame_black",
    "black_frame",
    "hud_mismatch",
    "ocr_error",
    "vision_error",
    "eye_state_mismatch",
    "settlement_failed",
    "avg_skip_failed",
)

_HAND_DIAMOND_REASONS: frozenset[str] = frozenset(
    {
        "static_coord_drift",
        "touch_coordinate_drift",
        "tile_projection_mismatch",
        "touch_missed_target",
        "touch_lost",
        "touch_failed",
    }
)

_BRAIN_DIAMOND_REASONS: frozenset[str] = frozenset(
    {
        "cost_insufficient",
        "cost_changed",
        "cost_or_block_changed",
        "block_changed",
        "unit_limit_reached",
        "block_or_tile_occupied",
        "tile_unbuildable",
        "offscreen_tile_rejected",
        "missing_aborted_cost_or_block",
        "unspent_ghost_deploy",
        "unverified_ghost_deploy",
        "action_cooldown_suppressed",
        "blind_action_rejected",
        "blocked_tile_cooldown",
    }
)

_EYE_EVENT_NAMES: frozenset[str] = frozenset(
    {
        "PureVisualCaptureUnavailable",
        "LifecycleCaptureUnavailable",
        "HeartbeatUnavailable",
        "NavError",
        "SettlementError",
    }
)


def _opt_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None
    return float(val)


def _opt_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        return None
    return int(val)


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


@dataclass
class ActionExecutionRecord:
    """单步动作执行证据记录（含 7 个标准归因证据字段）。"""

    action_type: str = ""
    operator_name: str = ""
    slot_key: str = ""
    location: list[int] | None = None
    tick: int | None = None
    t_ms: int | None = None
    success: bool = True
    is_virtual_slot: bool = False

    # 7 个标准证据字段（SPEC §3.3）
    pre_action_costs: float | None = None
    post_action_costs: float | None = None
    blocked_by_cost_or_limit: bool = False
    diamond_detect_reason: str | None = None
    touch_dispatched: bool = False
    touch_error: str | None = None
    action_cooldown_suppressed: bool = False

    # 辅助诊断字段
    reverted_ghost_deploy: bool = False
    remaining_slots: int | None = None
    expected_cost: float | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionExecutionRecord:
        loc_raw = data.get("location")
        loc_norm: list[int] | None = None
        if (
            isinstance(loc_raw, (list, tuple))
            and len(loc_raw) == 2
            and _opt_int(loc_raw[0]) is not None
            and _opt_int(loc_raw[1]) is not None
        ):
            loc_norm = [int(loc_raw[0]), int(loc_raw[1])]

        return cls(
            action_type=str(data.get("action_type") or data.get("type") or ""),
            operator_name=str(
                data.get("operator_name") or data.get("name") or ""
            ),
            slot_key=str(data.get("slot_key") or data.get("id") or ""),
            location=loc_norm,
            tick=_opt_int(data.get("tick")),
            t_ms=_opt_int(data.get("t_ms")),
            success=bool(data.get("success", True)),
            is_virtual_slot=bool(data.get("is_virtual_slot", False)),
            pre_action_costs=_opt_float(data.get("pre_action_costs")),
            post_action_costs=_opt_float(data.get("post_action_costs")),
            blocked_by_cost_or_limit=bool(
                data.get("blocked_by_cost_or_limit", False)
            ),
            diamond_detect_reason=_opt_str(data.get("diamond_detect_reason")),
            touch_dispatched=bool(data.get("touch_dispatched", False)),
            touch_error=_opt_str(data.get("touch_error")),
            action_cooldown_suppressed=bool(
                data.get("action_cooldown_suppressed", False)
            ),
            reverted_ghost_deploy=bool(data.get("reverted_ghost_deploy", False)),
            remaining_slots=_opt_int(data.get("remaining_slots")),
            expected_cost=_opt_float(data.get("expected_cost")),
            detail=_opt_str(data.get("detail")),
        )


@dataclass
class AttributionResult:
    """整局 4 路正交失败归因结果。"""

    category: AttributionCategory
    subreason: str
    confidence: float = 1.0
    evidence: dict[str, Any] = field(default_factory=dict)
    action_counts: dict[str, int] = field(default_factory=dict)
    legacy_format: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_record(
    item: ActionExecutionRecord | Mapping[str, Any],
) -> ActionExecutionRecord:
    if isinstance(item, ActionExecutionRecord):
        return item
    return ActionExecutionRecord.from_dict(item)


def _has_new_evidence_fields(records: Sequence[ActionExecutionRecord]) -> bool:
    return len(records) > 0


def classify_action_failure(
    record: ActionExecutionRecord | Mapping[str, Any],
) -> tuple[str, str]:
    """对单条失败/受阻动作记录判定归因类别 ``(category, subreason)``。

    关键正交准则：
    - 仅当 ``touch_dispatched=True`` 且存在真实 ``touch_error`` 或静态坐标偏离时标 ``hand``；
    - ``blocked_by_cost_or_limit=True``、因费用或阻挡瞬间变化导致的菱形未弹、
      冷却抑制、屏外/无效格或未扣费幽灵部署统一归为 ``brain``；
    - 视觉抓帧/识别/OCR 异常归为 ``eye``。
    """
    rec = _coerce_record(record)
    reason_low = (rec.diamond_detect_reason or "").strip().lower()
    err_low = (rec.touch_error or "").strip().lower()

    # 1. 感知异常（eye）
    if any(tok in reason_low for tok in _EYE_REASON_TOKENS) or any(
        tok in err_low for tok in _EYE_REASON_TOKENS
    ):
        return ("eye", f"eye:{reason_low or err_low}")

    # 2. 明确属于决策/费用/阻挡/冷却类（brain），优先于 touch_dispatched 判定，
    #    防止“已拖拽但费用或阻挡瞬间变化导致未出菱形”被误标为 hand
    if rec.action_cooldown_suppressed or reason_low == "action_cooldown_suppressed":
        return ("brain", "brain:action_cooldown_suppressed")

    if rec.blocked_by_cost_or_limit:
        return ("brain", "brain:blocked_by_cost_or_limit")

    if reason_low in _BRAIN_DIAMOND_REASONS:
        return ("brain", f"brain:{reason_low}")

    # 3. 真实触控故障或静态坐标偏离（hand）
    if rec.touch_dispatched and rec.touch_error is not None:
        return ("hand", "hand:touch_error")

    if rec.touch_dispatched and reason_low in _HAND_DIAMOND_REASONS:
        return ("hand", f"hand:{reason_low}")

    # 4. 通用 missing_aborted 菱形未弹：结合费用、人口与扣费变化判别 brain vs hand
    if reason_low in ("missing_aborted", "missing_diamond"):
        cost_short = (
            rec.pre_action_costs is not None
            and rec.expected_cost is not None
            and rec.pre_action_costs + 1e-6 < rec.expected_cost
        )
        slot_full = (
            rec.remaining_slots is not None
            and rec.remaining_slots <= 0
            and not rec.is_virtual_slot
        )
        no_cost_drop = (
            rec.pre_action_costs is not None
            and rec.post_action_costs is not None
            and rec.post_action_costs >= rec.pre_action_costs - 0.5
        )
        if cost_short or slot_full or no_cost_drop or not rec.touch_dispatched:
            return ("brain", "brain:diamond_missing_cost_or_block_change")
        return ("brain", "brain:diamond_missing_unconfirmed")

    # 5. 幽灵部署回滚（无真实 touch_error 且未标坐标偏离 -> 费用/合法格时机误判）
    if rec.reverted_ghost_deploy:
        return ("brain", "brain:unspent_ghost_deploy")

    # 6. 非触控派发失败（如盲发未在场单位、手牌缺卡、合法格校验不通过）
    if not rec.touch_dispatched and not rec.success:
        return ("brain", f"brain:{reason_low or 'invalid_action_rejected'}")

    if rec.touch_error is not None:
        return ("hand", "hand:touch_error_unverified")

    return ("brain", f"brain:{reason_low or 'action_execution_failed'}")


def _extract_action_records_from_episode(
    episode: Mapping[str, Any],
    action_records: Sequence[ActionExecutionRecord | Mapping[str, Any]] | None,
    events: Sequence[Mapping[str, Any]] | None,
) -> list[ActionExecutionRecord]:
    if action_records is not None:
        return [_coerce_record(r) for r in action_records]

    raw_ep_recs = episode.get("action_execution_records")
    if isinstance(raw_ep_recs, Sequence) and not isinstance(raw_ep_recs, (str, bytes)):
        return [_coerce_record(r) for r in raw_ep_recs if isinstance(r, Mapping)]

    ml = episode.get("model_loop")
    if isinstance(ml, Mapping):
        raw_ml_recs = ml.get("action_execution_records")
        if isinstance(raw_ml_recs, Sequence) and not isinstance(
            raw_ml_recs, (str, bytes)
        ):
            return [_coerce_record(r) for r in raw_ml_recs if isinstance(r, Mapping)]

    extracted: list[ActionExecutionRecord] = []
    if events is not None:
        for ev in events:
            if not isinstance(ev, Mapping):
                continue
            if ev.get("msg") in ("ActionExecution", "LoopActionExecution"):
                raw_rec = ev.get("record")
                payload: Mapping[str, Any] = (
                    raw_rec if isinstance(raw_rec, Mapping) else ev
                )
                extracted.append(_coerce_record(payload))
    return extracted


def _is_eye_failure(
    episode: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]] | None,
    strategy_hints: Mapping[str, Any] | None,
) -> tuple[bool, str]:
    ml = episode.get("model_loop")
    ml_dict = ml if isinstance(ml, Mapping) else {}
    hints = strategy_hints if isinstance(strategy_hints, Mapping) else {}

    if hints.get("eye_state_mismatch") or episode.get("eye_state_mismatch"):
        return True, "eye:visual_state_mismatch"
    if hints.get("hud_ocr_error") or episode.get("hud_ocr_error"):
        return True, "eye:hud_ocr_error"
    if hints.get("settlement_capture_failed") or episode.get("settlement_capture_failed"):
        return True, "eye:settlement_capture_failed"
    if hints.get("avg_skip_failed") or episode.get("avg_skip_failed"):
        return True, "eye:avg_skip_failed"

    fail_stage = str(episode.get("fail_stage") or "").strip().lower()
    if fail_stage in ("nav", "formation", "start"):
        return True, f"eye:fail_stage_{fail_stage}"

    err = str(episode.get("error") or "").strip().lower()
    for kw in (
        "nav:",
        "startup",
        "endpoint_check_failed",
        "ocr",
        "screencap",
        "black_frame",
        "settlement",
        "avg",
        "shell",
    ):
        if kw in err:
            return True, f"eye:{kw.rstrip(':')}"

    term_cause = str(
        episode.get("terminal_cause") or ml_dict.get("terminal_cause") or ""
    ).strip().lower()
    if term_cause in ("no_state_timeout", "battle_never_started", "left_battle_no_result"):
        return True, f"eye:{term_cause}"

    if events is not None:
        eye_evt_cnt = sum(
            1
            for ev in events
            if isinstance(ev, Mapping) and str(ev.get("msg") or "") in _EYE_EVENT_NAMES
        )
        ticks_val = _opt_int(ml_dict.get("ticks") or episode.get("ticks")) or 0
        if eye_evt_cnt >= 3 and ticks_val <= 2:
            return True, "eye:capture_or_heartbeat_unavailable"

    return False, ""


def _detect_strategy_deficit(
    episode: Mapping[str, Any],
    strategy_hints: Mapping[str, Any] | None,
) -> tuple[bool, str, dict[str, Any]]:
    hints = strategy_hints if isinstance(strategy_hints, Mapping) else {}
    details: dict[str, Any] = {}

    if hints.get("strategy_deficit") is True or episode.get("strategy_deficit") is True:
        details["explicit_strategy_deficit"] = True
        return True, "strategy_deficit:explicit_deficit", details

    missing_roles = hints.get("missing_roles") or episode.get("missing_roles")
    if isinstance(missing_roles, Sequence) and not isinstance(
        missing_roles, (str, bytes)
    ):
        if len(missing_roles) > 0:
            details["missing_roles"] = list(missing_roles)
            return True, "strategy_deficit:missing_required_role", details

    if hints.get("underleveled") is True or episode.get("underleveled") is True:
        details["underleveled"] = True
        return True, "strategy_deficit:roster_underleveled", details

    dps_ratio = _opt_float(hints.get("dps_ratio") or episode.get("dps_ratio"))
    if dps_ratio is not None and dps_ratio < 0.8:
        details["dps_ratio"] = dps_ratio
        return True, "strategy_deficit:dps_insufficient", details

    if hints.get("block_deficit") is True or episode.get("block_deficit") is True:
        details["block_deficit"] = True
        return True, "strategy_deficit:block_insufficient", details

    return False, "", details


def attribute_episode_failure(
    episode: Mapping[str, Any] | None = None,
    *,
    action_records: Sequence[ActionExecutionRecord | Mapping[str, Any]] | None = None,
    events: Sequence[Mapping[str, Any]] | None = None,
    states: Sequence[Mapping[str, Any]] | None = None,
    strategy_hints: Mapping[str, Any] | None = None,
) -> AttributionResult:
    """对单局对局日志做 4 路正交失败归因（``eye`` / ``hand`` / ``brain`` / ``strategy_deficit``）。

    向后兼容旧版不含 7 个动作证据字段的 ``episode.json``，同时对包含完整新字段的
    日志严格拆分失败根因，不再把非 ``eye`` 败局一律标为 ``hand``。
    """
    del states  # 预留与状态序列交叉核验扩展位
    ep = dict(episode or {})
    ml = ep.get("model_loop")
    ml_dict = dict(ml) if isinstance(ml, Mapping) else {}

    battle_result = str(ep.get("battle_result") or "").strip().lower()
    three_star = bool(
        ep.get("three_star_confirmed") or ml_dict.get("three_star_confirmed")
    )
    leak_detected = bool(ep.get("leak_detected") or ml_dict.get("leak_detected"))
    fail_stage = str(ep.get("fail_stage") or "").strip().lower()
    term_cause = str(
        ep.get("terminal_cause") or ml_dict.get("terminal_cause") or ""
    ).strip().lower()

    if (
        battle_result == "win"
        and not leak_detected
        and (three_star or fail_stage in ("", "done"))
    ):
        return AttributionResult(
            category="none",
            subreason="win:three_star_confirmed" if three_star else "win:cleared",
            confidence=1.0,
            evidence={"battle_result": battle_result, "three_star_confirmed": three_star},
            action_counts={},
            legacy_format=False,
        )

    parsed_records = _extract_action_records_from_episode(ep, action_records, events)
    legacy_format = not _has_new_evidence_fields(parsed_records)

    # 1. 优先识别明确眼（eye）故障（导航/结算/OCR/无状态断流/画面异常）
    eye_hit, eye_sub = _is_eye_failure(ep, events, strategy_hints)
    if eye_hit:
        return AttributionResult(
            category="eye",
            subreason=eye_sub,
            confidence=0.95,
            evidence={
                "fail_stage": fail_stage or None,
                "terminal_cause": term_cause or None,
                "error": ep.get("error"),
            },
            action_counts={"total": len(parsed_records)},
            legacy_format=legacy_format,
        )

    # 2. 基于标准动作证据记录进行 4 路精分（非旧格式）
    counts: dict[str, int] = {
        "total": len(parsed_records),
        "success": 0,
        "failed": 0,
        "eye": 0,
        "hand": 0,
        "brain": 0,
        "cooldown_suppressed": 0,
        "blocked_by_cost_or_limit": 0,
        "touch_dispatched": 0,
        "touch_errors": 0,
    }
    subreasons: dict[str, list[str]] = {"eye": [], "hand": [], "brain": []}

    for rec in parsed_records:
        if rec.touch_dispatched:
            counts["touch_dispatched"] += 1
        if rec.touch_error is not None:
            counts["touch_errors"] += 1
        if rec.action_cooldown_suppressed:
            counts["cooldown_suppressed"] += 1
        if rec.blocked_by_cost_or_limit:
            counts["blocked_by_cost_or_limit"] += 1

        is_problem = (
            not rec.success
            or rec.blocked_by_cost_or_limit
            or rec.action_cooldown_suppressed
            or rec.reverted_ghost_deploy
            or rec.touch_error is not None
        )
        if not is_problem:
            counts["success"] += 1
            continue

        counts["failed"] += 1
        cat, sub = classify_action_failure(rec)
        counts[cat] = counts.get(cat, 0) + 1
        subreasons[cat].append(sub)

    if not legacy_format:
        if (
            counts["eye"] > 0
            and counts["eye"] >= counts["hand"]
            and counts["eye"] >= counts["brain"]
        ):
            return AttributionResult(
                category="eye",
                subreason=subreasons["eye"][0],
                confidence=0.9,
                evidence={"action_subreasons": subreasons["eye"]},
                action_counts=counts,
                legacy_format=False,
            )

        if counts["hand"] > 0:
            return AttributionResult(
                category="hand",
                subreason=subreasons["hand"][0],
                confidence=0.95,
                evidence={
                    "hand_failures": counts["hand"],
                    "touch_errors": counts["touch_errors"],
                    "action_subreasons": subreasons["hand"],
                },
                action_counts=counts,
                legacy_format=False,
            )

        if counts["brain"] > 0:
            # 若存在明确练度/缺位硬伤且无明显高频决策卡死，仍可在 strategy_deficit 下标注，
            # 但当动作确实因费用/阻挡/冷却/菱形未弹/选格失误受阻时，归因至 brain
            return AttributionResult(
                category="brain",
                subreason=subreasons["brain"][0],
                confidence=0.9,
                evidence={
                    "brain_failures": counts["brain"],
                    "blocked_by_cost_or_limit": counts["blocked_by_cost_or_limit"],
                    "cooldown_suppressed": counts["cooldown_suppressed"],
                    "action_subreasons": subreasons["brain"],
                },
                action_counts=counts,
                legacy_format=False,
            )

        # 新格式动作均成功派发（或无失败动作记录），检查是否属于策略/练度硬缺口
        strat_hit, strat_sub, strat_ev = _detect_strategy_deficit(ep, strategy_hints)
        actions_sent = _opt_int(ml_dict.get("actions_sent") or ep.get("actions_sent"))
        if actions_sent is None:
            actions_sent = counts["success"]
        if strat_hit:
            return AttributionResult(
                category="strategy_deficit",
                subreason=strat_sub,
                confidence=0.9,
                evidence=strat_ev,
                action_counts=counts,
                legacy_format=False,
            )
        if actions_sent == 0:
            return AttributionResult(
                category="brain",
                subreason="brain:no_effective_action_dispatched",
                confidence=0.8,
                evidence={"actions_sent": actions_sent},
                action_counts=counts,
                legacy_format=False,
            )
        if (
            term_cause in ("out_of_battle", "battle_stalemate_timeout", "stream_end")
            or fail_stage == "done"
        ):
            return AttributionResult(
                category="strategy_deficit",
                subreason="strategy_deficit:cleared_exec_without_exec_fault",
                confidence=0.8,
                evidence={
                    "actions_sent": actions_sent,
                    "terminal_cause": term_cause or None,
                    "leak_detected": leak_detected,
                },
                action_counts=counts,
                legacy_format=False,
            )
        return AttributionResult(
            category="brain",
            subreason=f"brain:battle_unfinished_{term_cause or 'unknown'}",
            confidence=0.7,
            evidence={"terminal_cause": term_cause or None, "actions_sent": actions_sent},
            action_counts=counts,
            legacy_format=False,
        )

    # 3. 旧日志格式向后兼容分支（缺少 7 个新证据字段）
    legacy_reason = str(
        ep.get("legacy_reason") or ep.get("failure_reason") or ep.get("error") or ""
    ).strip()
    legacy_low = legacy_reason.lower()
    actions_sent_old = _opt_int(ml_dict.get("actions_sent") or ep.get("actions_sent")) or 0
    actions_lost_old = _opt_int(ml_dict.get("actions_lost") or ep.get("actions_lost")) or 0
    reverted_old = (
        _opt_int(
            ml_dict.get("unverified_deploys_reverted")
            or ep.get("unverified_deploys_reverted")
        )
        or 0
    )

    strat_hit_old, strat_sub_old, strat_ev_old = _detect_strategy_deficit(
        ep, strategy_hints
    )
    if strat_hit_old and actions_lost_old == 0 and reverted_old == 0:
        return AttributionResult(
            category="strategy_deficit",
            subreason=strat_sub_old,
            confidence=0.85,
            evidence={**strat_ev_old, "legacy_reason": legacy_reason or None},
            action_counts=counts,
            legacy_format=True,
        )

    if any(tok in legacy_low for tok in ("touch_error", "adb_touch_failed", "coord_drift")):
        return AttributionResult(
            category="hand",
            subreason="hand:legacy_touch_error",
            confidence=0.8,
            evidence={"legacy_reason": legacy_reason},
            action_counts=counts,
            legacy_format=True,
        )

    if reverted_old > 0 or actions_lost_old > 0 or "action_lost_or_diamond_aborted" in legacy_low:
        return AttributionResult(
            category="brain",
            subreason="brain:legacy_action_lost_or_diamond_aborted",
            confidence=0.7,
            evidence={
                "actions_lost": actions_lost_old,
                "unverified_deploys_reverted": reverted_old,
                "legacy_reclassified_from_hand": "action_lost_or_diamond_aborted"
                in legacy_low,
            },
            action_counts=counts,
            legacy_format=True,
        )

    if actions_sent_old == 0:
        return AttributionResult(
            category="brain",
            subreason="brain:legacy_zero_actions",
            confidence=0.7,
            evidence={"actions_sent": actions_sent_old},
            action_counts=counts,
            legacy_format=True,
        )

    if term_cause in ("out_of_battle", "battle_stalemate_timeout", "") or fail_stage == "done":
        return AttributionResult(
            category="strategy_deficit",
            subreason="strategy_deficit:legacy_insufficient_roster_or_dps",
            confidence=0.75,
            evidence={
                "actions_sent": actions_sent_old,
                "terminal_cause": term_cause or None,
                "leak_detected": leak_detected,
            },
            action_counts=counts,
            legacy_format=True,
        )

    return AttributionResult(
        category="brain",
        subreason=f"brain:legacy_{term_cause or 'battle_failed'}",
        confidence=0.65,
        evidence={"terminal_cause": term_cause or None, "actions_sent": actions_sent_old},
        action_counts=counts,
        legacy_format=True,
    )


__all__ = [
    "STANDARD_EVIDENCE_FIELDS",
    "ActionExecutionRecord",
    "AttributionCategory",
    "AttributionResult",
    "attribute_episode_failure",
    "classify_action_failure",
]
