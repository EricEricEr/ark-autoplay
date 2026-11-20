"""同一证据台账分别报告真实结局、操作确认与自主通关；合成演示不计实战。"""

from typing import Any

from .evidence_contract import CONTRACT_VERSION


def evaluate_task(
    task: Any,
    unseen_stage_ids: set[str] | None = None,
    *,
    teacher_checkpoint_sha256: str | None = None,
) -> dict:
    rows = []
    for result in task.results:
        receipts = [r for r in task.execution_receipts if r.get("attempt") == result["attempt"]]
        stage_id = task.stages[result["stage"]]["stage_id"]
        live = result.get("simulation_only") is False
        current_protocol = result.get("evidence_contract_version") == CONTRACT_VERSION
        recorded_hash = result.get("teacher_checkpoint_sha256")
        matching_model = (
            teacher_checkpoint_sha256 is not None and recorded_hash == teacher_checkpoint_sha256
        )
        verified = bool(
            live
            and current_protocol
            and result.get("autonomy_verified") is True
            and result.get("action_sources") == ["teacher"]
            and result.get("teacher_tactical_actions", 0) > 0
            and result.get("action_effects_unverified") == 0
        )
        rows.append(
            {
                "attempt": result["attempt"],
                "stage_id": stage_id,
                "entered": result["entered"],
                "simulation_only": result.get("simulation_only", True),
                "victory": result["victory"],
                "stars": result.get("stars"),
                "passed": result.get("passed", False),
                "evidence_contract_version": result.get("evidence_contract_version"),
                "autonomy_verified": verified,
                "entry_verified": bool(current_protocol and result.get("entry_verified")),
                "action_sources": result.get("action_sources", []),
                "teacher_checkpoint_sha256": recorded_hash,
                "unseen_stage": (
                    stage_id in unseen_stage_ids
                    if unseen_stage_ids is not None and matching_model
                    else None
                ),
                "submitted_commands": len(receipts),
                "effects_verified": sum(
                    r.get("actual_action_success_verified") is True for r in receipts
                ),
                "effects_unknown": sum(
                    r.get("actual_action_success_verified") is not True for r in receipts
                ),
            }
        )
    live_rows = [r for r in rows if r["simulation_only"] is False and r["entry_verified"]]
    active_entry = (
        task.active is not None
        and not task.simulation_only
        and task.evidence_contract_version == CONTRACT_VERSION
        and bool(task.active.get("entry_observation"))
    )
    return {
        "schema": "autoplay_evaluation/3",
        "attempts": rows,
        "real_entered_attempts": len(live_rows) + int(active_entry),
        "real_entered_unfinished_attempts": int(active_entry),
        "real_settled_attempts": len(live_rows),
        "real_verified_stage_passes": sum(r["passed"] for r in live_rows),
        "axis_assisted_passes": sum(
            r["passed"] and bool({"provided_axis", "reused_axis"} & set(r["action_sources"]))
            for r in live_rows
        ),
        "real_verified_autonomous_wins": sum(r["autonomy_verified"] for r in live_rows),
        "verified_unseen_stage_wins": sum(
            r["autonomy_verified"] and r["unseen_stage"] is True for r in live_rows
        ),
        "unknown_outcomes": sum(r["victory"] is None for r in live_rows),
        "simulation_attempts": sum(r["simulation_only"] for r in rows),
        "unverified_entry_attempts": sum(r["entered"] and not r["entry_verified"] for r in rows),
        "unfinished_attempt_present": task.active is not None,
        "pending_input_present": task.pending_input is not None,
        "unseen_stage_membership_supplied": (
            unseen_stage_ids is not None and teacher_checkpoint_sha256 is not None
        ),
        "current_state": task.state,
    }
