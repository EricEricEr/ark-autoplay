"""以已核实事实复盘，区分有效生命缺口与未知的面板伤害缺口。"""

import hashlib
import json
import math


def fingerprint(plan: dict) -> str:
    return hashlib.sha256(
        json.dumps(plan, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def review_failure(evidence: list[dict]) -> dict:
    """不从胜负或截图缺失推断伤害数值，不自动认定条件不足。"""
    facts, rejected, known_gaps = [], [], []
    for row in evidence:
        if row.get("verified") is not True or not row.get("evidence_id"):
            continue
        facts.append(dict(row))
        if (
            row.get("kind") == "action_rejected"
            and row.get("permanent_for_stage") is True
            and isinstance(row.get("action"), dict)
        ):
            rejected.append(fingerprint(row["action"]))
        if row.get("kind") == "enemy_remaining_hp":
            value = row.get("hp")
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
                and row.get("enemy_id")
            ):
                known_gaps.append(
                    {
                        "enemy_id": row["enemy_id"],
                        "observed_remaining_hp": value,
                        "required_raw_damage": None,
                        "evidence_id": row["evidence_id"],
                    }
                )
    return {
        "facts": facts,
        "avoid_action_fingerprints": sorted(set(rejected)),
        "damage_gaps": known_gaps,
        "damage_gap_unknown": not bool(known_gaps),
        "condition_insufficient_confirmed": False,
        "requires_user_confirmation_to_defer": True,
    }


def remember_plan(stage: dict, plan: dict, *, success: bool, result_id: str, review: dict) -> None:
    """存的是任务打法经验；不把失败动作当成功示范。"""
    identity = fingerprint(plan)
    entries = stage.setdefault("plans", [])
    item = next((r for r in entries if r["fingerprint"] == identity), None)
    if item is None:
        item = {
            "fingerprint": identity,
            "plan": plan,
            "successes": 0,
            "failures": 0,
            "result_ids": [],
            "reviews": [],
        }
        entries.append(item)
    if result_id in item["result_ids"]:
        return
    item["result_ids"].append(result_id)
    item["successes" if success else "failures"] += 1
    item["reviews"].append(review)


def successful_plan(stage: dict) -> dict | None:
    """优先复用成功经验；最终合法性仍由当前账号及权限重新检查。"""
    entries = [r for r in stage.get("plans", []) if r["successes"] > 0]
    if not entries:
        return None
    entries.sort(key=lambda r: (-r["successes"], r["failures"], r["fingerprint"]))
    return entries[0]["plan"]
