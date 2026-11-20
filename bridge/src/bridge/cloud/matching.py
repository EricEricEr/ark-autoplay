"""按真实练度和声明的关卡入口筛选完整作业，不设置份数或动作数上限。"""

from __future__ import annotations

import copy
import re

from bridge.candidate_coverage import (
    _requirements,
    execution_key,
    expand_candidate_coverage,
)
from bridge.stage_modes import execution_mode_plan


def progress_key(code: str) -> tuple[int, int] | None:
    """只解释明确的普通主线关码，不猜测活动或难度解锁状态。"""
    match = re.fullmatch(r"(\d+)-(\d+)", code)
    return tuple(map(int, match.groups())) if match else None


def eligible(entry: dict, roster: dict, capabilities: dict) -> tuple[list[dict], str]:
    """缺少执行条件时单列原因；候选组保留每名合格候选覆盖。"""
    source, job = entry["source"], entry["maa_job"]
    sid, code = str(source["stage_id_raw"]), str(job["stage_name"])
    if source.get("entry_supported") is False:
        return [], "entry_unavailable"
    mode_plan = execution_mode_plan(entry)
    if mode_plan["reason"]:
        return [], mode_plan["reason"]
    access = stage_access_reason(sid, code, capabilities)
    runtime_check = access == "stage_access_unconfirmed" and bool(
        capabilities.get("probe_unconfirmed_stages")
    )
    if access and not runtime_check:
        return [], access
    if source.get("requires_originite") and not capabilities.get("allow_originite"):
        return [], "originite_not_authorized"
    if source.get("requires_medicine") and not capabilities.get("allow_medicine"):
        return [], "medicine_not_authorized"
    owned = {
        op["name"]: {**op, **op.get("extra", {})}
        for op in roster.get("own_opers", [])
        if op.get("name")
    }
    support = int(capabilities.get("support_limit", 1))
    if support not in (0, 1):
        raise ValueError("最多借用一名助战")
    requirements = {
        op["name"]: op for op in source.get("lineup_raw", []) if op.get("name")
    }
    fixed = job.get("opers", [])
    missing = 0
    for option in fixed:
        name = option.get("name")
        if name not in owned:
            missing += 1
            continue
        failed, unknown = _requirements(requirements.get(name, option), owned[name])
        if failed:
            return [], "requirements_not_met"
        if unknown:
            return [], "requirements_unverified"
    if missing > support or (fixed and missing == len(fixed)):
        return [], "squad_unavailable"
    if job.get("groups") or not fixed:
        variants, report = expand_candidate_coverage(
            copy.deepcopy(entry), owned, stage=source.get("stage_metadata", {})
        )
        if report.get("unverified_requirements"):
            unknown_names = {row["name"] for row in report["unverified_requirements"]}
            variants = [
                row
                for row in variants
                if not unknown_names.intersection(
                    row["source"].get("group_assignment", {}).values()
                )
            ]
        for variant in variants:
            variant["source"]["cloud_entry_verification"] = (
                "runtime_required" if runtime_check else "client_confirmed"
            )
        return variants, "candidate_unavailable" if not variants else ""
    result = copy.deepcopy(entry)
    result["source"]["cloud_entry_verification"] = (
        "runtime_required" if runtime_check else "client_confirmed"
    )
    return [result], ""


def stage_access_reason(sid: str, code: str, capabilities: dict) -> str:
    """只用关卡索引先检查入口，避免为未解锁关卡展开整份作业。"""
    blocked = set(capabilities.get("blocked_stages", []))
    if sid in blocked or code in blocked:
        return "stage_blocked"
    allowed = set(capabilities.get("accessible_stages", []))
    stage_key = progress_key(code) if sid.startswith("main_") else None
    progress = progress_key(str(capabilities.get("main_progress", "")))
    if (
        sid in allowed
        or code in allowed
        or (stage_key and progress and stage_key <= progress)
    ):
        return ""
    return "stage_access_unconfirmed"


def ranked_candidates(
    catalog: list[dict], roster: dict, capabilities: dict, completed: set[str]
) -> tuple[list[dict], list[dict]]:
    """保留全部可执行作业，暂不可执行项带原因返回。"""
    jobs, deferred = [], []
    for entry in catalog:
        variants, reason = eligible(entry, roster, capabilities)
        if reason:
            deferred.append(
                {
                    "job_id": entry["source"]["job_id"],
                    "stage": entry["source"]["stage_id_raw"],
                    "reason": reason,
                }
            )
        jobs.extend(
            row for row in variants if execution_key(row["source"]) not in completed
        )
    return jobs, deferred
