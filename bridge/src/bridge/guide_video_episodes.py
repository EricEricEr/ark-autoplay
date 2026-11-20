"""按关卡归档攻略整局：一局一份样本，保留完整录像、观测、动作与标注缺口。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from bridge.convert_guide_videos import fingerprints, member
from bridge.data_paths import data_path
from bridge.guide_video import digest, read_rows, write_json

EPISODE_SCHEMA = "guide_video_episode/1"
DATASET_SCHEMA = "guide_video_episodes/1"
CONDITION_FIELDS = (
    "elite",
    "level",
    "skill",
    "skill_level",
    "skill_mastery",
    "module_level",
    "potential",
    "trust",
)


def stage_identity(record: dict[str, Any]) -> dict[str, str]:
    """普通、突袭保留不同关卡身份，文件夹优先使用玩家可读关卡号。"""
    raw_id = str(record["stage_id"])
    mode = str(record.get("operation_type") or "unknown")
    code = str(record.get("operation") or raw_id)
    model_id = raw_id
    if mode == "challenge" and not raw_id.endswith("#f#"):
        model_id += "#f#"
    safe_code = code if re.fullmatch(r"[A-Za-z0-9_-]+", code) else raw_id
    if not re.fullmatch(r"[A-Za-z0-9_#-]+", safe_code):
        safe_code = "stage-" + hashlib.sha256(raw_id.encode()).hexdigest()[:16]
    suffix = {"normal": "", "challenge": "_突袭"}.get(
        mode, "_" + hashlib.sha256(mode.encode()).hexdigest()[:8]
    )
    return {
        "stage_id": model_id,
        "base_stage_id": raw_id,
        "code": code,
        "operation_type": mode,
        "directory": safe_code + suffix,
    }


def pack_episode(source: Path, target: Path) -> dict[str, Any]:
    """将已转换的单局录像完整归档；稀疏标签不能变成完整动作标注。"""
    target = data_path(target, label="整局样本保存位置")
    if target.exists() or target.is_relative_to(source.resolve()):
        raise ValueError("整局输出须在原件之外的新目录")
    conversion = json.loads(
        member(source, "conversion.json").read_text(encoding="utf-8")
    )
    if (
        conversion.get("schema") != "guide_video_conversion/1"
        or conversion.get("status") != "converted"
    ):
        raise ValueError("整局输入不是完成转换的真实来源")
    expected = conversion["artifacts_sha256"]
    if fingerprints(source) != expected:
        raise ValueError("转换包内容或摘要变化，不能继续沿用旧的整局标签")
    meta = json.loads(member(source, "source.json").read_text(encoding="utf-8"))
    annotations_path = member(source, "annotations.json")
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    matching = [
        record
        for record in meta["source"]["records"]
        if record.get("record_id") == annotations.get("record_id")
    ]
    if len(matching) != 1:
        raise ValueError("整局必须明确关联唯一关卡记录")
    stage = stage_identity(matching[0])
    key = str(meta["video_id"])
    if key != conversion["video_id"] or not re.fullmatch(r"[0-9a-f]{24}", key):
        raise ValueError("整局来源身份不一致")
    analysis_name = annotations["analysis"]
    frames_report = json.loads(
        member(source, analysis_name + "/report.json").read_text()
    )
    observations = read_rows(member(source, "observations.jsonl"))
    decisions = read_rows(member(source, "decisions/samples.jsonl"))
    if (
        not frames_report.get("complete_decode")
        or frames_report.get("decoded_frames") != frames_report.get("nominal_frames")
        or len(observations) != frames_report.get("analysis_frames")
        or not observations
    ):
        raise ValueError("缺少完整录像或规定采样下的全量观测")
    times = [row["frame"]["t_ms"] for row in observations]
    if any(a >= b for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("对局观测时间轴未严格递增")
    frame_ids = {row["frame"]["frame_id"] for row in observations}
    if len(frame_ids) != len(observations):
        raise ValueError("对局中存在重复帧身份")
    decisions.sort(
        key=lambda row: (
            row["evidence"]["before"]["t_ms"],
            row["evidence"]["after"]["t_ms"],
            row["sample_id"],
        )
    )
    seen = set()
    actions = []
    for position, decision in enumerate(decisions):
        if decision["sample_id"] in seen or decision["video_id"] != key:
            raise ValueError("动作重复或混入另一局录像")
        seen.add(decision["sample_id"])
        before, after = decision["evidence"]["before"], decision["evidence"]["after"]
        if before["frame_id"] not in frame_ids or after["frame_id"] not in frame_ids:
            raise ValueError("动作不属于本局观测时间轴")
        if before["t_ms"] >= after["t_ms"]:
            raise ValueError("动作前后时间倒置")
        actions.append(
            {
                "action_id": decision["sample_id"],
                "order": position,
                "time_interval_ms": [before["t_ms"], after["t_ms"]],
                "before_frame": before["frame_id"],
                "after_frame": after["frame_id"],
                "action": decision["action"],
                "state_before": decision["state"],
                "review": decision["review"],
                "policy_eligible": decision["policy_eligible"],
                "source_decision": decision,
            }
        )
    # 归档不能把稀疏标签自动变成完整标注；完整性须有逐局全量复核声明。
    inventory_review = annotations.get("action_inventory_review") or {}
    inventory_complete = inventory_review.get("complete") is True
    if inventory_complete:
        review = inventory_review.get("review") or {}
        if (
            review.get("status") != "reviewed"
            or review.get("method")
            not in {"assistant_visual_review", "human_visual_review"}
            or not review.get("reviewer")
            or inventory_review.get("first_frame_id")
            != observations[0]["frame"]["frame_id"]
            or inventory_review.get("last_frame_id")
            != observations[-1]["frame"]["frame_id"]
        ):
            raise ValueError("完整动作标注须有覆盖整局的明确复核声明")
    coverage = {
        "whole_recording_preserved": True,
        "complete_observation_stream_for_declared_sampling": True,
        "decoded_video_frames": frames_report["decoded_frames"],
        "analysis_frames": len(observations),
        "analysis_fps": frames_report.get("analysis_fps"),
        "last_decoded_frame_t_ms": frames_report["last_t_ms"],
        "action_annotations_complete": inventory_complete,
        "action_annotation_scope": "exhaustive_visual_review"
        if inventory_complete
        else "sparse_visual_review",
        "exhaustive_action_review": inventory_review if inventory_complete else None,
        "control_events_complete": bool(
            annotations.get("control_inventory_review", {}).get("complete")
        ),
        "frame_annotations_complete": annotations.get("frame_annotations_complete")
        is True,
        "known_actions": len(actions),
        "known_action_evidence_intervals_ms": [
            row["time_interval_ms"] for row in actions
        ],
        "action_inventory_unverified_ranges_ms": []
        if inventory_complete
        else [[0, frames_report["last_t_ms"]]],
        "unknown_history_requires_reset": not inventory_complete
        or any(not row["policy_eligible"] for row in actions),
        "note": "保存完整对局与全部已标注动作；未标注时段不是空动作，也不是等待动作",
    }
    target.mkdir(parents=True)
    recording = target / "recording"
    recording.mkdir()
    for relative in [*expected, "conversion.json"]:
        original = member(source, relative)
        copied = recording / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, copied)
        if digest(copied) != digest(original):
            raise ValueError("整局归档原件拷贝摘要变化")
    starts: dict[int, list[str]] = {}
    for action in actions:
        starts.setdefault(action["before_frame"], []).append(action["action_id"])
    with (target / "trajectory.jsonl").open("w", encoding="utf-8") as output:
        for step, observation in enumerate(observations):
            frame = observation["frame"]
            action_ids = starts.get(frame["frame_id"], [])
            row = {
                "schema": "guide_video_episode_step/1",
                "step": step,
                "t_ms": frame["t_ms"],
                "frame": {**frame, "path": "recording/" + frame["path"]},
                "observation": observation,
                "observation_root": "recording",
                "known_action_ids": action_ids,
                "action_label_status": "known_events_present"
                if action_ids
                else (
                    "no_policy_event_starts_at_frame"
                    if inventory_complete
                    else "unlabelled"
                ),
                "may_contain_unlabelled_actions": not inventory_complete,
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (target / "actions.jsonl").open("w", encoding="utf-8") as output:
        for action in actions:
            output.write(json.dumps(action, ensure_ascii=False) + "\n")
    control_events = annotations.get("control_events") or []
    with (target / "control_events.jsonl").open("w", encoding="utf-8") as output:
        for event in control_events:
            output.write(json.dumps(event, ensure_ascii=False) + "\n")
    write_json(target / "coverage.json", coverage)
    result = annotations.get("battle_result") or {"value": "unknown"}
    roster = annotations.get("roster") or []
    episode = {
        "schema": EPISODE_SCHEMA,
        "dataset": "guide_video",
        "sample_unit": "episode",
        "episode_id": key,
        "stage": stage,
        "source_video_id": key,
        "video_sha256": meta["video_sha256"],
        "source_record_id": annotations["record_id"],
        "source_url": meta["source"]["canonical_url"],
        "video_context": annotations.get("video_context") or {},
        "video": {
            "path": "recording/original.mp4",
            "sha256": meta["video_sha256"],
            "duration_ms_from_source": meta.get("playback", {}).get("timelength"),
        },
        "roster": roster,
        "map_devices": annotations.get("map_devices") or [],
        "squad_review": annotations.get("squad_review"),
        "roster_condition_fields": list(CONDITION_FIELDS),
        "roster_condition_masks": [
            {
                name: name in (operator.get("conditions") or {})
                for name in CONDITION_FIELDS
            }
            for operator in roster
        ],
        "battle_result": result,
        "annotation_assessment": annotations.get("annotation_assessment") or {},
        "operator_observations": annotations.get("operator_observations") or [],
        "control_inventory_review": annotations.get("control_inventory_review") or {},
        "coverage": coverage,
        "counts": {
            "episodes": 1,
            "observations": len(observations),
            "known_actions": len(actions),
            "eligible_policy_actions": sum(row["policy_eligible"] for row in actions),
            "control_events": len(control_events),
        },
        "files": {
            "trajectory": "trajectory.jsonl",
            "actions": "actions.jsonl",
            "coverage": "coverage.json",
            "decision_package": "recording/decisions",
            "control_events": "control_events.jsonl",
        },
        "files_sha256": {
            path.relative_to(target).as_posix(): digest(path)
            for path in sorted(target.rglob("*"))
            if path.is_file()
        },
    }
    write_json(target / "episode.json", episode)
    return episode


def organize_episodes(converted: Path, out: Path) -> dict[str, Any]:
    """按关卡收集全部已转换单局，不以动作数量或是否有标签过滤整局样本。"""
    converted = converted.resolve()
    out = data_path(out, label="按关卡整理的对局目录")
    if out.exists() or out.is_relative_to(converted) or converted.is_relative_to(out):
        raise ValueError("请选择原转换包之外、尚不存在的新输出目录")
    report = json.loads(
        member(converted, "conversion-report.json").read_text(encoding="utf-8")
    )
    if report.get("schema") != "guide_video_conversion/1":
        raise ValueError("不支持的转换包格式")
    out.mkdir(parents=True)
    index = []
    failures = []
    for item in report["results"]:
        if item["status"] != "converted":
            failures.append(
                {"video_id": item["video_id"], "reason": "source_conversion_failed"}
            )
            continue
        key = item["video_id"]
        if not re.fullmatch(r"[0-9a-f]{24}", key):
            raise ValueError("无效来源身份")
        source = converted / "videos" / key
        annotations = json.loads(
            member(source, "annotations.json").read_text(encoding="utf-8")
        )
        meta = json.loads(member(source, "source.json").read_text(encoding="utf-8"))
        matches = [
            record
            for record in meta["source"]["records"]
            if record.get("record_id") == annotations["record_id"]
        ]
        if len(matches) != 1:
            raise ValueError("对局无法唯一确定关卡")
        stage = stage_identity(matches[0])
        relative = Path("stages") / stage["directory"] / "episodes" / key
        episode = pack_episode(source, out / relative)
        index.append(
            {
                "episode_id": key,
                "stage_id": stage["stage_id"],
                "stage_code": stage["code"],
                "operation_type": stage["operation_type"],
                "path": relative.as_posix(),
                "episode_sha256": digest(out / relative / "episode.json"),
                "observations": episode["counts"]["observations"],
                "known_actions": episode["counts"]["known_actions"],
                "action_annotations_complete": episode["coverage"][
                    "action_annotations_complete"
                ],
            }
        )
    with (out / "index.jsonl").open("w", encoding="utf-8") as stream:
        for row in index:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    dataset = {
        "schema": DATASET_SCHEMA,
        "dataset": "guide_video",
        "sample_unit": "episode",
        "episodes": len(index),
        "stages": len({row["stage_id"] for row in index}),
        "episodes_by_stage": dict(Counter(row["stage_id"] for row in index)),
        "observations": sum(row["observations"] for row in index),
        "known_actions": sum(row["known_actions"] for row in index),
        "fully_action_annotated_episodes": sum(
            row["action_annotations_complete"] for row in index
        ),
        "partial_action_annotated_episodes": sum(
            not row["action_annotations_complete"] for row in index
        ),
        "index_sha256": digest(out / "index.jsonl"),
        "failed_sources": failures,
    }
    write_json(out / "DATASET.json", dataset)
    return dataset


def main(argv: list[str] | None = None) -> None:
    """输出按关卡组织的整局样本，不覆盖之前的决策点数据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converted", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            organize_episodes(args.converted, args.out), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
