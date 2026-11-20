"""攻略视频证据标注与独立样本导出；未复核预测不充当真实操作日志。"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from bridge.data_paths import data_path
from bridge.guide_video import digest, read_rows, write_json

ANNOTATION_SCHEMA = "guide_video_annotations/1"
SAMPLE_SCHEMA = "guide_video_sample/1"
REVIEW_METHODS = {"assistant_visual_review", "human_visual_review"}
ACTION_TYPES = {"Deploy", "Skill", "Retreat", "SpeedUp", "BulletTime"}
ROSTER_FIELDS = (
    "elite",
    "level",
    "skill",
    "skill_level",
    "skill_mastery",
    "module_level",
    "potential",
    "trust",
)


def propose_ocr(analysis: Path, layout: Path, out: Path) -> dict[str, Any]:
    """从显式画面区域提取未复核数值候选；缺字或多义时保留未知，不修补OCR字符。"""
    out = data_path(out, label="视频识别候选位置")
    if out.exists():
        raise ValueError("候选输出已经存在，请使用新目录")
    boxes = json.loads(layout.read_text(encoding="utf-8"))
    if not boxes or set(boxes) - {"costs", "kills_ratio"}:
        raise ValueError("请明确提供费用或击杀计数的相对画面区域")
    for box in boxes.values():
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in box
            )
            or not 0 <= box[0] < box[2] <= 1
            or not 0 <= box[1] < box[3] <= 1
        ):
            raise ValueError("画面区域必须是0到1之间的左上与右下坐标")
    frames = {row["frame_id"]: row for row in read_rows(analysis / "frames.jsonl")}
    report = json.loads((analysis / "ocr-report.json").read_text(encoding="utf-8-sig"))
    ocr_rows = read_rows(_inside(analysis, report["output_file"]))
    proposals = []
    coverage: Counter = Counter()
    for row in ocr_rows:
        frame = frames[row["frame_id"]]
        if row.get("frame_sha256") != frame["sha256"]:
            raise ValueError("OCR与画面摘要不一致")
        values: dict[str, int] = {}
        raw_texts = {}
        if not row.get("error"):
            words = [
                word for line in row.get("lines", []) for word in line.get("words", [])
            ]
            for name, box in boxes.items():
                selected = [
                    word
                    for word in words
                    if (
                        box[0]
                        <= (word["box"][0] + word["box"][2] / 2) / frame["width"]
                        <= box[2]
                        and box[1]
                        <= (word["box"][1] + word["box"][3] / 2) / frame["height"]
                        <= box[3]
                    )
                ]
                selected.sort(key=lambda word: word["box"][0])
                text = "".join(word["text"].replace(" ", "") for word in selected)
                raw_texts[name] = text
                if name == "costs" and re.fullmatch(r"[0-9]{1,3}", text):
                    values["costs"] = int(text)
                    coverage["costs"] += 1
                elif name == "kills_ratio" and re.fullmatch(r"[0-9]+/[0-9]+", text):
                    kills, total = map(int, text.split("/"))
                    if 0 <= kills <= total and total > 0:
                        values.update(kills=kills, total_kills=total)
                        coverage["kills_ratio"] += 1
        proposals.append(
            {
                "schema": "guide_video_ocr_proposal/1",
                "frame_id": frame["frame_id"],
                "t_ms": frame["t_ms"],
                "frame_sha256": frame["sha256"],
                "state_candidates": values,
                "raw_region_text": raw_texts,
                "review_status": "unreviewed",
                "policy_eligible": False,
                "phase": "not_inferred",
            }
        )
    out.mkdir(parents=True)
    with (out / "proposals.jsonl").open("w", encoding="utf-8") as stream:
        for row in proposals:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema": "guide_video_ocr_proposals/1",
        "frames": len(proposals),
        "numeric_candidates": dict(coverage),
        "policy_labels": 0,
        "ocr_sha256": digest(analysis / report["output_file"]),
        "layout_sha256": digest(layout),
    }
    write_json(out / "report.json", summary)
    return summary


def _inside(root: Path, name: str) -> Path:
    """证据必须是资料根内的相对文件，禁止读取目录外文件。"""
    member = Path(name)
    if member.is_absolute() or ".." in member.parts:
        raise ValueError("证据路径必须是根内相对路径")
    result = (root / member).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError("证据缺失或位于资料根之外")
    return result


def _reviewed(value: dict[str, Any]) -> bool:
    """区分画面复核、自动预测和原始输入日志，不把复核方式伪称为真实输入记录。"""
    return (
        value.get("status") == "reviewed"
        and value.get("method") in REVIEW_METHODS
        and isinstance(value.get("reviewer"), str)
        and bool(value["reviewer"].strip())
    )


def _action_errors(action: dict[str, Any], roster: list[dict], devices: list[dict] | None = None) -> list[str]:
    """战术标签缺少必要参数时只能留作复核，不能用默认格子或朝向补齐。"""
    kind = action.get("type")
    errors = []
    if kind not in ACTION_TYPES:
        errors.append("unsupported_or_missing_action_type")
    if action.get("target_kind") == "map_device":
        matches = [d for d in devices or [] if d.get("name") == action.get("name")
                   and d.get("location") == action.get("location")]
        if kind != "Skill" or len(matches) != 1:
            errors.append("map_device_target_not_reviewed")
    elif action.get("target_kind") not in {None, "operator"}:
        errors.append("unsupported_target_kind")
    elif kind in {"Deploy", "Skill", "Retreat"}:
        names = {row.get("name") for row in roster}
        if not action.get("name") or action.get("name") not in names:
            errors.append("operator_missing_from_reviewed_roster")
    if kind == "Deploy":
        location = action.get("location")
        if (
            not isinstance(location, list)
            or len(location) != 2
            or any(
                not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in location
            )
        ):
            errors.append("deploy_location_missing")
        if action.get("direction") not in {"Up", "Down", "Left", "Right"}:
            errors.append("deploy_direction_missing")
    return errors


def _check_state(state: dict[str, Any]) -> None:
    """只接收实际可见的状态；没有观察到的字段应省略而非填写零值。"""
    allowed = {"costs", "kills", "total_kills", "in_speedup", "hand", "deployed"}
    if set(state) - allowed:
        raise ValueError("状态含未支持字段，请保留在原标注中而非混入监督输入")
    for key in ("costs", "kills", "total_kills"):
        value = state.get(key)
        if key in state and (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("可见数值状态必须为非负有限值")
    if "in_speedup" in state and not isinstance(state["in_speedup"], bool):
        raise ValueError("未识别的倍速不能用数字或字符串冒充布尔观测")
    for key in ("hand", "deployed"):
        if key in state and not isinstance(state[key], list):
            raise ValueError("手牌及部署列表缺失时应省略字段")


def export_annotations(video: Path, annotation_path: Path, out: Path) -> dict[str, Any]:
    """校验视频摘要、画面证据和先后顺序；全部候选留存，合格样本单独标识。"""
    video = video.resolve()
    out = data_path(out, label="视频标注导出位置")
    if out.exists() or out.is_relative_to(video):
        raise ValueError("导出须使用视频资料目录之外的新目录")
    source = json.loads((video / "source.json").read_text(encoding="utf-8"))
    annotation = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    if annotation.get("schema") != ANNOTATION_SCHEMA:
        raise ValueError("不支持的视频标注格式")
    if (
        not source.get("download_complete")
        or digest(video / "original.mp4") != source["video_sha256"]
        or annotation.get("video_sha256") != source["video_sha256"]
    ):
        raise ValueError("标注与视频原件摘要不一致")
    analysis = video / annotation["analysis"]
    report = json.loads(
        _inside(video, annotation["analysis"] + "/report.json").read_text()
    )
    if (
        not report.get("complete_decode")
        or report.get("video_sha256") != source["video_sha256"]
    ):
        raise ValueError("标注没有完整解码证据")
    frames_list = read_rows(_inside(video, annotation["analysis"] + "/frames.jsonl"))
    frames = {row["frame_id"]: row for row in frames_list}
    times = [row["t_ms"] for row in frames_list]
    if len(frames) != len(frames_list) or any(
        a >= b for a, b in zip(times, times[1:], strict=False)
    ):
        raise ValueError("帧身份重复或时间戳未严格递增")

    def evidence(frame_id: int) -> dict[str, Any]:
        if frame_id not in frames:
            raise ValueError("标注引用了未保存的帧")
        frame = frames[frame_id]
        if digest(_inside(analysis, frame["path"])) != frame["sha256"]:
            raise ValueError("画面摘要变化，原标注不可复用")
        return {**frame, "path": annotation["analysis"] + "/" + frame["path"]}

    control_ids = set()
    for event in annotation.get("control_events") or []:
        key = event.get("event_id")
        if not isinstance(key, str) or not key or key in control_ids:
            raise ValueError("控制事件身份重复或缺失")
        control_ids.add(key)
        if not isinstance(event.get("type"), str) or not event["type"]:
            raise ValueError("控制事件必须保留真实类型")
        before, after = evidence(event["before_frame"]), evidence(event["after_frame"])
        if before["t_ms"] >= after["t_ms"] or event.get("time_interval_ms") != [
            before["t_ms"],
            after["t_ms"],
        ]:
            raise ValueError("控制事件与画面时间轴不一致")
        if (
            not _reviewed(event.get("review") or {})
            or event.get("policy_action") is not False
        ):
            raise ValueError("界面控制须经过复核，不能伪造为支持的战术动作")
    control_review = annotation.get("control_inventory_review") or {}
    if control_review.get("complete") is True and not _reviewed(
        control_review.get("review") or {}
    ):
        raise ValueError("控制完整性声明缺少复核记录")

    matching = [
        row
        for row in source["source"]["records"]
        if row.get("record_id") == annotation.get("record_id")
    ]
    if len(matching) != 1:
        raise ValueError("须明确选择该分P关联的一条攻略记录")
    record = matching[0]
    if annotation.get("stage_id") != record["stage_id"]:
        raise ValueError("标注关卡与来源记录不一致")
    roster = annotation.get("roster") or []
    devices = annotation.get("map_devices") or []
    device_names = set()
    for device in devices:
        location = device.get("location")
        if (not device.get("name") or device["name"] in device_names
                or device["name"] in {r.get("name") for r in roster}
                or not _reviewed(device.get("review") or {})
                or not device.get("identity_frames")
                or not isinstance(location, list) or len(location) != 2
                or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in location)):
            raise ValueError("地图装置须有独立名称、坐标及画面复核证据，不能冒充编队成员")
        device_names.add(device["name"])
        for frame in device["identity_frames"]:
            evidence(frame)
    names = [row.get("name") for row in roster]
    if len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError("实际编队的干员身份重复或缺失")
    for row in roster:
        if not row.get("char_id") or not _reviewed(row.get("review") or {}):
            raise ValueError("实际编队成员须有独立身份及画面复核记录")
        refs = row.get("identity_frames") or []
        if not refs:
            raise ValueError("编队身份缺少画面证据")
        for frame in refs:
            evidence(frame)
        defaults = row.get("default_conditions") or {}
        if not isinstance(defaults, dict) or set(defaults) - {"trust"}:
            raise ValueError("默认练度只支持显式授权的信赖，不能代填潜能或模组等级")
        for field in defaults.values():
            if (
                not isinstance(field, dict)
                or not isinstance(field.get("value"), (int, float))
                or isinstance(field["value"], bool)
                or not math.isfinite(field["value"])
                or not 0 <= field["value"] <= 200
                or field.get("source") != "user_default"
                or not isinstance(field.get("user_rule_id"), str)
                or not field["user_rule_id"].strip()
                or not isinstance(field.get("basis"), str)
                or not field["basis"].strip()
            ):
                raise ValueError("默认信赖必须保留数值、用户默认来源及授权依据")
        for key, field in (row.get("conditions") or {}).items():
            if key not in ROSTER_FIELDS:
                raise ValueError("不支持的练度字段；原标注保留但不能静默转换")
            if not isinstance(field, dict) or not isinstance(
                field.get("value"), (int, float)
            ):
                raise ValueError("练度标签须提供数值及证据；未知字段应省略")
            if isinstance(field["value"], bool) or not math.isfinite(field["value"]):
                raise ValueError("练度标签不能是布尔值或非有限数值")
            if not field.get("frames"):
                raise ValueError("练度字段缺少画面证据")
            for frame in field["frames"]:
                evidence(frame)

    squad_review = annotation.get("squad_review") or {}
    squad_valid = (
        squad_review.get("complete") is True
        and squad_review.get("member_count") == len(roster)
        and _reviewed(squad_review.get("review") or {})
        and bool(squad_review.get("frames"))
    )
    for frame in squad_review.get("frames") or []:
        evidence(frame)
    result = annotation.get("battle_result") or {}
    result_valid = result.get("value") in {"win", "lost"} and _reviewed(
        result.get("review") or {}
    )
    result_evidence = evidence(result["frame_id"]) if result_valid else None
    event_ids: set[str] = set()
    samples = []
    for event in annotation.get("events") or []:
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id or event_id in event_ids:
            raise ValueError("候选动作身份缺失或重复")
        event_ids.add(event_id)
        before, after = evidence(event["before_frame"]), evidence(event["after_frame"])
        if before["t_ms"] >= after["t_ms"]:
            raise ValueError("动作前状态必须早于动作后证据，禁止使用未来画面作为输入")
        state = event.get("state") or {}
        _check_state(state)
        action = event.get("action") or {}
        reasons = _action_errors(action, roster, devices)
        if not _reviewed(event.get("review") or {}):
            reasons.append("video_label_not_reviewed")
        if not squad_valid:
            reasons.append("actual_squad_not_reviewed")
        if not state:
            reasons.append("no_visible_pre_action_state")
        if result.get("value") != "win" or not result_valid:
            reasons.append("winning_outcome_not_reviewed")
        if result_evidence and after["t_ms"] > result_evidence["t_ms"]:
            raise ValueError("动作证据发生在已确认结算之后")
        samples.append(
            {
                "schema": SAMPLE_SCHEMA,
                "dataset": "guide_video",
                "sample_id": f"{source['video_id']}:{event_id}",
                "video_id": source["video_id"],
                "video_sha256": source["video_sha256"],
                "annotation_sha256": digest(annotation_path),
                "source_url": source["source"]["canonical_url"],
                "record_id": record["record_id"],
                "stage_id": record["stage_id"],
                "operation_type": record.get("operation_type"),
                "source_index_team": record.get("team"),
                "video_context": annotation.get("video_context") or {},
                "roster": roster,
                "map_devices": devices,
                "actual_squad_review_complete": squad_valid,
                "squad_review": squad_review,
                "roster_conditions_complete": all(
                    set(ROSTER_FIELDS) <= set(row.get("conditions") or {})
                    for row in roster
                )
                and bool(roster),
                "action": action,
                "state": {**state, "t_ms": before["t_ms"]},
                "evidence": {
                    "before": before,
                    "after": after,
                    "result": result_evidence,
                },
                "event_time_interval_ms": [before["t_ms"], after["t_ms"]],
                "review": event.get("review"),
                "policy_eligible": not reasons,
                "ineligible_reasons": reasons,
                "battle_result": result.get("value") if result_valid else "unknown",
                "sequence_semantics": "independent_reviewed_decision",
                "license_status": source.get("license_status", "unknown"),
            }
        )
    out.mkdir(parents=True)
    with (out / "samples.jsonl").open("w", encoding="utf-8") as output:
        for sample in samples:
            output.write(json.dumps(sample, ensure_ascii=False) + "\n")
    summary = {
        "schema": "guide_video_dataset/1",
        "dataset": "guide_video",
        "video_id": source["video_id"],
        "annotation_sha256": digest(annotation_path),
        "samples_sha256": digest(out / "samples.jsonl"),
        "candidate_decisions": len(samples),
        "policy_decisions": sum(row["policy_eligible"] for row in samples),
        "ineligible_reasons": dict(
            Counter(reason for row in samples for reason in row["ineligible_reasons"])
        ),
        "source_index_team_size": len(record.get("team") or []),
        "reviewed_roster_size": len(roster),
        "review_method": "video_evidence_not_input_log",
        "originals_preserved": True,
    }
    write_json(out / "DATASET.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    """只导出显式提供的标注，默认不将自动预测转为策略监督对。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            export_annotations(args.video, args.annotations, args.out),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
