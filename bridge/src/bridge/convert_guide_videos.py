"""批量转换本地攻略视频：保留完整分析流、来源和未知字段，复核决策独立导出。"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from bridge.data_paths import data_path
from bridge.guide_video import SOURCE_SCHEMA, digest, read_rows, write_json
from bridge.guide_video_annotations import _check_state, _reviewed, export_annotations

SCHEMA = "guide_video_conversion/1"
STATE_FIELDS = ("costs", "kills", "total_kills", "in_speedup", "hand", "deployed")


def member(root: Path, relative: str) -> Path:
    """输入文件须在声明的资料根内；不沿符号联接读取根外内容。"""
    name = Path(relative)
    path = (root / name).resolve()
    if (
        name.is_absolute()
        or ".." in name.parts
        or not path.is_relative_to(root.resolve())
    ):
        raise ValueError("资料路径超出已声明根目录")
    if not path.is_file():
        raise ValueError(f"资料缺失：{relative}")
    return path


def unique_rows(path: Path) -> dict[int, dict[str, Any]]:
    """同一帧的识别结果只能出现一次，不能静默覆盖冲突记录。"""
    rows = read_rows(path)
    result = {row["frame_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("同一识别流中存在重复帧身份")
    return result


def fingerprints(root: Path) -> dict[str, str]:
    """逐个产物记录摘要，便于逐份核对转换结果。"""
    return {
        str(path.relative_to(root)).replace("\\", "/"): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "conversion.json"
    }


def convert_video(
    video: Path,
    target: Path,
    *,
    analysis_name: str = "analysis-2fps",
    annotations: Path | None = None,
    proposal_name: str | None = None,
) -> dict[str, Any]:
    """完整转换一段已有原件；OCR候选只作候选，真实复核值另有掩码。"""
    target = data_path(target, label="单视频转换位置")
    if target.is_relative_to(video.resolve()):
        raise ValueError("不能在原视频目录内写入转换产物")
    if annotations is not None:
        annotation_meta = json.loads(annotations.read_text(encoding="utf-8-sig"))
        if annotation_meta.get("analysis") != analysis_name:
            raise ValueError("标注与本次选定的分析版本不一致")
    source_path = member(video, "source.json")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if (
        source.get("schema") != SOURCE_SCHEMA
        or source.get("download_complete") is not True
    ):
        raise ValueError("原件来源不完整，不能当作完整视频转换")
    media = member(video, "original.mp4")
    if digest(media) != source.get("video_sha256"):
        raise ValueError("视频原件摘要不符")
    report_path = member(video, analysis_name + "/report.json")
    frame_path = member(video, analysis_name + "/frames.jsonl")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("schema") != "guide_video_frames/1"
        or report.get("complete_decode") is not True
        or report.get("video_sha256") != source["video_sha256"]
        or report.get("decoded_frames", 0) <= 0
        or report.get("decoded_frames") != report.get("nominal_frames")
    ):
        raise ValueError("缺少完整原视频的解码证据")
    frames = read_rows(frame_path)
    analysis = frame_path.parent
    if not frames or len(frames) != report.get("analysis_frames"):
        raise ValueError("分析帧清单数量不符")
    previous = -1.0
    seen = set()
    for frame in frames:
        timestamp = frame.get("t_ms")
        if (
            not isinstance(timestamp, (int, float))
            or isinstance(timestamp, bool)
            or not math.isfinite(timestamp)
            or timestamp < 0
            or timestamp <= previous
            or frame["frame_id"] in seen
        ):
            raise ValueError("分析帧身份重复或时间戳无效")
        previous = timestamp
        seen.add(frame["frame_id"])
        image = member(analysis, frame["path"])
        if digest(image) != frame["sha256"]:
            raise ValueError("分析画面摘要不符")
    ocr: dict[int, dict[str, Any]] = {}
    ocr_path = None
    if (analysis / "ocr-report.json").is_file():
        ocr_report = json.loads(
            (analysis / "ocr-report.json").read_text(encoding="utf-8-sig")
        )
        ocr_path = member(analysis, ocr_report["output_file"])
        ocr = unique_rows(ocr_path)
        if set(ocr) - seen:
            raise ValueError("OCR引用了分析清单以外的帧")
    proposals: dict[int, dict[str, Any]] = {}
    proposal_file = None
    if proposal_name is not None:
        proposal_file = member(video, proposal_name + "/proposals.jsonl")
        proposal_report = json.loads(
            member(video, proposal_name + "/report.json").read_text()
        )
        if ocr_path is None or proposal_report.get("ocr_sha256") != digest(ocr_path):
            raise ValueError("OCR候选与本次识别版本不一致")
        proposals = unique_rows(proposal_file)
        if set(proposals) - seen:
            raise ValueError("候选引用了分析清单以外的帧")

    target.mkdir(parents=True)
    if annotations is not None:
        annotation_meta = json.loads(annotations.read_text(encoding="utf-8-sig"))
        for relative, expected_sha in (
            annotation_meta.get("evidence_files") or {}
        ).items():
            if not relative.startswith("evidence/"):
                raise ValueError("额外标注证据必须放在独立evidence目录")
            evidence = member(video, relative)
            if digest(evidence) != expected_sha:
                raise ValueError("额外标注证据摘要不符")
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(evidence, destination)
            if digest(destination) != expected_sha:
                raise ValueError("标注证据拷贝后摘要不符")
    shutil.copy2(source_path, target / "source.json")
    shutil.copy2(media, target / "original.mp4")
    if digest(target / "original.mp4") != source["video_sha256"]:
        raise ValueError("转换包原视频拷贝摘要不符")
    destination_analysis = target / analysis_name
    destination_analysis.mkdir(parents=True)
    shutil.copy2(frame_path, destination_analysis / "frames.jsonl")
    shutil.copy2(report_path, destination_analysis / "report.json")
    if ocr_path is not None:
        shutil.copy2(ocr_path, destination_analysis / "ocr.jsonl")
    if proposal_file is not None:
        shutil.copy2(proposal_file, destination_analysis / "ocr-proposals.jsonl")
    package = target / "decisions"
    if annotations is not None:
        shutil.copy2(annotations, target / "annotations.json")
        decisions = export_annotations(video, annotations, package)
    else:
        package.mkdir()
        (package / "samples.jsonl").write_text("", encoding="utf-8")
        decisions = {
            "schema": "guide_video_dataset/1",
            "dataset": "guide_video",
            "video_id": source["video_id"],
            "candidate_decisions": 0,
            "policy_decisions": 0,
            "ineligible_reasons": {"annotations_missing": 1},
            "samples_sha256": digest(package / "samples.jsonl"),
        }
        write_json(package / "DATASET.json", decisions)
    samples = read_rows(package / "samples.jsonl")
    reviewed: dict[int, dict[str, Any]] = {}
    evidence_ids: dict[int, list[str]] = {}
    frame_details: dict[int, dict[str, Any]] = {}
    if annotations is not None:
        annotation_meta = json.loads(annotations.read_text(encoding="utf-8-sig"))
        frame_index = {frame["frame_id"]: frame for frame in frames}
        for annotation in annotation_meta.get("frame_annotations") or []:
            frame_id = annotation.get("frame_id")
            if frame_id not in frame_index or frame_id in frame_details:
                raise ValueError("逐帧标注重复或不属于本次分析时间轴")
            frame = frame_index[frame_id]
            if (
                annotation.get("frame_sha256") != frame["sha256"]
                or annotation.get("t_ms") != frame["t_ms"]
            ):
                raise ValueError("逐帧标注与画面摘要或时间戳不一致")
            if not _reviewed(annotation.get("review") or {}):
                raise ValueError("逐帧确认值必须有真实复核记录")
            state = annotation.get("state") or {}
            _check_state(state)
            reviewed[frame_id] = dict(state)
            frame_details[frame_id] = annotation
        if annotation_meta.get("frame_annotations_complete") is True and set(
            frame_details
        ) != set(frame_index):
            raise ValueError("逐帧标注完整性声明没有覆盖全部分析帧")
    for sample in samples:
        review = sample.get("review") or {}
        if review.get("status") != "reviewed" or review.get("method") not in {
            "human_visual_review",
            "assistant_visual_review",
        }:
            continue
        frame_id = sample["evidence"]["before"]["frame_id"]
        visible = {
            key: value for key, value in sample["state"].items() if key in STATE_FIELDS
        }
        known = reviewed.setdefault(frame_id, {})
        for key, value in visible.items():
            if key in known and known[key] != value:
                raise ValueError("同一画面的已复核状态发生冲突")
            known[key] = value
        evidence_ids.setdefault(frame_id, []).append(sample["sample_id"])
    ocr_success = candidate_values = verified_values = 0
    with (target / "observations.jsonl").open("w", encoding="utf-8") as stream:
        for frame in frames:
            frame_id = frame["frame_id"]
            recognized = ocr.get(frame_id)
            proposal = proposals.get(frame_id)
            for row in (recognized, proposal):
                if row is not None and row.get("frame_sha256") != frame["sha256"]:
                    raise ValueError("识别流与实际画面摘要不一致")
            src = member(analysis, frame["path"])
            copied = target / analysis_name / frame["path"]
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, copied)
            if digest(copied) != frame["sha256"]:
                raise ValueError("拷贝后的分析画面摘要不符")
            known = reviewed.get(frame_id, {})
            candidates = (proposal or {}).get("state_candidates") or {}
            row = {
                "schema": "guide_video_observation/1",
                "dataset": "guide_video",
                "video_id": source["video_id"],
                "video_sha256": source["video_sha256"],
                "frame": {**frame, "path": analysis_name + "/" + frame["path"]},
                "ocr": recognized,
                "state_candidates": candidates,
                "verified_state": known,
                "verified_state_mask": {key: key in known for key in STATE_FIELDS},
                "verification_sample_ids": evidence_ids.get(frame_id, []),
                "frame_annotation": frame_details.get(frame_id),
                "policy_eligible": False,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            ocr_success += int(recognized is not None and not recognized.get("error"))
            candidate_values += len(candidates)
            verified_values += len(known)
    outcome = {
        "schema": SCHEMA,
        "video_id": source["video_id"],
        "status": "converted",
        "video_sha256": source["video_sha256"],
        "source_sha256": digest(source_path),
        "annotations_sha256": digest(annotations) if annotations is not None else None,
        "analysis_manifest_sha256": digest(frame_path),
        "decoded_frames": report["decoded_frames"],
        "observation_frames": len(frames),
        "ocr_frames": ocr_success,
        "unreviewed_numeric_candidates": candidate_values,
        "verified_state_values": verified_values,
        "candidate_decisions": decisions["candidate_decisions"],
        "policy_decisions": decisions["policy_decisions"],
        "ineligible_reasons": decisions["ineligible_reasons"],
        "artifacts_sha256": fingerprints(target),
    }
    write_json(target / "conversion.json", outcome)
    return outcome


def convert_all(videos: Path, manifest: Path, out: Path) -> dict[str, Any]:
    """转换输入根下全部真实来源，单段失败留痕后继续；不设置局数或动作数上限。"""
    videos = videos.resolve()
    out = data_path(out, label="攻略批量转换位置")
    if out.exists() or out.is_relative_to(videos) or videos.is_relative_to(out):
        raise ValueError("请选择原视频目录之外、尚不存在的新输出目录")
    plan = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if plan.get("schema") != "guide_video_conversion_inputs/1":
        raise ValueError("不支持的转换输入清单")
    settings = {entry["video_id"]: entry for entry in plan["videos"]}
    if len(settings) != len(plan["videos"]):
        raise ValueError("输入清单中存在重复的视频身份")
    inventory = {path.name: path for path in videos.iterdir() if path.is_dir()}
    all_ids = sorted(set(inventory) | set(settings))
    if not all_ids or any(not re.fullmatch(r"[0-9a-f]{24}", key) for key in all_ids):
        raise ValueError("视频根包含非来源目录，不能混入测试夹具或其他数据集")
    out.mkdir(parents=True)
    (out / "videos").mkdir()
    results = []
    for key in all_ids:
        entry = settings.get(key, {})
        temporary = out / "videos" / f".working-{key}-{uuid.uuid4().hex}"
        try:
            source_video = inventory[key]
            if not source_video.resolve().is_relative_to(videos):
                raise ValueError("视频来源目录指向资料根之外")
            annotation = (
                member(manifest.parent, entry["annotations"])
                if entry.get("annotations")
                else None
            )
            row = convert_video(
                source_video,
                temporary,
                analysis_name=entry.get("analysis", "analysis-2fps"),
                annotations=annotation,
                proposal_name=entry.get("proposals"),
            )
            if row["video_id"] != key:
                raise ValueError("来源身份与目录身份不一致")
            destination = out / "videos" / key
            if not all(
                path.resolve().is_relative_to((out / "videos").resolve())
                for path in (temporary, destination)
            ):
                raise ValueError("转换目录移动超出本次输出根")
            temporary.rename(destination)
        except Exception as exc:
            row = {"video_id": key, "status": "failed", "error": str(exc)}
        results.append(row)
        write_json(out / "progress.json", {"schema": SCHEMA, "results": results})
        print(
            json.dumps(
                {k: v for k, v in row.items() if k != "artifacts_sha256"},
                ensure_ascii=False,
            ),
            flush=True,
        )
    reasons: Counter = Counter()
    for row in results:
        reasons.update(row.get("ineligible_reasons") or {})
    summary = {
        "schema": SCHEMA,
        "dataset": "guide_video",
        "videos": len(results),
        "converted_videos": sum(row["status"] == "converted" for row in results),
        "failed_videos": sum(row["status"] == "failed" for row in results),
        "observation_frames": sum(row.get("observation_frames", 0) for row in results),
        "policy_decisions": sum(row.get("policy_decisions", 0) for row in results),
        "candidate_decisions": sum(
            row.get("candidate_decisions", 0) for row in results
        ),
        "ineligible_reasons": dict(reasons),
        "input_manifest_sha256": digest(manifest),
        "results": results,
    }
    write_json(out / "conversion-report.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    """只转换现有本地视频，不下载新资料或启动模型优化。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = convert_all(args.videos, args.manifest, args.out)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "results"}, ensure_ascii=False
        )
    )
    if report["failed_videos"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
