"""本地视频批量转换回归：完整保留、真假标签分离、摘要与失败继续。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bridge.convert_guide_videos import convert_all, convert_video
from bridge.guide_video import SOURCE_SCHEMA, digest, read_rows, write_json


def make_video(root: Path, key: str, count: int = 5) -> Path:
    """创建明确的合成夹具，不将其称为真实视频解码证据。"""
    video = root / key
    analysis = video / "analysis-2fps"
    (analysis / "frames").mkdir(parents=True)
    (video / "original.mp4").write_bytes(b"synthetic-video-fixture")
    sha = digest(video / "original.mp4")
    write_json(
        video / "source.json",
        {
            "schema": SOURCE_SCHEMA,
            "video_id": key,
            "download_complete": True,
            "video_sha256": sha,
            "source": {
                "canonical_url": "https://example.invalid/fixture",
                "records": [
                    {
                        "record_id": "fixture",
                        "stage_id": "main_01-07",
                        "operation_type": "normal",
                        "team": [],
                    }
                ],
            },
        },
    )
    frames = []
    ocr = []
    proposals = []
    for index in range(count):
        picture = analysis / "frames" / f"{index}.jpg"
        picture.write_bytes(f"synthetic-frame-{index}".encode())
        frame = {
            "frame_id": index,
            "t_ms": index * 500,
            "path": f"frames/{index}.jpg",
            "width": 100,
            "height": 100,
            "sha256": digest(picture),
        }
        frames.append(frame)
        ocr.append(
            {
                "frame_id": index,
                "frame_sha256": frame["sha256"],
                "text": str(15 + index),
                "method": "synthetic_ocr_unreviewed",
                "lines": [],
            }
        )
        proposals.append(
            {
                "frame_id": index,
                "frame_sha256": frame["sha256"],
                "state_candidates": {"costs": 15 + index},
                "policy_eligible": False,
            }
        )
    for name, rows in (("frames.jsonl", frames), ("ocr.jsonl", ocr)):
        (analysis / name).write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )
    write_json(
        analysis / "report.json",
        {
            "schema": "guide_video_frames/1",
            "complete_decode": True,
            "video_sha256": sha,
            "decoded_frames": count,
            "nominal_frames": count,
            "analysis_frames": count,
        },
    )
    write_json(analysis / "ocr-report.json", {"output_file": "ocr.jsonl"})
    proposal_root = analysis / "proposals-v1"
    proposal_root.mkdir()
    (proposal_root / "proposals.jsonl").write_text(
        "\n".join(json.dumps(row) for row in proposals), encoding="utf-8"
    )
    write_json(
        proposal_root / "report.json", {"ocr_sha256": digest(analysis / "ocr.jsonl")}
    )
    return video


def make_annotation(path: Path, video: Path) -> Path:
    """以明确的合成视觉复核记录测试标签分流，数值与OCR候选故意不同。"""
    source = json.loads((video / "source.json").read_text(encoding="utf-8"))
    review = {
        "status": "reviewed",
        "method": "assistant_visual_review",
        "reviewer": "fixture",
    }
    write_json(
        path,
        {
            "schema": "guide_video_annotations/1",
            "video_sha256": source["video_sha256"],
            "analysis": "analysis-2fps",
            "record_id": "fixture",
            "stage_id": "main_01-07",
            "video_context": {"execution_mode": "synthetic_fixture"},
            "roster": [
                {
                    "name": "合成干员",
                    "char_id": "char_fixture",
                    "identity_frames": [0],
                    "review": review,
                    "conditions": {},
                }
            ],
            "squad_review": {
                "complete": True,
                "member_count": 1,
                "frames": [0],
                "review": review,
            },
            "battle_result": {"value": "win", "frame_id": 4, "review": review},
            "events": [
                {
                    "event_id": "fixture-skill",
                    "before_frame": 0,
                    "after_frame": 1,
                    "state": {"costs": 20},
                    "action": {"type": "Skill", "name": "合成干员"},
                    "review": review,
                }
            ],
        },
    )
    return path


def test_all_frames_and_raw_candidates_are_preserved(tmp_path):
    """超过旧动作默认值的分析流也全量转换，自动OCR不会变成监督真值。"""
    video = make_video(tmp_path / "input", "a" * 24, count=75)
    output = tmp_path / "converted"
    report = convert_video(video, output, proposal_name="analysis-2fps/proposals-v1")
    rows = read_rows(output / "observations.jsonl")
    assert report["observation_frames"] == len(rows) == 75
    assert report["policy_decisions"] == 0
    assert all(row["verified_state"] == {} for row in rows)
    assert not any(any(row["verified_state_mask"].values()) for row in rows)
    assert all(row["policy_eligible"] is False for row in rows)
    assert [row["state_candidates"]["costs"] for row in rows] == list(range(15, 90))
    assert digest(video / "original.mp4") == digest(output / "original.mp4")


def test_verified_values_do_not_rewrite_unreviewed_ocr(tmp_path):
    """已复核值和不一致的OCR原候选分别保留，缺失字段不被填成已观察到的零。"""
    video = make_video(tmp_path / "input", "a" * 24)
    annotation = make_annotation(tmp_path / "annotation.json", video)
    output = tmp_path / "converted"
    report = convert_video(
        video,
        output,
        annotations=annotation,
        proposal_name="analysis-2fps/proposals-v1",
    )
    rows = read_rows(output / "observations.jsonl")
    assert rows[0]["state_candidates"] == {"costs": 15}
    assert rows[0]["verified_state"] == {"costs": 20}
    assert rows[0]["verified_state_mask"]["costs"] is True
    assert rows[0]["verified_state_mask"]["hand"] is False
    assert report["verified_state_values"] == 1
    assert report["policy_decisions"] == 1
    sample = read_rows(output / "decisions/samples.jsonl")[0]
    assert sample["video_context"] == {"execution_mode": "synthetic_fixture"}


@pytest.mark.parametrize("change", ["video", "frame"])
def test_changed_original_is_rejected_before_output(tmp_path, change):
    """原件或画面改变时不能沿用旧标注及旧摘要。"""
    video = make_video(tmp_path / "input", "a" * 24)
    path = video / (
        "original.mp4" if change == "video" else "analysis-2fps/frames/0.jpg"
    )
    path.write_bytes(b"changed-synthetic-fixture")
    with pytest.raises(ValueError, match="摘要"):
        convert_video(video, tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


@pytest.mark.parametrize(
    "change",
    ["nan", "negative", "backwards", "duplicate_id", "absolute_path", "traversal"],
)
def test_bad_frame_metadata_cannot_escape_or_change_timeline(tmp_path, change):
    """时间、身份与路径错误均在拷贝前拒绝，不绕过资料根。"""
    video = make_video(tmp_path / "input", "a" * 24)
    path = video / "analysis-2fps/frames.jsonl"
    rows = read_rows(path)
    if change == "nan":
        rows[0]["t_ms"] = float("nan")
    elif change == "negative":
        rows[0]["t_ms"] = -0.5
    elif change == "backwards":
        rows[1]["t_ms"] = 0
    elif change == "duplicate_id":
        rows[1]["frame_id"] = rows[0]["frame_id"]
    elif change == "absolute_path":
        rows[0]["path"] = str((video / "original.mp4").resolve())
    else:
        rows[0]["path"] = "../original.mp4"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        convert_video(video, tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


def test_duplicate_ocr_frame_is_rejected(tmp_path):
    """同一帧不能被两条识别结果静默覆盖。"""
    video = make_video(tmp_path / "input", "a" * 24)
    path = video / "analysis-2fps/ocr.jsonl"
    rows = read_rows(path)
    rows.append(rows[0])
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        convert_video(video, tmp_path / "converted")


def test_stale_proposal_version_is_rejected(tmp_path):
    """不能把另一轮OCR结果与本轮候选拼成伪完整样本。"""
    video = make_video(tmp_path / "input", "a" * 24)
    write_json(
        video / "analysis-2fps/proposals-v1/report.json", {"ocr_sha256": "wrong"}
    )
    with pytest.raises(ValueError, match="版本"):
        convert_video(
            video, tmp_path / "converted", proposal_name="analysis-2fps/proposals-v1"
        )


def test_annotation_analysis_must_match_copied_frames(tmp_path):
    """不能导出引用另一个分析目录的标签，却只拷贝当前选定的画面。"""
    video = make_video(tmp_path / "input", "a" * 24)
    annotation = make_annotation(tmp_path / "annotation.json", video)
    value = json.loads(annotation.read_text(encoding="utf-8"))
    value["analysis"] = "different-analysis"
    write_json(annotation, value)
    with pytest.raises(ValueError, match="分析版本"):
        convert_video(video, tmp_path / "converted", annotations=annotation)
    assert not (tmp_path / "converted").exists()


def test_failure_is_recorded_and_remaining_videos_are_converted(tmp_path):
    """前段原件损坏也会继续转换后段，并准确报告成功与失败。"""
    source = tmp_path / "input"
    bad = make_video(source, "a" * 24)
    make_video(source, "b" * 24)
    (bad / "original.mp4").write_bytes(b"changed-fixture")
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"schema": "guide_video_conversion_inputs/1", "videos": []})
    report = convert_all(source, manifest, tmp_path / "converted")
    assert report["converted_videos"] == report["failed_videos"] == 1
    assert [row["status"] for row in report["results"]] == ["failed", "converted"]
    assert (tmp_path / "converted/videos" / ("b" * 24) / "observations.jsonl").is_file()


def test_outputs_cannot_overwrite_or_live_inside_inputs(tmp_path):
    """转换输出不覆盖既有资料，也不能污染下次扫描的来源根。"""
    source = tmp_path / "input"
    make_video(source, "a" * 24)
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"schema": "guide_video_conversion_inputs/1", "videos": []})
    for output in (source, source / "converted"):
        with pytest.raises(ValueError, match="新输出"):
            convert_all(source, manifest, output)


def add_frame_annotations(annotation: Path, video: Path) -> dict:
    """为合成画面提供逐帧复核，包括确认未显示战场数值的画面。"""
    value = json.loads(annotation.read_text(encoding="utf-8"))
    frames = read_rows(video / "analysis-2fps/frames.jsonl")
    value["frame_annotations_complete"] = True
    value["frame_annotations"] = [
        {
            "frame_id": frame["frame_id"],
            "t_ms": frame["t_ms"],
            "frame_sha256": frame["sha256"],
            "state": {"costs": 20} if i == 0 else {},
            "details": {"hud_visible": i == 0, "paused": False if i == 0 else None},
            "review": {
                "status": "reviewed",
                "method": "human_visual_review",
                "reviewer": "fixture",
            },
        }
        for i, frame in enumerate(frames)
    ]
    write_json(annotation, value)
    return value


def test_whole_frame_annotations_and_unknown_masks_are_preserved(tmp_path):
    """全部帧完成检查不意味着全部数值已知；未显示状态仍有空掩码。"""
    video = make_video(tmp_path / "input", "a" * 24)
    annotation = make_annotation(tmp_path / "annotation.json", video)
    add_frame_annotations(annotation, video)
    out = tmp_path / "converted"
    convert_video(video, out, annotations=annotation)
    rows = read_rows(out / "observations.jsonl")
    assert len(rows) == 5
    assert all(row["frame_annotation"] is not None for row in rows)
    assert rows[0]["verified_state"] == {"costs": 20}
    assert rows[1]["verified_state"] == {}
    assert not any(rows[1]["verified_state_mask"].values())


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "hash", "timestamp", "unreviewed", "conflict"]
)
def test_invalid_whole_frame_annotation_is_rejected(tmp_path, change):
    """完整声明必须逐帧对应；也不能与已复核的动作前状态冲突。"""
    video = make_video(tmp_path / "input", "a" * 24)
    annotation = make_annotation(tmp_path / "annotation.json", video)
    value = add_frame_annotations(annotation, video)
    if change == "missing":
        value["frame_annotations"].pop()
    elif change == "duplicate":
        value["frame_annotations"].append(value["frame_annotations"][0])
    elif change == "hash":
        value["frame_annotations"][0]["frame_sha256"] = "wrong"
    elif change == "timestamp":
        value["frame_annotations"][0]["t_ms"] = 999
    elif change == "unreviewed":
        value["frame_annotations"][0]["review"]["status"] = "proposal"
    else:
        value["frame_annotations"][0]["state"]["costs"] = 21
    write_json(annotation, value)
    with pytest.raises(ValueError):
        convert_video(video, tmp_path / "converted", annotations=annotation)


@pytest.mark.parametrize("change", ["valid", "outside", "bad_hash"])
def test_supplemental_annotation_evidence_is_verified(tmp_path, change):
    """参考证据是独立原件，不能读取输入外文件或沿用错误摘要。"""
    video = make_video(tmp_path / "input", "a" * 24)
    annotation = make_annotation(tmp_path / "annotation.json", video)
    value = json.loads(annotation.read_text(encoding="utf-8"))
    evidence = video / "evidence/ref.json"
    evidence.parent.mkdir()
    write_json(evidence, {"kind": "synthetic-reference"})
    relative = (
        "evidence/../../external.json" if change == "outside" else "evidence/ref.json"
    )
    value["evidence_files"] = {
        relative: "wrong" if change == "bad_hash" else digest(evidence)
    }
    write_json(annotation, value)
    if change == "valid":
        convert_video(video, tmp_path / "converted", annotations=annotation)
        assert digest(tmp_path / "converted/evidence/ref.json") == digest(evidence)
    else:
        with pytest.raises(ValueError):
            convert_video(video, tmp_path / "converted", annotations=annotation)
