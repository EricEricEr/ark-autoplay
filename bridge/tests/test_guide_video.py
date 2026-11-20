"""攻略来源、分P和证据导出的合成回归；不联网，不包含游戏素材。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bridge.guide_video import (
    acquire,
    build_catalog,
    digest,
    video_identity,
    write_json,
)
from bridge.guide_video_annotations import export_annotations, propose_ocr


@pytest.mark.parametrize("query,page", [("", 1), ("?p=2", 2), ("?p=17&t=100", 17)])
def test_video_identity_preserves_page(query: str, page: int) -> None:
    """播放位置不作为分P身份，分P不能被抹掉。"""
    identity = video_identity("https://www.bilibili.com/video/BV1234567890/" + query)
    assert identity["page"] == page
    assert identity["canonical_url"].endswith(f"?p={page}")


@pytest.mark.parametrize("query", ["?p=", "?p=0", "?p=-1", "?p=abc", "?p=1&p=2"])
def test_bad_page_is_not_first_page(query: str) -> None:
    """损坏分P不能悄悄变成第一P。"""
    assert (
        video_identity("https://bilibili.com/video/BV1234567890" + query)["platform"]
        == "unsupported"
    )


def test_unsupported_source_is_preserved() -> None:
    """其他来源仍在索引里，不冒充已可下载。"""
    url = "https://example.invalid/video/BV1234567890"
    assert video_identity(url)["platform"] == "unsupported"


def test_catalog_preserves_all_record_associations(tmp_path: Path) -> None:
    """相同视频下载一次，全部关卡、队伍和来源记录均保留。"""
    rows = [
        {"record_id": "a", "video_url": "https://bilibili.com/video/BV1234567890?p=1"},
        {"record_id": "b", "video_url": "https://bilibili.com/video/BV1234567890"},
        {"record_id": "c", "video_url": "https://bilibili.com/video/BV1234567890?p=2"},
        {"record_id": "d", "video_url": "https://example.invalid/video"},
    ]
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = build_catalog(source, tmp_path / "catalog")
    assert report["records"] == report["record_associations_preserved"] == 4
    assert report["unique_video_parts"] == 3
    assert report["platforms"] == {"bilibili": 2, "unsupported": 1}
    with pytest.raises(ValueError, match="已存在"):
        build_catalog(source, tmp_path / "catalog")


def test_acquire_never_falls_back_to_wrong_page(tmp_path: Path, monkeypatch) -> None:
    """请求的分P不存在时，不领取另一个CID。"""
    import hashlib

    import bridge.guide_video as module

    identity = video_identity("https://bilibili.com/video/BV1234567890?p=2")
    identity["video_id"] = hashlib.sha256(
        identity["canonical_url"].encode()
    ).hexdigest()[:24]
    calls = []

    def request(endpoint, parameters):
        calls.append(endpoint)
        return {"pages": [{"page": 1, "cid": 123}]}

    monkeypatch.setattr(module, "_json_request", request)
    with pytest.raises(ValueError, match="分P不存在"):
        acquire(identity, tmp_path / "videos")
    assert calls == ["x/web-interface/view"]
    assert not list(tmp_path.rglob("*.mp4"))


def test_public_720p_mp4_format_keeps_offered_quality(tmp_path, monkeypatch):
    """公开视频的mp4720格式应直接保留，不能误判后降低到低清版本。"""
    import hashlib
    import io

    import bridge.guide_video as module

    identity = video_identity("https://bilibili.com/video/BV1234567890?p=1")
    identity["video_id"] = hashlib.sha256(
        identity["canonical_url"].encode()
    ).hexdigest()[:24]
    payload = b"synthetic-public-mp4"
    calls = []

    def request(endpoint, parameters):
        calls.append((endpoint, parameters))
        if endpoint == "x/web-interface/view":
            return {"pages": [{"page": 1, "cid": 123}]}
        return {
            "format": "mp4720", "quality": 64, "timelength": 1000,
            "durl": [{"url": "https://example.invalid/public", "size": len(payload)}],
        }

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

    monkeypatch.setattr(module, "_json_request", request)
    monkeypatch.setattr(
        module.BILIBILI_DIRECT_OPENER, "open", lambda *a, **k: Response(payload)
    )
    source = acquire(identity, tmp_path / "videos")
    assert source["playback"]["quality"] == 64
    assert source["playback"]["format"] == "mp4720"
    assert len(calls) == 2


def test_insufficient_storage_does_not_start_partial_download(tmp_path, monkeypatch):
    """完整原件预计大小已知时，不把磁盘写满后才将任务记失败。"""
    import errno
    import hashlib
    from collections import namedtuple

    import bridge.guide_video as module

    identity = video_identity("https://bilibili.com/video/BV1234567890?p=1")
    identity["video_id"] = hashlib.sha256(
        identity["canonical_url"].encode()
    ).hexdigest()[:24]

    def request(endpoint, parameters):
        if endpoint == "x/web-interface/view":
            return {"pages": [{"page": 1, "cid": 123}]}
        return {
            "format": "mp4720", "quality": 64,
            "durl": [{"url": "https://example.invalid/public", "size": 100}],
        }

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(module, "_json_request", request)
    monkeypatch.setattr(module.shutil, "disk_usage", lambda path: usage(100, 1, 99))
    with pytest.raises(OSError) as failure:
        acquire(identity, tmp_path / "videos")
    assert failure.value.errno == errno.ENOSPC
    assert not list(tmp_path.rglob("*.part"))


def test_write_guard_stops_mid_download_and_does_not_retry_mirrors(tmp_path, monkeypatch):
    """空间阈值中断后保留已写部分，不继续尝试媒体镜像。"""
    import errno
    import hashlib
    import io

    import bridge.guide_video as module

    identity = video_identity("https://bilibili.com/video/BV1234567890?p=1")
    identity["video_id"] = hashlib.sha256(identity["canonical_url"].encode()).hexdigest()[:24]
    payload = b"x" * (2 * 1024 * 1024)

    def request(endpoint, parameters):
        if endpoint == "x/web-interface/view":
            return {"pages": [{"page": 1, "cid": 123}]}
        return {"format": "mp4720", "durl": [{"url": "https://example.invalid/public",
            "backup_url": ["https://example.invalid/backup"], "size": len(payload)}]}

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

    opened, checks = [], []

    def open_media(*args, **kwargs):
        opened.append(True)
        return Response(payload)

    def guard():
        checks.append(True)
        if len(checks) == 4:
            raise OSError(errno.ENOSPC, "空间保护测试")

    monkeypatch.setattr(module, "_json_request", request)
    monkeypatch.setattr(module.BILIBILI_DIRECT_OPENER, "open", open_media)
    with pytest.raises(OSError) as error:
        acquire(identity, tmp_path / "videos", write_guard=guard)
    assert error.value.errno == errno.ENOSPC
    assert len(opened) == 1
    partials = list(tmp_path.rglob("*.part.0"))
    assert len(partials) == 1 and partials[0].stat().st_size == 1024 * 1024
    assert not list(tmp_path.rglob("source.json"))
    assert not list(tmp_path.rglob("original.mp4"))


@pytest.fixture
def evidence_bundle(tmp_path: Path):
    """所有证据均为合成字节；测试不将它们作为真实解码结果发布。"""
    video = tmp_path / "video"
    analysis = video / "analysis"
    (analysis / "frames").mkdir(parents=True)
    (video / "original.mp4").write_bytes(b"synthetic-video-fixture")
    video_hash = digest(video / "original.mp4")
    record = {
        "record_id": "record",
        "stage_id": "main_01-07",
        "operation_type": "normal",
        "team": [],
    }
    write_json(
        video / "source.json",
        {
            "video_id": "synthetic",
            "video_sha256": video_hash,
            "download_complete": True,
            "source": {
                "canonical_url": "https://example.invalid/fixture",
                "records": [record],
            },
        },
    )
    frames = []
    for index in range(3):
        path = analysis / "frames" / f"{index}.jpg"
        path.write_bytes(f"synthetic-frame-{index}".encode())
        frames.append(
            {
                "frame_id": index,
                "t_ms": index * 1000,
                "path": f"frames/{index}.jpg",
                "sha256": digest(path),
                "width": 100,
                "height": 100,
            }
        )
    (analysis / "frames.jsonl").write_text(
        "\n".join(json.dumps(row) for row in frames), encoding="utf-8"
    )
    write_json(
        analysis / "report.json", {"complete_decode": True, "video_sha256": video_hash}
    )
    review = {
        "status": "reviewed",
        "method": "assistant_visual_review",
        "reviewer": "synthetic-fixture",
    }
    annotation = {
        "schema": "guide_video_annotations/1",
        "video_sha256": video_hash,
        "record_id": "record",
        "stage_id": "main_01-07",
        "analysis": "analysis",
        "roster": [
            {
                "name": "合成干员",
                "char_id": "char_fixture",
                "review": review,
                "identity_frames": [0],
                "conditions": {"level": {"value": 42, "frames": [0]}},
            }
        ],
        "battle_result": {"value": "win", "frame_id": 2, "review": review},
        "squad_review": {
            "complete": True,
            "member_count": 1,
            "frames": [0],
            "review": review,
        },
        "events": [
            {
                "event_id": "skill",
                "action": {"type": "Skill", "name": "合成干员"},
                "before_frame": 0,
                "after_frame": 1,
                "state": {"costs": 20},
                "review": review,
            }
        ],
    }
    return video, annotation, frames


def _export(tmp_path, video, annotation):
    path = tmp_path / "annotation.json"
    write_json(path, annotation)
    return export_annotations(video, path, tmp_path / "export")


@pytest.mark.parametrize("field", ["trust", "potential", "module_level"])
def test_user_default_is_only_allowed_for_authorized_trust(
    tmp_path, evidence_bundle, field
):
    """显式默认信赖保留来源；模组和潜能仍必须依靠画面证据。"""
    video, annotation, _ = evidence_bundle
    annotation["roster"][0]["default_conditions"] = {field: {
        "value": 200, "source": "user_default", "user_rule_id": "confirmed-rule",
        "basis": "用户明确指定的默认信赖",
    }}
    if field == "trust":
        assert _export(tmp_path, video, annotation)["policy_decisions"] == 1
        row = json.loads(
            (tmp_path / "export/samples.jsonl").read_text(encoding="utf-8")
        )
        assert "trust" not in row["roster"][0].get("conditions", {})
        field_source = row["roster"][0]["default_conditions"]["trust"]["source"]
        assert field_source == "user_default"
    else:
        with pytest.raises(ValueError, match="默认练度"):
            _export(tmp_path, video, annotation)


def test_reviewed_decision_has_provenance_and_unknown_roster(tmp_path, evidence_bundle):
    """复核标签保留身份和未知练度，不变成虚构的MAA日志。"""
    video, annotation, _ = evidence_bundle
    summary = _export(tmp_path, video, annotation)
    assert summary["policy_decisions"] == 1
    row = json.loads((tmp_path / "export/samples.jsonl").read_text(encoding="utf-8"))
    assert row["dataset"] == "guide_video"
    assert row["roster_conditions_complete"] is False
    assert row["actual_squad_review_complete"] is True
    assert row["event_time_interval_ms"] == [0, 1000]
    assert row["state"] == {"costs": 20, "t_ms": 0}
    assert row["sequence_semantics"] == "independent_reviewed_decision"
    assert row["review"]["method"] == "assistant_visual_review"


@pytest.mark.parametrize(
    "change",
    [
        "unreviewed",
        "missing_coordinate",
        "unknown_result",
        "no_state",
        "incomplete_squad",
    ],
)
def test_uncertain_labels_are_retained_outside_policy(
    tmp_path, evidence_bundle, change
):
    """没有确认的参数或结果，不能通过默认值混入成功示范。"""
    video, annotation, _ = evidence_bundle
    event = annotation["events"][0]
    if change == "unreviewed":
        event["review"] = {"status": "proposal"}
    elif change == "missing_coordinate":
        event["action"]["type"] = "Deploy"
    elif change == "unknown_result":
        annotation["battle_result"] = {"value": "unknown"}
    elif change == "incomplete_squad":
        annotation["squad_review"] = {}
    else:
        event["state"] = {}
    report = _export(tmp_path, video, annotation)
    assert report["candidate_decisions"] == 1
    assert report["policy_decisions"] == 0
    assert report["ineligible_reasons"]


@pytest.mark.parametrize(
    "change", ["future_frame", "changed_frame", "changed_video", "escaped_analysis"]
)
def test_bad_evidence_is_rejected(tmp_path, evidence_bundle, change):
    """摘要变化、跨目录证据和时间倒置必须在训练前被拦截。"""
    video, annotation, _ = evidence_bundle
    if change == "future_frame":
        annotation["events"][0].update(before_frame=1, after_frame=0)
    elif change == "changed_frame":
        (video / "analysis/frames/0.jpg").write_bytes(b"changed-fixture")
    elif change == "changed_video":
        (video / "original.mp4").write_bytes(b"changed-video")
    else:
        annotation["analysis"] = "../outside"
    with pytest.raises(ValueError):
        _export(tmp_path, video, annotation)
    assert not (tmp_path / "export").exists()


def test_ocr_proposals_keep_unknown_characters_unknown(tmp_path, evidence_bundle):
    """O与0、缺失斜线都不通过猜填变成已确认状态。"""
    video, _, frames = evidence_bundle
    analysis = video / "analysis"
    rows = [
        {
            "frame_id": i,
            "frame_sha256": frame["sha256"],
            "lines": [{"words": [{"text": text, "box": [80, 60, 10, 10]}]}],
        }
        for i, (frame, text) in enumerate(zip(frames, ("O10", "10", "?"), strict=True))
    ]
    (analysis / "ocr.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    write_json(analysis / "ocr-report.json", {"output_file": "ocr.jsonl"})
    layout = tmp_path / "layout.json"
    write_json(layout, {"costs": [0.7, 0.5, 1, 0.8]})
    report = propose_ocr(analysis, layout, tmp_path / "proposals")
    assert report["numeric_candidates"] == {"costs": 1}
    assert report["policy_labels"] == 0
    proposals = [
        json.loads(line)
        for line in (tmp_path / "proposals/proposals.jsonl").read_text().splitlines()
    ]
    assert [row["state_candidates"] for row in proposals] == [{}, {"costs": 10}, {}]
    assert not any(row["policy_eligible"] for row in proposals)


def test_cli_can_select_an_exact_page(tmp_path, monkeypatch):
    """合集下载明确的第二P，不要求丢弃完整索引或下载其他分P。"""
    import bridge.guide_video as module

    records = tmp_path / "records.jsonl"
    records.write_text(
        "\n".join(
            json.dumps(
                {
                    "record_id": str(page),
                    "video_url": f"https://bilibili.com/video/BV1234567890?p={page}",
                }
            )
            for page in (1, 2)
        ),
        encoding="utf-8",
    )
    module.build_catalog(records, tmp_path / "catalog")
    catalog = tmp_path / "catalog/catalog.jsonl"
    second = module.read_rows(catalog)[1]
    calls = []

    def fake_acquire(item, root):
        calls.append(item["page"])
        return {"bytes": 1}

    monkeypatch.setattr(module, "acquire", fake_acquire)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    module.main(
        [
            "acquire",
            "--catalog",
            str(catalog),
            "--root",
            str(tmp_path / "videos"),
            "--video-id",
            second["video_id"],
        ]
    )
    assert calls == [2]


def test_cli_records_failure_and_continues_remaining_videos(tmp_path, monkeypatch):
    """一个视频失败不阻断后续，最终退出码和每份去向都能反映失败。"""
    import bridge.guide_video as module

    records = tmp_path / "records.jsonl"
    records.write_text(
        "\n".join(
            json.dumps(
                {
                    "record_id": str(index),
                    "video_url": f"https://bilibili.com/video/BV123456789{index}",
                }
            )
            for index in (0, 1, 2)
        ),
        encoding="utf-8",
    )
    module.build_catalog(records, tmp_path / "catalog")
    catalog = tmp_path / "catalog/catalog.jsonl"
    items = module.read_rows(catalog)
    calls = []

    def fake_acquire(item, root):
        calls.append(item["video_id"])
        if len(calls) == 1:
            raise ValueError("synthetic-download-failure")
        return {"bytes": 1}

    monkeypatch.setattr(module, "acquire", fake_acquire)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    arguments = [
        "acquire",
        "--catalog",
        str(catalog),
        "--root",
        str(tmp_path / "videos"),
    ]
    for item in items:
        arguments.extend(["--video-id", item["video_id"]])
    with pytest.raises(SystemExit) as result:
        module.main(arguments)
    assert result.value.code == 1
    assert calls == [item["video_id"] for item in items]
    report = json.loads(
        (tmp_path / "videos/acquisition.json").read_text(encoding="utf-8")
    )
    assert [row["phase"] for row in report["results"]] == [
        "failed",
        "downloaded",
        "downloaded",
    ]


@pytest.mark.parametrize(
    "change", ["valid", "bad_time", "duplicate", "unreviewed", "policy"]
)
def test_control_events_preserve_time_and_never_become_policy_actions(
    tmp_path, evidence_bundle, change
):
    """暂停与查看等控制单列，不能以非真实时刻或未复核标签冒充战术动作。"""
    video, annotation, _ = evidence_bundle
    review = {
        "status": "reviewed",
        "method": "human_visual_review",
        "reviewer": "fixture",
    }
    event = {
        "event_id": "pause",
        "type": "Pause",
        "before_frame": 0,
        "after_frame": 1,
        "time_interval_ms": [0, 1000],
        "review": review,
        "policy_action": False,
    }
    annotation["control_events"] = [event]
    annotation["control_inventory_review"] = {"complete": True, "review": review}
    if change == "bad_time":
        event["time_interval_ms"] = [1, 1000]
    elif change == "duplicate":
        annotation["control_events"].append(event)
    elif change == "unreviewed":
        event["review"] = {"status": "proposal"}
    elif change == "policy":
        event["policy_action"] = True
    if change == "valid":
        report = _export(tmp_path, video, annotation)
        assert report["candidate_decisions"] == 1
    else:
        with pytest.raises(ValueError):
            _export(tmp_path, video, annotation)
