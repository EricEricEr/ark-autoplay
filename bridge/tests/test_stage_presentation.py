"""验证真实关卡名称、稳定展示顺序和公开字段隔离。"""

import json

import pytest

from bridge.cloud.presentation import load_presentation, stage_order
from bridge.collector.storage import write_json
from tests.test_cloud_collection import entry
from tests.test_cloud_collection import server as server  # noqa: F401


def labels(rows):
    """小样本仅使用已核验的实际关卡身份；顺序值是程序内部显示权重。"""
    return {
        stage: {
            "order": index,
            "name": name,
            "display_code": display,
            "group_name": group,
            "category": category,
        }
        for index, (stage, name, display, group, category) in enumerate(rows)
    }


def test_campaign_shows_specific_stage_name_without_changing_identity(server):
    store, _ = server
    store.import_catalog([entry(1, "camp_01", "乌萨斯"), entry(2, "camp_02", "炎国")])
    write_json(
        store.root / "stage-presentation.local.json",
        {
            "schema": "collector_stage_presentation/1",
            "stages": labels(
                [
                    ("camp_01", "切尔诺伯格", "切尔诺伯格", "剿灭作战", "campaign"),
                    ("camp_02", "龙门外环", "龙门外环", "剿灭作战", "campaign"),
                ]
            ),
        },
    )
    rows = store.public_stats()["datasets"]["prescribed"]["stages"]
    assert [(r["stage"], r["code"], r["display_code"]) for r in rows] == [
        ("camp_01", "乌萨斯", "切尔诺伯格"),
        ("camp_02", "炎国", "龙门外环"),
    ]


def test_chapters_and_activity_groups_do_not_move_when_accepted_counts_change(server):
    store, _ = server
    stages = [
        ("main_01-02", "1-2"),
        ("main_01-10", "1-10"),
        ("main_02-01", "2-1"),
        ("a001_01", "GT-1"),
        ("a001_02", "GT-2"),
        ("act13side_01", "NL-1"),
    ]
    store.import_catalog(
        [entry(i + 1, sid, code) for i, (sid, code) in enumerate(reversed(stages))]
    )
    metadata = labels(
        [
            (
                sid,
                "",
                code,
                "骑兵与猎人"
                if code.startswith("GT-")
                else "长夜临光"
                if code.startswith("NL-")
                else "主线",
                "activity" if code.startswith(("GT-", "NL-")) else "main",
            )
            for sid, code in stages
        ]
    )
    write_json(
        store.root / "stage-presentation.local.json",
        {"schema": "collector_stage_presentation/1", "stages": metadata},
    )
    store.seed_counts(
        [{"dataset": "prescribed", "stage": "main_01-02", "accepted": 20}]
    )
    result = store.public_stats()["datasets"]["prescribed"]
    assert [row["stage"] for row in result["stages"]] == [sid for sid, _ in stages]
    assert result["totals"]["accepted"] == 20
    assert [row["group_name"] for row in result["stages"]][3:] == [
        "骑兵与猎人",
        "骑兵与猎人",
        "长夜临光",
    ]


def test_missing_metadata_still_uses_numeric_main_chapter_order():
    rows = [("main_02-01", "2-1"), ("main_01-10", "1-10"), ("main_01-02", "1-2")]
    assert sorted(rows, key=lambda row: stage_order(*row, {})) == [
        ("main_01-02", "1-2"),
        ("main_01-10", "1-10"),
        ("main_02-01", "2-1"),
    ]


def test_presentation_does_not_publish_extra_private_fields(server):
    store, _ = server
    store.import_catalog([entry()])
    metadata = labels([("main_00-01", "坍塌", "0-1", "序章", "main")])
    metadata["main_00-01"]["token"] = "never-publish-this-private-value"
    write_json(
        store.root / "stage-presentation.local.json",
        {"schema": "collector_stage_presentation/1", "stages": metadata},
    )
    assert "never-publish-this-private-value" not in json.dumps(store.public_stats())


def test_bad_presentation_format_is_rejected_without_echoing_content(tmp_path):
    path = tmp_path / "stage-presentation.local.json"
    placeholder = "never-public"  # 测试占位值，非凭据
    write_json(path, {"schema": "other-private-document", "token": placeholder})
    with pytest.raises(ValueError, match="关卡显示元数据格式不正确"):
        load_presentation(path)
