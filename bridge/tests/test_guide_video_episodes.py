"""整局归档回归：按关卡分组、整局计数和动作缺口，全部为合成资料。"""

from __future__ import annotations

import json

import pytest

from bridge.convert_guide_videos import convert_video
from bridge.guide_video import digest, read_rows, write_json
from bridge.guide_video_episodes import organize_episodes, pack_episode

from .test_convert_guide_videos import make_annotation, make_video


@pytest.fixture
def converted_episodes(tmp_path):
    """同关两局与另一模式一局；决策条数不作为对局数量。"""
    converted = tmp_path / "converted"
    results = []
    for number, count in enumerate((3, 2, 1)):
        key = f"{number + 1:024x}"
        raw = make_video(tmp_path / "raw", key, count=6)
        source = json.loads((raw / "source.json").read_text(encoding="utf-8"))
        source["source"]["records"][0].update(
            stage_id="main_03-08" if number == 2 else "main_01-07",
            operation="3-8" if number == 2 else "1-7",
            operation_type="challenge" if number == 2 else "normal",
        )
        write_json(raw / "source.json", source)
        report = json.loads(
            (raw / "analysis-2fps/report.json").read_text(encoding="utf-8")
        )
        report.update(last_t_ms=2500, analysis_fps=2)
        write_json(raw / "analysis-2fps/report.json", report)
        annotation = make_annotation(tmp_path / f"annotation-{number}.json", raw)
        value = json.loads(annotation.read_text(encoding="utf-8"))
        value["stage_id"] = source["source"]["records"][0]["stage_id"]
        template = value["events"][0]
        value["events"] = [
            {
                **template,
                "event_id": f"skill-{index}",
                "before_frame": index * 2,
                "after_frame": index * 2 + 1,
            }
            for index in range(count)
        ]
        value["battle_result"]["frame_id"] = 5
        write_json(annotation, value)
        convert_video(raw, converted / "videos" / key, annotations=annotation)
        results.append({"video_id": key, "status": "converted"})
    write_json(
        converted / "conversion-report.json",
        {"schema": "guide_video_conversion/1", "results": results},
    )
    return converted


def test_one_episode_per_game_and_separate_stage_modes(tmp_path, converted_episodes):
    """三局仍是三局，同一关下的两个不同队伍录像不合成一局。"""
    out = tmp_path / "episodes"
    report = organize_episodes(converted_episodes, out)
    assert report["episodes"] == 3 and report["known_actions"] == 6
    assert report["episodes_by_stage"] == {"main_01-07": 2, "main_03-08#f#": 1}
    assert report["observations"] == 18
    index = read_rows(out / "index.jsonl")
    assert [row["known_actions"] for row in index] == [3, 2, 1]
    assert len(list((out / "stages/1-7/episodes").iterdir())) == 2
    assert len(list((out / "stages/3-8_突袭/episodes").iterdir())) == 1
    for row in index:
        root = out / row["path"]
        meta = json.loads((root / "episode.json").read_text(encoding="utf-8"))
        assert meta["sample_unit"] == "episode"
        assert meta["counts"]["episodes"] == 1
        assert digest(root / "recording/original.mp4") == meta["video_sha256"]
        assert len(read_rows(root / "trajectory.jsonl")) == 6


def test_packaging_does_not_promote_sparse_labels_to_complete(
    tmp_path, converted_episodes
):
    """完整录像和动作标签的完整性分开；未标注的帧不会被写为等待或空动作。"""
    out = tmp_path / "episodes"
    organize_episodes(converted_episodes, out)
    row = read_rows(out / "index.jsonl")[0]
    root = out / row["path"]
    coverage = json.loads((root / "coverage.json").read_text(encoding="utf-8"))
    assert coverage["whole_recording_preserved"] is True
    assert coverage["action_annotations_complete"] is False
    assert coverage["unknown_history_requires_reset"] is True
    trajectory = read_rows(root / "trajectory.jsonl")
    assert all(step["may_contain_unlabelled_actions"] for step in trajectory)
    assert trajectory[1]["known_action_ids"] == []
    assert trajectory[1]["action_label_status"] == "unlabelled"
    assert "action" not in trajectory[1]


def test_changed_input_rejected_and_original_is_preserved(tmp_path, converted_episodes):
    """归档必须核对先前转换的所有摘要，不能吞掉原件变更。"""
    source = next((converted_episodes / "videos").iterdir())
    (source / "original.mp4").write_bytes(b"changed-synthetic-fixture")
    with pytest.raises(ValueError, match="摘要"):
        pack_episode(source, tmp_path / "episode")
    assert not (tmp_path / "episode").exists()


def test_episode_output_cannot_overwrite_source(converted_episodes):
    """新的按关卡目录不能覆盖或写回先前转换包。"""
    with pytest.raises(ValueError, match="新输出"):
        organize_episodes(converted_episodes, converted_episodes)
