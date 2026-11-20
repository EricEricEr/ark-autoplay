"""整局训练记录回归：一局一条、保留稀疏时间轴和未知历史，不包含游戏素材。"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from ark_core.models.track_a.policy_v1 import TrackAPolicyV1
from ark_core.protocol.action import ACTION_TYPES
from ark_core.training.guide_episode_data import (
    build_episode_dataset,
    encode_episode_dataset,
    read_episodes,
)
from ark_core.training.imitate import TrainConfig, compute_loss, shift_history
from ark_core.training.imitate_v1 import collate_v1, forward_batch_v1, load_records_v1


def write(path: Path, value) -> None:
    """保存合成元数据。"""
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def rows(path: Path, values: list[dict]) -> None:
    """保存合成时序。"""
    path.write_text(
        "\n".join(json.dumps(value, ensure_ascii=False) for value in values), encoding="utf-8"
    )


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def episode_dataset(tmp_path):
    """三局、六个标签、每局六条观测，静态特征也为合成数据。"""
    dataset, processed = tmp_path / "dataset", tmp_path / "processed"
    dataset.mkdir()
    processed.mkdir()
    stage = {
        "stage_id": "main_01-07",
        "rows": 2,
        "cols": 2,
        "grid": [0, 1, 1, 0, 0] * 4,
        "spawns": [],
        "opt_initial_cost": 10,
    }
    pq.write_table(
        pa.Table.from_pylist([stage, {**stage, "stage_id": "main_03-08#f#"}]),
        processed / "stagefeat.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "char_id": "char_fixture",
                    "name": "合成干员",
                    "rarity_tier": 3,
                    "sub_profession": "fixture",
                    "attack": 100.0,
                }
            ]
        ),
        processed / "featvec_operators.parquet",
    )
    index = []
    for number, count in enumerate((3, 2, 1)):
        key = f"{number + 1:024x}"
        mode = "challenge" if number == 2 else "normal"
        sid = "main_03-08#f#" if mode == "challenge" else "main_01-07"
        relative = f"stages/{sid}/episodes/{key}"
        root = dataset / relative
        package = root / "recording/decisions"
        package.mkdir(parents=True)
        media = root / "recording/original.mp4"
        media.write_bytes(b"synthetic-video")
        review = {"status": "reviewed", "method": "assistant_visual_review", "reviewer": "fixture"}
        roster = [
            {
                "name": "合成干员",
                "char_id": "char_fixture",
                "conditions": {"level": {"value": 42, "frames": [0]}},
            }
        ]
        samples, actions = [], []
        for i in range(count):
            before, after = i * 2, i * 2 + 1
            sample = {
                "schema": "guide_video_sample/1",
                "dataset": "guide_video",
                "sample_id": f"{key}:action-{i}",
                "video_id": key,
                "video_sha256": sha(media),
                "stage_id": "main_03-08" if mode == "challenge" else "main_01-07",
                "operation_type": mode,
                "policy_eligible": True,
                "state": {"costs": 20 + i, "t_ms": before * 500},
                "action": {"type": "Skill", "name": "合成干员"},
                "roster": roster,
                "review": review,
                "evidence": {
                    "before": {"frame_id": before, "t_ms": before * 500},
                    "after": {"frame_id": after, "t_ms": after * 500},
                },
                "actual_squad_review_complete": True,
                "squad_review": {"member_count": 1},
                "battle_result": "win",
                "sequence_semantics": "independent_reviewed_decision",
            }
            samples.append(sample)
            actions.append(
                {
                    "action_id": sample["sample_id"],
                    "before_frame": before,
                    "after_frame": after,
                    "action": sample["action"],
                    "source_decision": sample,
                }
            )
        rows(package / "samples.jsonl", samples)
        write(
            package / "DATASET.json",
            {
                "schema": "guide_video_dataset/1",
                "dataset": "guide_video",
                "samples_sha256": sha(package / "samples.jsonl"),
            },
        )
        trajectory = []
        for i in range(6):
            picture = root / f"recording/frame-{i}.jpg"
            picture.write_bytes(f"synthetic-frame-{i}".encode())
            matching = [
                action["source_decision"] for action in actions if action["before_frame"] == i
            ]
            known = {"costs": matching[0]["state"]["costs"]} if matching else {}
            trajectory.append(
                {
                    "t_ms": i * 500,
                    "frame": {
                        "frame_id": i,
                        "path": f"recording/frame-{i}.jpg",
                        "sha256": sha(picture),
                    },
                    "observation": {"verified_state": known},
                    "known_action_ids": [p["sample_id"] for p in matching],
                }
            )
        rows(root / "trajectory.jsonl", trajectory)
        rows(root / "actions.jsonl", actions)
        coverage = {
            "whole_recording_preserved": True,
            "complete_observation_stream_for_declared_sampling": True,
            "unknown_history_requires_reset": True,
            "action_annotations_complete": False,
        }
        write(root / "coverage.json", coverage)
        episode = {
            "schema": "guide_video_episode/1",
            "sample_unit": "episode",
            "episode_id": key,
            "source_video_id": key,
            "video_sha256": sha(media),
            "stage": {"stage_id": sid, "operation_type": mode},
            "video": {"path": "recording/original.mp4", "sha256": sha(media)},
            "coverage": coverage,
            "roster": roster,
            "counts": {"observations": 6, "known_actions": count, "eligible_policy_actions": count},
            "files": {
                "trajectory": "trajectory.jsonl",
                "actions": "actions.jsonl",
                "decision_package": "recording/decisions",
            },
            "files_sha256": {
                p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()
            },
        }
        write(root / "episode.json", episode)
        index.append(
            {
                "episode_id": key,
                "stage_id": sid,
                "path": relative,
                "episode_sha256": sha(root / "episode.json"),
            }
        )
    rows(dataset / "index.jsonl", index)
    write(
        dataset / "DATASET.json",
        {
            "schema": "guide_video_episodes/1",
            "sample_unit": "episode",
            "index_sha256": sha(dataset / "index.jsonl"),
            "episodes": 3,
        },
    )
    return dataset, processed


def test_three_games_are_three_records_with_six_action_labels(episode_dataset):
    """一局一条记录，同时保留全部观测及全部有标签动作。"""
    dataset, processed = episode_dataset
    records, _, report = encode_episode_dataset(dataset, processed)
    assert len(records) == report["episodes"] == 3
    assert [len(record["type"]) for record in records] == [3, 2, 1]
    assert report["known_policy_actions"] == 6 and report["observation_frames"] == 18
    assert report["episodes_by_stage"] == {"main_01-07": 2, "main_03-08#f#": 1}
    assert all(record["sample_unit"] == "episode" for record in records)
    assert [len(record["trajectory_raw"]) for record in records] == [6, 6, 6]
    assert report["roster_observations"] == 3


def test_sparse_episode_history_never_implies_unobserved_actions(episode_dataset):
    """跨越未知间隔时重置动作输入，避免把相邻标签误当连续操作。"""
    dataset, processed = episode_dataset
    records, features, _ = encode_episode_dataset(dataset, processed)
    batch = collate_v1(records, features, 12)
    assert batch["lengths"].tolist() == [3, 2, 1]
    valid = torch.arange(3).unsqueeze(0) < batch["lengths"].unsqueeze(1)
    h_type, h_target, h_cell, h_dir = shift_history(batch)
    assert torch.all(h_type[valid] == len(ACTION_TYPES))
    assert torch.all(h_target[valid] == 0) and torch.all(h_dir[valid] == 0)
    assert torch.all(h_cell[valid] == 0)
    legacy = copy.deepcopy(records[0])
    legacy.pop("history_reset")
    legacy_batch = collate_v1([legacy], features, 12)
    legacy_history = shift_history(legacy_batch)[0]
    assert legacy_history[0, 1] == legacy_batch["type"][0, 0]


def test_episode_npz_really_loads_as_three_games(episode_dataset, tmp_path):
    dataset, processed = episode_dataset
    output = tmp_path / "training"
    build_episode_dataset(dataset, processed, output)
    records, features, vocabulary, state_dim, channels = load_records_v1(
        output / "guide_episodes.npz"
    )
    assert len(records) == 3 and features.shape == (1, 1)
    assert vocabulary == [] and state_dim == 12 and channels == 5


@pytest.mark.parametrize("change", ["shape", "dtype", "first"])
def test_invalid_history_reset_is_rejected(episode_dataset, change):
    dataset, processed = episode_dataset
    records, features, _ = encode_episode_dataset(dataset, processed)
    if change == "shape":
        records[0]["history_reset"] = np.zeros(1, np.bool_)
    elif change == "dtype":
        records[0]["history_reset"] = np.ones(3, np.int64)
    else:
        records[0]["history_reset"][0] = False
    with pytest.raises(ValueError):
        collate_v1(records, features, 12)


def test_changed_episode_source_is_rejected(episode_dataset):
    dataset, _ = episode_dataset
    row = json.loads((dataset / "index.jsonl").read_text(encoding="utf-8").splitlines()[0])
    (dataset / row["path"] / "recording/original.mp4").write_bytes(b"changed-fixture")
    with pytest.raises(ValueError, match="摘要"):
        read_episodes(dataset)


def test_grouped_episode_forward_and_backward_are_finite(episode_dataset):
    """完整对局计数及掩码可以实际进入既有网络，而非只改文件夹名字。"""
    dataset, processed = episode_dataset
    records, features, _ = encode_episode_dataset(dataset, processed)
    batch = collate_v1(records, features, 12)
    model = TrackAPolicyV1(
        featvec_dim=1,
        vocab_size=1,
        max_squad=0,
        state_dim=12,
        d_model=16,
        n_heads=2,
        n_layers=1,
        n_dec_layers=1,
        dropout=0,
    )
    loss, _ = compute_loss(forward_batch_v1(model, batch), batch, TrainConfig())
    assert torch.isfinite(loss)
    loss.backward()
    assert model.state_proj.weight.grad is not None
    assert torch.isfinite(model.state_proj.weight.grad).all()


def refresh_first_episode(dataset: Path, episode: dict) -> None:
    """更改合成夹具后同步摘要，测试真正的语义检查而非只触发旧摘要。"""
    index = [
        json.loads(line)
        for line in (dataset / "index.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    root = dataset / index[0]["path"]
    write(root / "coverage.json", episode["coverage"])
    episode["files_sha256"] = {
        path.relative_to(root).as_posix(): sha(path)
        for path in root.rglob("*")
        if path.is_file() and path != root / "episode.json"
    }
    write(root / "episode.json", episode)
    index[0]["episode_sha256"] = sha(root / "episode.json")
    rows(dataset / "index.jsonl", index)
    manifest = json.loads((dataset / "DATASET.json").read_text(encoding="utf-8"))
    manifest["index_sha256"] = sha(dataset / "index.jsonl")
    write(dataset / "DATASET.json", manifest)


def test_episode_without_action_labels_is_still_preserved(episode_dataset):
    """无动作标签的完整录像也保留一条对局记录，不制造零号动作。"""
    dataset, processed = episode_dataset
    index = json.loads((dataset / "index.jsonl").read_text(encoding="utf-8").splitlines()[0])
    root = dataset / index["path"]
    episode = json.loads((root / "episode.json").read_text(encoding="utf-8"))
    rows(root / "recording/decisions/samples.jsonl", [])
    declaration = json.loads(
        (root / "recording/decisions/DATASET.json").read_text(encoding="utf-8")
    )
    declaration["samples_sha256"] = sha(root / "recording/decisions/samples.jsonl")
    write(root / "recording/decisions/DATASET.json", declaration)
    rows(root / "actions.jsonl", [])
    trajectory = [
        json.loads(line)
        for line in (root / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for step in trajectory:
        step["known_action_ids"] = []
    rows(root / "trajectory.jsonl", trajectory)
    episode["counts"].update(known_actions=0, eligible_policy_actions=0)
    refresh_first_episode(dataset, episode)
    records, _, report = encode_episode_dataset(dataset, processed)
    assert report["episodes"] == len(records) == 3
    assert len(records[0]["type"]) == 0
    assert len(records[0]["trajectory_raw"]) == 6
    assert records[0]["policy_allowed"] is False


@pytest.mark.parametrize("reviewed", [False, True])
def test_complete_action_history_requires_whole_episode_review(episode_dataset, reviewed):
    """完整标注需要明确的整局复核，不能靠改一个布尔值升级。"""
    dataset, processed = episode_dataset
    index = json.loads((dataset / "index.jsonl").read_text(encoding="utf-8").splitlines()[0])
    root = dataset / index["path"]
    episode = json.loads((root / "episode.json").read_text(encoding="utf-8"))
    episode["coverage"].update(
        action_annotations_complete=True, unknown_history_requires_reset=False
    )
    if reviewed:
        episode["coverage"]["exhaustive_action_review"] = {
            "complete": True,
            "first_frame_id": 0,
            "last_frame_id": 5,
            "review": {
                "status": "reviewed",
                "method": "human_visual_review",
                "reviewer": "fixture",
            },
        }
    refresh_first_episode(dataset, episode)
    if not reviewed:
        with pytest.raises(ValueError, match="复核"):
            encode_episode_dataset(dataset, processed)
    else:
        records, features, report = encode_episode_dataset(dataset, processed)
        assert report["fully_action_annotated_episodes"] == 1
        assert records[0]["history_reset"].tolist() == [True, False, False]
        batch = collate_v1(records, features, 12)
        history = shift_history(batch)[0]
        assert history[0, 1] == batch["type"][0, 0]
