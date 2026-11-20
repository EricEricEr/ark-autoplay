"""按关卡读取攻略整局样本；一局一条记录，完整观测与稀疏动作标签分别保留。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .all_fields_data import observed_state
from .guide_video_data import encode_video_packages, roster_condition_tensors, operator_identities
from .imitation_data import Vocab, _load_featvec, _load_stagefeat
from .state_action_data import STATE_DIM, BuildStatsV1, _load_name_map, encode_episode


def _io_path(path: Path) -> Path:
    raw = str(Path(path).resolve())
    if os.name != 'nt' or raw.startswith('\\\\?\\'):
        return Path(raw)
    if raw.startswith('\\\\'):
        return Path('\\\\?\\UNC\\' + raw[2:])
    return Path('\\\\?\\' + raw)


def _member(root: Path, relative: str) -> Path:
    """整局及证据文件必须位于数据集根内。"""
    name = Path(relative)
    result = (root / name).resolve()
    def scope(path):
        value=str(path.resolve())
        if value.startswith('\\\\?\\') and len(value)>7 and value[4].isalpha() and value[5:7]==':\\':
            return Path(value[4:])
        return Path(value)
    if name.is_absolute() or ".." in name.parts or not scope(result).is_relative_to(scope(root)):
        raise ValueError("整局文件路径超出资料根")
    if not result.is_file():
        raise ValueError(f"缺少整局文件：{relative}")
    return result


def _rows(path: Path) -> list[dict[str, Any]]:
    """完整读取时序，保留没有动作标签的观测。"""
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def read_episodes(dataset: Path) -> list[dict[str, Any]]:
    """核对一局一份索引、全部文件摘要与时序，不按动作数量过滤对局。"""
    dataset = _io_path(dataset)
    manifest = json.loads((dataset / "DATASET.json").read_text(encoding="utf-8"))
    index_path = _member(dataset, "index.jsonl")
    if (
        manifest.get("schema") != "guide_video_episodes/1"
        or manifest.get("sample_unit") != "episode"
        or hashlib.sha256(index_path.read_bytes()).hexdigest() != manifest.get("index_sha256")
    ):
        raise ValueError("不是按完整对局组织的数据集，或索引摘要变化")
    episodes = []
    seen = set()
    for row in _rows(index_path):
        episode_file = _member(dataset, row["path"] + "/episode.json")
        if hashlib.sha256(episode_file.read_bytes()).hexdigest() != row["episode_sha256"]:
            raise ValueError("整局元数据摘要变化")
        root = episode_file.parent
        episode = json.loads(episode_file.read_text(encoding="utf-8"))
        key = episode.get("episode_id")
        if key in seen or key != row["episode_id"]:
            raise ValueError("同一局重复导入或来源身份不一致")
        seen.add(key)
        if (
            episode.get("schema") != "guide_video_episode/1"
            or episode.get("sample_unit") != "episode"
        ):
            raise ValueError("不能把决策点冒充完整对局记录")
        if episode["stage"]["stage_id"] != row["stage_id"]:
            raise ValueError("关卡索引与对局关卡不一致")
        coverage = episode["coverage"]
        retired = episode.get('source_retirement') or {}
        retirement_file = root / 'source-retirement.json'
        retired_valid = (
            episode.get('video', {}).get('storage') == 'observations_without_source_video/1'
            and episode['video'].get('path') is None
            and coverage.get('source_video_removed_by_user_policy') is True
            and retired.get('schema') == 'guide_source_video_retention/1'
            and retired.get('verified_original_sha256') == episode['video'].get('sha256') == episode.get('video_sha256')
            and retired.get('source_url') == episode.get('source_url')
            and retired.get('all_analysis_frames_preserved') is True
            and retired.get('user_requested_original_removal') is True
            and retirement_file.is_file()
            and json.loads(retirement_file.read_text(encoding='utf-8')) == retired
            and episode['files_sha256'].get('source-retirement.json') == hashlib.sha256(retirement_file.read_bytes()).hexdigest()
        )
        if (
            (coverage.get("whole_recording_preserved") is not True and not retired_valid)
            or coverage.get("complete_observation_stream_for_declared_sampling") is not True
            or not isinstance(coverage.get("unknown_history_requires_reset"), bool)
            or (
                not coverage.get("action_annotations_complete")
                and coverage.get("unknown_history_requires_reset") is not True
            )
            or (not retired_valid and episode["video"]["path"] not in episode["files_sha256"])
            or (not retired_valid and episode["files_sha256"].get(episode["video"]["path"]) != episode["video"]["sha256"])
        ):
            raise ValueError("整局缺少完整录像或标注缺口声明")
        for relative, expected in episode["files_sha256"].items():
            if hashlib.sha256(_member(root, relative).read_bytes()).hexdigest() != expected:
                raise ValueError(f"整局资料摘要变化：{relative}")
        trajectory = _rows(_member(root, episode["files"]["trajectory"]))
        actions = _rows(_member(root, episode["files"]["actions"]))
        controls = (
            _rows(_member(root, episode["files"]["control_events"]))
            if episode["files"].get("control_events")
            else []
        )
        if len(controls) != episode["counts"].get("control_events", 0):
            raise ValueError("对局控制事件数量不符")
        if (
            len(trajectory) != episode["counts"]["observations"]
            or len(actions) != episode["counts"]["known_actions"]
        ):
            raise ValueError("整局时序或动作数量不符")
        times = [step["t_ms"] for step in trajectory]
        if (
            not times
            or any(
                not isinstance(t, (int, float))
                or isinstance(t, bool)
                or not math.isfinite(t)
                or t < 0
                for t in times
            )
            or any(a >= b for a, b in zip(times, times[1:], strict=False))
        ):
            raise ValueError("整局观测时序不完整或时间倒退")
        for step in trajectory:
            frame = step["frame"]
            if episode["files_sha256"].get(frame["path"]) != frame["sha256"]:
                raise ValueError("整局画面未纳入同一份摘要清单")
        action_ids = [action["action_id"] for action in actions]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError("对局中重复的动作身份")
        referenced = [key for step in trajectory for key in step["known_action_ids"]]
        if Counter(referenced) != Counter(action_ids):
            raise ValueError("动作没有逐项关联到本局时间轴")
        if coverage.get("action_annotations_complete") is True:
            inventory = coverage.get("exhaustive_action_review") or {}
            review = inventory.get("review") or {}
            if (
                review.get("status") != "reviewed"
                or review.get("method") not in {"assistant_visual_review", "human_visual_review"}
                or not review.get("reviewer")
                or inventory.get("first_frame_id") != trajectory[0]["frame"]["frame_id"]
                or inventory.get("last_frame_id") != trajectory[-1]["frame"]["frame_id"]
            ):
                raise ValueError("完整动作标注没有覆盖整局的复核证据")
        episodes.append(
            {
                "meta": episode,
                "root": root,
                "relative": row["path"],
                "trajectory": trajectory,
                "actions": actions,
                "controls": controls,
            }
        )
    if len(episodes) != manifest["episodes"]:
        raise ValueError("整局索引数量不符")
    return episodes


def encode_episode_dataset(
    dataset: Path, processed: Path
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """一局一个变长记录；未标注间隔不生成假动作，也不沿用不完整的动作历史。"""
    episodes = read_episodes(dataset)
    parts = [episode["root"] / episode["meta"]["files"]["decision_package"] for episode in episodes]
    decisions, features, decision_report = encode_video_packages(parts, processed)
    by_video: dict[str, list[dict[str, Any]]] = {}
    for decision in decisions:
        by_video.setdefault(decision["source_video_id"], []).append(decision)
    stages = _load_stagefeat(processed / "stagefeat.parquet")
    operator_ids, _ = _load_featvec(processed / "featvec_operators.parquet")
    name_map = _load_name_map(processed / "featvec_operators.parquet")
    identities=operator_identities(processed / "featvec_operators.parquet")
    feature_index = {key: i for i, key in enumerate(operator_ids)}
    records = []
    temporal_fields = (
        "type",
        "target",
        "cell",
        "cell_supervision",
        "dir",
        "state_feat",
        "observed_states",
        "observed_mask",
    )
    for episode in episodes:
        meta = episode["meta"]
        if any((op['name'],op['char_id']) not in identities for op in meta['roster']):
            raise ValueError('视频干员名字与静态身份表不一致')
        members = sorted(
            by_video.get(meta["source_video_id"], []),
            key=lambda row: (
                row["sample_provenance"]["evidence"]["before"]["t_ms"],
                row["sample_provenance"]["evidence"]["after"]["t_ms"],
                row["episode_id"],
            ),
        )
        if len(members) != meta["counts"]["eligible_policy_actions"]:
            raise ValueError("对局内有应被保留的标签未被训练编码器完整读取")
        stage_id = meta["stage"]["stage_id"]
        if stage_id not in stages:
            raise ValueError(f"整局缺少明确关卡静态特征：{stage_id}")
        if members:
            record = copy.deepcopy(members[0])
            for other in members:
                if other["stage_id"] != stage_id or not np.array_equal(
                    other["squad_idx"], record["squad_idx"]
                ):
                    raise ValueError("同一局内出现不同关卡或编队，拒绝合并")
            for name in temporal_fields:
                record[name] = np.concatenate([member[name] for member in members], axis=0)
        else:
            record = encode_episode(
                episode_id=meta["episode_id"],
                stage_id=stage_id,
                job={
                    "opers": [{"name": op["name"], "id": op["char_id"]} for op in meta["roster"]],
                    "actions": [],
                },
                battle_states=[],
                action_events=None,
                sf=stages[stage_id],
                name2cid={op['name']:op['char_id'] for op in meta['roster']},
                featvec_idx=feature_index,
                vocab=Vocab(extra_tokens=decision_report["target_vocab"]),
                stats=BuildStatsV1(),
            )
            if record is None:
                raise ValueError("无动作标签的对局也必须保留其真实静态资料")
            record["observed_states"] = np.zeros((0, STATE_DIM), np.float32)
            record["observed_mask"] = np.zeros((0, STATE_DIM), np.bool_)
            record.update(roster_condition_tensors(meta["roster"]))
        provenance = [member["sample_provenance"] for member in members]
        full_states = [
            observed_state(
                step["observation"]["verified_state"],
                i,
                len(episode["trajectory"]),
                len(meta["roster"]),
            )
            for i, step in enumerate(episode["trajectory"])
        ]
        record.pop("sample_provenance", None)
        record.update(
            episode_id=meta["episode_id"],
            sample_unit="episode",
            collection_dataset="guide_video",
            source_kind="guide_video",
            source_video_id=meta["source_video_id"],
            source_video_sha256=meta["video_sha256"],
            stage_id=stage_id,
            operation_type=meta["stage"]["operation_type"],
            sequence_semantics=(
                "episode_with_sparse_reviewed_actions"
                if meta["coverage"]["unknown_history_requires_reset"]
                else "episode_reviewed_action_sequence"
            ),
            history_reset=np.full(
                len(members), meta["coverage"]["unknown_history_requires_reset"], dtype=np.bool_
            ),
            action_times_ms=np.asarray([p["state"]["t_ms"] for p in provenance], np.float64),
            decision_provenance=provenance,
            action_types_raw=np.asarray([p["action"]["type"] for p in provenance]),
            action_target_kinds=np.asarray([p["action"].get("target_kind") or ("operator" if p["action"].get("name") else "global") for p in provenance]),
            action_direction_observed=np.asarray([p["action"].get("direction") in {"Up", "Down", "Left", "Right"} for p in provenance], dtype=np.bool_),
            episode_provenance=meta,
            episode_bundle_relative=episode["relative"],
            trajectory_raw=episode["trajectory"],
            all_actions_raw=episode["actions"],
            control_events_raw=episode["controls"],
            timeline_state_values=np.stack([row[0] for row in full_states]),
            timeline_state_masks=np.stack([row[1] for row in full_states]),
            battle_states_raw=[p["state"] for p in provenance],
            action_events_raw=None,
            policy_allowed=bool(members),
        )
        record["job_raw"] = {
            "opers": [{"name": op["name"], "id": op["char_id"]} for op in meta["roster"]],
            "actions": [p["action"] for p in provenance],
            "source": "video_visual_review",
        }
        if len(members):
            record["history_reset"][0] = True
        records.append(record)
    report = {
        "schema": "guide_video_episode_training/1",
        "sample_unit": "episode",
        "episodes": len(records),
        "stages": len({record["stage_id"] for record in records}),
        "episodes_by_stage": dict(Counter(record["stage_id"] for record in records)),
        "known_policy_actions": sum(len(record["type"]) for record in records),
        "observation_frames": sum(len(record["trajectory_raw"]) for record in records),
        "control_events": sum(len(record["control_events_raw"]) for record in records),
        "fully_action_annotated_episodes": sum(
            bool(record["episode_provenance"]["coverage"]["action_annotations_complete"])
            for record in records
        ),
        "history_resets": sum(int(record["history_reset"].sum()) for record in records),
        "state_observations": sum(int(record["observed_mask"].sum()) for record in records),
        "roster_observations": sum(
            int(record["roster_condition_observed_mask"].sum()) for record in records
        ),
        "roster_defaults": sum(
            int(record["roster_condition_default_mask"].sum()) for record in records
        ),
        "decision_encoding": decision_report,
    }
    return records, features, report


def build_episode_dataset(dataset: Path, processed: Path, out: Path) -> dict[str, Any]:
    """保存整局训练记录，不把局内动作点扩张成额外对局数。"""
    from ark_core.datapipe.sources import _output_path

    out = _output_path(out)
    if out.exists():
        raise ValueError("整局训练输出已存在，请选择新目录")
    records, features, report = encode_episode_dataset(dataset, processed)
    out.mkdir(parents=True)
    np.savez_compressed(
        out / "guide_episodes.npz",
        records=np.asarray(records, dtype=object),
        featvec=features,
        vocab=np.asarray(report["decision_encoding"]["target_vocab"], dtype=object),
        state_dim=np.asarray(STATE_DIM),
        grid_channels=np.asarray(5),
        sample_unit=np.asarray("episode"),
        source_dataset=np.asarray("guide_video"),
        history_reset_required=np.asarray(True),
    )
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    """读取按关卡组织的数据集，生成一局一条的训练NPZ。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            build_episode_dataset(args.dataset, args.processed, args.out),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
