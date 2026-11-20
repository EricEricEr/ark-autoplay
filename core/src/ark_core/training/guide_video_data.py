"""将有画面证据的攻略决策编码为既有策略张量，保留来源、未知掩码和独立决策边界。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ark_core.training.guide_summon_support import (
    KINDS,
    action_entity,
    attach_entities,
    token,
    validate_record,
)
from .all_fields_data import observed_state
from .imitation_data import Vocab, _load_featvec, _load_stagefeat
from .state_action_data import STATE_DIM, BuildStatsV1, _load_name_map, encode_episode

DEVICE_ACTION_ALIASES = {'DeployDevice': 'Deploy', 'DeviceDeploy': 'Deploy', 'DeviceRemove': 'Retreat', 'RemoveDevice': 'Retreat', 'RetreatDevice': 'Retreat'}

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


def operator_identities(path):
    import pyarrow.parquet as pq
    table=pq.read_table(path,columns=['name','char_id'])
    return set(zip(table['name'].to_pylist(),table['char_id'].to_pylist()))


def device_vocab(packages: list[Path]) -> list[str]:
    """使用既有非干员词表槽位；整份导出共用同一目标布局。"""
    tokens = set()
    for package in packages:
        raw = (package / "samples.jsonl").read_bytes()
        manifest = json.loads((package / "DATASET.json").read_text(encoding="utf-8"))
        if manifest.get("samples_sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("视频样本摘要不符")
        for line in raw.decode("utf-8").splitlines():
            sample = json.loads(line)
            action = sample.get("action") or {}
            if sample.get("policy_eligible") is True and action.get("target_kind") == "map_device":
                tokens.add("name:" + str(action.get("name") or ""))
            if sample.get("policy_eligible") is True and action.get("target_kind") in KINDS:
                tokens.add(token(action_entity(action, sample["roster"], sample.get("summons") or [])))
    return sorted(tokens)


def encode_video_packages(
    packages: list[Path], processed: Path
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """显式接入独立视频数据集；未知值有掩码，不伪造MAA回调或完整动作历史。"""
    stages = _load_stagefeat(processed / "stagefeat.parquet")
    ids, features = _load_featvec(processed / "featvec_operators.parquet")
    identities = operator_identities(processed / "featvec_operators.parquet")
    index = {cid: i for i, cid in enumerate(ids)}
    target_tokens = device_vocab(packages)
    records = []
    dispositions = []
    seen = set()
    for package in packages:
        manifest = json.loads((package / "DATASET.json").read_text(encoding="utf-8"))
        raw = (package / "samples.jsonl").read_bytes()
        if (
            manifest.get("schema") != "guide_video_dataset/1"
            or manifest.get("dataset") != "guide_video"
            or manifest.get("samples_sha256") != hashlib.sha256(raw).hexdigest()
        ):
            raise ValueError("视频数据集声明或样本摘要不符")
        for line in raw.decode("utf-8").splitlines():
            sample = json.loads(line)
            sample_id = sample["sample_id"]
            if sample_id in seen:
                raise ValueError("视频决策重复导入")
            seen.add(sample_id)
            if (
                sample.get("schema") != "guide_video_sample/1"
                or sample.get("dataset") != "guide_video"
            ):
                raise ValueError("不得将其他用途资料冒充攻略视频")
            disposition = {
                "sample_id": sample_id,
                "policy_eligible": sample.get("policy_eligible") is True,
            }
            dispositions.append(disposition)
            if not disposition["policy_eligible"]:
                disposition["reasons"] = sample.get("ineligible_reasons") or ["not_reviewed"]
                continue
            review = sample.get("review") or {}
            before = (sample.get("evidence") or {}).get("before") or {}
            after = (sample.get("evidence") or {}).get("after") or {}
            if (
                review.get("status") != "reviewed"
                or review.get("method") not in {"assistant_visual_review", "human_visual_review"}
                or not review.get("reviewer")
                or sample.get("battle_result") != "win"
                or sample.get("actual_squad_review_complete") is not True
                or (sample.get("squad_review") or {}).get("member_count") != len(sample["roster"])
                or sample.get("sequence_semantics") != "independent_reviewed_decision"
                or before.get("t_ms") != sample["state"].get("t_ms")
                or not isinstance(before.get("t_ms"), (int, float))
                or not isinstance(after.get("t_ms"), (int, float))
                or before["t_ms"] >= after["t_ms"]
            ):
                raise ValueError("候选标签不能仅靠policy_eligible标记变成已复核的策略监督")
            stage_id = sample["stage_id"]
            mode = sample.get("operation_type")
            if mode == "challenge":
                stage_id = stage_id if "#f#" in stage_id else stage_id + "#f#"
            elif mode != "normal":
                raise ValueError("该攻略模式缺少明确映射，保留原标注，不按普通模式训练")
            if stage_id not in stages:
                raise ValueError(f"攻略关卡缺少静态特征：{stage_id}")
            roster = sample["roster"]
            for operator in roster:
                if (operator["name"],operator["char_id"]) not in identities:
                    raise ValueError("视频干员名字与静态身份表不一致")
            action = sample["action"]
            if action.get("target_kind") == "map_device":
                devices = [d for d in sample.get("map_devices") or []
                           if d.get("name") == action.get("name") and d.get("location") == action.get("location")]
                loc = action.get("location")
                if (DEVICE_ACTION_ALIASES.get(action.get("type"), action.get("type")) not in {"Deploy", "Skill", "Retreat"} or len(devices) != 1
                        or not isinstance(loc, list) or len(loc) != 2
                        or any(not isinstance(v, int) or isinstance(v, bool) for v in loc)
                        or not 0 <= loc[0] < stages[stage_id]["cols"]
                        or not 0 <= loc[1] < stages[stage_id]["rows"]
                        or not devices[0].get("identity_frames")
                        or devices[0].get("review", {}).get("status") != "reviewed"
                        or devices[0].get("review", {}).get("method") not in {"assistant_visual_review", "human_visual_review"}
                        or not devices[0].get("review", {}).get("reviewer")
                        or action.get("name") in {op["name"] for op in roster}):
                    raise ValueError("地图装置目标缺少独立身份、位置或画面复核")
            if DEVICE_ACTION_ALIASES.get(action.get("type"), action.get("type")) == "Deploy" or action.get("target_kind") in KINDS:
                location = action.get("location")
                if (
                    not isinstance(location, list)
                    or len(location) != 2
                    or not all(isinstance(n, int) and not isinstance(n, bool) for n in location)
                    or not 0 <= location[0] < stages[stage_id]["cols"]
                    or not 0 <= location[1] < stages[stage_id]["rows"]
                ):
                    raise ValueError("攻略部署格子超出关卡，拒绝默认回退到第零格")
            if action.get("type") in DEVICE_ACTION_ALIASES and action.get("target_kind") != "map_device":
                raise ValueError("装置动作不能用干员身份编码")
            encoding_action = dict(action)
            if action.get("target_kind") in KINDS:
                entity = action_entity(action, roster, sample.get("summons") or [])
                encoding_action["name"] = token(entity)[5:]
            if action.get("target_kind") == "map_device":
                encoding_action["type"] = DEVICE_ACTION_ALIASES.get(action["type"], action["type"])
            job = {
                "opers": [{"name": op["name"], "id": op["char_id"]} for op in roster],
                "actions": [encoding_action],
            }
            record = encode_episode(
                episode_id=sample_id,
                stage_id=stage_id,
                job=job,
                battle_states=[sample["state"]],
                action_events=None,
                sf=stages[stage_id],
                name2cid={op["name"]: op["char_id"] for op in roster},
                featvec_idx=index,
                vocab=Vocab(extra_tokens=target_tokens),
                stats=BuildStatsV1(),
            )
            if record is None or len(record["type"]) != 1:
                raise ValueError("攻略决策未被完整编码，不能静默跳过")
            values, mask = observed_state(sample["state"], 0, 1, len(roster))
            record.update(
                collection_dataset="guide_video",
                source_kind="guide_video",
                source_video_id=sample["video_id"],
                source_video_sha256=sample["video_sha256"],
                sample_provenance=sample,
                action_types_raw=np.asarray([action["type"]]),
                action_target_kinds=np.asarray([action.get("target_kind") or ("operator" if action.get("name") else "global")]),
                action_direction_observed=np.asarray([action.get("direction") in {"Up", "Down", "Left", "Right"}], dtype=np.bool_),
                observed_states=values[None, :],
                observed_mask=mask[None, :],
                **roster_condition_tensors(roster),
                operation_type=sample.get("operation_type"),
                sequence_semantics="independent_reviewed_decision",
            )
            record["job_raw"]["actions"] = [dict(action)]
            record["cell_supervision"] = np.asarray([action.get("type") == "Deploy" or action.get("target_kind") in KINDS], dtype=np.bool_)
            attach_entities(record, sample, target_tokens)
            validate_record(record, target_tokens)
            # 旧策略输入可消费可见状态；动态练度保留在独立张量，不能声称旧策略已使用它。
            records.append(record)
    report = {
        "schema": "guide_video_training/1",
        "dataset": "guide_video",
        "candidate_decisions": len(dispositions),
        "policy_decisions": len(records),
        "videos": len({r["source_video_id"] for r in records}),
        "families": dict(Counter(r["family"] for r in records)),
        "state_observations": sum(int(r["observed_mask"].sum()) for r in records),
        "roster_observations": sum(int(r["roster_condition_observed_mask"].sum()) for r in records),
        "roster_defaults": sum(int(r["roster_condition_default_mask"].sum()) for r in records),
        "existing_policy_uses_dynamic_roster": False,
        "input_logs_fabricated": 0,
        "target_vocab": target_tokens,
        "per_decision": dispositions,
    }
    return records, features, report


def roster_condition_tensors(roster: list[dict[str, Any]]) -> dict[str, Any]:
    """画面值优先，用户默认值另有掩码，未知值不会变成实测值。"""
    values = np.zeros((len(roster), len(ROSTER_FIELDS)), dtype=np.float32)
    observed = np.zeros_like(values, dtype=np.bool_)
    defaulted = np.zeros_like(values, dtype=np.bool_)
    for row, operator in enumerate(roster):
        for column, name in enumerate(ROSTER_FIELDS):
            field = (operator.get("conditions") or {}).get(name)
            if field is not None:
                values[row, column], observed[row, column] = field["value"], True
                continue
            field = (operator.get("default_conditions") or {}).get(name)
            if field is not None:
                if name != "trust" or field.get("source") != "user_default":
                    raise ValueError("不能把未授权默认练度混入有效输入")
                values[row, column], defaulted[row, column] = field["value"], True
    return {
        "roster_conditions": values,
        "roster_condition_mask": observed | defaulted,
        "roster_condition_observed_mask": observed,
        "roster_condition_default_mask": defaulted,
        "roster_condition_fields": ROSTER_FIELDS,
        "roster_condition_provenance_schema": "guide_roster_provenance/1",
    }


def build_video_dataset(packages: list[Path], processed: Path, out: Path) -> dict[str, Any]:
    """生成与既有v1加载器一致的独立NPZ，保留复核来源与未知字段掩码。"""
    from ark_core.datapipe.sources import _output_path

    out = _output_path(out)
    if out.exists():
        raise ValueError("输出已存在，请保留旧资料并选择新目录")
    records, features, report = encode_video_packages(packages, processed)
    out.mkdir(parents=True)
    np.savez_compressed(
        out / "guide_video.npz",
        records=np.asarray(records, dtype=object),
        featvec=features,
        vocab=np.asarray(report["target_vocab"], dtype=object),
        state_dim=np.asarray(STATE_DIM),
        grid_channels=np.asarray(5),
        source_dataset=np.asarray("guide_video"),
    )
    report["processed_sha256"] = {
        name: hashlib.sha256((processed / name).read_bytes()).hexdigest()
        for name in ("stagefeat.parquet", "featvec_operators.parquet")
    }
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> None:
    """生成独立NPZ，调用者按关卡家族划分训练并显式选择视频资料。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, action="append", required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = build_video_dataset(args.package, args.processed, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
