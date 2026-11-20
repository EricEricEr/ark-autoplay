"""视频标签训练入口合成回归：独立来源、未知掩码、模式与数据完整性。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ark_core.training.guide_video_data import build_video_dataset, encode_video_packages


def test_default_trust_is_distinct_from_visual_observation():
    """默认200可作为有效输入，但不能增加实测计数或覆盖实际信赖。"""
    from ark_core.training.guide_video_data import ROSTER_FIELDS, roster_condition_tensors

    default = {"trust": {"value": 200, "source": "user_default"}}
    tensors = roster_condition_tensors([
        {"conditions": {}, "default_conditions": default},
        {"conditions": {"trust": {"value": 80}}, "default_conditions": default},
        {"conditions": {}},
    ])
    i = ROSTER_FIELDS.index("trust")
    assert tensors["roster_conditions"][:, i].tolist() == [200, 80, 0]
    assert tensors["roster_condition_mask"][:, i].tolist() == [True, True, False]
    assert tensors["roster_condition_observed_mask"][:, i].tolist() == [False, True, False]
    assert tensors["roster_condition_default_mask"][:, i].tolist() == [True, False, False]


@pytest.fixture
def video_package(tmp_path):
    """构造独立的攻略样本包和小型静态特征表。"""
    processed = tmp_path / "processed"
    processed.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "stage_id": "main_01-07",
                    "rows": 2,
                    "cols": 2,
                    "grid": [0, 1, 1, 0, 0] * 4,
                    "spawns": [],
                    "opt_initial_cost": 10,
                }
            ]
        ),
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
    sample = {
        "schema": "guide_video_sample/1",
        "dataset": "guide_video",
        "sample_id": "fixture:skill",
        "video_id": "fixture",
        "video_sha256": "0" * 64,
        "stage_id": "main_01-07",
        "operation_type": "normal",
        "policy_eligible": True,
        "state": {"costs": 20, "t_ms": 100},
        "action": {"type": "Skill", "name": "合成干员"},
        "roster": [
            {
                "name": "合成干员",
                "char_id": "char_fixture",
                "conditions": {"level": {"value": 42, "frames": [0]}},
            }
        ],
        "review": {
            "status": "reviewed",
            "method": "assistant_visual_review",
            "reviewer": "fixture",
        },
        "evidence": {"before": {"t_ms": 100}, "after": {"t_ms": 200}},
        "battle_result": "win",
        "actual_squad_review_complete": True,
        "squad_review": {"member_count": 1},
        "sequence_semantics": "independent_reviewed_decision",
    }
    package = tmp_path / "package"
    package.mkdir()
    _write_package(package, [sample])
    return package, processed, sample


def _write_package(package: Path, samples: list[dict]) -> None:
    raw = ("\n".join(json.dumps(row) for row in samples) + "\n").encode()
    (package / "samples.jsonl").write_bytes(raw)
    (package / "DATASET.json").write_text(
        json.dumps(
            {
                "schema": "guide_video_dataset/1",
                "dataset": "guide_video",
                "samples_sha256": hashlib.sha256(raw).hexdigest(),
            }
        ),
        encoding="utf-8",
    )


def test_video_records_preserve_masks_and_do_not_invent_history(video_package):
    """缺失手牌、部署和练度不构成真值，前后两次决策不拼成完整轨迹。"""
    package, processed, sample = video_package
    second = {**sample, "sample_id": "fixture:skill-2"}
    _write_package(package, [sample, second])
    records, features, report = encode_video_packages([package], processed)
    assert len(records) == 2
    assert all(len(row["type"]) == 1 for row in records)
    assert all(row["collection_dataset"] == "guide_video" for row in records)
    assert records[0]["observed_mask"].sum() == 1
    assert records[0]["roster_condition_mask"].sum() == 1
    assert records[0]["roster_conditions"][0, 1] == 42
    assert records[0]["action_events_raw"] is None
    assert np.isfinite(features).all()
    assert report["existing_policy_uses_dynamic_roster"] is False
    assert report["videos"] == 1


def test_rejected_labels_stay_out_of_policy(video_package):
    """保留候选的逐份去向，但不把它们编码成策略监督。"""
    package, processed, sample = video_package
    sample.update(policy_eligible=False, ineligible_reasons=["not_reviewed"])
    _write_package(package, [sample])
    records, _, report = encode_video_packages([package], processed)
    assert records == []
    assert report["per_decision"][0]["reasons"] == ["not_reviewed"]


def test_built_npz_can_be_loaded_by_existing_trainer(video_package, tmp_path):
    """落盘格式必须真的被既有训练加载器消费，不能只在内存中可用。"""
    from ark_core.training.imitate_v1 import load_records_v1

    package, processed, _ = video_package
    out = tmp_path / "training"
    build_video_dataset([package], processed, out)
    rows, features, vocab, state_dim, channels = load_records_v1(out / "guide_video.npz")
    assert len(rows) == 1 and state_dim == 12 and channels == 5
    assert features.shape == (1, 1) and vocab == []


@pytest.mark.parametrize(
    "change", ["unreviewed", "future_state", "unknown_result", "unknown_mode", "incomplete_squad"]
)
def test_eligibility_flag_cannot_bypass_evidence(video_package, change):
    """单独改一个布尔值不能把自动预测、未来输入或未知模式当作可靠标签。"""
    package, processed, sample = video_package
    if change == "unreviewed":
        sample["review"]["status"] = "proposal"
    elif change == "future_state":
        sample["state"]["t_ms"] = 201
    elif change == "unknown_result":
        sample["battle_result"] = "unknown"
    elif change == "incomplete_squad":
        sample["actual_squad_review_complete"] = False
    else:
        sample["operation_type"] = "unknown"
    _write_package(package, [sample])
    with pytest.raises(ValueError):
        encode_video_packages([package], processed)


@pytest.mark.parametrize("has_variant", [False, True])
def test_challenge_mode_cannot_fall_back_to_normal(video_package, has_variant):
    """突袭保留独立静态身份；变体缺失时明确报错。"""
    package, processed, sample = video_package
    sample["operation_type"] = "challenge"
    sample["stage_id"] = "main_03-08"
    _write_package(package, [sample])
    data = pq.read_table(processed / "stagefeat.parquet").to_pylist()
    data[0]["stage_id"] = "main_03-08"
    pq.write_table(pa.Table.from_pylist(data), processed / "stagefeat.parquet")
    if has_variant:
        data.append({**data[0], "stage_id": "main_03-08#f#"})
        pq.write_table(pa.Table.from_pylist(data), processed / "stagefeat.parquet")
        records, _, _ = encode_video_packages([package], processed)
        assert records[0]["stage_id"] == "main_03-08#f#"
    else:
        with pytest.raises(ValueError, match="静态特征"):
            encode_video_packages([package], processed)


@pytest.mark.parametrize(
    "change", ["duplicate", "bad_hash", "wrong_operator", "outside_cell", "wrong_dataset"]
)
def test_inconsistent_training_data_is_rejected(video_package, change):
    """无法证明身份或完整性的资料不能通过静默回退进入模型。"""
    package, processed, sample = video_package
    if change == "wrong_operator":
        sample["roster"][0]["char_id"] = "wrong"
    elif change == "outside_cell":
        sample["action"].update(type="Deploy", location=[9, 0], direction="Right")
    elif change == "wrong_dataset":
        sample["dataset"] = "everyday"
    _write_package(package, [sample, sample] if change == "duplicate" else [sample])
    if change == "bad_hash":
        with (package / "samples.jsonl").open("ab") as stream:
            stream.write(b" ")
    with pytest.raises(ValueError):
        encode_video_packages([package], processed)
