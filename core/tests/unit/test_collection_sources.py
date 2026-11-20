"""采集用途进入训练后仍可追踪；混合用途必须显式选择，不更改冻结原件。"""

import json
from pathlib import Path

import pytest

from ark_core.training.all_fields_data import load_sources
from ark_core.training.collection_sources import collection_dataset


def manifest(tmp_path: Path) -> Path:
    rows = []
    for dataset in ("prescribed", "everyday"):
        directory = tmp_path / dataset
        directory.mkdir()
        (directory / "episode.json").write_text(
            json.dumps(
                {
                    "stage_id": "SYNTHETIC",
                    "collection": {"schema": "collector_dataset/1", "dataset": dataset},
                }
            ),
            encoding="utf-8",
        )
        (directory / "job.json").write_text("{}", encoding="utf-8")
        rows.append({"snapshot_bundle": str(directory), "eligible": False})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def test_training_does_not_silently_mix_collection_purposes(tmp_path):
    path = manifest(tmp_path)
    with pytest.raises(ValueError, match="collection_datasets"):
        load_sources(path)
    assert [
        row["collection_dataset"] for row in load_sources(path, collection_datasets=["prescribed"])
    ] == ["prescribed"]
    explicit = load_sources(path, collection_datasets=["prescribed", "everyday"])
    assert {row["collection_dataset"] for row in explicit} == {"prescribed", "everyday"}
    for row in explicit:
        assert row["meta"]["collection"]["dataset"] == row["collection_dataset"]


def test_legacy_script_source_has_evidence_and_old_manual_is_unknown():
    assert collection_dataset({"source": {"type": "prts.plus"}}) == "prescribed"
    assert collection_dataset({"source": "player_manual"}) == "unclassified"


def test_conflicting_collection_declarations_stop_training():
    with pytest.raises(ValueError, match="冲突"):
        collection_dataset(
            {
                "collection": {"schema": "collector_dataset/1", "dataset": "everyday"},
                "source": {
                    "collection": {"schema": "collector_dataset/1", "dataset": "prescribed"}
                },
            }
        )
