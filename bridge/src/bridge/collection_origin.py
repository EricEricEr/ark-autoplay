"""采集用途：按设定采集与日常游玩留存分别记账，不按自动/手动猜测用途。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PRESCRIBED = "prescribed"
EVERYDAY = "everyday"
UNCLASSIFIED = "unclassified"
DATASETS = (PRESCRIBED, EVERYDAY, UNCLASSIFIED)
DATASET_LABELS = {
    PRESCRIBED: "按设定采集",
    EVERYDAY: "日常游玩留存",
    UNCLASSIFIED: "历史未分类",
}


def validate_dataset(value: str, *, capture: bool = False) -> str:
    """只接受明确的用途标识；新采集不能使用未分类用途。"""
    allowed = (PRESCRIBED, EVERYDAY) if capture else DATASETS
    if value not in allowed:
        raise ValueError("请选择‘按设定采集’或‘日常游玩留存’的数据集")
    return value


def collection_info(dataset: str, method: str) -> dict[str, str]:
    """用途与执行方式分开保存；分类不代表已通关或已有可靠战术标签。"""
    validate_dataset(dataset)
    return {
        "schema": "collector_dataset/1",
        "dataset": dataset,
        "method": method,
    }


def collection_of(meta: dict[str, Any]) -> dict[str, str]:
    """保留显式用途；旧脚本回放有来源证据，旧人工记录用途保持未分类。"""
    source = meta.get("source")
    nested = source.get("collection") if isinstance(source, dict) else None
    declared = [
        value for value in (meta.get("collection"), nested) if value is not None
    ]
    if declared:
        for value in declared:
            if (
                not isinstance(value, dict)
                or value.get("schema") != "collector_dataset/1"
            ):
                raise ValueError("invalid_collection_metadata")
            validate_dataset(value.get("dataset"))
        if len({value["dataset"] for value in declared}) != 1:
            raise ValueError("conflicting_collection_datasets")
        return dict(declared[0])
    if isinstance(source, dict) and source.get("type") == "prts.plus":
        return {
            **collection_info(PRESCRIBED, "job_replay"),
            "purpose_evidence": "recorded_script_source",
        }
    return collection_info(UNCLASSIFIED, "unknown")


def dataset_directory(data_root: Path, dataset: str) -> Path:
    """新资料按用途写入用户所选根的独立子目录，不迁移历史资料。"""
    return data_root / "datasets" / validate_dataset(dataset)


def dataset_marker(directory: Path) -> str | None:
    """读取采集根的用途声明，缺少时不根据目录名称猜填。"""
    path = directory / "DATASET.json"
    if not path.is_file():
        return None
    return collection_of({"collection": json.loads(path.read_text(encoding="utf-8"))})[
        "dataset"
    ]


def input_groups(data_root: Path) -> list[tuple[Path, str]]:
    """枚举新分库与旧根中的实际用途，损坏记录留给未分类质量报告处理。"""
    root = data_root.resolve()
    roots = [root]
    for dataset in DATASETS:
        candidate = dataset_directory(root, dataset)
        if candidate.is_dir():
            if not candidate.resolve().is_relative_to(root):
                raise ValueError("dataset_directory_outside_data_root")
            roots.append(candidate)
            for path in candidate.glob("part-*"):
                if path.is_dir():
                    if not path.resolve().is_relative_to(root):
                        raise ValueError("dataset_part_outside_data_root")
                    roots.append(path)
    groups = []
    for directory in roots:
        kinds = set()
        for pattern in ("episodes/*/*/episode.json", "manual_sessions/*/session.json"):
            for path in directory.glob(pattern):
                try:
                    if not path.resolve().is_relative_to(directory.resolve()):
                        raise ValueError("metadata_outside_data_root")
                    meta = json.loads(path.read_text(encoding="utf-8-sig"))
                    kinds.add(collection_of(meta)["dataset"])
                except (OSError, ValueError, TypeError, AttributeError):
                    kinds.add(UNCLASSIFIED)
        if not kinds and any(
            (directory / name).is_dir() for name in ("episodes", "manual_sessions")
        ):
            kinds.add(dataset_marker(directory) or UNCLASSIFIED)
        groups.extend((directory, dataset) for dataset in DATASETS if dataset in kinds)
    return groups


def record_dataset(path: Path) -> str:
    """损坏或缺失的用途声明进入未分类复核，不改写原记录。"""
    try:
        return collection_of(json.loads(path.read_text(encoding="utf-8-sig")))[
            "dataset"
        ]
    except (OSError, ValueError, TypeError, AttributeError):
        return UNCLASSIFIED
