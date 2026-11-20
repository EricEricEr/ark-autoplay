"""读取采集端的用途声明；保留历史来源证据，禁止不经选择混合两类训练资料。"""

from __future__ import annotations

from typing import Any

COLLECTION_DATASETS = ("prescribed", "everyday", "unclassified")


def collection_dataset(meta: dict[str, Any]) -> str:
    """用途元数据属于采集来源扩展，不改变状态或动作的协议字段。"""
    source = meta.get("source")
    nested = source.get("collection") if isinstance(source, dict) else None
    declared = [value for value in (meta.get("collection"), nested) if value is not None]
    if not declared:
        return (
            "prescribed"
            if isinstance(source, dict) and source.get("type") == "prts.plus"
            else "unclassified"
        )
    datasets = set()
    for value in declared:
        if (
            not isinstance(value, dict)
            or value.get("schema") != "collector_dataset/1"
            or value.get("dataset") not in COLLECTION_DATASETS
        ):
            raise ValueError("无效的采集用途声明，拒绝混入训练资料")
        datasets.add(str(value["dataset"]))
    if len(datasets) != 1:
        raise ValueError("采集用途声明冲突，拒绝混入训练资料")
    return next(iter(datasets))
