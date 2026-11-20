"""把多用途采集根转换成分开的数据集；每个部分保留原始来源与独立质量报告。"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from bridge.collection_origin import input_groups


def convert_groups(data_root: Path, out: Path) -> dict[str, Any] | None:
    """单一旧根保持原布局；多来源或新分库输出独立用途目录，不合并样本行。"""
    from bridge.convert_episodes import convert_single

    groups = input_groups(data_root)
    if not groups or (len(groups) == 1 and groups[0][0] == data_root):
        return None
    if any(
        out.is_relative_to(root / name)
        for root, _ in groups
        for name in ("episodes", "manual_sessions")
    ):
        raise ValueError("转换输出不能写入原始采集目录")
    out.parent.mkdir(parents=True, exist_ok=True)
    total: Counter[str] = Counter()
    datasets: dict[str, list[dict]] = {}
    with tempfile.TemporaryDirectory(
        prefix=".ds-", dir=out.parent
    ) as temporary:
        work = Path(temporary) / "package"
        work.mkdir()
        for index, (root, dataset) in enumerate(groups):
            relative = Path("datasets") / dataset / f"part-{index:04d}"
            report = convert_single(root, work / relative, dataset=dataset)
            total.update(report["counts"])
            datasets.setdefault(dataset, []).append(
                {"directory": relative.as_posix(), "report": report}
            )
        report = {
            "schema": "collector_dataset_bundle/1",
            "counts": dict(total),
            "datasets": datasets,
            "samples_merged": False,
            "originals_unchanged": True,
        }
        (work / "quality_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        manifest = {
            **report,
            "files": {
                path.relative_to(work).as_posix(): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sorted(work.rglob("*"))
                if path.is_file()
            },
        }
        (work / "MANIFEST.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        work.rename(out)
    return report
