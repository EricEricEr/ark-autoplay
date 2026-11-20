"""验证上传包的完整性及结构化样本；原件与失败记录均保留。"""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath

from bridge.collection_origin import collection_of, validate_dataset
from bridge.convert_episodes import paired_samples


def verify_archive(path: Path, dataset: str) -> tuple[dict, list[dict]]:
    """逐文件校验，不解压任意路径，不把人工触控当作战术监督。"""
    validate_dataset(dataset)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("上传包含重复路径")
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or ":" in item.filename
                or "\\" in item.filename
                or stat.S_ISLNK(item.external_attr >> 16)
            ):
                raise ValueError("上传包包含不安全路径")
        manifest = json.loads(archive.read("MANIFEST.json"))
        if (
            manifest.get("schema") != "collector_cloud_batch/1"
            or manifest.get("dataset") != dataset
        ):
            raise ValueError("上传包用途或版本不匹配")
        files = manifest["files"]
        if set(names) != set(files) | {"MANIFEST.json"}:
            raise ValueError("上传包文件清单不完整")
        for name, expected in files.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("上传包内文件校验失败")
        records = []
        for item in manifest["records"]:
            meta = json.loads(archive.read(item["metadata"]))
            if collection_of(meta)["dataset"] != dataset:
                raise ValueError("上传记录用途不一致")
            source = meta.get("source") if isinstance(meta.get("source"), dict) else {}
            record = {
                "record_id": item["record_id"],
                "task_id": item.get("task_id", ""),
                "stage": str(
                    meta.get("stage_id")
                    or source.get("stage_id_raw")
                    or meta.get("stage_label")
                    or "unknown"
                ),
                "attempted": True,
                "entered": bool(
                    meta.get("entered_battle") or meta.get("battle_observed")
                ),
                "won": meta.get("battle_result") == "win",
                "accepted": False,
                "quality_reason": "unpaired_or_unknown",
            }
            if (
                source.get("cloud_task_id")
                and source["cloud_task_id"] != record["task_id"]
            ):
                raise ValueError("上传记录任务身份不一致")
            if meta.get("schema") == "manual_session/1":
                record["quality_reason"] = "manual_raw_inputs_without_tactical_labels"
            elif meta.get("battle_result") == "win" and not meta.get("prts_detected"):
                base = PurePosixPath(item["metadata"]).parent
                try:

                    def rows(name, base=base):
                        return [
                            json.loads(line)
                            for line in archive.read(str(base / name)).splitlines()
                            if line.strip()
                        ]

                    job = json.loads(archive.read(str(base / "job.json")))
                    states_info = meta.get("battle_states")
                    states_info = states_info if isinstance(states_info, dict) else {}
                    states_name = states_info.get("file", "battle_states.jsonl")
                    states = rows(states_name)
                    events = rows("action_events.jsonl")
                    samples, _ = paired_samples(meta, job, states, events)
                    record.update(
                        accepted=bool(samples),
                        quality_reason="structure_checked_metadata_win",
                        samples=len(samples),
                    )
                except (KeyError, TypeError, ValueError) as error:
                    record["quality_reason"] = str(error)
            records.append(record)
        ids = [record["record_id"] for record in records]
        if len(ids) != len(set(ids)):
            raise ValueError("上传包包含重复记录")
        return manifest, records
