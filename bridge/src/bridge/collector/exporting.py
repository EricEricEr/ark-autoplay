"""由玩家主动导出交接包；凭据、本机配置和绝对个人路径不进入分享包。"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bridge.collection_origin import (
    DATASETS,
    UNCLASSIFIED,
    collection_info,
    collection_of,
    dataset_directory,
    dataset_marker,
    validate_dataset,
)
from bridge.data_paths import data_path

from .storage import now

PRIVATE_KEYS = {
    "cred",
    "token",
    "accesstoken",
    "refreshtoken",
    "authorization",
    "cookie",
    "password",
    "passwd",
    "phone",
    "email",
    "scanid",
    "scancode",
}


def redact(value: Any, data_root: Path, path: tuple[str, ...] = ()) -> Any:
    """保留干员/地图字段，移除登录态和玩家身份；本地归档本身不修改。"""
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            normalized = re.sub(r"[_\-]", "", str(key)).casefold()
            if normalized in PRIVATE_KEYS:
                continue
            if normalized in ("uid", "userid", "accountid", "nickname") and (
                not path or path[-1] in ("player", "account", "status")
            ):
                continue
            if key == "name" and path and path[-1] in ("player", "account", "status"):
                continue
            result[key] = redact(child, data_root, (*path, str(key)))
        return result
    if isinstance(value, list):
        return [redact(child, data_root, path) for child in value]
    if isinstance(value, str):
        if Path(value).is_absolute():
            try:
                return Path(value).resolve().relative_to(data_root.resolve()).as_posix()
            except ValueError:
                return "<本机路径>"
        value = re.sub(
            r"[A-Za-z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\r\n\"<>]+",
            "<本机路径>",
            value,
        )
        return value
    return value


def export_data(
    data_root: Path,
    target: Path,
    *,
    include_images: bool = False,
    redact_personal: bool = True,
    diagnostics_home: Path | None = None,
    diagnostics_only: bool = False,
    manual_only: bool = False,
    dataset: str | None = None,
    legacy_only: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, int]:
    """创建新ZIP，原件不删改；分享范围由玩家在导出界面明确选择。"""
    if not diagnostics_only:
        target = data_path(target, label="采集包导出位置")
    if target.exists():
        raise ValueError("请选择新的导出文件名，已有文件不会被覆盖")
    root = data_root.resolve()
    if dataset is not None:
        validate_dataset(dataset)
        selected = dataset_directory(root, dataset)
        if selected.is_dir():
            if not selected.resolve().is_relative_to(root):
                raise ValueError("数据集目录超出所选数据位置")
            root = selected.resolve()
    elif (
        not diagnostics_only
        and not legacy_only
        and any(dataset_directory(root, key).is_dir() for key in DATASETS)
    ):
        raise ValueError("请先选择要导出的数据集，按设定采集与日常游玩分别导出")
    declared = dataset_marker(root)
    if dataset is not None and declared is not None and dataset != declared:
        raise ValueError("导出用途与数据集目录声明不一致")
    file_datasets: dict[str, str] = {}
    allowed = (
        "episodes",
        "episodes_quarantine",
        "roster_snapshots",
        "tasks",
        "exports",
        "manual_sessions",
    )
    if manual_only:
        allowed = ("manual_sessions",)
    manual_images_omitted = False
    counts = {"files": 0, "images": 0, "redacted_json": 0}
    manifest = {}
    source_hashes = {}
    deferred_manifests = []
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            candidates = (
                []
                if diagnostics_only
                else [
                    path
                    for name in allowed
                    for path in (root / name).rglob("*")
                    if path.is_file()
                ]
            )
            candidates += (
                [root / "collection_results.jsonl"]
                if (root / "collection_results.jsonl").exists()
                and not diagnostics_only
                and not manual_only
                else []
            )
            if not diagnostics_only and (root / "DATASET.json").is_file():
                candidates.append(root / "DATASET.json")
            for source in sorted(candidates):
                if cancelled is not None and cancelled():
                    raise RuntimeError("导出已取消，原始资料保留")
                if source.resolve() == target.resolve():
                    continue
                relative = source.relative_to(root)
                if source.is_symlink() or not source.resolve().is_relative_to(root):
                    continue
                if ".secrets" in relative.parts or source.name.endswith(
                    (".local.json", ".local.yaml")
                ):
                    continue
                suffix = source.suffix.casefold()
                purpose = declared or UNCLASSIFIED
                if (
                    relative.parts[0] in ("episodes", "episodes_quarantine")
                    and len(relative.parts) >= 4
                ):
                    metadata = root.joinpath(*relative.parts[:3]) / "episode.json"
                elif (
                    relative.parts[0] == "manual_sessions" and len(relative.parts) >= 3
                ):
                    metadata = root.joinpath(*relative.parts[:2]) / "session.json"
                else:
                    metadata = None
                if metadata is not None and metadata.is_file():
                    purpose = collection_of(
                        json.loads(metadata.read_text(encoding="utf-8-sig"))
                    )["dataset"]
                    if declared is not None and purpose != declared:
                        raise ValueError(
                            "采集记录用途与所在数据集不一致，请保留原件复核"
                        )
                if dataset is not None and purpose != dataset:
                    continue
                image = suffix in (".png", ".jpg", ".jpeg", ".mp4")
                if image and not include_images:
                    manual_images_omitted |= relative.parts[0] == "manual_sessions"
                    continue
                raw_task_archive = (
                    not redact_personal
                    and relative.parts[0] == "tasks"
                    and suffix in (".zip", ".arktask")
                )
                if (
                    suffix not in (".json", ".jsonl")
                    and not image
                    and not raw_task_archive
                ):
                    continue
                payload = source.read_bytes()
                source_hashes[relative.as_posix()] = hashlib.sha256(payload).hexdigest()
                if source.name == "MANIFEST.json" and redact_personal:
                    deferred_manifests.append(
                        (relative, json.loads(payload.decode("utf-8-sig")))
                    )
                    continue
                if suffix == ".json" and redact_personal:
                    payload = json.dumps(
                        redact(json.loads(payload.decode("utf-8-sig")), root),
                        ensure_ascii=False,
                        indent=2,
                    ).encode()
                    counts["redacted_json"] += 1
                elif suffix == ".jsonl" and redact_personal:
                    lines = []
                    for line in payload.decode("utf-8-sig").splitlines():
                        try:
                            lines.append(
                                json.dumps(
                                    redact(json.loads(line), root), ensure_ascii=False
                                )
                            )
                        except json.JSONDecodeError as error:
                            raise ValueError(
                                f"存在未写完的记录：{relative}。请先暂停采集并保留原件交维护者复核"
                            ) from error
                    payload = ("\n".join(lines) + "\n").encode()
                    counts["redacted_json"] += 1
                archive.writestr(relative.as_posix(), payload)
                file_datasets[relative.as_posix()] = purpose
                manifest[relative.as_posix()] = hashlib.sha256(payload).hexdigest()
                counts["files"] += 1
                counts["images"] += int(image)
            if diagnostics_home is not None:
                from .diagnostics import diagnostic_payloads

                payloads = diagnostic_payloads(
                    root, diagnostics_home, cancelled=cancelled
                )
                counts["diagnostic_logs"] = len(payloads) - 1
                for relative, payload in payloads:
                    archive.writestr(relative, payload)
                    manifest[relative] = hashlib.sha256(payload).hexdigest()
                    counts["files"] += 1
            for relative, document in deferred_manifests:
                prefix = relative.parent.as_posix().rstrip(".")
                prefix = prefix + "/" if prefix else ""
                document = redact(document, root)
                document["files"] = {
                    name[len(prefix) :]: digest
                    for name, digest in manifest.items()
                    if name.startswith(prefix)
                }
                document["export_redaction"] = True
                document["source_manifest_sha256"] = source_hashes[relative.as_posix()]
                payload = json.dumps(document, ensure_ascii=False, indent=2).encode()
                archive.writestr(relative.as_posix(), payload)
                file_datasets[relative.as_posix()] = declared or dataset or UNCLASSIFIED
                manifest[relative.as_posix()] = hashlib.sha256(payload).hexdigest()
                counts["files"] += 1
            archive.writestr(
                "MANIFEST.json",
                json.dumps(
                    {
                        "schema": "collector_export/2",
                        "collection": collection_info(dataset or declared, "export")
                        if dataset or declared
                        else None,
                        "collection_datasets": sorted(set(file_datasets.values())),
                        "file_datasets": file_datasets,
                        "created_at": now(),
                        "counts": counts,
                        "includes_images": include_images,
                        "manual_only": manual_only,
                        "legacy_only": legacy_only,
                        "manual_images_omitted": manual_images_omitted,
                        "manual_inputs_are_not_tactical_action_labels": True,
                        "login_credentials_included": False,
                        "personal_fields_redacted": redact_personal,
                        "raw_records_not_certified_as_wins": not redact_personal,
                        "files": manifest,
                        "source_file_sha256": source_hashes,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
        return counts
    except BaseException:
        # 此文件只由当前函数创建，失败时不留下冒充成功的交付包。
        if target.exists():
            target.unlink()
        raise


def redact_text(text: str, root: Path) -> str:
    """诊断全文保留，移除凭据字段、账号标识和个人目录，不导出配置原文。"""
    text = text.replace(str(root), "<数据目录>").replace(root.as_posix(), "<数据目录>")
    text = re.sub(
        r"[A-Za-z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\r\n\"<>]+",
        "<本机路径>",
        text,
    )
    text = re.sub(r"(?i)(?:Bearer\s+)[\w.\-]+", "Bearer <已移除>", text)
    text = re.sub(
        r"""(?ix)(["']?(?:uid|userid|nickname|password|cred|token|access_token|refresh_token|cookie|authorization)["']?\s*[:=]\s*)(["'][^"'\r\n]*["']|[^\s,;}\r\n]+)""",
        r"\1<已移除>",
        text,
    )
    return text
