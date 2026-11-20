"""云端同步：只打包已完成资料，身份凭据留在档案中，原件不删除。"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import secrets
import time
import uuid
import zipfile
from dataclasses import asdict
from pathlib import Path

from bridge.cloud import SYNC_SECONDS
from bridge.cloud.httpd import CHUNK_BYTES
from bridge.cloud.protocol import Transport, digest, encoded, endpoint, file_hash
from bridge.collection_origin import (
    DATASETS,
    PRESCRIBED,
    collection_info,
    collection_of,
    dataset_directory,
)
from bridge.data_paths import data_path
from bridge.roster_state import build_state

from .exporting import redact
from .resilience import account_key
from .storage import DeviceLease, Settings, read_json, read_results, write_json
from .task_package import import_queue


@contextlib.contextmanager
def batch_archive(path: Path):
    """失败时仅移除本次创建的缓存包，原始目录及旧文件不受影响。"""
    created = False
    try:
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            created = True
            yield archive
    except BaseException:
        if created:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
        raise


def roster_payload(settings: Settings) -> dict:
    """沿用统一名册入口，只传练度，不传森空岛登录态或账号身份字段。"""
    path = Path(settings.roster_file)
    if not settings.roster_file or not path.is_file():
        raise ValueError("请先获取干员练度")
    document = read_json(path)
    if document.get("schema") == "roster_state/1.0":
        result = {
            "schema": document["schema"],
            "own_opers": copy.deepcopy(document.get("own_opers", [])),
        }
    else:
        overrides = path.parent / "user_overrides.json"
        kwargs = {"skland" if document.get("ops") else "operbox": path}
        result = build_state(
            **kwargs, overrides=overrides if overrides.is_file() else None
        ).to_json()
    if not result.get("own_opers"):
        raise ValueError("练度资料没有可识别的干员")
    result["own_opers"] = sorted(result["own_opers"], key=lambda row: row["name"])
    return result


class CloudSync:
    """按服务和采集账号隔离身份、队列、上传断点与收据。"""

    def __init__(self, settings: Settings, home: Path, *, cancelled=lambda: False):
        settings = Settings(**copy.deepcopy(asdict(settings)))
        self.settings, self.home, self.cancelled = settings, home, cancelled
        if settings.demo:
            raise ValueError("演示资料不能上传到采集云端")
        self.options = settings.extras.get("cloud", {})
        self.url = endpoint(str(self.options.get("url", "")))
        if self.options.get("images") not in ("include", "omit"):
            raise ValueError("请明确选择是否上传原始截图")
        self.account = account_key(settings)
        self.slot = digest([self.url, self.account])
        self.root = data_path(settings.data_dir)
        self.directory = self.root / "cloud_sync" / self.slot[:24]
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_file = self.directory / "state.local.json"
        self.state = read_json(self.state_file, {})
        if self.state.get("identity", self.slot) != self.slot:
            raise ValueError("云端账号档案身份冲突，保留原资料")
        self.state["identity"] = self.slot
        self.credentials_file = self.home / "cloud-credentials.local.json"
        credentials = read_json(self.credentials_file, {})
        self.credentials = credentials.get(self.slot, {})
        self.transport = Transport(self.url, self.credentials.get("token", ""))

    def checkpoint(self):
        """状态刷盘后才继续网络交接。"""
        write_json(self.state_file, self.state)

    def save_credentials(self):
        """接入码及令牌不进入数据包、作业包或子进程规格。"""
        values = read_json(self.credentials_file, {})
        values[self.slot] = self.credentials
        write_json(self.credentials_file, values)

    def save_enrollment(self, key: str):
        """由用户在设置中明确填写服务的采集接入码。"""
        if key:
            self.credentials["enrollment_key"] = key
            self.save_credentials()

    def stopped(self):
        """关闭软件时保留已持久化的上传进度。"""
        if self.cancelled():
            raise RuntimeError("同步已停止，资料及断点保留")

    def identify(self):
        """首次登记或练度变更时上传；其他请求仅带凭据和版本。"""
        self.stopped()
        roster = roster_payload(self.settings)
        version = digest(roster)
        if not self.credentials.get("token"):
            if not self.credentials.get("enrollment_key"):
                from .bootstrap import cloud_bootstrap

                defaults = cloud_bootstrap(self.home)
                if defaults.get("url") == self.url:
                    self.save_enrollment(defaults.get("enrollment_key", ""))
            key = self.credentials.setdefault("client_key", secrets.token_urlsafe(32))
            self.save_credentials()
            result = self.transport.request(
                "/v1/register",
                {
                    "client_key": key,
                    "enrollment_key": self.credentials.get("enrollment_key", ""),
                    "alias": self.settings.nickname,
                    "roster": roster,
                },
            )
            self.credentials.update(
                {
                    name: result[name]
                    for name in ("account_id", "token", "roster_version")
                }
            )
            self.credentials["alias"] = self.settings.nickname
            self.transport.token = self.credentials["token"]
            self.save_credentials()
        if (
            self.credentials.get("roster_version") != version
            or self.credentials.get("alias") != self.settings.nickname
        ):
            result = self.transport.request(
                "/v1/roster", {"roster": roster, "alias": self.settings.nickname}
            )
            self.credentials.update(
                roster_version=result["roster_version"], alias=self.settings.nickname
            )
            self.save_credentials()

    def capabilities(self) -> dict:
        """账号解锁与补给权限由本地明确设置，服务器不能扩大授权。"""
        return {
            "probe_unconfirmed_stages": bool(
                self.options.get("automatic_task_selection")
            ),
            "main_progress": self.options.get("main_progress", ""),
            "accessible_stages": self.options.get("accessible_stages", []),
            "blocked_stages": self.options.get("blocked_stages", []),
            "support_limit": self.settings.support_unit_usage,
            "allow_originite": bool(
                self.settings.allow_originite and self.settings.resource_authorized_at
            ),
            "allow_medicine": bool(
                self.settings.allow_medicine and self.settings.resource_authorized_at
            ),
        }

    def completed(self) -> list[dict]:
        """只选当前账号已收尾的记录；旧归属不明资料留本地，不猜配账号。"""
        records = []
        roots = [self.root, *(dataset_directory(self.root, kind) for kind in DATASETS)]
        queue_entries = self.state.get("entries", {})
        for root in roots:
            if not root.is_dir() or not root.resolve().is_relative_to(
                self.root.resolve()
            ):
                continue
            for row in read_results(root / "collection_results.jsonl"):
                if (
                    row.get("collector_account") != self.account
                    or not row.get("receipt_complete")
                    or row.get("retry_pending")
                    or row.get("retry_before_battle")
                ):
                    continue
                attempt = str(row.get("attempt_id") or "")
                if not attempt:
                    continue
                task = row.get("cloud_task_id", "")
                entry = queue_entries.get(task, {})
                declared = row.get("episode")
                path = Path(declared) if declared else None
                if path and not path.is_absolute():
                    path = root / path
                if path and path.is_dir():
                    path /= "episode.json"
                if (
                    path
                    and path.is_file()
                    and path.resolve().is_relative_to(root.resolve())
                ):
                    meta = read_json(path)
                    task = (meta.get("source") or {}).get("cloud_task_id") or task
                    records.append(
                        {
                            "record_id": "auto-" + attempt,
                            "root": root,
                            "path": path,
                            "meta": meta,
                            "task_id": task,
                        }
                    )
                else:
                    meta = {
                        **row,
                        "schema": "collector_result/1",
                        "stage_id": entry.get("source", {}).get("stage_id_raw")
                        or row.get("stage_code", "unknown"),
                        "source": {"cloud_task_id": task},
                        "collection": row.get("collection")
                        or collection_info(PRESCRIBED, "job_replay"),
                    }
                    records.append(
                        {
                            "record_id": "auto-" + attempt,
                            "root": root,
                            "path": None,
                            "meta": meta,
                            "task_id": task,
                        }
                    )
            for path in (root / "manual_sessions").glob("*/session.json"):
                if not path.resolve().is_relative_to(root.resolve()):
                    continue
                meta = read_json(path)
                if meta.get("collector_account") != self.account or meta.get(
                    "phase"
                ) not in ("complete", "failed"):
                    continue
                records.append(
                    {
                        "record_id": "manual-" + str(meta["session_id"]),
                        "root": root,
                        "path": path,
                        "meta": meta,
                        "task_id": "",
                    }
                )
        return list(
            {
                (record["record_id"], collection_of(record["meta"])["dataset"]): record
                for record in records
            }.values()
        )

    def make_batch(self, dataset: str, records: list[dict]) -> dict:
        """复制闭合记录形成不可变批次；原始图像不重新编码。"""
        from bridge.convert_episodes import resolve_job

        batch = uuid.uuid4().hex
        path = self.directory / "outbox" / f"{batch}.zip"
        path.parent.mkdir(exist_ok=True)
        files, sources, listed, deferred_manifests = {}, {}, [], []
        with batch_archive(path) as archive:

            def write(name, payload, original=None):
                if name in files:
                    return
                archive.writestr(name, payload)
                files[name] = hashlib.sha256(payload).hexdigest()
                if original:
                    sources[name] = original

            for record in records:
                self.stopped()
                metadata, root = record["meta"], record["root"]
                source_metadata = metadata.get("source")
                source_metadata = (
                    source_metadata if isinstance(source_metadata, dict) else {}
                )
                source_path = record["path"]
                if source_path:
                    relative = source_path.relative_to(root).as_posix()
                    base = source_path.parent
                    prefix = base.relative_to(root).as_posix()
                    for source in sorted(base.rglob("*")):
                        if (
                            not source.is_file()
                            or source.is_symlink()
                            or not source.resolve().is_relative_to(root.resolve())
                        ):
                            continue
                        suffix = source.suffix.lower()
                        if suffix not in (
                            ".json",
                            ".jsonl",
                            ".png",
                            ".jpg",
                            ".jpeg",
                            ".mp4",
                        ):
                            continue
                        if (
                            source.name.endswith((".local.json", ".local.yaml"))
                            or ".secrets" in source.parts
                        ):
                            continue
                        name = source.relative_to(root).as_posix()
                        if suffix in (".png", ".jpg", ".jpeg", ".mp4"):
                            if self.options["images"] != "include":
                                continue
                            archive.write(source, name)
                            files[name] = file_hash(source)
                            sources[name] = files[name]
                        elif suffix == ".jsonl":
                            source_hash, exported_hash = (
                                hashlib.sha256(),
                                hashlib.sha256(),
                            )
                            with (
                                source.open("rb") as raw,
                                archive.open(name, "w") as output,
                            ):
                                for line in raw:
                                    source_hash.update(line)
                                    if line.strip():
                                        payload = (
                                            encoded(redact(json.loads(line), root))
                                            + b"\n"
                                        )
                                        output.write(payload)
                                        exported_hash.update(payload)
                            files[name] = exported_hash.hexdigest()
                            sources[name] = source_hash.hexdigest()
                        else:
                            original = source.read_bytes()
                            if source.name == "MANIFEST.json":
                                deferred_manifests.append(
                                    (
                                        name,
                                        redact(json.loads(original), root),
                                        hashlib.sha256(original).hexdigest(),
                                        prefix + "/",
                                    )
                                )
                                continue
                            if suffix == ".json":
                                payload = encoded(redact(json.loads(original), root))
                            else:
                                payload = b"".join(
                                    encoded(redact(json.loads(line), root)) + b"\n"
                                    for line in original.splitlines()
                                    if line.strip()
                                )
                            write(name, payload, hashlib.sha256(original).hexdigest())
                    if (
                        source_path.name == "episode.json"
                        and prefix + "/job.json" not in files
                    ):
                        try:
                            job = read_json(resolve_job(root.resolve(), base, metadata))
                        except (OSError, ValueError):
                            job = source_metadata.get("collector_job_original")
                        if isinstance(job, dict):
                            write(prefix + "/job.json", encoded(redact(job, root)))
                    roster_ref = source_metadata.get("collector_roster_file")
                    if roster_ref:
                        roster = root / roster_ref
                        if (
                            roster.resolve().is_relative_to(root.resolve())
                            and roster.is_file()
                        ):
                            write(
                                roster.relative_to(root).as_posix(),
                                encoded(redact(read_json(roster), root)),
                                file_hash(roster),
                            )
                else:
                    relative = f"results/{record['record_id']}.json"
                    write(relative, encoded(redact(metadata, root)))
                listed.append(
                    {
                        "record_id": record["record_id"],
                        "metadata": relative,
                        "task_id": record["task_id"],
                    }
                )
            for name, document, original, prefix in deferred_manifests:
                document["files"] = {
                    key[len(prefix) :]: value
                    for key, value in files.items()
                    if key.startswith(prefix)
                }
                document["export_redaction"] = True
                document["source_manifest_sha256"] = original
                write(name, encoded(document), original)
            write("DATASET.json", encoded(collection_info(dataset, "cloud_transfer")))
            archive.writestr(
                "MANIFEST.json",
                encoded(
                    {
                        "schema": "collector_cloud_batch/1",
                        "batch_id": batch,
                        "dataset": dataset,
                        "records": listed,
                        "includes_images": self.options["images"] == "include",
                        "files": files,
                        "source_file_sha256": sources,
                        "personal_fields_redacted": True,
                        "login_credentials_included": False,
                    }
                ),
            )
        return {
            "batch_id": batch,
            "dataset": dataset,
            "sha256": file_hash(path),
            "bytes": path.stat().st_size,
            "record_ids": [row["record_id"] for row in records],
            "path": str(path),
        }

    def upload(self, batch: dict):
        """先恢复服务端断点，收到完整摘要一致的收据后才标记已上传。"""
        self.stopped()
        status = self.transport.request(
            "/v1/uploads/begin",
            {key: batch[key] for key in ("batch_id", "dataset", "sha256", "bytes")},
        )
        if not status.get("committed"):
            offset = status["offset"]
            if not isinstance(offset, int) or not 0 <= offset <= batch["bytes"]:
                raise ValueError("云端上传断点无效")
            with Path(batch["path"]).open("rb") as stream:
                stream.seek(offset)
                while chunk := stream.read(CHUNK_BYTES):
                    self.stopped()
                    result = self.transport.request(
                        f"/v1/uploads/{batch['batch_id']}/{offset}",
                        raw=chunk,
                        method="PUT",
                    )
                    if result.get("offset") != offset + len(chunk):
                        raise ValueError("云端没有确认完整分块")
                    offset = result["offset"]
        receipt = self.transport.request(f"/v1/uploads/{batch['batch_id']}/commit", {})
        if (
            receipt.get("sha256") != batch["sha256"]
            or receipt.get("batch_id") != batch["batch_id"]
            or receipt.get("bytes") != batch["bytes"]
            or not receipt.get("confirmed")
        ):
            raise ValueError("云端尚未确认完整批次，保留本地资料")
        self.state.setdefault("receipts", {})[batch["batch_id"]] = receipt
        uploaded = self.state.setdefault("uploaded", {})
        uploaded.setdefault(batch["dataset"], []).extend(batch["record_ids"])
        self.state["pending"] = [
            row
            for row in self.state.get("pending", [])
            if row["batch_id"] != batch["batch_id"]
        ]
        self.checkpoint()
        cache = Path(batch["path"])
        if cache.name == batch["batch_id"] + ".zip" and cache.resolve().is_relative_to(
            (self.directory / "outbox").resolve()
        ):
            with contextlib.suppress(OSError):
                cache.unlink(missing_ok=True)

    def release(self) -> dict:
        """停止采集后显式交还任务，保留任务原件、轨迹和上传收据。"""
        self.identify()
        result = self.transport.request("/v1/tasks/release", {})
        if not result.get("released"):
            raise ValueError("云端尚未确认交还任务")
        self.state["pending_queue"] = ""
        self.checkpoint()
        return result

    def synchronize(self, *, force: bool = False, fetch: bool = True) -> dict:
        """24小时批量上传；局末回报仅释放任务，不冒充资料已上传。"""
        lease = DeviceLease(f"cloud:{self.home.resolve()}:{self.slot}")
        if not lease.acquire():
            return {"busy": True, "message": "正在同步云端"}
        try:
            self.state = read_json(self.state_file, {})
            self.state["identity"] = self.slot
            self.identify()
            records = self.completed()
            done = {row["task_id"] for row in records if row["task_id"]}
            unreported = done - set(self.state.get("reported_tasks", []))
            if unreported:
                result = self.transport.request(
                    "/v1/tasks/complete", {"tasks": sorted(unreported)}
                )
                if set(result.get("confirmed", [])) != unreported:
                    raise ValueError("任务完成回报未确认")
                self.state["reported_tasks"] = sorted(
                    done | set(self.state.get("reported_tasks", []))
                )
                self.checkpoint()
            due = (
                force or time.time() - self.state.get("last_upload", 0) >= SYNC_SECONDS
            )
            if due:
                for batch in list(self.state.get("pending", [])):
                    self.upload(batch)
                for kind in DATASETS:
                    uploaded = set(self.state.get("uploaded", {}).get(kind, []))
                    selected = [
                        row
                        for row in records
                        if collection_of(row["meta"])["dataset"] == kind
                        and row["record_id"] not in uploaded
                    ]
                    if selected:
                        batch = self.make_batch(kind, selected)
                        self.state.setdefault("pending", []).append(batch)
                        self.checkpoint()
                        self.upload(batch)
                self.state["last_upload"] = time.time()
            if fetch:
                result = self.transport.request(
                    "/v1/tasks",
                    {
                        "roster_version": self.credentials["roster_version"],
                        "capabilities": self.capabilities(),
                    },
                )
                self.state["deferred"] = result.get("deferred", [])
                self.state["waiting"] = result.get("waiting", False)
                if result.get("jobs"):
                    entries = self.state.setdefault("entries", {})
                    for entry in result["jobs"]:
                        entries[entry["source"]["cloud_task_id"]] = entry
                    queue = self.directory / f"queue-{digest(result['jobs'])[:20]}.json"
                    write_json(
                        queue, {"title": "云端分配的采集任务", "jobs": result["jobs"]}
                    )
                    path, _ = import_queue(
                        queue, dataset_directory(self.root, PRESCRIBED)
                    )
                    self.state["pending_queue"] = str(path)
                else:
                    self.state["pending_queue"] = ""
                self.state["last_fetch"] = time.time()
            self.state.update(last_sync=time.time(), error="")
            self.checkpoint()
            return {
                "queue_file": self.state.get("pending_queue", ""),
                "waiting": self.state.get("waiting", False),
                "message": "云端同步完成",
                "receipts": len(self.state.get("receipts", {})),
            }
        finally:
            lease.close()
