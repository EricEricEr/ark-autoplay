"""云端持久记账：账号练度、在途作业、分块上传与主存储取回收据。"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

from bridge.candidate_coverage import execution_key
from bridge.collection_origin import PRESCRIBED, validate_dataset
from bridge.data_paths import data_path
from bridge.stage_modes import MODE_LABELS, stage_mode

from . import ASSIGNED_TTL_SECONDS, PROTOCOL, RETENTION_SECONDS
from .archive import verify_archive
from .matching import eligible, ranked_candidates, stage_access_reason
from .presentation import display_fields, load_presentation, stage_order
from .protocol import digest, encoded, file_hash, safe_id

# HMAC 域前缀：区分令牌与身份摘要的派生（常量，非凭据）
_TOKEN_DOMAIN = "token:"
_SQLITE_BUSY_TIMEOUT_MS = 30000


class CloudStore:
    """事务内派单和确认，断电或重传不会生成重复训练样本。"""

    def __init__(
        self,
        root: Path,
        *,
        enrollment_key: str,
        admin_token: str,
        task_ttl_seconds: float = ASSIGNED_TTL_SECONDS,
    ):
        self.root = data_path(root, label="云端资料位置")
        self.root.mkdir(parents=True, exist_ok=True)
        self.enrollment_key, self.admin_token = enrollment_key, admin_token
        if not enrollment_key or not admin_token:
            raise ValueError("须配置采集接入码和维护者访问凭据")
        self.task_ttl_seconds = float(task_ttl_seconds)
        self.lock = threading.RLock()
        self._lock = self.lock
        self._batch_locks_guard = threading.Lock()
        self._batch_locks: dict[str, threading.RLock] = {}
        secret = self.root / "server-secret.local"
        if not secret.exists():
            with secret.open("xb") as stream:
                stream.write(secrets.token_bytes(32))
        self.secret = secret.read_bytes()
        with self.transaction() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY, client_hash TEXT UNIQUE, token_hash TEXT,
                    alias TEXT, roster TEXT, version TEXT, capabilities TEXT);
                CREATE TABLE IF NOT EXISTS catalog (key TEXT PRIMARY KEY, entry TEXT);
                CREATE TABLE IF NOT EXISTS stage_catalog (
                    stage TEXT PRIMARY KEY, code TEXT);
                CREATE TABLE IF NOT EXISTS catalog_stage (
                    key TEXT PRIMARY KEY, stage TEXT, ready INTEGER NOT NULL DEFAULT 1);
                CREATE INDEX IF NOT EXISTS catalog_stage_index ON catalog_stage(stage);
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, account TEXT, key TEXT, stage TEXT,
                    entry TEXT, status TEXT, created REAL);
                CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY, account TEXT, dataset TEXT, hash TEXT,
                    bytes INTEGER, status TEXT, created REAL, committed REAL,
                    retrieved REAL, receipt TEXT);
                CREATE TABLE IF NOT EXISTS records (
                    account TEXT, id TEXT, dataset TEXT, stage TEXT, task TEXT,
                    entered INTEGER, won INTEGER, accepted INTEGER, detail TEXT,
                    PRIMARY KEY(account,id,dataset));
                CREATE TABLE IF NOT EXISTS baseline (
                    dataset TEXT, stage TEXT, accepted INTEGER,
                    PRIMARY KEY(dataset,stage));
            """)
            if "ready" not in {
                row["name"] for row in db.execute("PRAGMA table_info(catalog_stage)")
            }:
                db.execute(
                    "ALTER TABLE catalog_stage ADD COLUMN "
                    "ready INTEGER NOT NULL DEFAULT 1"
                )
            if (
                db.execute("SELECT 1 FROM catalog_stage LIMIT 1").fetchone() is None
                or db.execute("SELECT 1 FROM stage_catalog LIMIT 1").fetchone() is None
            ):
                for row in db.execute("SELECT key,entry FROM catalog"):
                    entry = json.loads(row["entry"])
                    db.execute(
                        "INSERT OR REPLACE INTO catalog_stage VALUES (?,?,?)",
                        (
                            row["key"],
                            entry["source"]["stage_id_raw"],
                            entry["source"].get("entry_supported") is not False,
                        ),
                    )
                    db.execute(
                        "INSERT OR REPLACE INTO stage_catalog VALUES (?,?)",
                        (
                            entry["source"]["stage_id_raw"],
                            entry["maa_job"]["stage_name"],
                        ),
                    )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(
            self.root / "cloud.sqlite3", timeout=_SQLITE_BUSY_TIMEOUT_MS / 1000.0
        )
        db.row_factory = sqlite3.Row
        db.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def _batch_lock(self, batch: str) -> threading.RLock:
        key = safe_id(batch)
        with self._batch_locks_guard:
            return self._batch_locks.setdefault(key, threading.RLock())

    @contextmanager
    def transaction(self):
        """单服务多线程原子记账；连接开启 WAL 与 busy_timeout 并按请求关闭。"""
        with self.lock:
            db = self._connect()
            try:
                with db:
                    yield db
            finally:
                db.close()

    def authenticate(self, token: str) -> str:
        """维护者与采集者权限分离，不以昵称授权。"""
        if token and hmac.compare_digest(token, self.admin_token):
            return "admin"
        hashed = hashlib.sha256(token.encode()).hexdigest()
        with self.transaction() as db:
            row = db.execute(
                "SELECT id FROM accounts WHERE token_hash=?", (hashed,)
            ).fetchone()
        if not row:
            raise PermissionError("访问凭据无效")
        return row["id"]

    def register(self, value: dict) -> dict:
        """客户端先保存接入随机数，丢失响应后仍能恢复同一身份。"""
        if not hmac.compare_digest(
            str(value.get("enrollment_key", "")), self.enrollment_key
        ):
            raise PermissionError("采集接入码无效")
        client_key = str(value["client_key"])
        if len(client_key) < 32:
            raise ValueError("客户端身份随机数不完整")
        client_hash = hmac.new(self.secret, client_key.encode(), "sha256").hexdigest()
        token = hmac.new(
            self.secret, (_TOKEN_DOMAIN + client_key).encode(), "sha256"
        ).hexdigest()
        roster = value["roster"]
        if not isinstance(roster.get("own_opers"), list) or not roster["own_opers"]:
            raise ValueError("须先获取练度")
        version = digest(roster)
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        alias = str(value.get("alias", "采集账号"))
        roster_text = encoded(roster).decode()
        with self.transaction() as db:
            row = db.execute(
                "SELECT id,version FROM accounts WHERE client_hash=?", (client_hash,)
            ).fetchone()
            account = row["id"] if row else uuid.uuid4().hex
            if not row:
                db.execute(
                    "INSERT INTO accounts VALUES (?,?,?,?,?,?,?)",
                    (
                        account,
                        client_hash,
                        token_hash,
                        alias,
                        roster_text,
                        version,
                        "{}",
                    ),
                )
            else:
                db.execute(
                    "UPDATE accounts SET token_hash=?,alias=?,roster=?,version=? "
                    "WHERE id=?",
                    (token_hash, alias, roster_text, version, account),
                )
                if row["version"] != version:
                    db.execute(
                        "UPDATE tasks SET status='superseded' "
                        "WHERE account=? AND status='assigned'",
                        (account,),
                    )
        return {
            "schema": PROTOCOL,
            "account_id": account,
            "token": token,
            "roster_version": version,
        }

    def update_roster(self, account: str, value: dict) -> dict:
        """练度变化才发送完整名册；显示名变化不创建新账号。"""
        roster = value["roster"]
        if not isinstance(roster.get("own_opers"), list) or not roster["own_opers"]:
            raise ValueError("练度资料为空")
        version = digest(roster)
        with self.transaction() as db:
            db.execute(
                "UPDATE accounts SET roster=?,version=?,alias=? WHERE id=?",
                (
                    encoded(roster).decode(),
                    version,
                    str(value.get("alias", "采集账号")),
                    account,
                ),
            )
            db.execute(
                "UPDATE tasks SET status='superseded' "
                "WHERE account=? AND status='assigned'",
                (account,),
            )
        return {"roster_version": version}

    def import_stages(self, entries: Iterable[dict]) -> dict:
        """独立登记真实关卡目录；没有作业的关卡也参与覆盖统计，不生成任务。"""
        imported = 0
        with self.transaction() as db:
            for entry in entries:
                if not isinstance(entry, dict) or any(
                    not isinstance(entry.get(key), str) or not entry[key].strip()
                    for key in ("stage_id", "code")
                ):
                    raise ValueError("关卡目录须提供真实stage_id与非空code")
                stage, code = entry["stage_id"], entry["code"]
                existing = db.execute(
                    "SELECT code FROM stage_catalog WHERE stage=?", (stage,)
                ).fetchone()
                if existing is not None and existing["code"] != code:
                    raise ValueError("关卡代码与既有身份不符，目录未导入")
                db.execute(
                    "INSERT OR IGNORE INTO stage_catalog VALUES (?,?)", (stage, code)
                )
                imported += 1
            total = db.execute("SELECT COUNT(*) FROM stage_catalog").fetchone()[0]
        return {"imported_stages": imported, "catalog_stages": total}

    def import_catalog(self, entries: Iterable[dict]) -> dict:
        """合并完整作业；原始参数、全部候选与长动作序列不截断。"""
        imported = 0
        with self.transaction() as db:
            for entry in entries:
                if (
                    not isinstance(entry, dict)
                    or not isinstance(entry.get("source"), dict)
                    or not isinstance(entry.get("maa_job"), dict)
                    or not entry["source"].get("job_id")
                    or not entry["source"].get("stage_id_raw")
                    or not entry["maa_job"].get("stage_name")
                    or not isinstance(entry["maa_job"].get("actions"), list)
                ):
                    raise ValueError("作业目录缺少完整来源或执行内容")
                key = execution_key(entry["source"])
                imported += 1
                db.execute(
                    "INSERT OR REPLACE INTO catalog VALUES (?,?)",
                    (key, encoded(entry).decode()),
                )
                db.execute(
                    "INSERT OR REPLACE INTO stage_catalog VALUES (?,?)",
                    (entry["source"]["stage_id_raw"], entry["maa_job"]["stage_name"]),
                )
                db.execute(
                    "INSERT OR REPLACE INTO catalog_stage VALUES (?,?,?)",
                    (
                        key,
                        entry["source"]["stage_id_raw"],
                        entry["source"].get("entry_supported") is not False,
                    ),
                )
        return {"imported": imported}

    def seed_counts(self, rows: list[dict]) -> None:
        """维护者提供已验收基线；按用途单列，不冒认上传即验收。"""
        with self.transaction() as db:
            for row in rows:
                dataset = validate_dataset(row["dataset"])
                count = row["accepted"]
                if not isinstance(count, int) or count < 0:
                    raise ValueError("已验收基线数量无效")
                db.execute(
                    "INSERT OR REPLACE INTO baseline VALUES (?,?,?)",
                    (dataset, row["stage"], count),
                )

    def _expire_stale_tasks(
        self, db: sqlite3.Connection, *, clock: float | None = None
    ) -> int:
        """超过配置 TTL 未完成确认的在途 assigned 任务自动释放，防掉线卡死。"""
        if self.task_ttl_seconds <= 0:
            return 0
        now = time.time() if clock is None else clock
        cursor = db.execute(
            "UPDATE tasks SET status='expired' WHERE status='assigned' AND created<=?",
            (now - self.task_ttl_seconds,),
        )
        return int(cursor.rowcount or 0)

    def expire_stale_tasks(self, *, clock: float | None = None) -> int:
        """显式触发超时在途任务回收，返回本次释放的任务条数。"""
        with self.transaction() as db:
            return self._expire_stale_tasks(db, clock=clock)

    def tasks(
        self, account: str, value: dict, *, clock: float | None = None
    ) -> dict:
        """按缺口领取一关的全部可执行作业；完成后可立即领取下一关。"""
        capabilities = value["capabilities"]
        now = time.time() if clock is None else clock
        with self.transaction() as db:
            self._expire_stale_tasks(db, clock=now)
            row = db.execute("SELECT * FROM accounts WHERE id=?", (account,)).fetchone()
            if (
                not row
                or not row["roster"]
                or row["version"] != value.get("roster_version")
            ):
                raise ValueError("练度版本变化，请先更新练度")
            db.execute(
                "UPDATE accounts SET capabilities=? WHERE id=?",
                (encoded(capabilities).decode(), account),
            )
            active = db.execute(
                "SELECT * FROM tasks WHERE account=? AND status='assigned'", (account,)
            ).fetchall()
            usable = []
            for item in active:
                entry = json.loads(item["entry"])
                _, reason = eligible(entry, json.loads(row["roster"]), capabilities)
                if reason:
                    db.execute(
                        "UPDATE tasks SET status='deferred' WHERE id=?", (item["id"],)
                    )
                else:
                    usable.append(item)
            active = usable
            if active:
                return {
                    "jobs": [json.loads(item["entry"]) for item in active],
                    "deferred": [],
                    "waiting": False,
                }
            completed = {
                item["key"]
                for item in db.execute(
                    "SELECT key FROM tasks WHERE account=? "
                    "AND status IN ('received','completed')",
                    (account,),
                )
            }
            in_flight = {
                item["key"]
                for item in db.execute("SELECT key FROM tasks WHERE status='assigned'")
            }
            counts = self._stats(db, PRESCRIBED)

            def rank(stage):
                stat = counts.get(stage, {})
                return (
                    stat.get("accepted", 0) + stat.get("in_flight", 0),
                    stat.get("accepted", 0),
                    str(stage),
                )

            codes = {
                item["stage"]: item["code"]
                for item in db.execute("SELECT stage,code FROM stage_catalog")
            }
            stages = sorted(codes, key=rank)
            selected, deferred, waiting = [], [], False
            for stage in stages:
                access = stage_access_reason(stage, codes[stage], capabilities)
                runtime_probe = access == "stage_access_unconfirmed" and bool(
                    capabilities.get("probe_unconfirmed_stages")
                )
                if access and not runtime_probe:
                    deferred.append({"stage": stage, "reason": access})
                    continue
                unavailable = db.execute(
                    "SELECT COUNT(*) FROM catalog_stage WHERE stage=? AND ready=0",
                    (stage,),
                ).fetchone()[0]
                if unavailable:
                    deferred.append(
                        {
                            "stage": stage,
                            "reason": "entry_or_parameters_unavailable",
                            "jobs": unavailable,
                        }
                    )
                catalog = (
                    json.loads(item["entry"])
                    for item in db.execute(
                        "SELECT catalog.entry FROM catalog JOIN catalog_stage "
                        "ON catalog.key=catalog_stage.key WHERE catalog_stage.stage=? "
                        "AND catalog_stage.ready=1",
                        (stage,),
                    )
                )
                jobs, issues = ranked_candidates(
                    catalog, json.loads(row["roster"]), capabilities, completed
                )
                deferred.extend(issues)
                selected = [
                    entry
                    for entry in jobs
                    if execution_key(entry["source"]) not in in_flight
                ]
                if selected:
                    break
                waiting |= bool(jobs)
            if not selected:
                return {
                    "jobs": [],
                    "deferred": deferred,
                    "waiting": waiting,
                    "remaining": None,
                    "deferred_evaluation_complete": True,
                }
            for entry in selected:
                task_id = uuid.uuid4().hex
                entry["source"]["cloud_task_id"] = task_id
                entry["source"]["cloud_account_id"] = account
                db.execute(
                    "INSERT INTO tasks VALUES (?,?,?,?,?,?,?)",
                    (
                        task_id,
                        account,
                        execution_key(entry["source"]),
                        stage,
                        encoded(entry).decode(),
                        "assigned",
                        now,
                    ),
                )
            return {
                "jobs": selected,
                "deferred": deferred,
                "remaining": None,
                "deferred_evaluation_complete": False,
                "waiting": False,
            }

    def complete_tasks(self, account: str, tasks: list[str]) -> dict:
        """局末仅释放在途占用；尚未上传验收的任务不计有效数据。"""
        with self.transaction() as db:
            for task in tasks:
                db.execute(
                    "UPDATE tasks SET status='completed' "
                    "WHERE id=? AND account=? AND status='assigned'",
                    (safe_id(task), account),
                )
        return {"confirmed": list(tasks)}

    def release_tasks(self, account: str) -> dict:
        """采集者显式交还未完成任务，断线不自动取消已分配任务。"""
        with self.transaction() as db:
            db.execute(
                "UPDATE tasks SET status='released' "
                "WHERE account=? AND status='assigned'",
                (account,),
            )
        return {"released": True}

    def begin_batch(self, account: str, value: dict) -> dict:
        """同一批次身份只能绑定同一份文件，恢复已有分块进度。"""
        batch = safe_id(value["batch_id"])
        dataset = validate_dataset(value["dataset"])
        if not re.fullmatch(r"[a-f0-9]{64}", str(value["sha256"])):
            raise ValueError("整批摘要格式无效")
        if not isinstance(value["bytes"], int) or value["bytes"] < 0:
            raise ValueError("上传字节数无效")
        with self.transaction() as db:
            row = db.execute("SELECT * FROM batches WHERE id=?", (batch,)).fetchone()
            if row:
                if (row["account"], row["dataset"], row["hash"], row["bytes"]) != (
                    account,
                    dataset,
                    value["sha256"],
                    value["bytes"],
                ):
                    raise ValueError("批次身份冲突")
            else:
                db.execute(
                    "INSERT INTO batches VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (
                        batch,
                        account,
                        dataset,
                        value["sha256"],
                        value["bytes"],
                        "uploading",
                        time.time(),
                        None,
                        None,
                        None,
                    ),
                )
            path = self.batch_path(batch, partial=True)
            return {
                "batch_id": batch,
                "offset": path.stat().st_size if path.exists() else 0,
                "committed": bool(row and row["status"] in ("received", "purged")),
                "sha256": value["sha256"],
            }

    def batch_path(self, batch: str, *, partial: bool = False) -> Path:
        """存储位置完全由服务端ID决定，客户端不能指定任意本机路径。"""
        directory = self.root / "batches"
        directory.mkdir(exist_ok=True)
        return directory / (safe_id(batch) + (".part" if partial else ".zip"))

    def append_chunk(
        self, account: str, batch: str, offset: int, payload: bytes
    ) -> dict:
        """只追加完整收到的分块；磁盘 I/O 与 fsync 在全局数据库锁外执行。"""
        batch = safe_id(batch)
        with self._batch_lock(batch):
            with self.transaction() as db:
                row = db.execute(
                    "SELECT status,bytes FROM batches WHERE id=? AND account=?",
                    (batch, account),
                ).fetchone()
                if not row or row["status"] != "uploading":
                    raise ValueError("批次不处于上传状态")
                expected_bytes = int(row["bytes"])
            path = self.batch_path(batch, partial=True)
            current = path.stat().st_size if path.exists() else 0
            if (
                offset < 0
                or offset > current
                or offset + len(payload) > expected_bytes
            ):
                raise ValueError("上传分块位置无效")
            if offset < current:
                with path.open("rb") as stream:
                    stream.seek(offset)
                    if stream.read(len(payload)) != payload:
                        raise ValueError("重复分块内容冲突")
            else:
                with path.open("ab") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
            return {"offset": path.stat().st_size}

    def commit_batch(self, account: str, batch: str) -> dict:
        """核验完整包和逐文件清单后原子入账；压缩包解压与哈希校验移出全局锁外。"""
        batch = safe_id(batch)
        with self._batch_lock(batch):
            with self.transaction() as db:
                row = db.execute(
                    "SELECT status,dataset,hash,bytes,receipt "
                    "FROM batches WHERE id=? AND account=?",
                    (batch, account),
                ).fetchone()
                if not row:
                    raise ValueError("批次不存在")
                if row["status"] != "uploading":
                    return json.loads(row["receipt"])
                dataset = str(row["dataset"])
                expected_hash = str(row["hash"])
                expected_bytes = int(row["bytes"])

            # 耗时的整包 SHA-256、Zip 读取、逐文件摘要与配对核验全部在全局数据库锁外执行
            partial, final = (
                self.batch_path(batch, partial=True),
                self.batch_path(batch),
            )
            path = final if final.exists() else partial
            if (
                not path.exists()
                or path.stat().st_size != expected_bytes
                or file_hash(path) != expected_hash
            ):
                raise ValueError("整批上传尚未完整或校验不符")
            manifest, records = verify_archive(path, dataset)
            if manifest["batch_id"] != batch:
                raise ValueError("包内批次身份不匹配")
            serialized_records = [
                (record, encoded(record).decode()) for record in records
            ]

            with self.transaction() as db:
                current = db.execute(
                    "SELECT status,receipt FROM batches WHERE id=? AND account=?",
                    (batch, account),
                ).fetchone()
                if not current:
                    raise ValueError("批次不存在")
                if current["status"] != "uploading":
                    return json.loads(current["receipt"])
                for record, detail_text in serialized_records:
                    task = record["task_id"]
                    if task:
                        owner = db.execute(
                            "SELECT account,stage FROM tasks WHERE id=?", (task,)
                        ).fetchone()
                        if (
                            not owner
                            or owner["account"] != account
                            or owner["stage"] != record["stage"]
                        ):
                            raise ValueError("记录与当前账号任务不匹配")
                    db.execute(
                        "INSERT OR IGNORE INTO records VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            account,
                            record["record_id"],
                            dataset,
                            record["stage"],
                            task,
                            record["entered"],
                            record["won"],
                            record["accepted"],
                            detail_text,
                        ),
                    )
                    if task:
                        db.execute(
                            "UPDATE tasks SET status='received' "
                            "WHERE id=? AND account=?",
                            (task, account),
                        )
                if path == partial and partial.exists():
                    partial.replace(final)
                receipt = {
                    "batch_id": batch,
                    "sha256": expected_hash,
                    "bytes": expected_bytes,
                    "records": len(records),
                    "received_at": time.time(),
                    "confirmed": True,
                }
                db.execute(
                    "UPDATE batches SET status='received',committed=?,receipt=? "
                    "WHERE id=?",
                    (receipt["received_at"], encoded(receipt).decode(), batch),
                )
                return receipt

    def _stats(self, db, dataset: str) -> dict:
        """用途与质量分开统计，在途、尝试、进入战斗和验收不混为一项。"""
        rows = {}
        for item in db.execute(
            "SELECT stage,COUNT(*) attempted,SUM(entered) entered,SUM(won) won,"
            "SUM(accepted) accepted FROM records WHERE dataset=? GROUP BY stage",
            (dataset,),
        ):
            rows[item["stage"]] = dict(item)
        for item in db.execute("SELECT * FROM baseline WHERE dataset=?", (dataset,)):
            stat = rows.setdefault(item["stage"], {})
            stat["accepted"] = stat.get("accepted", 0) + item["accepted"]
        if dataset == PRESCRIBED:
            for item in db.execute(
                "SELECT stage,COUNT(*) planned,SUM(status='assigned') in_flight "
                "FROM tasks GROUP BY stage"
            ):
                rows.setdefault(item["stage"], {}).update(dict(item))
        return rows

    def stats(self, *, clock: float | None = None) -> dict:
        """仅提供汇总数量，不暴露账号名册、令牌或昵称。"""
        with self.transaction() as db:
            self._expire_stale_tasks(db, clock=clock)
            return {
                kind: self._stats(db, kind)
                for kind in ("prescribed", "everyday", "unclassified")
            }

    def public_stats(self, *, clock: float | None = None) -> dict:
        """公开汇总采用固定字段；玩家自填标签、账号、明细和凭据不进入响应。"""
        metrics = ("planned", "in_flight", "attempted", "entered", "won", "accepted")
        with self.transaction() as db:
            self._expire_stale_tasks(db, clock=clock)
            known = {
                str(row["stage"]): str(row["code"])
                for row in db.execute("SELECT stage,code FROM stage_catalog")
            }
            presentation = load_presentation(
                self.root / "stage-presentation.local.json"
            )
            groups = {}
            for kind in ("prescribed", "everyday", "unclassified"):
                stats = self._stats(db, kind)
                totals = {
                    key: sum(int(row.get(key) or 0) for row in stats.values())
                    for key in metrics
                }
                totals["review"] = db.execute(
                    "SELECT COUNT(*) FROM records WHERE dataset=? AND accepted=0",
                    (kind,),
                ).fetchone()[0]
                totals["historical_accepted"] = db.execute(
                    "SELECT COALESCE(SUM(accepted),0) FROM baseline WHERE dataset=?",
                    (kind,),
                ).fetchone()[0]
                rows = [
                    {
                        "stage": stage,
                        "code": code,
                        "mode": stage_mode(stage, code),
                        "mode_label": MODE_LABELS[stage_mode(stage, code)],
                        **display_fields(stage, code, presentation),
                        **{
                            key: int(stats.get(stage, {}).get(key) or 0)
                            for key in metrics
                        },
                    }
                    for stage, code in known.items()
                ]
                rows.sort(
                    key=lambda row: stage_order(row["stage"], row["code"], presentation)
                )
                totals["covered_stages"] = sum(row["accepted"] > 0 for row in rows)
                groups[kind] = {"totals": totals, "stages": rows}
            return {
                "schema": "collector_progress/1",
                "updated_at": datetime.datetime.now(datetime.UTC).isoformat(),
                "catalog_stages": len(known),
                "datasets": groups,
            }

    def received_batches(self) -> list[dict]:
        """维护者取得待取回批次的内容身份。"""
        with self.transaction() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id,dataset,hash,bytes,committed,retrieved "
                    "FROM batches WHERE status='received'"
                )
            ]

    def acknowledge_retrieval(self, batch: str, sha256: str) -> dict:
        """主存储完整校验成功后显式确认；下载请求本身不触发清理。"""
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM batches WHERE id=?", (safe_id(batch),)
            ).fetchone()
            if not row or row["status"] != "received" or row["hash"] != sha256:
                raise ValueError("主存储取回校验信息不符")
            db.execute(
                "UPDATE batches SET retrieved=? WHERE id=?", (time.time(), batch)
            )
        return {"retrieval_confirmed": True}

    def cleanup(self, *, clock: float | None = None) -> list[str]:
        """仅清理本服务创建、已取回验收且满两天的包，保留收据与统计。"""
        clock = time.time() if clock is None else clock
        purged = []
        with self.transaction() as db:
            for row in db.execute(
                "SELECT * FROM batches "
                "WHERE status='received' AND retrieved IS NOT NULL"
            ).fetchall():
                if clock - row["committed"] >= RETENTION_SECONDS:
                    self.batch_path(row["id"]).unlink(missing_ok=True)
                    db.execute(
                        "UPDATE batches SET status='purged' WHERE id=?", (row["id"],)
                    )
                    purged.append(row["id"])
        return purged
