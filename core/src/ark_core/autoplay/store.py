"""SQLite事务保存任务；乐观版本检查防止两份控制器重复花同一笔预算。"""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .task import Task


class ConcurrentChange(RuntimeError):
    """任务已被另一控制器修改，调用方应重新载入。"""


class TaskStore:
    """只有显式选择的数据目录会产生文件，不在源码目录隐式落盘。"""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        if self.path.drive.upper() == "C:":
            raise ValueError("项目任务资料请选择非C盘目录")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS tasks "
                "(id TEXT PRIMARY KEY, revision INTEGER NOT NULL, body TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, body TEXT NOT NULL)"
            )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    def claim_recovery(self, device: str, now: float):
        """同一设备换任务或重启软件也共享同一个恢复窗口。"""
        from .permissions import RecoveryWindow

        key = "recovery:" + device
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body FROM settings WHERE key=?", (key,)).fetchone()
            window = RecoveryWindow(**json.loads(row[0])) if row else RecoveryWindow()
            allowed = window.request(now)
            from dataclasses import asdict

            db.execute(
                "INSERT INTO settings VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET body=excluded.body",
                (key, json.dumps(asdict(window))),
            )
        return allowed, window

    def save(self, task: Task) -> None:
        expected = task.revision
        raw = task.to_dict()
        raw["revision"] = expected + 1
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT revision FROM tasks WHERE id=?", (task.id,)).fetchone()
            if (current is None and expected != 0) or (
                current is not None and current[0] != expected
            ):
                raise ConcurrentChange("任务版本已变化，拒绝覆盖预算和进度")
            db.execute(
                "INSERT INTO tasks VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE "
                "SET revision=excluded.revision, body=excluded.body",
                (
                    task.id,
                    expected + 1,
                    json.dumps(raw, ensure_ascii=False, allow_nan=False),
                ),
            )
        task.revision = expected + 1

    def load(self, task_id: str, *, after_restart: bool = True) -> Task:
        with self.connect() as db:
            row = db.execute("SELECT body FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(task_id)
        task = Task.from_dict(json.loads(row[0]))
        if after_restart:
            task.restore_after_restart()
        return task

    @staticmethod
    def read_only(path: Path, task_id: str) -> Task:
        """查进度或评估时不初始化数据库，也不触发任务恢复。"""
        from contextlib import closing

        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT body FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(task_id)
        return Task.from_dict(json.loads(row[0]))

    def set_global_support(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError("全局助战开关必须为布尔")
        with self.connect() as db:
            db.execute(
                "INSERT INTO settings VALUES ('support', ?) "
                "ON CONFLICT(key) DO UPDATE SET body=excluded.body",
                (json.dumps(enabled),),
            )

    def global_support(self) -> bool:
        with self.connect() as db:
            row = db.execute("SELECT body FROM settings WHERE key='support'").fetchone()
        return False if row is None else json.loads(row[0]) is True

    def authorize_account(self, account: str, *, medicine: bool, originite: bool) -> None:
        if not account or type(medicine) is not bool or type(originite) is not bool:
            raise ValueError("账号及两项授权必须明确")
        with self.connect() as db:
            db.execute(
                "INSERT INTO settings VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET body=excluded.body",
                (
                    "auth:" + account,
                    json.dumps({"medicine": medicine, "originite": originite}),
                ),
            )

    def account_authorization(self, account: str) -> dict[str, bool]:
        with self.connect() as db:
            row = db.execute(
                "SELECT body FROM settings WHERE key=?", ("auth:" + account,)
            ).fetchone()
        return {"medicine": False, "originite": False} if row is None else json.loads(row[0])
