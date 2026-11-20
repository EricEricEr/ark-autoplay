"""界面与后台执行器之间的应用服务；恢复上次任务不依赖命令行。"""

from __future__ import annotations

import contextlib
import hashlib
import os
import site
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from bridge.collection_origin import (
    EVERYDAY,
    PRESCRIBED,
    collection_info,
    dataset_directory,
    validate_dataset,
)
from bridge.data_paths import data_path

from .discovery import check_runtime, validate_address
from .resilience import account_key, load_settings, reconcile, writable_probe
from .storage import (
    app_home,
    command_for,
    now,
    process_alive,
    process_birth,
    read_json,
    write_json,
)
from .task_package import import_queue, load_queue


def child_environment() -> dict[str, str]:
    """子进程使用同一份程序；开发环境的源码路径仅存在本机环境变量中。"""
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYINSTALLER_RESET_ENVIRONMENT="1")
    if not getattr(sys, "frozen", False):
        source = str(Path(__file__).resolve().parents[2])
        paths = [
            source,
            *site.getsitepackages(),
            *env.get("PYTHONPATH", "").split(os.pathsep),
        ]
        env["PYTHONPATH"] = os.pathsep.join(
            dict.fromkeys(path for path in paths if path)
        )
    return env


class CollectorService:
    """维护一个本地采集档案，界面重开后可继续观察同一后台进程。"""

    def __init__(self, home: Path | None = None, *, demo: bool = False) -> None:
        self.home = home or app_home()
        self.settings_file = self.home / "settings.local.json"
        self.persistence_notice = ""
        try:
            self.home.mkdir(parents=True, exist_ok=True)
            self.settings, self.startup_notice = load_settings(self.settings_file)
        except OSError as error:
            from .storage import Settings

            self.settings = Settings()
            self.persistence_notice = (
                f"设置位置暂时不可用：{type(error).__name__}。可在设置中选择可写位置。"
            )
            self.startup_notice = self.persistence_notice
        if not self.settings.account_binding:
            self.settings.account_binding = f"local-{uuid.uuid4().hex}"
        self.process: subprocess.Popen | None = None
        self.auxiliary: set[subprocess.Popen] = set()
        self.auxiliary_lock = threading.Lock()
        self.launch_lock = threading.RLock()
        self.closing = threading.Event()
        self.cloud_busy = False
        self.cloud_last_try = 0.0
        self.cloud_message = "未启用云端协作"
        if demo:
            self.settings.demo = True
            self.settings.data_dir = str(self.home / "demo-data")
            self.prepare_demo()
        elif self.settings.demo:
            self.settings.demo = False
            self.settings.data_dir = ""
            self.settings.queue_file = ""
            self.settings.last_run_dir = ""
        self.cloud_defaults = {}
        if not demo:
            from .bootstrap import cloud_bootstrap

            try:
                self.cloud_defaults = cloud_bootstrap(self.home)
                if self.cloud_defaults:
                    self.settings.extras.setdefault("cloud", {}).setdefault(
                        "url", self.cloud_defaults["url"]
                    )
                    self.cloud_message = "服务已预配置：获取练度后点击获取数据"
            except (OSError, ValueError, TypeError) as error:
                self.cloud_message = str(error)

    def save(self) -> bool:
        """保存界面已明确选择的选项。"""
        try:
            self.settings.save(self.settings_file)
        except OSError as error:
            self.persistence_notice = (
                f"本次设置未能保存（{type(error).__name__}）；"
                "请在设置中选择可写的设置文件位置。"
            )
            return False
        self.persistence_notice = ""
        return True

    def set_profile_directory(self, selected: Path) -> None:
        """用户明确选择可写的设置位置；旧设置、凭据与采集资料保留原处。"""
        if self.is_running():
            raise RuntimeError("请先停止采集，再修改设置文件位置")
        selected = selected.expanduser().resolve()
        writable_probe(selected)
        target = selected / "settings.local.json"
        if target.exists() and selected != self.home.resolve():
            from .storage import Settings

            settings = Settings.load(target)
        else:
            settings = self.settings
            settings.save(target)
        self.settings = settings
        self.home, self.settings_file = selected, target
        self.persistence_notice = ""
        if getattr(sys, "frozen", False):
            try:
                write_json(
                    Path(sys.executable).parent / "collector-profile.local.json",
                    {
                        "profile_home": str(selected),
                        "user": hashlib.sha256(str(Path.home()).encode()).hexdigest(),
                    },
                )
            except OSError:
                self.persistence_notice = (
                    "设置已保存；软件目录无法记住新位置，"
                    "下次打开时需再次选择该设置目录。"
                )

    def live_file(self, run_dir: Path, token: str) -> Path:
        """设置位置受限时使用本次已选数据目录的状态，不要求管理员权限。"""
        try:
            writable_probe(self.home / "live")
        except OSError:
            return run_dir / "status.json"
        return self.home / "live" / f"{token}.json"

    def run_auxiliary(self, arguments: list[str], **kwargs) -> int:
        """记录本窗口创建的扫描进程，关闭时只清理自身进程树。"""
        if self.closing.is_set():
            raise RuntimeError("软件正在退出")
        process = subprocess.Popen(arguments, **kwargs)
        with self.auxiliary_lock:
            self.auxiliary.add(process)
        try:
            if self.closing.is_set():
                from .worker import stop_owned_process

                stop_owned_process(process)
            return process.wait()
        finally:
            with self.auxiliary_lock:
                self.auxiliary.discard(process)

    def request_shutdown(self) -> None:
        """窗口确认退出时立即登记取消，与创建采集进程互斥。"""
        with self.launch_lock:
            self.closing.set()

    def shutdown(self, *, grace_s: float = 20) -> None:
        """明确退出时停止本档案采集和扫描，写盘受限不阻断资源释放。"""
        from .worker import stop_owned_process

        self.request_shutdown()
        with self.launch_lock:
            owned = self.process
        with self.auxiliary_lock:
            pending = list(self.auxiliary)
        for process in pending:
            stop_owned_process(process)
        if owned is not None and owned.poll() is None:
            with contextlib.suppress(OSError, ValueError):
                self.send("stop_now")
            try:
                owned.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                stop_owned_process(owned)
            return
        state = self.status()
        if state.get("alive"):
            with contextlib.suppress(OSError, ValueError):
                self.send("stop_now")
            until = time.monotonic() + grace_s
            while self.is_running() and time.monotonic() < until:
                time.sleep(0.1)
            if self.is_running():
                self.stop_unresponsive()

    def data_root(self) -> Path:
        """真实资料必须由用户选择非C盘目录；演示合成资料留在独立演示档案。"""
        if self.settings.demo:
            return Path(self.settings.data_dir).resolve()
        return data_path(self.settings.data_dir)

    def capture_root(self, dataset: str) -> Path:
        """采集开始前确定独立数据根；演示资料保持在原独立演示档案。"""
        validate_dataset(dataset)
        root = self.data_root()
        return root if self.settings.demo else dataset_directory(root, dataset)

    def runtime_settings(self, root: Path) -> dict[str, Any]:
        """子进程只写本次用途的数据根，界面仍保存玩家选择的总数据位置。"""
        settings = asdict(self.settings)
        settings["data_dir"] = str(root)
        return settings

    def set_data_directory(self, value: str | Path) -> None:
        """保存有效的数据目录；换目录后重新导入任务，原目录和任务原件保留。"""
        selected = data_path(value)
        if self.is_running():
            raise RuntimeError("请先停止当前任务再修改数据位置")
        previous = self.settings.data_dir
        changed = not previous or Path(previous).expanduser().resolve() != selected
        self.settings.data_dir = str(selected)
        if changed:
            self.settings.queue_file = ""
            self.settings.last_run_dir = ""
        self.save()

    def prepare_demo(self) -> None:
        """演示使用真实关卡身份及明确标注的模拟任务，独立于真实轨迹。"""
        demo_queue = self.home / "demo_tasks.json"
        stages = (
            ("main_01-07", "1-7"),
            ("main_02-03", "2-3"),
            ("main_03-04", "3-4"),
            ("main_04-06", "4-6"),
            ("main_05-10", "5-10"),
            ("main_06-05", "6-5"),
        )
        jobs = [
            {
                "source": {
                    "job_id": f"SYNTHETIC-{index}",
                    "stage_id_raw": stage,
                },
                "maa_job": {
                    "stage_name": code,
                    "opers": [],
                    "actions": [{"type": "Output", "doc": "synthetic"}],
                },
            }
            for index, (stage, code) in enumerate(stages)
        ]
        write_json(demo_queue, {"title": "演示采集任务（不连接游戏）", "jobs": jobs})
        path, _ = import_queue(demo_queue, Path(self.settings.data_dir))
        self.settings.queue_file = str(path)
        self.settings.last_run_dir = ""
        self.settings.extras["last_capture_mode"] = "jobs"

    def import_tasks(self, source: Path) -> dict[str, Any]:
        """玩家点击导入后，建立本地任务副本。"""
        if self.is_running():
            raise RuntimeError("请先完成当前采集，再更换任务")
        root = self.capture_root(PRESCRIBED)
        write_json(root / "DATASET.json", collection_info(PRESCRIBED, "job_replay"))
        path, details = import_queue(source, root)
        self.settings.queue_file = str(path)
        self.settings.last_run_dir = ""
        self.settings.extras["last_capture_mode"] = "jobs"
        self.save()
        return details

    def task_summary(self) -> dict[str, Any]:
        """计算全部任务数量，不设置份数上限。"""
        if not self.settings.queue_file:
            return {"jobs": 0, "stages": 0, "title": "还没有导入采集任务"}
        metadata, entries = load_queue(Path(self.settings.queue_file))
        return {
            "jobs": len(entries),
            "stages": len({row["source"]["stage_id_raw"] for row in entries}),
            "title": metadata.get("title") or "采集任务",
        }

    def configure_cloud(self, options: dict, enrollment_key: str = "") -> None:
        """保存用户指定的服务器、上传范围和可执行条件，不采用云端补给授权。"""
        from bridge.cloud.matching import progress_key
        from bridge.cloud.protocol import endpoint

        if self.is_running() or self.cloud_busy:
            raise RuntimeError("请在本轮采集和云端同步结束后修改云端设置")
        options = dict(options)
        if options.get("enabled"):
            options["url"] = endpoint(options.get("url", ""))
            if options.get("images") not in ("include", "omit"):
                raise ValueError("请选择原始截图的上传范围")
            progress = options.get("main_progress", "")
            if progress and progress_key(progress) is None:
                raise ValueError("主线进度请填写关卡代码，例如12-18")
        old_url = self.settings.extras.get("cloud", {}).get("url")
        self.settings.extras["cloud"] = options
        if old_url != options.get("url"):
            self.settings.queue_file = ""
        self.cloud_last_try = 0
        self.save()
        if enrollment_key and options.get("enabled"):
            from .cloud_sync import CloudSync

            CloudSync(self.settings, self.home).save_enrollment(enrollment_key)
        self.cloud_message = (
            "云端已启用，等待同步" if options.get("enabled") else "未启用云端协作"
        )

    def cloud_synchronize(self, *, force: bool = False, activate: bool = False) -> dict:
        """后台同步已闭合资料；采集中仅暂存新任务，不更换当前战斗。"""
        from .cloud_sync import CloudSync

        if not self.settings.extras.get("cloud", {}).get("enabled"):
            return {"message": "未启用云端协作"}
        synchronizer = CloudSync(
            self.settings, self.home, cancelled=self.closing.is_set
        )
        try:
            result = synchronizer.synchronize(force=force)
        except Exception as error:
            self.cloud_message = str(error)
            raise
        if (
            account_key(self.settings) != synchronizer.account
            or self.settings.extras.get("cloud", {}).get("url") != synchronizer.url
        ):
            return {"message": "原账号同步已结束，新账号单独领取任务"}
        self.cloud_message = result.get("message", "同步完成")
        if (
            result.get("queue_file")
            and not self.is_running()
            and (activate or self.settings.extras.get("last_capture_mode") != "manual")
        ):
            self.settings.queue_file = result["queue_file"]
            self.settings.extras["last_capture_mode"] = "jobs"
            self.save()
        elif not result.get("queue_file"):
            if (
                not self.is_running()
                and self.settings.extras.get("last_capture_mode") != "manual"
            ):
                self.settings.queue_file = ""
                self.save()
            self.cloud_message = (
                "当前匹配作业正在其他采集者处执行"
                if result.get("waiting")
                else "暂无新的可执行任务；解锁或练度变化后可再同步"
            )
        return result

    def get_data_and_collect(self) -> dict:
        """一次点击完成练度同步、领取任务和开始自动采集；不抢占已有采集。"""
        from .cloud_sync import CloudSync

        self.ensure_open()
        if self.is_running():
            raise RuntimeError("当前采集仍在运行，新任务只能在局末衔接")
        if (
            not self.settings.roster_file
            or not Path(self.settings.roster_file).is_file()
        ):
            raise ValueError("请先获取当前账号的干员练度")
        self.data_root()
        if not self.settings.accepted_notice:
            raise ValueError("请先确认采集说明")
        options = dict(self.settings.extras.get("cloud", {}))
        if not options.get("url"):
            raise ValueError("尚未配置采集服务，请使用配套接入配置或在云端协作中填写")
        if options.get("images") not in ("include", "omit"):
            raise ValueError("首次使用须选择原始截图上传范围")
        options.update(enabled=True, automatic_task_selection=True)
        self.settings.extras["cloud"] = options
        self.save()
        sync = CloudSync(self.settings, self.home, cancelled=self.closing.is_set)
        if self.cloud_defaults.get("url") == options["url"]:
            sync.save_enrollment(self.cloud_defaults.get("enrollment_key", ""))
        result = self.cloud_synchronize(activate=True)
        self.ensure_open()
        if not result.get("queue_file"):
            raise ValueError(self.cloud_message)
        self.start(cloud_tasks_ready=True)
        return result

    def ensure_open(self) -> None:
        """退出后拒绝领任务及启动；网络返回后的取消也必须检查。"""
        if self.closing.is_set():
            raise RuntimeError("软件正在退出，已取消启动采集")

    def launch_worker(self, run_dir: Path, data_root: Path, option: str) -> None:
        """与退出共用锁，确保刚创建的子进程一定能被退出流程接管。"""
        with self.launch_lock:
            self.ensure_open()
            with (run_dir / "worker.log").open("ab", buffering=0) as stream:
                self.process = subprocess.Popen(
                    command_for(option, str(run_dir / "run.json")),
                    cwd=data_root,
                    env=child_environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=stream,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )

    def release_cloud_tasks(self):
        """用户显式交还当前账号任务，不能在战斗进行时释放在途占用。"""
        from .cloud_sync import CloudSync

        if self.is_running() or self.cloud_busy:
            raise RuntimeError("请先结束当前采集和同步，再交还任务")
        result = CloudSync(
            self.settings, self.home, cancelled=self.closing.is_set
        ).release()
        self.settings.queue_file = ""
        self.save()
        return result

    def status(self) -> dict[str, Any]:
        """业务状态与真实进程同时核对，旧running不冒充仍在运行。"""
        if not self.settings.last_run_dir:
            return {
                "status": "idle",
                "message": "准备完成后，点击开始采集",
                "alive": False,
            }
        run_dir = Path(self.settings.last_run_dir)
        try:
            spec = read_json(run_dir / "run.json", {}) or {}
            state = (
                read_json(Path(spec.get("live_file", run_dir / "status.json")), {})
                or {}
            )
        except (OSError, ValueError, UnicodeError):
            spec, state = {}, {}
        if state and state.get("run_token") != spec.get("run_token"):
            return {
                "status": "error",
                "message": "任务状态不匹配，请重新打开软件",
                "alive": False,
            }
        alive = process_alive(int(state.get("pid") or 0))
        if alive and state.get("process_birth"):
            alive = process_birth(int(state["pid"])) == state["process_birth"]
        if not state:
            alive = self.process is not None and self.process.poll() is None
            return {
                "status": "starting" if alive else "interrupted",
                "manual": bool(spec.get("manual"))
                or self.settings.extras.get("last_capture_mode") == "manual",
                "alive": alive,
                "message": "正在启动采集"
                if alive
                else "上次任务未正常结束，可以继续未完成任务",
            }
        if alive and time.time() - state.get("heartbeat_epoch", time.time()) > 30:
            return {
                **state,
                "status": "unresponsive",
                "alive": True,
                "message": "采集监督器失去响应。可点‘停止无响应任务’，"
                "保留数据后重新检查。",
            }
        if (
            state.get("status")
            not in (
                "finished",
                "stopped",
                "error",
                "storage_error",
                "conversion_error",
                "needs_user",
            )
            and not alive
        ):
            return {
                **state,
                "status": "interrupted",
                "alive": False,
                "message": "采集进程已退出，已采数据保留，可点击继续未完成任务",
            }
        return {**state, "alive": alive}

    def is_running(self) -> bool:
        """暂停、重连期间也占用当前采集器。"""
        state = self.status()
        return bool(state.get("alive"))

    def start(
        self,
        *,
        retry_failed: bool = False,
        restart_all: bool = False,
        conversion_only: bool = False,
        cloud_tasks_ready: bool = False,
    ) -> Path:
        """开始新一轮或续跑；运行版本无需Python环境或命令窗口。"""
        self.ensure_open()
        if self.is_running():
            raise RuntimeError("采集已经在进行")
        if (
            self.settings.extras.get("last_capture_mode") == "manual"
            and not conversion_only
        ):
            raise ValueError("当前是手动录制模式；如需自动作业，请先重新导入任务")
        base_root = self.data_root()
        if (
            not conversion_only
            and not cloud_tasks_ready
            and self.settings.extras.get("cloud", {}).get("enabled")
        ):
            result = self.cloud_synchronize(activate=True)
            if not result.get("queue_file"):
                raise ValueError(self.cloud_message)
        data_root = base_root if conversion_only else self.capture_root(PRESCRIBED)
        if not conversion_only:
            self.task_summary()
        if not conversion_only and not self.settings.queue_file:
            raise ValueError("请先点击导入采集任务")
        if not self.settings.demo and not conversion_only:
            if not self.settings.accepted_notice:
                raise ValueError("请先阅读并确认采集说明")
            if not self.settings.adb_path or not self.settings.maa_dir:
                raise ValueError("请先完成环境检查")
            if not self.settings.device_addr and not self.settings.instance_index:
                raise ValueError("请先选择模拟器")
            check_runtime(Path(self.settings.maa_dir))
            if (
                self.settings.allow_originite or self.settings.allow_medicine
            ) and not self.settings.resource_authorized_at:
                raise ValueError("补给选项尚未得到账号持有者确认")
        data_root.mkdir(parents=True, exist_ok=True)
        writable_probe(data_root)
        if not conversion_only:
            write_json(
                data_root / "DATASET.json", collection_info(PRESCRIBED, "job_replay")
            )
        if data_root != base_root:
            reconcile(base_root, account_key(self.settings), demo=self.settings.demo)
        reconcile(data_root, account_key(self.settings), demo=self.settings.demo)
        run_dir = data_root / "runs" / ("r-" + uuid.uuid4().hex[:16])
        run_dir.mkdir(parents=True)
        token = uuid.uuid4().hex
        if not conversion_only:
            self.settings.extras["last_capture_mode"] = "jobs"
        write_json(
            run_dir / "run.json",
            {
                "schema": "collector_run/1",
                "run_token": token,
                "settings": self.runtime_settings(data_root),
                "collection": None
                if conversion_only
                else collection_info(PRESCRIBED, "job_replay"),
                "legacy_data_root": str(base_root) if data_root != base_root else None,
                "run_dir": str(run_dir),
                "retry_failed": retry_failed,
                "restart_all": restart_all,
                "conversion_only": conversion_only,
                "live_file": str(self.live_file(run_dir, token)),
                "profile_home": str(self.home),
            },
        )
        write_json(run_dir / "control.json", {"command": "continue", "at": now()})
        self.settings.last_run_dir = str(run_dir)
        self.save()
        self.launch_worker(run_dir, data_root, "--run")
        return run_dir

    def start_manual(self, stage_label: str = "", *, dataset: str = EVERYDAY) -> Path:
        """无队列旁路录制；不加载MAA、不导航、不启动或控制游戏。"""
        self.ensure_open()
        if self.is_running():
            raise RuntimeError("请先停止当前采集，再开始手动录制")
        if self.settings.demo:
            raise ValueError("演示模式不连接真实设备，请在正式档案中使用手动录制")
        validate_dataset(dataset, capture=True)
        data = self.capture_root(dataset)
        validate_address(self.settings.device_addr)
        if not self.settings.adb_path or not self.settings.maa_dir:
            raise ValueError("请先选择MuMu和运行库；运行库仅用于识别战斗与结算")
        check_runtime(Path(self.settings.maa_dir))
        token = uuid.uuid4().hex
        run_dir = data / "runs" / ("manual-" + token)
        run_dir.mkdir(parents=True)
        collection = collection_info(dataset, "manual_observation")
        write_json(data / "DATASET.json", collection)
        self.settings.extras["last_capture_mode"] = "manual"
        self.settings.extras["manual_stage_label"] = stage_label
        self.settings.extras["manual_dataset"] = dataset
        write_json(
            run_dir / "run.json",
            {
                "schema": "manual_run/1",
                "run_token": token,
                "manual": True,
                "settings": self.runtime_settings(data),
                "collection": collection,
                "run_dir": str(run_dir),
                "session_dir": str(data / "manual_sessions" / token),
                "stage_label": stage_label,
                "profile_home": str(self.home),
                "live_file": str(self.live_file(run_dir, token)),
            },
        )
        write_json(run_dir / "control.json", {"command": "continue", "at": now()})
        self.settings.last_run_dir = str(run_dir)
        self.save()
        self.launch_worker(run_dir, data, "--manual")
        return run_dir

    def send(self, command: str) -> None:
        """界面按钮发送显式控制，不按连续失败次数停止队列。"""
        if command not in (
            "pause_after",
            "continue",
            "stop_after",
            "stop_now",
            "resume_checked",
        ):
            raise ValueError("未知控制操作")
        if not self.settings.last_run_dir:
            return
        write_json(
            Path(self.settings.last_run_dir) / "control.json",
            {
                "command": command,
                "at": now(),
                "challenge": self.status().get("challenge"),
            },
        )

    def recover(self) -> None:
        """界面一键检查磁盘、核对记账并恢复，所有操作仍在本地。"""
        writable_probe(self.data_root())
        if self.settings.extras.get("last_capture_mode") == "manual":
            if self.is_running():
                raise RuntimeError("手动录制仍在运行，可停止后开始新的录制")
            self.start_manual(
                self.settings.extras.get("manual_stage_label", ""),
                dataset=self.settings.extras.get("manual_dataset", EVERYDAY),
            )
            return
        if self.is_running():
            self.send("resume_checked")
        else:
            if self.status().get("status") == "needs_user" and not self.settings.demo:
                from . import worker
                from .supervisor import home_visible

                worker.prepare_device(self.settings, lambda **_: None, lambda: False)
                if not home_visible(self.settings, worker):
                    raise RuntimeError("尚未识别到游戏主页，请处理登录或弹窗后重试")
            self.start()

    def stop_unresponsive(self) -> None:
        """只终止身份已核对的本档案监督进程，其作业组负责清理子进程。"""
        from .worker import run_command

        state = self.status()
        pid = int(state.get("pid") or 0)
        if not pid or not state.get("alive"):
            return
        if (
            not state.get("process_birth")
            or process_birth(pid) != state["process_birth"]
        ):
            raise RuntimeError("进程身份已变化，请重新打开软件核对")
        run_command(["taskkill", "/PID", str(pid), "/T", "/F"])
        if self.process:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=10)
