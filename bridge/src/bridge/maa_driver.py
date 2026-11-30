"""MAA 驱动封装（共享基础设施）。

职责（对应设计文档 §10 数据工厂的执行底座）：对官方 MAA 发行版的 Python
接口（``asst``）做薄封装——动态加载、单实例连接、回调事件流（线程安全）、
Copilot 任务下发与任务链等待、ADB 截图与点触。

红线与约束：

- 只动态加载官方 MAA 安装目录的接口文件，**不复制、不修改其任何内容**
  （协议级复用，依据见 ``docs/adr/0001-pure-python-driver.md``）；
- 一切机器相关路径（MAA 目录、adb 路径、实例地址）均来自
  ``configs/instances/*.yaml``，代码内不出现任何本机路径常量；
- ``asst`` 的导入在首次使用时惰性完成，纯逻辑单测不需要安装 MAA。

回调事实（**2026-10-09 更新**）：

- **官方发行版**：回调包含连接/截图协商、任务链生命周期与作战动作事件
  （``SubTaskExtraInfo`` 的 ``CopilotAction``），但**不含**费用/击杀等战场状态
  （导出的 C API 无 ``GetCost``/``GetKills``）。
- **打过补丁的 MaaCore**（``patches/0001-battle-state-callback.patch``）：额外发出
  ``SubTaskExtraInfo`` + ``what="BattleState"``，含费用/击杀/待部署栏/已部署干员。
  状态转换见 ``battle_state`` 模块。

两者的 ``Asst*`` 接口与 bundle 结构完全兼容，故本驱动无需区分——把实例配置的
``maa_dir`` 指向哪个运行时，就拿到对应能力。

任务链在作业动作全部执行完毕时即完成，**不等作战自然结束**，胜负判定需
在任务链结束后由结算画面模板判定（见 ``navigator.detect_result``）。
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import math
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from bridge.resource_policy import (
    medicine_allowed,
    originite_allowed,
    protect_task_params,
)

if TYPE_CHECKING:
    from PIL import Image

_LOG = logging.getLogger(__name__)

DEFAULT_WAIT_CHAIN_TIMEOUT_S: float = 30.0
"""`wait_chain` 遇到非正或非有限超时入参时的有限保底超时（秒），禁止无限死等。"""

# asst 模块级缓存：同一进程只允许 Asst.load 一次
_ASST_CTX: dict[str, Any] = {}
"""已加载的 asst 上下文：{"Asst": cls, "Message": cls, "maa_dir": str}。"""

_CHAIN_TERMINAL_MSGS = ("TaskChainCompleted", "TaskChainError", "AllTasksCompleted")
"""任务链终态回调名（实测：Copilot 单任务链以 TaskChainCompleted 收尾）。"""


@dataclass
class MaaEvent:
    """一条 MAA 回调事件（已解码）。"""

    t_wall_ms: int
    """墙钟毫秒时间戳（``time.time() * 1000``），用于跨进程对齐截图。"""
    t_mono_ms: int
    """单调时钟毫秒（进程内相对量，计算间隔专用）。"""
    msg: str
    """回调类型名（``Message`` 枚举名，未知时为 ``msg(<int>)``）。"""
    details: dict[str, Any]
    """回调 JSON 体（解码失败时为 ``{"raw": ...}``）。"""


@dataclass
class ChainResult:
    """任务链等待结果。"""

    finished_ok: bool
    """True=TaskChainCompleted；False=TaskChainError / 超时 / 未收到终态。"""
    terminal_msg: str | None
    """触发收尾的终态回调名；超时未收尾为 None。"""
    events: list[MaaEvent] = field(default_factory=list)
    """等待窗口内观察到的全部事件。"""


def load_instance_config(path: str | Path) -> dict[str, Any]:
    """读取 MuMu 实例定义（configs/instances/*.yaml）。"""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"实例配置不是 mapping: {path}")
    for key in ("adb_path", "adb_host", "adb_port", "maa_dir", "resolution"):
        if key not in cfg:
            raise ValueError(f"实例配置缺少字段 {key}: {path}")
    for key in ("adb_path", "adb_host", "maa_dir"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"请在本地实例配置中填写 {key}: {path}")
    port = cfg["adb_port"]
    if (
        isinstance(port, bool)
        or not isinstance(port, (int, str))
        or not str(port).isdigit()
        or not 1 <= int(port) <= 65535
    ):
        raise ValueError(f"请填写当前MuMu实例的有效 adb_port: {path}")
    cfg["adb_port"] = int(port)
    originite_allowed(cfg)  # 在连接 DLL/游戏之前拒绝含糊的资源授权值。
    return cfg


def resolve_narrow_path(path: str | Path) -> str:
    """把目录路径收敛为可安全传给窄字符（ANSI 语义）C API 的形态。

    背景（2026-10-21 字节级实锤）：当前部署的 patched MaaCore.dll 对
    ``AsstSetUserDir`` 传入的窄字符串按 **系统 ANSI(GBK)** 解释建目录——
    asst.py 官方约定传 UTF-8 字节，DLL 却按 ANSI 落盘，
    ``<work>/debug/maa_user`` 里的中文/全角问号被写成乱码树
    （乱码名按 GBK 编码回去恰为原路径的 UTF-8 字节）。

    修复策略：让传给 DLL 的路径**不含非 ASCII**，按序尝试——

    1. 已是 ASCII：原样返回（零开销）；
    2. Windows 8.3 短名（同目录的 ASCII 别名；**本机已禁用 8.3，实测走不到**）；
    3. **Junction 别名**：优先在ASCII临时目录建
       ``arkmaa_<sha1[:10]>`` 目录联接指向目标，返回 ASCII 别名——
       落盘字节经由 NTFS 重解析点写进真实 CJK 目录（"落回正确的 ark-data 下"）。
       联接由 ``mklink /J`` 创建（普通用户权限即可，非 symlink，免提权）；
       已存在且指向一致则复用。临时目录含中文且无短名时，使用
       ProgramData下按当前用户隔离的兼容目录。缓存清理不影响原数据，
       下次进程启动自动重建；不覆盖或删除被其他目录占用的别名。

    都失败（路径不存在/非 Windows/联接创建被拒）则抛 ``RuntimeError``——
    好过静默把日志写进乱码树。

    ⚠️ 为什么不能"显式按 ANSI 编码路径"：asst.py 在 ``Asst.load`` 内部固定
    ``.encode("utf-8")``，字节级控制点在它手里；而"双重乱码"（GBK 字节
    伪装成 UTF-8 字符串）只在特定字节序列上成立，不是通用解。
    """
    p = str(Path(path).resolve())
    if p.isascii():
        return p
    if not Path(p).exists():
        raise RuntimeError(f"路径不存在，无法收敛为窄字符安全形态: {p!r}")
    short = _win32_short_name(p)
    if short and short.isascii() and Path(short).exists():
        return short
    return _junction_alias(p)


def _junction_alias(p: str) -> str:
    """建立ASCII别名；临时目录含中文时换用兼容缓存，不改系统配置。"""
    import hashlib  # noqa: PLC0415  # 仅乱码救场路径用
    import subprocess  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    digest = hashlib.sha1(p.encode("utf-8")).hexdigest()[:10]
    roots = [Path(tempfile.gettempdir())]
    # 临时根不能新写入时gettempdir会回退；原根中已有的有效链接仍应复用。
    roots.extend(
        Path(value)
        for name in ("TMPDIR", "TEMP", "TMP")
        if (value := os.environ.get(name)) and Path(value).is_absolute()
    )
    roots = list(dict.fromkeys(roots))
    if os.name == "nt" and os.environ.get("PROGRAMDATA"):
        user_key = hashlib.sha256(str(Path.home()).encode("utf-8")).hexdigest()[:16]
        roots.append(
            Path(os.environ["PROGRAMDATA"]) / "ArkAutoplay/path-aliases" / user_key
        )
    for root in roots:
        narrow_root = str(root)
        if not narrow_root.isascii():
            narrow_root = _win32_short_name(narrow_root) or ""
        if not narrow_root or not narrow_root.isascii():
            continue
        root = Path(narrow_root)
        alias = root / f"arkmaa_{digest}"
        try:
            root.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(alias):
                if os.path.isjunction(alias) and os.path.samefile(alias, p):
                    return str(alias)
                raise RuntimeError(f"MAA兼容目录被占用，拒绝覆盖：{alias}")
            result = subprocess.run(
                ["cmd", "/d", "/c", "mklink", "/J", str(alias), p],
                capture_output=True,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if (
                result.returncode == 0
                and os.path.isjunction(alias)
                and os.path.samefile(alias, p)
            ):
                return str(alias)
        except OSError:
            continue
    raise RuntimeError(
        "无法准备MAA兼容目录。可在软件设置中以管理员权限重新打开，"
        "或将采集运行库与数据位置选择为纯英文路径后重试。"
    )


def _win32_short_name(path: str) -> str | None:
    """GetShortPathNameW 包装；非 Windows / 路径不存在 / 未启用 8.3 时返回 None。"""
    if os.name != "nt":
        return None
    import ctypes  # noqa: PLC0415  # 惰性导入：仅 Windows 窄路径救场时用

    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, len(buf))
    if n == 0 or n >= len(buf):
        return None
    return buf.value


def _load_asst(maa_dir: str, user_dir: str) -> dict[str, Any]:
    """惰性加载 asst 接口；进程内只加载一次，重复调用直接复用。"""
    if _ASST_CTX:
        if _ASST_CTX["maa_dir"] != maa_dir:
            raise RuntimeError("同一进程不支持加载两个不同 MAA 目录")
        return _ASST_CTX
    os.add_dll_directory(maa_dir)
    py_dir = os.path.join(maa_dir, "Python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    from asst.asst import Asst  # noqa: PLC0415  # 惰性导入：依赖官方安装目录
    from asst.utils import Message  # noqa: PLC0415

    Path(user_dir).mkdir(parents=True, exist_ok=True)
    # 传给 DLL 窄字符 API 的路径必须 ASCII 安全（见 resolve_narrow_path 的
    # 乱码事故说明）；maa_dir 本身是 ASCII 时为零开销。
    maa_dir_narrow = resolve_narrow_path(maa_dir)
    user_dir_narrow = resolve_narrow_path(user_dir)
    if user_dir_narrow != str(Path(user_dir).resolve()):
        print(
            f"[maa] user_dir 按 8.3 短名传给 DLL: {user_dir} -> {user_dir_narrow}",
            flush=True,
        )
    post_battle_resources = Path(__file__).parent / "resources" / "post_battle"
    if not Asst.load(
        path=maa_dir_narrow,
        incremental_path=resolve_narrow_path(post_battle_resources),
        user_dir=user_dir_narrow,
    ):
        raise RuntimeError(f"Asst.load 失败: {maa_dir}")
    _ASST_CTX.update({"Asst": Asst, "Message": Message, "maa_dir": maa_dir})
    return _ASST_CTX


class MaaDriver:
    """单个 MAA 实例的驱动句柄。

    用法::

        driver = MaaDriver(load_instance_config(cfg_path), user_dir)
        driver.connect()
        tid = driver.append_copilot(job_path)
        driver.start()
        result = driver.wait_chain(timeout_s=600)
    """

    def __init__(self, instance_cfg: dict[str, Any], user_dir: str | Path) -> None:
        """以实例配置初始化；``user_dir`` 为 MAA 运行数据落盘目录。"""
        self._cfg = instance_cfg
        self._allow_originite = originite_allowed(instance_cfg)
        self._allow_medicine = medicine_allowed(instance_cfg)
        self._adb = str(instance_cfg["adb_path"])
        self._addr = f"{instance_cfg['adb_host']}:{instance_cfg['adb_port']}"
        ctx = _load_asst(str(instance_cfg["maa_dir"]), str(user_dir))
        self._asst_mod = ctx["Asst"]
        self._msg_mod = ctx["Message"]
        self._events: list[MaaEvent] = []
        self._queue: queue.Queue[MaaEvent] = queue.Queue()
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._t0_mono = time.monotonic()
        self._asst: Any = None

    # ---- 回调与事件流 ----

    def _on_callback(self, msg: int, details: bytes, arg: Any) -> None:
        """MAA 线程回调：只做解码与入队，严禁重活。"""
        del arg
        now_wall = int(time.time() * 1000)
        now_mono = int((time.monotonic() - self._t0_mono) * 1000)
        try:
            name = self._msg_mod(msg).name
        except Exception:  # noqa: BLE001  # 未知枚举值不能打断回调线程
            name = f"msg({msg})"
        try:
            body = json.loads(details.decode("utf-8"))
        except Exception:  # noqa: BLE001  # 保留原文便于排查
            body = {"raw": repr(details[:200])}
        evt = MaaEvent(now_wall, now_mono, name, body)
        with self._lock:
            self._events.append(evt)
        self._queue.put(evt)

    def mark(self) -> int:
        """返回当前事件日志游标（配合 :meth:`events_since` 使用）。"""
        with self._lock:
            return len(self._events)

    def events_since(self, mark: int) -> tuple[list[MaaEvent], int]:
        """返回 ``(mark 之后的新事件, 新游标)``。"""
        with self._lock:
            return list(self._events[mark:]), len(self._events)

    def wait_chain(self, timeout_s: float, mark: int | None = None) -> ChainResult:
        """等待当前任务链收尾，返回 ``ChainResult``。

        终态判定：见到 ``TaskChainCompleted`` 记为成功；``TaskChainError``
        记为失败；``AllTasksCompleted`` 只在链自身终态尚未出现时作收尾信号。

        ⚠️ 快速链同批到达竞态（2026-10-24 实测 SingleStep 心跳链）：
        ``TaskChainCompleted`` 与紧随的 ``AllTasksCompleted`` 常在**同一批**
        事件里到达，若让后者覆盖前者，一条成功链会被误报为未收尾
        （``finished_ok=False``）。故 ``AllTasksCompleted`` 不覆盖已有终态。
        超时返回 ``finished_ok=False`` 且 ``terminal_msg=None``。
        """
        cursor = self.mark() if mark is None else mark
        seen: list[MaaEvent] = []
        finite_pos = math.isfinite(timeout_s) and float(timeout_s) > 0.0
        effective_timeout_s = (
            float(timeout_s) if finite_pos else float(DEFAULT_WAIT_CHAIN_TIMEOUT_S)
        )
        if not finite_pos:
            _LOG.warning(
                "wait_chain 收到非正或非有限超时 timeout_s=%r，启用有限保底超时 %.1fs",
                timeout_s,
                effective_timeout_s,
            )
        deadline = time.monotonic() + effective_timeout_s
        terminal: str | None = None
        while time.monotonic() < deadline:
            fresh, cursor = self.events_since(cursor)
            seen.extend(fresh)
            for evt in fresh:
                if evt.msg not in _CHAIN_TERMINAL_MSGS:
                    continue
                if evt.msg == "AllTasksCompleted" and terminal is not None:
                    continue
                terminal = evt.msg
            if terminal is not None:
                break
            time.sleep(0.03)
        ok = terminal == "TaskChainCompleted"
        if terminal is None:
            _LOG.warning(
                "wait_chain 在 %.2fs 后超时未见终态（seen=%d）",
                effective_timeout_s,
                len(seen),
            )
        if ok and not any(e.msg == "AllTasksCompleted" for e in seen):
            # AllTasksCompleted 紧随其后：短粒度轮询收敛即退，避免每拍固定硬睡 0.5s
            drain_deadline = time.monotonic() + 0.15
            while time.monotonic() < drain_deadline:
                fresh, cursor = self.events_since(cursor)
                seen.extend(fresh)
                all_done = any(e.msg == "AllTasksCompleted" for e in fresh)
                if all_done or not self.running():
                    break
                time.sleep(0.02)
        return ChainResult(ok, terminal, seen)

    # ---- 连接与任务 ----

    def connect(self) -> bool:
        """创建 Asst 实例并连接模拟器，返回是否成功。"""
        cb_type = self._asst_mod.CallBackType

        @cb_type
        def _cb(msg: int, details: bytes, arg: Any) -> None:
            self._on_callback(msg, details, arg)

        self._cb_ref = _cb  # 持有引用，防止 CFUNCTYPE 被 GC
        self._asst = self._asst_mod(callback=_cb)
        ok = bool(self._asst.connect(self._adb, self._addr))
        if ok:
            time.sleep(1.0)  # 等待截图通道协商（ConnectionInfo）
        return ok

    def append_task(self, task_type: str, params: dict[str, Any] | None = None) -> int:
        """下发**任意** MAA 任务，返回 task id（0 表示参数被拒）。

        通用入口。用它可复用 MAA 自己实现的界面识别与导航，而不必自写：
        例如 ``append_task("StartUp", {"client_type": "Official"})`` 会让 MAA
        **自己识别当前界面并逐步导航到主界面**（社区多年打磨的逻辑）。

        注意实测坑（``docs/adr/0001``）：v6 的 ``StartUp`` 必须传
        ``client_type``，否则本方法返回 0。
        """
        if self._asst is None:
            raise RuntimeError("尚未 connect")
        safe = protect_task_params(
            task_type,
            params,
            allow_originite=getattr(self, "_allow_originite", False),
            allow_medicine=getattr(self, "_allow_medicine", False),
        )
        return int(self._asst.append_task(task_type, safe))

    def append_copilot(
        self, job_path: str | Path, formation: bool = True, support_unit_usage: int = 0
    ) -> int:
        """下发 Copilot 自动战斗任务，返回 task id（0 表示参数被拒）。

        ``support_unit_usage``（D4，2026-10-10 用户批准）：助战借用策略，
        0=不用 / 1=WhenNeeded（恰好缺 1 组时由 MAA 借入作业缺失的那名干员，
        名字由 MAA 自己推导，无需作业标注）/ 2=Specific / 3=Random。
        缺省 0 保持既有行为，工厂路径显式传 1。
        """
        if self._asst is None:
            raise RuntimeError("尚未 connect")
        return int(
            self.append_task(
                "Copilot",
                {
                    "filename": str(job_path),
                    "formation": formation,
                    "support_unit_usage": support_unit_usage,
                },
            )
        )

    def set_task_params(self, task_id: int, params: dict[str, Any]) -> bool:
        """动态改任务参数（``AsstSetTaskParams`` 薄封装），返回是否被接受。

        运行中的任务可在下一轮重新读取参数——``SingleStep`` 逐动作喂入
        依赖此语义（``PackageTask::run`` 每轮重读 subtasks）。
        """
        if self._asst is None:
            raise RuntimeError("尚未 connect")
        safe = protect_task_params(
            "",
            params,
            allow_originite=getattr(self, "_allow_originite", False),
            allow_medicine=getattr(self, "_allow_medicine", False),
        )
        return bool(self._asst.set_task_params(int(task_id), safe))

    def start(self) -> bool:
        """开始执行已下发的任务队列。"""
        return bool(self._asst.start())

    def running(self) -> bool:
        """任务是否仍在执行。"""
        return bool(self._asst and self._asst.running())

    def stop(self) -> bool:
        """请求停止当前任务（MAA 在管线步间检查停止标记）。"""
        if self._asst is None:
            return False
        return bool(self._asst.stop())

    def close(self) -> None:
        """停止并释放实例（幂等；关闭路径不容许抛出）。"""
        with contextlib.suppress(Exception):
            self.stop()
        self._asst = None

    # ---- ADB 通道（截图与模拟输入）----

    @property
    def adb_addr(self) -> str:
        """当前实例的 ADB 地址。"""
        return self._addr

    def screencap(self, timeout_s: float = 15.0) -> Image.Image:
        """经 adb exec-out 截一帧，返回 PIL Image（RGB）。

        串行化（内部锁）以避免与事件截图、状态采集并发打 adb。
        PIL 惰性导入：闭环运行器装载决策策略时不需要截图通道
        （core venv 可无 Pillow import 本模块，截图时再报错）。
        """
        from PIL import Image  # noqa: PLC0415  # 见 docstring：惰性导入

        with self._cap_lock:
            proc = subprocess.run(
                [self._adb, "-s", self._addr, "exec-out", "screencap", "-p"],
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"adb screencap 失败 rc={proc.returncode}")
        return Image.open(io.BytesIO(proc.stdout)).convert("RGB")

    def _adb_shell_input(self, args: list[str]) -> None:
        subprocess.run(
            [self._adb, "-s", self._addr, "shell", "input", *args],
            capture_output=True,
            timeout=10,
            check=False,
        )

    def tap(self, x: int, y: int) -> None:
        """点触 (x, y)（1920x1080 基线像素坐标）。"""
        self._adb_shell_input(["tap", str(x), str(y)])

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 800) -> None:
        """匀速滑动（地图拖动 / 列表翻页用）。"""
        self._adb_shell_input(
            ["swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms)]
        )

    def key_back(self) -> None:
        """发送安卓返回键（游戏内多数界面等效于左上角返回箭头）。"""
        self._adb_shell_input(["keyevent", "4"])


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    """冒烟入口：连接实例并打印 10 秒事件流。

    用法::

        python -m bridge.maa_driver [--instance <yaml>] [--user-dir <dir>]
            [--seconds 10]
    """
    import argparse

    parser = argparse.ArgumentParser(description="maa_driver 连接冒烟")
    parser.add_argument(
        "--instance",
        required=True,
        help="用户自行配置的本地实例 YAML",
    )
    parser.add_argument(
        "--user-dir",
        default=None,
        help="MAA 运行数据目录（默认 <cwd>/debug/maa_user）",
    )
    parser.add_argument("--seconds", type=float, default=10.0, help="监听时长（秒）")
    args = parser.parse_args()

    user_dir = args.user_dir or str(Path.cwd() / "debug" / "maa_user")
    driver = MaaDriver(load_instance_config(args.instance), user_dir)
    print(f"[smoke] 连接 {driver.adb_addr} ...")
    if not driver.connect():
        print("[smoke] connect 失败")
        return 1
    img = driver.screencap()
    print(f"[smoke] screencap 正常: {img.size[0]}x{img.size[1]}")
    print(f"[smoke] 监听 {args.seconds}s 事件流：")
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        try:
            evt = driver._queue.get(timeout=0.5)
        except queue.Empty:
            continue
        print(f"  +{evt.t_mono_ms:>8}ms {evt.msg} {str(evt.details)[:160]}")
    driver.close()
    print("[smoke] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
