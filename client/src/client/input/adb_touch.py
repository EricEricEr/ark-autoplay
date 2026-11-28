"""input.adb_touch：ADB `shell input` 兼容回退触控后端。"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence

from client.capture.adb import SubprocessOutput, SubprocessRunner
from client.input.base import InputError, SleepFn, TouchBackend


def _default_runner(cmd: Sequence[str], timeout_s: float) -> SubprocessOutput:
    proc = subprocess.run(
        list(cmd),
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    return SubprocessOutput(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


class AdbTouchBackend(TouchBackend):
    """通过 `adb -s <serial> shell input` 执行点击、拖拽与按键操作。"""

    def __init__(
        self,
        adb_path: str = "adb",
        serial: str = "127.0.0.1:7555",
        *,
        timeout_s: float = 8.0,
        runner: SubprocessRunner | None = None,
        sleep_fn: SleepFn = time.sleep,
    ) -> None:
        self.adb_path = str(adb_path)
        self.serial = str(serial)
        self.timeout_s = float(timeout_s)
        self._runner = runner or _default_runner
        self._sleep = sleep_fn
        self._last_point: tuple[int, int] | None = None

    @property
    def name(self) -> str:
        return "adb_input"

    def is_available(self) -> bool:
        return bool(self.adb_path and self.serial)

    def _run_shell(self, *args: str) -> None:
        cmd = [self.adb_path, "-s", self.serial, "shell", "input", *args]
        res = self._runner(cmd, self.timeout_s)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise InputError(
                f"ADB input 执行失败 ({' '.join(cmd)}): rc={res.returncode}, err={err}"
            )

    def touch_down(self, contact: int, x: int, y: int) -> None:
        del contact
        self._last_point = (int(x), int(y))

    def touch_move(self, contact: int, x: int, y: int) -> None:
        del contact
        if self._last_point is None:
            self._last_point = (int(x), int(y))
            return
        x1, y1 = self._last_point
        self._run_shell("swipe", str(x1), str(y1), str(int(x)), str(int(y)), "35")
        self._last_point = (int(x), int(y))

    def touch_up(self, contact: int) -> None:
        del contact
        self._last_point = None

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        del hold_ms
        self._run_shell("tap", str(int(x)), str(int(y)))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        steps: int = 12,
        hold_end_ms: int = 30,
    ) -> None:
        del steps
        self._run_shell(
            "swipe",
            str(int(x1)),
            str(int(y1)),
            str(int(x2)),
            str(int(y2)),
            str(max(20, int(duration_ms))),
        )
        if hold_end_ms > 0:
            self._sleep(hold_end_ms / 1000.0)

    def key_press(self, android_keycode: int) -> None:
        self._run_shell("keyevent", str(int(android_keycode)))
