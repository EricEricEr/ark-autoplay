"""input.nemu_touch：基于 `NemuIpcClient` 的低延迟 MuMu IPC 触控后端。"""

from __future__ import annotations

import time

from client.capture.nemu_ipc import NemuIpcClient
from client.input.base import ANDROID_TO_LINUX_KEYCODE, InputError, SleepFn, TouchBackend


class NemuTouchBackend(TouchBackend):
    """通过 MuMu `external_renderer_ipc` 直接注入触点按下/移动/抬起与按键事件。"""

    def __init__(
        self,
        client: NemuIpcClient,
        *,
        sleep_fn: SleepFn = time.sleep,
    ) -> None:
        self.client = client
        self._sleep = sleep_fn

    @property
    def name(self) -> str:
        return "nemu_ipc_touch"

    def is_available(self) -> bool:
        return self.client.is_available()

    def touch_down(self, contact: int, x: int, y: int) -> None:
        if not self.client.connected:
            self.client.connect()
        if not self.client.touch_down(contact, x, y):
            raise InputError(f"nemu touch_down 失败: contact={contact}, ({x},{y})")

    def touch_move(self, contact: int, x: int, y: int) -> None:
        # MuMu IPC 没有独立 move 接口，沿用 MaaFramework 做法以 touch_down 更新触点坐标
        self.touch_down(contact, x, y)

    def touch_up(self, contact: int) -> None:
        if not self.client.connected:
            return
        if not self.client.touch_up(contact):
            raise InputError(f"nemu touch_up 失败: contact={contact}")

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        if not self.client.connected:
            self.client.connect()
        try:
            self.touch_down(0, x, y)
            if hold_ms > 0:
                self._sleep(hold_ms / 1000.0)
        finally:
            self.client.touch_up(0)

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
        if not self.client.connected:
            self.client.connect()
        n_steps = max(1, int(steps))
        step_dt = max(0.0, float(duration_ms) / 1000.0 / n_steps)
        try:
            self.touch_down(0, x1, y1)
            for i in range(1, n_steps + 1):
                t = i / n_steps
                # 缓入缓出插值（smoothstep），减少模拟器拖拽掉帧丢判
                alpha = t * t * (3.0 - 2.0 * t)
                xi = int(round(x1 + (x2 - x1) * alpha))
                yi = int(round(y1 + (y2 - y1) * alpha))
                if step_dt > 0.0:
                    self._sleep(step_dt)
                self.touch_move(0, xi, yi)
            if hold_end_ms > 0:
                self._sleep(hold_end_ms / 1000.0)
        finally:
            # 无论中途是否抛错都强制抬手，防止手指卡死在屏幕上
            self.client.touch_up(0)

    def key_press(self, android_keycode: int) -> None:
        linux_code = ANDROID_TO_LINUX_KEYCODE.get(int(android_keycode))
        if linux_code is None:
            raise InputError(f"未登记的 Android keycode 映射: {android_keycode}")
        if not self.client.connected:
            self.client.connect()
        ok_down = self.client.key_down(linux_code)
        ok_up = self.client.key_up(linux_code)
        if not (ok_down and ok_up):
            raise InputError(f"nemu key_press 失败: android={android_keycode}, linux={linux_code}")
