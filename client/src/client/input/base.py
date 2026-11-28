"""input.base：触控抽象协议、方向常量与通用异常定义。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Protocol, runtime_checkable

Direction = Literal["RIGHT", "DOWN", "LEFT", "UP"]

DIRECTION_VECTORS: dict[Direction, tuple[int, int]] = {
    "RIGHT": (1, 0),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "UP": (0, -1),
}

_DIR_ALIASES: dict[str, Direction] = {
    "RIGHT": "RIGHT",
    "右": "RIGHT",
    "0": "RIGHT",
    "DOWN": "DOWN",
    "下": "DOWN",
    "1": "DOWN",
    "LEFT": "LEFT",
    "左": "LEFT",
    "2": "LEFT",
    "UP": "UP",
    "上": "UP",
    "3": "UP",
}

# 常用 Android KeyEvent -> Linux input-event-code 映射（用于 MuMu IPC 按键直发）
ANDROID_TO_LINUX_KEYCODE: dict[int, int] = {
    4: 158,   # KEYCODE_BACK -> KEY_BACK
    62: 57,   # KEYCODE_SPACE -> KEY_SPACE
    66: 28,   # KEYCODE_ENTER -> KEY_ENTER
    111: 1,   # KEYCODE_ESCAPE -> KEY_ESC
}


class InputError(RuntimeError):
    """触控模拟执行异常。"""


def normalize_direction(direction: str | int) -> Direction:
    """将中英文或索引朝向统一规范为 `RIGHT / DOWN / LEFT / UP`。"""
    key = str(direction).strip().upper()
    if key in _DIR_ALIASES:
        return _DIR_ALIASES[key]
    raise InputError(f"不支持的部署朝向: {direction!r}")


SleepFn = Callable[[float], None]


@runtime_checkable
class TouchBackend(Protocol):
    """底层触控后端统一协议（MuMu nemu_ipc / ADB input）。"""

    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def touch_down(self, contact: int, x: int, y: int) -> None: ...

    def touch_move(self, contact: int, x: int, y: int) -> None: ...

    def touch_up(self, contact: int) -> None: ...

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None: ...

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
    ) -> None: ...

    def key_press(self, android_keycode: int) -> None: ...
