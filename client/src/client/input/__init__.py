"""触控模拟输入模块：MuMu IPC / ADB 回退链、720p 坐标换算与明日方舟战术手势封装。"""

from client.input.adb_touch import AdbTouchBackend
from client.input.base import (
    ANDROID_TO_LINUX_KEYCODE,
    DIRECTION_VECTORS,
    Direction,
    InputError,
    TouchBackend,
    normalize_direction,
)
from client.input.chain import FallbackTouchChain
from client.input.controller import (
    LOGICAL_720P_SIZE,
    ArknightsTouchController,
    CoordinateMapper,
    FrameCaptureFn,
    TacticalHudLayout720p,
    clamp_direction_swipe_720p,
)
from client.input.nemu_touch import NemuTouchBackend

__all__ = [
    "ANDROID_TO_LINUX_KEYCODE",
    "DIRECTION_VECTORS",
    "LOGICAL_720P_SIZE",
    "AdbTouchBackend",
    "ArknightsTouchController",
    "CoordinateMapper",
    "Direction",
    "FallbackTouchChain",
    "FrameCaptureFn",
    "InputError",
    "NemuTouchBackend",
    "TacticalHudLayout720p",
    "TouchBackend",
    "clamp_direction_swipe_720p",
    "normalize_direction",
]
