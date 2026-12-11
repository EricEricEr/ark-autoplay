"""capture.adb：ADB `exec-out screencap` 回退截图后端（支持 PNG 与 raw RGBA 快速模式）。"""

from __future__ import annotations

import io
import struct
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from client.capture.base import CaptureBackend, CaptureError, CaptureFrame, normalize_rgb_frame


@dataclass(frozen=True)
class SubprocessOutput:
    """子进程执行结果（便于离线测试注入 mock runner）。"""

    returncode: int
    stdout: bytes
    stderr: bytes = b""


SubprocessRunner = Callable[[Sequence[str], float], SubprocessOutput]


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


def decode_adb_raw_screencap(payload: bytes) -> np.ndarray:
    """解码 Android `screencap` 原生二进制流（12 字节或 16 字节头部 + RGBA 像素）。"""
    if len(payload) < 16:
        raise CaptureError(f"ADB raw screencap 载荷过短: {len(payload)} 字节")
    width, height, fmt = struct.unpack_from("<III", payload, 0)
    if width <= 0 or height <= 0 or width > 8192 or height > 8192:
        raise CaptureError(f"ADB raw screencap 尺寸非法: {width}x{height} (fmt={fmt})")
    expected_pixels = width * height * 4
    # Android >= 8.0 带 16 字节头 (width, height, format, dataspace/pad)，旧版 12 字节头
    if len(payload) >= 16 + expected_pixels:
        offset = len(payload) - expected_pixels
        if offset not in (12, 16):
            offset = 16
    elif len(payload) >= 12 + expected_pixels:
        offset = 12
    else:
        raise CaptureError(
            f"ADB raw screencap 像素字节不足: got={len(payload)}, expected>={12 + expected_pixels}"
        )
    rgba = np.frombuffer(payload, dtype=np.uint8, count=expected_pixels, offset=offset).reshape(
        (height, width, 4)
    )
    return np.ascontiguousarray(rgba[..., :3])


class AdbCaptureBackend(CaptureBackend):
    """基于 ADB `exec-out screencap` 的兼容回退截图后端。"""

    def __init__(
        self,
        adb_path: str = "adb",
        serial: str = "127.0.0.1:7555",
        *,
        raw_mode: bool = False,
        timeout_s: float = 10.0,
        target_size: tuple[int, int] | None = None,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self.adb_path = str(adb_path)
        self.serial = str(serial)
        self.raw_mode = bool(raw_mode)
        self.timeout_s = float(timeout_s)
        self.target_size = target_size
        self._runner = runner or _default_runner
        self._connected = False
        self._last_size: tuple[int, int] = target_size or (0, 0)
        self._native_size: tuple[int, int] = (0, 0)

    @property
    def name(self) -> str:
        return "adb_screencap_raw" if self.raw_mode else "adb_screencap_png"

    def is_available(self) -> bool:
        return bool(self.adb_path and self.serial)

    def connect(self) -> None:
        res = self._runner([self.adb_path, "-s", self.serial, "get-state"], self.timeout_s)
        if res.returncode != 0:
            raise CaptureError(
                f"ADB 设备不可用 ({self.serial}): rc={res.returncode}, "
                f"err={res.stderr.decode('utf-8', errors='replace').strip()}"
            )
        self._connected = True

    def close(self) -> None:
        self._connected = False

    def get_native_size(self) -> tuple[int, int]:
        """返回设备未经 ``target_size`` 缩放的原始物理分辨率 ``(width, height)``。"""
        if self._native_size[0] > 0 and self._native_size[1] > 0:
            return self._native_size
        self.capture()
        if self._native_size[0] > 0 and self._native_size[1] > 0:
            return self._native_size
        return self.get_size()

    def get_size(self) -> tuple[int, int]:
        if self.target_size is not None:
            return self.target_size
        if self._last_size[0] > 0 and self._last_size[1] > 0:
            return self._last_size
        frame = self.capture()
        return frame.width, frame.height

    def capture(self) -> CaptureFrame:
        t0 = time.perf_counter()
        cmd = [self.adb_path, "-s", self.serial, "exec-out", "screencap"]
        if not self.raw_mode:
            cmd.append("-p")
        res = self._runner(cmd, self.timeout_s)
        if res.returncode != 0 or not res.stdout:
            raise CaptureError(
                f"ADB screencap 失败: rc={res.returncode}, bytes={len(res.stdout)}"
            )
        if self.raw_mode:
            rgb = decode_adb_raw_screencap(res.stdout)
        else:
            with Image.open(io.BytesIO(res.stdout)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        self._native_size = (int(rgb.shape[1]), int(rgb.shape[0]))
        rgb = normalize_rgb_frame(rgb, target_size=self.target_size)
        self._last_size = (int(rgb.shape[1]), int(rgb.shape[0]))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CaptureFrame(
            image=rgb,
            width=self._last_size[0],
            height=self._last_size[1],
            timestamp_ns=time.time_ns(),
            backend=self.name,
            instance_id=self.serial,
            latency_ms=latency_ms,
            metadata={"serial": self.serial},
        )
