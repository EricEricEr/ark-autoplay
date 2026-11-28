"""capture.win32：Windows 窗口高速截图抽象（DXGI 桌面复制接口钩子 + GDI BitBlt/PrintWindow）。

支持注入 `Win32WindowProvider` 协议实现进行 100% 离线单元测试，
无需在测试环境中打开真实模拟器窗口。
"""

from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes
from typing import Protocol, runtime_checkable

import numpy as np

from client.capture.base import CaptureBackend, CaptureError, CaptureFrame, normalize_rgb_frame


@runtime_checkable
class Win32WindowProvider(Protocol):
    """Win32 帧抓取提供者接口（可由 DXGI Desktop Duplication 或 GDI BitBlt 实现）。"""

    @property
    def mode_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def open_window(self, hwnd: int | None = None, title_substring: str | None = None) -> int: ...

    def grab_bgra(self, hwnd: int) -> np.ndarray:
        """抓取目标窗口客户区 BGRA `(H, W, 4)` uint8 顶向下数组。"""
        ...

    def close(self) -> None: ...


class GdiWin32Provider(Win32WindowProvider):
    """基于 Windows `user32.dll` / `gdi32.dll` 的 GDI BitBlt / PrintWindow 截图实现。"""

    def __init__(self, *, use_print_window: bool = False) -> None:
        self.use_print_window = bool(use_print_window)
        self._hwnd: int = 0

    @property
    def mode_name(self) -> str:
        return "win32_printwindow" if self.use_print_window else "win32_gdi_bitblt"

    def is_available(self) -> bool:
        return sys.platform == "win32"

    def open_window(self, hwnd: int | None = None, title_substring: str | None = None) -> int:
        if not self.is_available():
            raise CaptureError("GdiWin32Provider 仅支持 Windows 平台")
        if hwnd is not None and hwnd > 0:
            self._hwnd = int(hwnd)
            return self._hwnd
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        found = 0
        if title_substring:
            target = title_substring.lower()
            matches: list[int] = []
            enum_cb = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

            def _cb(h: int, _lp: int) -> bool:
                if not user32.IsWindowVisible(h):
                    return True
                length = user32.GetWindowTextLengthW(h)
                if length <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(h, buf, length + 1)
                if target in buf.value.lower():
                    matches.append(int(h))
                    return False
                return True

            user32.EnumWindows(enum_cb(_cb), 0)
            if matches:
                found = matches[0]
        if found <= 0:
            raise CaptureError(f"未找到匹配的 Win32 窗口: hwnd={hwnd}, title={title_substring!r}")
        self._hwnd = found
        return self._hwnd

    def grab_bgra(self, hwnd: int) -> np.ndarray:
        if not self.is_available():
            raise CaptureError("GdiWin32Provider 仅支持 Windows 平台")
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        gdi32 = ctypes.windll.gdi32  # type: ignore[attr-defined]

        rect = wintypes.RECT()
        if not user32.GetClientRect(int(hwnd), ctypes.byref(rect)):
            raise CaptureError(f"GetClientRect 失败: hwnd={hwnd}")
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
        if width <= 0 or height <= 0:
            raise CaptureError(f"窗口客户区大小无效: {width}x{height}")

        hwnd_dc = user32.GetDC(int(hwnd))
        if not hwnd_dc:
            raise CaptureError(f"GetDC 失败: hwnd={hwnd}")
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        try:
            if self.use_print_window:
                # PW_CLIENTONLY | PW_RENDERFULLCONTENT = 0x1 | 0x2
                ok = user32.PrintWindow(int(hwnd), mem_dc, 3)
            else:
                # SRCCOPY = 0x00CC0020
                ok = gdi32.BitBlt(mem_dc, 0, 0, width, height, hwnd_dc, 0, 0, 0x00CC0020)
            if not ok:
                raise CaptureError(f"{self.mode_name} 抓图失败: hwnd={hwnd}")

            class _BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", wintypes.DWORD),
                    ("biWidth", wintypes.LONG),
                    ("biHeight", wintypes.LONG),
                    ("biPlanes", wintypes.WORD),
                    ("biBitCount", wintypes.WORD),
                    ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD),
                    ("biXPelsPerMeter", wintypes.LONG),
                    ("biYPelsPerMeter", wintypes.LONG),
                    ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD),
                ]

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = width
            bmi.biHeight = -height  # 负高度表示顶向下 DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf = (ctypes.c_uint8 * (width * height * 4))()
            lines = gdi32.GetDIBits(mem_dc, bmp, 0, height, buf, ctypes.byref(bmi), 0)
            if lines != height:
                raise CaptureError(f"GetDIBits 读取行数异常: {lines} != {height}")
            return np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4)).copy()
        finally:
            gdi32.SelectObject(mem_dc, old_obj)
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(int(hwnd), hwnd_dc)

    def close(self) -> None:
        self._hwnd = 0


class Win32CaptureBackend(CaptureBackend):
    """Win32（GDI BitBlt / DXGI 桌面复制提供者）截图后端。"""

    def __init__(
        self,
        provider: Win32WindowProvider | None = None,
        *,
        hwnd: int | None = None,
        title_substring: str | None = "MuMu",
        target_size: tuple[int, int] | None = None,
    ) -> None:
        self.provider = provider or GdiWin32Provider()
        self.hwnd = hwnd
        self.title_substring = title_substring
        self.target_size = target_size
        self._active_hwnd: int = 0
        self._last_size: tuple[int, int] = target_size or (0, 0)

    @property
    def name(self) -> str:
        return self.provider.mode_name

    def is_available(self) -> bool:
        return self.provider.is_available()

    def connect(self) -> None:
        self._active_hwnd = self.provider.open_window(
            hwnd=self.hwnd, title_substring=self.title_substring
        )

    def close(self) -> None:
        self._active_hwnd = 0
        self.provider.close()

    def get_size(self) -> tuple[int, int]:
        if self.target_size is not None:
            return self.target_size
        if self._last_size[0] > 0 and self._last_size[1] > 0:
            return self._last_size
        frame = self.capture()
        return frame.width, frame.height

    def capture(self) -> CaptureFrame:
        if self._active_hwnd <= 0:
            self.connect()
        t0 = time.perf_counter()
        bgra = self.provider.grab_bgra(self._active_hwnd)
        if bgra.ndim != 3 or bgra.shape[2] < 3:
            raise CaptureError(f"Win32 provider 返回无效帧形状: {bgra.shape}")
        # BGRA -> RGB
        rgb = np.ascontiguousarray(bgra[..., 2::-1])
        rgb = normalize_rgb_frame(rgb, target_size=self.target_size)
        self._last_size = (int(rgb.shape[1]), int(rgb.shape[0]))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CaptureFrame(
            image=rgb,
            width=self._last_size[0],
            height=self._last_size[1],
            timestamp_ns=time.time_ns(),
            backend=self.name,
            instance_id=self._active_hwnd,
            latency_ms=latency_ms,
            metadata={"hwnd": self._active_hwnd},
        )
