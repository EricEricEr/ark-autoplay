"""屏幕抓取模块：MuMu `nemu_ipc`、Win32（DXGI/GDI）与 ADB screencap 三级高速截图抽象。"""

from client.capture.adb import AdbCaptureBackend, SubprocessOutput, decode_adb_raw_screencap
from client.capture.base import CaptureBackend, CaptureError, CaptureFrame, normalize_rgb_frame
from client.capture.chain import BackendHealth, FallbackCaptureChain
from client.capture.nemu_ipc import NemuCaptureBackend, NemuIpcClient, find_mumu_ipc_dll
from client.capture.win32 import GdiWin32Provider, Win32CaptureBackend, Win32WindowProvider

__all__ = [
    "AdbCaptureBackend",
    "BackendHealth",
    "CaptureBackend",
    "CaptureError",
    "CaptureFrame",
    "FallbackCaptureChain",
    "GdiWin32Provider",
    "NemuCaptureBackend",
    "NemuIpcClient",
    "SubprocessOutput",
    "Win32CaptureBackend",
    "Win32WindowProvider",
    "decode_adb_raw_screencap",
    "find_mumu_ipc_dll",
    "normalize_rgb_frame",
]
