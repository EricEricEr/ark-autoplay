"""capture.nemu_ipc：MuMu 模拟器 `external_renderer_ipc.dll` 高速截图与底层 IPC 封装。

严格对齐 MuMu `external_renderer_ipc` C ABI：
- `nemu_connect(wchar_t* path, int inst_index) -> int`（0 为失败，非 0 为连接句柄）
- `nemu_disconnect(int handle)`
- `nemu_get_display_id(int handle, char* pkg, int app_index) -> int`
- `nemu_capture_display(handle, display_id, buf_size, *w, *h, buf) -> int`
  （返回 0 表示成功；`buf == NULL` 时仅查询宽高；像素格式为底向上 RGBA）

支持注入模拟 DLL 对象（`ipc_lib`）进行 100% 离线单元测试，不依赖真机或启动 MuMu。
"""

from __future__ import annotations

import ctypes
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from client.capture.base import CaptureBackend, CaptureError, CaptureFrame, normalize_rgb_frame

MUMU_IPC_RELATIVE_PATHS: tuple[Path, ...] = (
    Path("nx_device/15.0/shell/sdk/external_renderer_ipc.dll"),
    Path("nx_device/12.0/shell/sdk/external_renderer_ipc.dll"),
    Path("shell/sdk/external_renderer_ipc.dll"),
)


def find_mumu_ipc_dll(mumu_root: str | Path) -> Path | None:
    """在 MuMu 安装目录中按版本顺序查找 `external_renderer_ipc.dll`。"""
    root = Path(mumu_root)
    for rel in MUMU_IPC_RELATIVE_PATHS:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    return None


def _bind_ctypes_signatures(dll: Any) -> None:
    """为原生 WinDLL 绑定精确的 ctypes 参数与返回类型。"""
    if not isinstance(dll, ctypes.CDLL):
        return
    dll.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
    dll.nemu_connect.restype = ctypes.c_int
    dll.nemu_disconnect.argtypes = [ctypes.c_int]
    dll.nemu_disconnect.restype = None
    if hasattr(dll, "nemu_get_display_id"):
        dll.nemu_get_display_id.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        dll.nemu_get_display_id.restype = ctypes.c_int
    dll.nemu_capture_display.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
    ]
    dll.nemu_capture_display.restype = ctypes.c_int
    if hasattr(dll, "nemu_input_event_finger_touch_down"):
        dll.nemu_input_event_finger_touch_down.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        dll.nemu_input_event_finger_touch_down.restype = ctypes.c_int
    if hasattr(dll, "nemu_input_event_finger_touch_up"):
        dll.nemu_input_event_finger_touch_up.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        dll.nemu_input_event_finger_touch_up.restype = ctypes.c_int
    if hasattr(dll, "nemu_input_event_key_down"):
        dll.nemu_input_event_key_down.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        dll.nemu_input_event_key_down.restype = ctypes.c_int
    if hasattr(dll, "nemu_input_event_key_up"):
        dll.nemu_input_event_key_up.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        dll.nemu_input_event_key_up.restype = ctypes.c_int
    if hasattr(dll, "nemu_input_text"):
        dll.nemu_input_text.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
        dll.nemu_input_text.restype = ctypes.c_int


class NemuIpcClient:
    """MuMu `external_renderer_ipc` 线程安全客户端（同时服务高速截图与高速触控）。"""

    def __init__(
        self,
        mumu_path: str | Path,
        instance_index: int = 0,
        *,
        package_name: str = "default",
        ipc_lib: Any | None = None,
        dll_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self.mumu_path = Path(mumu_path)
        self.instance_index = int(instance_index)
        self.package_name = package_name or "default"
        self._injected_lib = ipc_lib
        self._dll_loader = dll_loader
        self._lib: Any | None = ipc_lib
        self._handle: int = 0
        self._width: int = 0
        self._height: int = 0
        self._buffer: ctypes.Array[ctypes.c_uint8] | None = None
        self._cached_display_id: int | None = None

    @property
    def connected(self) -> bool:
        return self._lib is not None and self._handle != 0

    def is_available(self) -> bool:
        if self._injected_lib is not None:
            return True
        return find_mumu_ipc_dll(self.mumu_path) is not None

    def connect(self) -> None:
        """加载 IPC DLL 并建立到指定 MuMu 实例的共享内存连接。"""
        if self.connected:
            return
        if self._lib is None:
            dll_path = find_mumu_ipc_dll(self.mumu_path)
            if dll_path is None:
                raise CaptureError(f"未找到 MuMu external_renderer_ipc.dll: {self.mumu_path}")
            if self._dll_loader is not None:
                self._lib = self._dll_loader(dll_path)
            else:
                self._lib = ctypes.WinDLL(str(dll_path))  # type: ignore[attr-defined]
        _bind_ctypes_signatures(self._lib)
        assert self._lib is not None

        handle = int(self._lib.nemu_connect(str(self.mumu_path), self.instance_index))
        if handle == 0:
            raise CaptureError(
                f"nemu_connect 失败: path={self.mumu_path}, instance={self.instance_index}"
            )
        self._handle = handle
        self._cached_display_id = None
        self._probe_display_size()

    def close(self) -> None:
        """断开 MuMu IPC 连接并释放缓冲区。"""
        if self._lib is not None and self._handle != 0:
            try:
                self._lib.nemu_disconnect(self._handle)
            finally:
                self._handle = 0
                self._cached_display_id = None
                self._buffer = None

    def get_display_id(self) -> int:
        """解析目标包名对应的 display_id（命中真实包名时缓存，fallback 时不缓存）。"""
        if self._cached_display_id is not None:
            return self._cached_display_id
        if not self.connected or self._lib is None:
            raise CaptureError("NemuIpcClient 尚未连接")
        if not hasattr(self._lib, "nemu_get_display_id"):
            return 0
        pkg = self.package_name.encode("utf-8")
        did = int(self._lib.nemu_get_display_id(self._handle, pkg, 0))
        if did >= 0:
            if self.package_name != "default":
                self._cached_display_id = did
            return did
        if self.package_name != "default":
            did = int(self._lib.nemu_get_display_id(self._handle, b"default", 0))
        return did if did >= 0 else 0

    def _probe_display_size(self) -> tuple[int, int]:
        if not self.connected or self._lib is None:
            raise CaptureError("NemuIpcClient 尚未连接")
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        did = self.get_display_id()
        rc = int(
            self._lib.nemu_capture_display(
                self._handle,
                did,
                0,
                ctypes.byref(w),
                ctypes.byref(h),
                None,
            )
        )
        if rc != 0 or w.value <= 0 or h.value <= 0:
            raise CaptureError(
                f"nemu_capture_display 探测尺寸失败: rc={rc}, size=({w.value},{h.value})"
            )
        self._width = int(w.value)
        self._height = int(h.value)
        self._ensure_buffer(self._width, self._height)
        return self._width, self._height

    def _ensure_buffer(self, width: int, height: int) -> ctypes.Array[ctypes.c_uint8]:
        needed = int(width) * int(height) * 4
        if self._buffer is None or len(self._buffer) < needed:
            self._buffer = (ctypes.c_uint8 * needed)()
        return self._buffer

    def get_size(self) -> tuple[int, int]:
        if not self.connected:
            self.connect()
        if self._width <= 0 or self._height <= 0:
            return self._probe_display_size()
        return self._width, self._height

    def capture_rgb(self) -> np.ndarray:
        """通过共享内存抓帧，将底向上 RGBA 转为标准顶向下 RGB `(H, W, 3)`。"""
        if not self.connected or self._lib is None:
            self.connect()
        assert self._lib is not None

        did = self.get_display_id()
        w = ctypes.c_int(self._width)
        h = ctypes.c_int(self._height)
        buf = self._ensure_buffer(max(self._width, 1), max(self._height, 1))
        rc = int(
            self._lib.nemu_capture_display(
                self._handle,
                did,
                len(buf),
                ctypes.byref(w),
                ctypes.byref(h),
                ctypes.cast(buf, ctypes.c_void_p),
            )
        )
        if rc != 0:
            # 尺寸变化或 display 失效时重新探测一次
            self._cached_display_id = None
            nw, nh = self._probe_display_size()
            did = self.get_display_id()
            w = ctypes.c_int(nw)
            h = ctypes.c_int(nh)
            buf = self._ensure_buffer(nw, nh)
            rc = int(
                self._lib.nemu_capture_display(
                    self._handle,
                    did,
                    len(buf),
                    ctypes.byref(w),
                    ctypes.byref(h),
                    ctypes.cast(buf, ctypes.c_void_p),
                )
            )
            if rc != 0:
                raise CaptureError(f"nemu_capture_display 截图失败: rc={rc}")

        width = int(w.value)
        height = int(h.value)
        self._width, self._height = width, height
        raw = np.frombuffer(buf, dtype=np.uint8, count=width * height * 4).reshape(
            (height, width, 4)
        )
        # MuMu external_renderer_ipc 输出为 OpenGL 底向上 RGBA，需上下翻转并剥离 Alpha
        rgb_top_down = np.ascontiguousarray(raw[::-1, :, :3])
        return rgb_top_down

    def touch_down(self, contact: int, x: int, y: int) -> bool:
        """发送触点按下/移动事件（`contact` 从 0 起，内部转为 MuMu `finger_id = contact + 1`）。"""
        if not self.connected or self._lib is None:
            raise CaptureError("NemuIpcClient 尚未连接")
        if not hasattr(self._lib, "nemu_input_event_finger_touch_down"):
            raise CaptureError("当前 MuMu IPC 库不支持 finger_touch_down")
        did = self.get_display_id()
        rc = int(
            self._lib.nemu_input_event_finger_touch_down(
                self._handle, did, int(contact) + 1, int(x), int(y)
            )
        )
        return rc == 0

    def touch_up(self, contact: int) -> bool:
        """发送触点抬起事件。"""
        if not self.connected or self._lib is None:
            raise CaptureError("NemuIpcClient 尚未连接")
        if not hasattr(self._lib, "nemu_input_event_finger_touch_up"):
            raise CaptureError("当前 MuMu IPC 库不支持 finger_touch_up")
        did = self.get_display_id()
        rc = int(self._lib.nemu_input_event_finger_touch_up(self._handle, did, int(contact) + 1))
        return rc == 0

    def key_down(self, linux_keycode: int) -> bool:
        if not self.connected or self._lib is None:
            raise CaptureError("NemuIpcClient 尚未连接")
        if not hasattr(self._lib, "nemu_input_event_key_down"):
            return False
        did = self.get_display_id()
        return int(self._lib.nemu_input_event_key_down(self._handle, did, int(linux_keycode))) == 0

    def key_up(self, linux_keycode: int) -> bool:
        if not self.connected or self._lib is None:
            raise CaptureError("NemuIpcClient 尚未连接")
        if not hasattr(self._lib, "nemu_input_event_key_up"):
            return False
        did = self.get_display_id()
        return int(self._lib.nemu_input_event_key_up(self._handle, did, int(linux_keycode))) == 0


class NemuCaptureBackend(CaptureBackend):
    """基于 `NemuIpcClient` 的高速共享内存截图后端。"""

    def __init__(
        self,
        client: NemuIpcClient,
        *,
        target_size: tuple[int, int] | None = None,
    ) -> None:
        self.client = client
        self.target_size = target_size

    @property
    def name(self) -> str:
        return "nemu_ipc"

    def is_available(self) -> bool:
        return self.client.is_available()

    def connect(self) -> None:
        self.client.connect()

    def close(self) -> None:
        self.client.close()

    def get_native_size(self) -> tuple[int, int]:
        """返回模拟器渲染层未经 ``target_size`` 缩放的物理分辨率 ``(width, height)``。"""
        return self.client.get_size()

    def get_size(self) -> tuple[int, int]:
        if self.target_size is not None:
            return self.target_size
        return self.client.get_size()

    def capture(self) -> CaptureFrame:
        t0 = time.perf_counter()
        rgb = self.client.capture_rgb()
        rgb = normalize_rgb_frame(rgb, target_size=self.target_size)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CaptureFrame(
            image=rgb,
            width=int(rgb.shape[1]),
            height=int(rgb.shape[0]),
            timestamp_ns=time.time_ns(),
            backend=self.name,
            instance_id=self.client.instance_index,
            latency_ms=latency_ms,
            metadata={"display_id": self.client.get_display_id()},
        )
