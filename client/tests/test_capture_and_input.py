"""高速截图抽象（MuMu nemu_ipc / Win32 / ADB）与触控手势封装离线单元测试。"""

from __future__ import annotations

import ctypes
import io
import struct
from pathlib import Path

import numpy as np
import pytest
from ark_core.perception.tile_map import BattleCameraModel
from PIL import Image

from client.capture import (
    AdbCaptureBackend,
    CaptureError,
    FallbackCaptureChain,
    NemuCaptureBackend,
    NemuIpcClient,
    SubprocessOutput,
    Win32CaptureBackend,
    find_mumu_ipc_dll,
)
from client.input import (
    AdbTouchBackend,
    ArknightsTouchController,
    CoordinateMapper,
    FallbackTouchChain,
    InputError,
    NemuTouchBackend,
    normalize_direction,
)


class _FakeNemuLib:
    """模拟 MuMu `external_renderer_ipc.dll` C 接口（全离线，不连接真机）。"""

    def __init__(
        self, width: int = 1280, height: int = 720, fail_capture_once: bool = False
    ) -> None:
        self.width = width
        self.height = height
        self.fail_capture_once = fail_capture_once
        self.connected_handles: set[int] = set()
        self.next_handle = 100
        self.display_calls: list[bytes] = []
        self.touch_events: list[tuple[str, int, int, int, int]] = []
        self.key_events: list[tuple[str, int, int]] = []
        self.raise_on_move_at: int | None = None
        # 顶向下标准 RGB 参考图，将在 capture 时翻转为底向上 RGBA 写入缓冲区
        rng = np.random.default_rng(7)
        self.expected_rgb = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
        self.expected_rgb[:20, :40] = (12, 200, 240)
        self.expected_rgb[-20:, -40:] = (240, 40, 20)

    def nemu_connect(self, _path: str, _inst: int) -> int:
        self.next_handle += 1
        self.connected_handles.add(self.next_handle)
        return self.next_handle

    def nemu_disconnect(self, handle: int) -> None:
        self.connected_handles.discard(handle)

    def nemu_get_display_id(self, handle: int, pkg: bytes, _app_idx: int) -> int:
        if handle not in self.connected_handles:
            return -1
        self.display_calls.append(pkg)
        return 3 if pkg == b"com.example.game" else 0

    def nemu_capture_display(
        self,
        handle: int,
        _display_id: int,
        buf_size: int,
        w_ptr: object,
        h_ptr: object,
        buf_ptr: object,
    ) -> int:
        if handle not in self.connected_handles:
            return -1
        w_obj = w_ptr._obj  # type: ignore[attr-defined]
        h_obj = h_ptr._obj  # type: ignore[attr-defined]
        w_obj.value = self.width
        h_obj.value = self.height
        if buf_ptr is None or buf_size == 0:
            return 0
        if self.fail_capture_once:
            self.fail_capture_once = False
            return -2
        needed = self.width * self.height * 4
        if buf_size < needed:
            return -3
        rgba_bottom_up = np.empty((self.height, self.width, 4), dtype=np.uint8)
        rgba_bottom_up[..., :3] = self.expected_rgb[::-1]
        rgba_bottom_up[..., 3] = 255
        raw_bytes = rgba_bottom_up.tobytes()
        ctypes.memmove(buf_ptr, raw_bytes, needed)  # type: ignore[arg-type]
        return 0

    def nemu_input_event_finger_touch_down(
        self, handle: int, display_id: int, finger_id: int, x: int, y: int
    ) -> int:
        if handle not in self.connected_handles:
            return -1
        if self.raise_on_move_at is not None and len(self.touch_events) >= self.raise_on_move_at:
            raise RuntimeError("模拟 IPC 滑动中断")
        self.touch_events.append(("down", display_id, finger_id, x, y))
        return 0

    def nemu_input_event_finger_touch_up(self, handle: int, display_id: int, finger_id: int) -> int:
        if handle not in self.connected_handles:
            return -1
        self.touch_events.append(("up", display_id, finger_id, -1, -1))
        return 0

    def nemu_input_event_key_down(self, handle: int, display_id: int, key_code: int) -> int:
        if handle not in self.connected_handles:
            return -1
        self.key_events.append(("key_down", display_id, key_code))
        return 0

    def nemu_input_event_key_up(self, handle: int, display_id: int, key_code: int) -> int:
        if handle not in self.connected_handles:
            return -1
        self.key_events.append(("key_up", display_id, key_code))
        return 0


class _FakeWin32Provider:
    def __init__(self, width: int = 1920, height: int = 1080, *, available: bool = True) -> None:
        self._w = width
        self._h = height
        self._avail = available
        self.closed = False
        self.frame_bgra = np.zeros((height, width, 4), dtype=np.uint8)
        self.frame_bgra[..., 0] = 210  # B
        self.frame_bgra[..., 1] = 120  # G
        self.frame_bgra[..., 2] = 30   # R
        self.frame_bgra[..., 3] = 255

    @property
    def mode_name(self) -> str:
        return "win32_dxgi_mock"

    def is_available(self) -> bool:
        return self._avail

    def open_window(self, hwnd: int | None = None, title_substring: str | None = None) -> int:
        del hwnd, title_substring
        return 0x1234

    def grab_bgra(self, hwnd: int) -> np.ndarray:
        assert hwnd == 0x1234
        return self.frame_bgra

    def close(self) -> None:
        self.closed = True


def test_find_mumu_ipc_dll_candidate_order(tmp_path: Path) -> None:
    dll_12 = tmp_path / "nx_device/12.0/shell/sdk/external_renderer_ipc.dll"
    dll_12.parent.mkdir(parents=True)
    dll_12.write_bytes(b"stub")
    assert find_mumu_ipc_dll(tmp_path) == dll_12

    dll_15 = tmp_path / "nx_device/15.0/shell/sdk/external_renderer_ipc.dll"
    dll_15.parent.mkdir(parents=True)
    dll_15.write_bytes(b"stub15")
    assert find_mumu_ipc_dll(tmp_path) == dll_15


def test_nemu_ipc_capture_flips_rgba_and_recovers_on_retry(tmp_path: Path) -> None:
    fake_lib = _FakeNemuLib(width=1280, height=720, fail_capture_once=True)
    client = NemuIpcClient(
        tmp_path, instance_index=2, package_name="com.example.game", ipc_lib=fake_lib
    )
    backend = NemuCaptureBackend(client)
    backend.connect()
    frame = backend.capture()
    assert frame.width == 1280
    assert frame.height == 720
    assert frame.backend == "nemu_ipc"
    assert frame.instance_id == 2
    assert np.array_equal(frame.image, fake_lib.expected_rgb)
    # 命中真实包名后 display_id 应被缓存，避免高频抓帧反复询问 DLL
    n_calls_before = len(fake_lib.display_calls)
    _ = backend.capture()
    assert len(fake_lib.display_calls) == n_calls_before
    backend.close()
    assert not client.connected


def test_win32_and_adb_capture_backends() -> None:
    provider = _FakeWin32Provider(width=1920, height=1080)
    win_backend = Win32CaptureBackend(provider=provider, target_size=(1280, 720))
    win_backend.connect()
    w_frame = win_backend.capture()
    assert (w_frame.width, w_frame.height) == (1280, 720)
    # BGRA(210, 120, 30, 255) -> RGB(30, 120, 210)
    assert tuple(w_frame.image[10, 10]) == (30, 120, 210)

    # ADB PNG 模式
    png_buf = io.BytesIO()
    src_rgb = np.full((720, 1280, 3), (45, 90, 180), dtype=np.uint8)
    Image.fromarray(src_rgb, mode="RGB").save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    def _adb_png_runner(cmd: object, _timeout: float) -> SubprocessOutput:
        cmd_list = list(cmd)  # type: ignore[arg-type]
        if "get-state" in cmd_list:
            return SubprocessOutput(0, b"device\n")
        return SubprocessOutput(0, png_bytes)

    adb_png = AdbCaptureBackend(runner=_adb_png_runner)
    adb_png.connect()
    f_png = adb_png.capture()
    assert (f_png.width, f_png.height) == (1280, 720)
    assert tuple(f_png.image[100, 100]) == (45, 90, 180)

    # ADB raw RGBA 模式（16 字节头部）
    rgba = np.full((720, 1280, 4), (77, 144, 211, 255), dtype=np.uint8)
    raw_header = struct.pack("<IIII", 1280, 720, 1, 0)
    raw_payload = raw_header + rgba.tobytes()

    adb_raw = AdbCaptureBackend(
        raw_mode=True,
        runner=lambda _c, _t: SubprocessOutput(0, raw_payload),
    )
    f_raw = adb_raw.capture()
    assert (f_raw.width, f_raw.height) == (1280, 720)
    assert tuple(f_raw.image[50, 50]) == (77, 144, 211)


def test_fallback_capture_chain_switches_automatically() -> None:
    class _BrokenBackend:
        name = "nemu_ipc"

        def is_available(self) -> bool:
            return True

        def connect(self) -> None:
            raise CaptureError("IPC 连接失败")

        def close(self) -> None:
            pass

        def get_size(self) -> tuple[int, int]:
            return (1280, 720)

        def capture(self) -> object:
            raise CaptureError("抓帧断开")

    win_ok = Win32CaptureBackend(_FakeWin32Provider(1280, 720))
    chain = FallbackCaptureChain([_BrokenBackend(), win_ok])  # type: ignore[list-item]
    active = chain.connect()
    assert active == "win32_dxgi_mock"
    frame = chain.capture()
    assert frame.backend == "win32_dxgi_mock"
    assert chain.health["nemu_ipc"].failures == 1
    assert chain.health["win32_dxgi_mock"].successes == 1


def test_nemu_touch_always_releases_on_swipe_exception(tmp_path: Path) -> None:
    fake_lib = _FakeNemuLib()
    client = NemuIpcClient(tmp_path, ipc_lib=fake_lib)
    client.connect()
    touch = NemuTouchBackend(client, sleep_fn=lambda _s: None)

    touch.tap(300, 400)
    assert fake_lib.touch_events[0] == ("down", 0, 1, 300, 400)  # finger_id = contact + 1
    assert fake_lib.touch_events[1] == ("up", 0, 1, -1, -1)

    touch.key_press(111)  # Android ESC -> Linux KEY_ESC (1)
    assert fake_lib.key_events == [("key_down", 0, 1), ("key_up", 0, 1)]

    # 中途异常也必须执行 touch_up 抬手
    fake_lib.touch_events.clear()
    fake_lib.raise_on_move_at = 2
    with pytest.raises(RuntimeError):
        touch.swipe(100, 100, 500, 500, steps=5)
    assert fake_lib.touch_events[-1][0] == "up"


def test_adb_touch_chain_and_arknights_tactical_gestures(tmp_path: Path) -> None:
    # 先测试 FallbackTouchChain 自动从失效主通道切换到 ADB
    adb_cmds: list[list[str]] = []

    def _adb_runner(cmd: object, _t: float) -> SubprocessOutput:
        adb_cmds.append(list(cmd))  # type: ignore[arg-type]
        return SubprocessOutput(0, b"")

    fake_lib = _FakeNemuLib()
    client = NemuIpcClient(tmp_path, ipc_lib=fake_lib)
    # 未连接且 dll 不存在（传入 broken backend）触发回退
    broken_touch = NemuTouchBackend(NemuIpcClient(tmp_path / "missing"), sleep_fn=lambda _s: None)
    adb_touch = AdbTouchBackend(runner=_adb_runner, sleep_fn=lambda _s: None)
    chain = FallbackTouchChain([broken_touch, adb_touch])
    chain.tap(120, 240)
    assert chain.active_backend_name == "adb_input"
    assert adb_cmds[-1][-3:] == ["tap", "120", "240"]

    # 结合 720p -> 1080p 坐标换算与 BattleCameraModel 测试全部战术手势
    client.connect()
    nemu_touch = NemuTouchBackend(client, sleep_fn=lambda _s: None)
    mapper = CoordinateMapper(1280, 720, 1920, 1080)
    ctrl = ArknightsTouchController(nemu_touch, mapper=mapper, sleep_fn=lambda _s: None)
    cam = BattleCameraModel.default_720p(rows=8, cols=12)

    assert normalize_direction("右") == "RIGHT"
    assert normalize_direction("2") == "LEFT"
    with pytest.raises(InputError):
        normalize_direction("DIAGONAL")

    res = ctrl.deploy_operator_on_tile(slot_index=0, row=4, col=6, direction="UP", camera=cam)
    assert res["direction"] == "UP"
    tile_dev = res["tile_device"]
    dir_end_dev = res["dir_end_device"]
    assert isinstance(tile_dev, tuple) and isinstance(dir_end_dev, tuple)
    tx, ty = tile_dev
    dx_end, dy_end = dir_end_dev
    assert dx_end == tx
    assert dy_end < ty  # UP 方向在屏幕上 y 减小

    # 技能、撤退、倍速、暂停、取消部署
    ctrl.activate_skill((640.0, 360.0))
    ctrl.retreat_operator((640.0, 360.0))
    sp_pt = ctrl.toggle_speed()
    pa_pt = ctrl.toggle_pause()
    ca_pt = ctrl.cancel_deploy()
    assert sp_pt == mapper.to_device(*ctrl.layout.speed_button)
    assert pa_pt == mapper.to_device(*ctrl.layout.pause_button)
    assert ca_pt == mapper.to_device(*ctrl.layout.cancel_point)
