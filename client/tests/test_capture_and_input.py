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
        self.frame_bgra[..., 2] = 30  # R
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


def test_deploy_operator_pure_with_pause_calibration_and_diamond_tracking(
    tmp_path: Path,
) -> None:
    from ark_core.perception import TilePosLevel, TilePosProjector

    from client.input import clamp_direction_swipe_720p

    class _SpyTouchBackend:
        def __init__(self) -> None:
            self.events: list[tuple[str, tuple[int, ...]]] = []

        @property
        def name(self) -> str:
            return "spy_touch"

        def is_available(self) -> bool:
            return True

        def touch_down(self, contact: int, x: int, y: int) -> None:
            self.events.append(("down", (contact, x, y)))

        def touch_move(self, contact: int, x: int, y: int) -> None:
            self.events.append(("move", (contact, x, y)))

        def touch_up(self, contact: int) -> None:
            self.events.append(("up", (contact,)))

        def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
            del hold_ms
            self.events.append(("tap", (x, y)))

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
            del duration_ms, steps, hold_end_ms
            self.events.append(("swipe", (x1, y1, x2, y2)))

        def key_press(self, android_keycode: int) -> None:
            self.events.append(("key", (android_keycode,)))

    tiles = [
        [{"heightType": 0, "buildableType": 1, "tileKey": "tile_road"} for _ in range(11)]
        for _ in range(8)
    ]
    tiles[5][7] = {"heightType": 1, "buildableType": 2, "tileKey": "tile_wall"}
    lvl = TilePosLevel.from_dict(
        {
            "stageId": "main_01-12",
            "code": "1-12",
            "levelId": "obt/main/level_main_01-12",
            "name": "1-12",
            "height": 8,
            "width": 11,
            "view": [
                [0.0, -5.6, -8.92],
                [0.7989417447890186, -6.1, -9.784485156868895],
            ],
            "tiles": tiles,
        }
    )
    proj = TilePosProjector(lvl)
    mapper = CoordinateMapper(1280, 720, 1920, 1080)
    spy = _SpyTouchBackend()
    ctrl = ArknightsTouchController(spy, mapper=mapper, sleep_fn=lambda _s: None)

    # 模拟 1080p 抓帧：面板弹出后朝向菱形向右平移 +220px@1080p
    exp_x_1080, exp_y_1080 = proj.scale_to_resolution(1920, 1080).tile_to_pixel(
        5, 7, side=True, calibrate_highland_drop=True
    )
    shifted_cx = int(round(exp_x_1080 + 220))
    shifted_cy = int(round(exp_y_1080))
    diamond_frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    # 中心暗圆盘 + 四向白箭头
    yy, xx = np.mgrid[shifted_cy - 55 : shifted_cy + 55, shifted_cx - 55 : shifted_cx + 55]
    ring = ((xx - shifted_cx) ** 2 + (yy - shifted_cy) ** 2) <= 45**2
    diamond_frame[shifted_cy - 55 : shifted_cy + 55, shifted_cx - 55 : shifted_cx + 55][ring] = (
        25,
        25,
        30,
    )
    for ax, ay in (
        (shifted_cx, shifted_cy - 108),
        (shifted_cx, shifted_cy + 108),
        (shifted_cx - 108, shifted_cy),
        (shifted_cx + 108, shifted_cy),
    ):
        diamond_frame[ay - 16 : ay + 16, ax - 16 : ax + 16] = (245, 245, 245)

    res = ctrl.deploy_operator_pure(
        slot_index=0,
        row=5,
        col=7,
        direction="LEFT",
        projector=proj,
        capture_fn=lambda: diamond_frame,
    )
    assert res["diamond_detected"] is True
    assert res["diamond_source"] == "direction_wheel"
    assert res["paused_toggled"] is True

    # 1. 严格事件序列：暂停 tap -> 一段高台校准 swipe -> 二段真菱形中心 swipe -> 恢复暂停 tap
    assert [e[0] for e in spy.events] == ["tap", "swipe", "swipe", "tap"]
    pause_dev = mapper.to_device(*ctrl.layout.pause_button)
    assert spy.events[0][1] == pause_dev
    assert spy.events[3][1] == pause_dev
    # 一段终点为校准后高台像素
    _, _, s1_end_x, s1_end_y = spy.events[1][1]
    assert s1_end_x == pytest.approx(exp_x_1080, abs=2.0)
    assert s1_end_y == pytest.approx(exp_y_1080, abs=2.0)
    # 二段起点必须跟随视觉检测到的 +220px 真菱形中心，而非旧 tile_xy
    s2_start_x, s2_start_y, _, _ = spy.events[2][1]
    assert abs(s2_start_x - shifted_cx) < 12
    assert abs(s2_start_y - shifted_cy) < 12
    assert abs(s2_start_x - s1_end_x) > 150

    # 2. 边界内推补偿（col=0 向左滑 / row=0 向上滑，终点绝不越界）
    s_l, e_l = clamp_direction_swipe_720p((30.0, 360.0), "LEFT", distance_px=260.0)
    assert s_l[0] > 30.0 and e_l[0] >= 12.0
    s_u, e_u = clamp_direction_swipe_720p((640.0, 20.0), "UP", distance_px=260.0)
    assert s_u[1] > 20.0 and e_u[1] >= 12.0

    # 3. 异常时 finally 仍保障触控抬手与暂停恢复
    fake_lib = _FakeNemuLib(width=1920, height=1080)
    client = NemuIpcClient(tmp_path, ipc_lib=fake_lib)
    client.connect()
    nemu_touch = NemuTouchBackend(client, sleep_fn=lambda _s: None)
    ctrl_err = ArknightsTouchController(nemu_touch, mapper=mapper, sleep_fn=lambda _s: None)

    def _boom_capture():
        raise RuntimeError("抓帧中断")

    with pytest.raises(RuntimeError, match="抓帧中断"):
        ctrl_err.deploy_operator_pure(
            slot_index=0,
            row=5,
            col=7,
            direction="RIGHT",
            projector=proj,
            capture_fn=_boom_capture,
        )
    # 末尾必须存在触控抬手与恢复暂停点击（最后一次 tap 的 down -> up）
    assert fake_lib.touch_events[-1][0] == "up"
    tap_downs = [e for e in fake_lib.touch_events if e[0] == "down" and (e[3], e[4]) == pause_dev]
    assert len(tap_downs) == 2


def test_deploy_operator_pure_handles_none_and_degenerate_frames() -> None:
    """capture_fn 返回 None 或退化数组时不抛 ValueError，安全触发 cancel_deploy 并恢复暂停。"""

    class _SpyTouchBackend:
        def __init__(self) -> None:
            self.events: list[tuple[str, tuple[int, ...]]] = []

        @property
        def name(self) -> str:
            return "spy_touch"

        def is_available(self) -> bool:
            return True

        def touch_down(self, contact: int, x: int, y: int) -> None:
            self.events.append(("down", (contact, x, y)))

        def touch_move(self, contact: int, x: int, y: int) -> None:
            self.events.append(("move", (contact, x, y)))

        def touch_up(self, contact: int) -> None:
            self.events.append(("up", (contact,)))

        def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
            del hold_ms
            self.events.append(("tap", (x, y)))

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
            del duration_ms, steps, hold_end_ms
            self.events.append(("swipe", (x1, y1, x2, y2)))

        def key_press(self, android_keycode: int) -> None:
            self.events.append(("key", (android_keycode,)))

    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    mapper = CoordinateMapper(1280, 720, 1280, 720)
    pause_dev = mapper.to_device(1205, 52)
    cancel_dev = mapper.to_device(80, 120)

    for bad_frame in (None, np.zeros((10,), dtype=np.uint8)):
        spy = _SpyTouchBackend()
        ctrl = ArknightsTouchController(spy, mapper=mapper, sleep_fn=lambda _s: None)
        res = ctrl.deploy_operator_pure(
            slot_index=0,
            row=4,
            col=6,
            direction="RIGHT",
            projector=cam,
            capture_fn=lambda bf=bad_frame: bf,
            abort_if_diamond_missing=True,
        )
        assert res["aborted"] is True
        assert res["diamond_detected"] is False
        assert res["diamond_source"] == "missing_aborted"
        assert [e[0] for e in spy.events] == ["tap", "swipe", "tap", "tap"]
        assert spy.events[0] == ("tap", pause_dev)
        assert spy.events[2] == ("tap", cancel_dev)
        assert spy.events[3] == ("tap", pause_dev)

    # abort_if_diamond_missing=False 时退回先验二段朝向并正常恢复暂停
    spy_fb = _SpyTouchBackend()
    ctrl_fb = ArknightsTouchController(spy_fb, mapper=mapper, sleep_fn=lambda _s: None)
    res_fb = ctrl_fb.deploy_operator_pure(
        slot_index=0,
        row=4,
        col=6,
        direction="RIGHT",
        projector=cam,
        capture_fn=lambda: None,
        abort_if_diamond_missing=False,
    )
    assert res_fb.get("aborted") is None
    assert res_fb["diamond_detected"] is False
    assert res_fb["diamond_source"] == "fallback_prior"
    assert [e[0] for e in spy_fb.events] == ["tap", "swipe", "swipe", "tap"]


def test_deploy_operator_pure_choose_facing_false_and_overflow_hand_layout() -> None:
    """无朝向道具 choose_facing=False 直投免二段滑且不触发取消；>12 卡槽自适应不重叠。"""

    class _SpyTouch:
        def __init__(self) -> None:
            self.events: list[tuple[str, tuple[int, ...]]] = []

        @property
        def name(self) -> str:
            return "spy"

        def is_available(self) -> bool:
            return True

        def touch_down(self, contact: int, x: int, y: int) -> None:
            self.events.append(("down", (contact, x, y)))

        def touch_move(self, contact: int, x: int, y: int) -> None:
            self.events.append(("move", (contact, x, y)))

        def touch_up(self, contact: int) -> None:
            self.events.append(("up", (contact,)))

        def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
            del hold_ms
            self.events.append(("tap", (x, y)))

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
            del duration_ms, steps, hold_end_ms
            self.events.append(("swipe", (x1, y1, x2, y2)))

        def key_press(self, android_keycode: int) -> None:
            self.events.append(("key", (android_keycode,)))

    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    mapper = CoordinateMapper(1280, 720, 1280, 720)
    spy = _SpyTouch()
    ctrl = ArknightsTouchController(spy, mapper=mapper, sleep_fn=lambda _s: None)

    cap_called = {"n": 0}

    def _cap() -> np.ndarray:
        cap_called["n"] += 1
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    res = ctrl.deploy_operator_pure(
        slot_index=0,
        row=3,
        col=5,
        direction=None,
        projector=cam,
        choose_facing=False,
        capture_fn=_cap,
        abort_if_diamond_missing=True,
    )
    assert res.get("aborted") is None
    assert res["choose_facing"] is False
    assert res["diamond_source"] == "skipped_no_facing"
    assert cap_called["n"] == 0
    assert [e[0] for e in spy.events] == ["tap", "swipe", "tap"]
    pause_dev = mapper.to_device(*ctrl.layout.pause_button)
    assert spy.events[0][1] == pause_dev
    assert spy.events[2][1] == pause_dev

    # 14 张混排手牌槽位中心严格从右向左单调递减，左端不重叠挤在 x=56
    xs_14 = [ctrl.layout.card_center(i, total_hand_cards=14)[0] for i in range(14)]
    assert all(xs_14[i] > xs_14[i + 1] for i in range(13))
    assert xs_14[-1] >= 56


def test_deploy_operator_pure_120ms_diamond_retry_recovers_delayed_render() -> None:
    """首帧菱形尚未渲染完（返回暗帧）、120ms 重采第 2 帧出现白菱形外框时成功防丢拍部署。"""
    from PIL import ImageDraw

    class _SpyTouch:
        def __init__(self) -> None:
            self.events: list[tuple[str, tuple[int, ...]]] = []

        @property
        def name(self) -> str:
            return "spy"

        def is_available(self) -> bool:
            return True

        def touch_down(self, contact: int, x: int, y: int) -> None:
            self.events.append(("down", (contact, x, y)))

        def touch_move(self, contact: int, x: int, y: int) -> None:
            self.events.append(("move", (contact, x, y)))

        def touch_up(self, contact: int) -> None:
            self.events.append(("up", (contact,)))

        def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
            del hold_ms
            self.events.append(("tap", (x, y)))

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
            del duration_ms, steps, hold_end_ms
            self.events.append(("swipe", (x1, y1, x2, y2)))

        def key_press(self, android_keycode: int) -> None:
            self.events.append(("key", (android_keycode,)))

    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    tx_720, ty_720 = cam.tile_to_pixel(4, 6)
    dcx = int(round(tx_720 * 1.5 + 90.0))
    dcy = int(round(ty_720 * 1.5))

    unrendered_1080 = np.full((1080, 1920, 3), 68, dtype=np.uint8)
    pil_rendered = Image.fromarray(unrendered_1080.copy(), mode="RGB")
    draw_r = ImageDraw.Draw(pil_rendered)
    draw_r.ellipse(
        [dcx - 52, dcy - 52, dcx + 52, dcy + 52], fill=(108, 114, 126)
    )
    pts = [(dcx, dcy - 110), (dcx + 140, dcy), (dcx, dcy + 110), (dcx - 140, dcy)]
    draw_r.line([*pts, pts[0]], fill=(248, 248, 250), width=8)
    rendered_1080 = np.asarray(pil_rendered, dtype=np.uint8)

    sleeps_ms: list[int] = []
    spy = _SpyTouch()
    mapper = CoordinateMapper(1280, 720, 1920, 1080)
    ctrl = ArknightsTouchController(
        spy,
        mapper=mapper,
        sleep_fn=lambda s: sleeps_ms.append(int(round(s * 1000.0))),
    )

    seq = [unrendered_1080, rendered_1080]
    calls = {"n": 0}

    def _cap() -> np.ndarray:
        idx = min(calls["n"], len(seq) - 1)
        calls["n"] += 1
        return seq[idx]

    res = ctrl.deploy_operator_pure(
        slot_index=0,
        row=4,
        col=6,
        direction="RIGHT",
        projector=cam,
        capture_fn=_cap,
        abort_if_diamond_missing=True,
    )
    assert calls["n"] == 2
    assert res.get("aborted") is None
    assert res["diamond_detected"] is True
    assert res["diamond_source"] == "pause_white_diamond"
    assert res["diamond_attempts"] == 2
    # 默认时序核验：pause_settle=90ms, settle=180ms, retry=120ms, post_deploy=100ms
    assert sleeps_ms == [90, 180, 120, 100]
    assert [e[0] for e in spy.events] == ["tap", "swipe", "swipe", "tap"]
