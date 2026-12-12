"""PurePythonActionChannel 离线单测（零 MAA 依赖、高台校准与朝向菱形定位）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ark_core.perception import BattleCameraModel, TilePosLevel, TilePosProjector
from client.input import ArknightsTouchController, CoordinateMapper

from bridge.loop_runner import HEARTBEAT_ACTION, make_channel
from bridge.pure_action_channel import (
    PurePythonActionChannel,
    compute_hand_slot_center_720p,
    compute_hand_slot_rect_720p,
    parse_resolution_value,
)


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


def _make_projector_1_12() -> TilePosProjector:
    tiles = [
        [
            {"heightType": 0, "buildableType": 1, "tileKey": "tile_road"}
            for _ in range(11)
        ]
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
    return TilePosProjector(lvl)


def _make_shifted_wheel_frame(cx: int, cy: int) -> np.ndarray:
    frame = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    yy, xx = np.mgrid[cy - 55 : cy + 55, cx - 55 : cx + 55]
    ring = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 45**2
    frame[cy - 55 : cy + 55, cx - 55 : cx + 55][ring] = (20, 20, 25)
    for ax, ay in ((cx, cy - 108), (cx, cy + 108), (cx - 108, cy), (cx + 108, cy)):
        frame[ay - 16 : ay + 16, ax - 16 : ax + 16] = (245, 245, 245)
    return frame


def test_pure_channel_deploy_with_camera_shift_and_highland_and_fail_rollback() -> None:
    # 1. 官方客户端包名必须被严格拒绝
    with pytest.raises(ValueError, match="com.hypergryph.arknights"):
        PurePythonActionChannel("0-1", package_name="com.hypergryph.arknights")

    proj = _make_projector_1_12()
    spy = _SpyTouchBackend()
    mapper = CoordinateMapper(1280, 720, 1920, 1080)
    ctrl = ArknightsTouchController(spy, mapper=mapper, sleep_fn=lambda _s: None)

    exp_x, exp_y = proj.scale_to_resolution(1920, 1080).tile_to_pixel(
        5, 7, side=True, calibrate_highland_drop=True
    )
    shifted_cx = int(round(exp_x + 210))
    shifted_cy = int(round(exp_y))
    good_frame = _make_shifted_wheel_frame(shifted_cx, shifted_cy)
    dark_frame = np.full((1080, 1920, 3), 25, dtype=np.uint8)
    frames = [good_frame, dark_frame]
    cap_idx = {"i": 0}

    def _capture() -> np.ndarray:
        idx = min(cap_idx["i"], len(frames) - 1)
        cap_idx["i"] += 1
        return frames[idx]

    ch = make_channel(
        "pure_touch",
        None,  # type: ignore[arg-type]
        "1-12",
        15.0,
        10.0,
        controller=ctrl,
        projector=proj,
        screencap_fn=_capture,
        device_width=1920,
        device_height=1080,
    )
    assert isinstance(ch, PurePythonActionChannel)
    assert ch.open_stage() == 1
    assert ch.push_actions([dict(HEARTBEAT_ACTION)]) is True

    ch.update_context(
        {
            "hand": [
                {"name": "克洛丝", "index": 0, "available": True},
                {"name": "芬", "index": 1, "available": True},
            ],
            "deployed": [],
            "in_speedup": False,
        }
    )

    # 2. 面板平移后按视觉真中心发起二段滑动
    ok = ch.push_actions(
        [{"type": "Deploy", "name": "克洛丝", "location": [7, 5], "direction": "Left"}]
    )
    assert ok is True
    assert [e[0] for e in spy.events] == ["tap", "swipe", "swipe", "tap"]
    _, _, s1_end_x, s1_end_y = spy.events[1][1]
    assert abs(s1_end_x - exp_x) < 2.0
    assert abs(s1_end_y - exp_y) < 2.0
    s2_start_x, s2_start_y, _, _ = spy.events[2][1]
    assert abs(s2_start_x - shifted_cx) < 12
    assert abs(s2_start_y - shifted_cy) < 12

    # 3. 未检出朝向菱形时安全取消部署并返回 False（不写入台账）
    spy.events.clear()
    fail_ok = ch.push_actions(
        [{"type": "Deploy", "name": "芬", "location": [7, 5], "direction": "Right"}]
    )
    assert fail_ok is False
    # 暂停 -> 一段拖拽 -> cancel_deploy -> 恢复暂停（无二段朝向滑动）
    assert [e[0] for e in spy.events] == ["tap", "swipe", "tap", "tap"]
    cancel_dev = mapper.to_device(*ctrl.layout.cancel_point)
    assert spy.events[2][1] == cancel_dev

    # 4. 其他纯 Python 战术动作（含 Skill / Retreat 二段固定投影按钮精确命中）
    spy.events.clear()
    assert (
        ch.push_actions([{"type": "Skill", "name": "克洛丝", "location": [7, 5]}])
        is True
    )
    assert ch.push_actions([{"type": "SpeedUp"}]) is True
    assert (
        ch.push_actions([{"type": "Retreat", "name": "克洛丝", "location": [7, 5]}])
        is True
    )
    assert len(spy.events) == 5
    proj_1080 = proj.scale_to_resolution(1920, 1080)
    exp_skill_xy = proj_1080.skill_button_pixel()
    exp_retreat_xy = proj_1080.retreat_button_pixel()
    assert abs(spy.events[1][1][0] - exp_skill_xy[0]) < 2.0
    assert abs(spy.events[1][1][1] - exp_skill_xy[1]) < 2.0
    assert abs(spy.events[4][1][0] - exp_retreat_xy[0]) < 2.0
    assert abs(spy.events[4][1][1] - exp_retreat_xy[1]) < 2.0

    # 5. 全程零 asst/MAA 导入
    assert "asst" not in sys.modules
    assert "MaaCore" not in sys.modules


def test_pure_channel_package_suffix_block_and_cfg_fallback_and_adaptive_res(
    tmp_path: Path,
) -> None:
    """验证组件后缀包名拦截、driver._cfg 自动回退与首次抓帧自适应分辨率。"""
    # 1. 带 Activity 组件后缀、冒号进程后缀与子包名的官方包必须拦截；非官方包放行
    for bad_pkg in (
        "com.hypergryph.arknights/com.u8.sdk.U8UnityContext",
        " COM.HYPERGRYPH.ARKNIGHTS/MainActivity ",
        "com.hypergryph.arknights.sub",
        "com.hypergryph.arknights:remote",
        "com.hypergryph.arknights:remote/MainActivity",
    ):
        with pytest.raises(ValueError, match="com.hypergryph.arknights"):
            PurePythonActionChannel("1-12", package_name=bad_pkg)
    PurePythonActionChannel("1-12", package_name="com.hypergryph.arknights_local")
    PurePythonActionChannel(
        "1-12", package_name="com.hypergryph.arknights_local:remote"
    )

    # 2. 从 driver._cfg (maa_dir) 自动解析 TilePosProjector 与设备分辨率
    maa_dir = tmp_path / "maa_res"
    tile_dir = maa_dir / "resource" / "Arknights-Tile-Pos"
    tile_dir.mkdir(parents=True)
    lvl_dict = {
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
        "tiles": [
            [
                {"heightType": 0, "buildableType": 1, "tileKey": "tile_road"}
                for _ in range(11)
            ]
            for _ in range(8)
        ],
    }
    (tile_dir / "main_01-12-obt-main-level_main_01-12.json").write_text(
        json.dumps(lvl_dict), encoding="utf-8"
    )

    class _FakeCfgDriver:
        def __init__(self, cfg: dict) -> None:
            self._cfg = cfg
            self.ops: list[tuple[str, tuple[int, ...]]] = []

        def tap(self, x: int, y: int) -> None:
            self.ops.append(("tap", (x, y)))

        def swipe(
            self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 240
        ) -> None:
            del duration_ms
            self.ops.append(("swipe", (x1, y1, x2, y2)))

    drv = _FakeCfgDriver(
        {
            "maa_dir": str(maa_dir),
            "package_name": "com.example.local",
            "device_width": 1920,
            "device_height": 1080,
        }
    )
    ch = make_channel("pure_touch", drv, "1-12", 10.0, 10.0)  # type: ignore[arg-type]
    assert isinstance(ch, PurePythonActionChannel)
    proj = ch._ensure_projector()
    assert isinstance(proj, TilePosProjector)
    assert proj.level.stage_id == "main_01-12"

    # Skill / Retreat 在 1-12 1080p 精准命中侧视固定投影按钮
    assert (
        ch.push_actions([{"type": "Skill", "name": "Narantuya", "location": [2, 5]}])
        is True
    )
    assert (
        ch.push_actions([{"type": "Retreat", "name": "Narantuya", "location": [2, 5]}])
        is True
    )
    proj_1080 = proj.scale_to_resolution(1920, 1080)
    exp_skill = proj_1080.skill_button_pixel()
    exp_retreat = proj_1080.retreat_button_pixel()
    assert abs(drv.ops[1][1][0] - exp_skill[0]) < 2.0
    assert abs(drv.ops[1][1][1] - exp_skill[1]) < 2.0
    assert abs(drv.ops[3][1][0] - exp_retreat[0]) < 2.0
    assert abs(drv.ops[3][1][1] - exp_retreat[1]) < 2.0

    # 3. 未传分辨率时，首次抓帧自动自适应为 1280x720（而非死锁 1920x1080）
    drv_720 = _FakeCfgDriver({"maa_dir": str(maa_dir)})
    proj_720 = _make_projector_1_12().scale_to_resolution(1280, 720)
    exp_720_x, exp_720_y = proj_720.tile_to_pixel(
        5, 7, side=True, calibrate_highland_drop=True
    )
    wheel_720 = np.full((720, 1280, 3), 38, dtype=np.uint8)
    cx, cy = int(round(exp_720_x)), int(round(exp_720_y))
    yy, xx = np.mgrid[cy - 40 : cy + 40, cx - 40 : cx + 40]
    wheel_720[cy - 40 : cy + 40, cx - 40 : cx + 40][
        ((xx - cx) ** 2 + (yy - cy) ** 2) <= 32**2
    ] = (20, 20, 25)
    for ax, ay in ((cx, cy - 72), (cx, cy + 72), (cx - 72, cy), (cx + 72, cy)):
        wheel_720[ay - 12 : ay + 12, ax - 12 : ax + 12] = (245, 245, 245)

    ch_720 = PurePythonActionChannel(
        "1-12",
        driver=drv_720,
        screencap_fn=lambda: wheel_720,
        use_pause_for_deploy=False,
    )
    ch_720.update_context({"hand": [{"name": "克洛丝", "index": 0}], "deployed": []})
    assert (
        ch_720.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "克洛丝",
                    "location": [7, 5],
                    "direction": "Left",
                }
            ]
        )
        is True
    )
    assert ch_720._device_width == 1280 and ch_720._device_height == 720
    # 抓帧后二段朝向滑动与后续 Skill 均在 1280x720 坐标内（未按 1.5x 放大）
    _, _, dir_end_x, dir_end_y = drv_720.ops[1][1]
    assert 0 <= dir_end_x < 1280 and 0 <= dir_end_y < 720
    drv_720.ops.clear()
    assert ch_720.push_actions([{"type": "Skill", "name": "克洛丝"}]) is True
    exp_720_skill = proj_720.skill_button_pixel()
    assert abs(drv_720.ops[1][1][0] - exp_720_skill[0]) < 2.0
    assert abs(drv_720.ops[1][1][1] - exp_720_skill[1]) < 2.0

    # 4. 仅有 BattleCameraModel（无 skill_button_pixel）时安全回退旧偏移点击
    spy_cam = _SpyTouchBackend()
    ctrl_cam = ArknightsTouchController(
        spy_cam, mapper=CoordinateMapper(1280, 720, 1280, 720), sleep_fn=lambda _s: None
    )
    cam = BattleCameraModel.default_720p(rows=8, cols=11)
    ch_cam = PurePythonActionChannel(
        "1-12",
        controller=ctrl_cam,
        projector=cam,
        device_width=1280,
        device_height=720,
    )
    assert (
        ch_cam.push_actions([{"type": "Skill", "name": "X", "location": [2, 5]}])
        is True
    )
    tx, ty = cam.tile_to_pixel(5, 2)
    assert spy_cam.events[1] == (
        "tap",
        (
            int(round(tx + ctrl_cam.layout.skill_offset_xy[0])),
            int(round(ty + ctrl_cam.layout.skill_offset_xy[1])),
        ),
    )


def test_pure_channel_resolution_cfg_and_720p_first_tick_no_split() -> None:
    """验证标准 resolution 配置解析、720p 首拍不分裂与 SpeedUp/Skill 自适应。"""
    # 1. 标准 YAML resolution 字段（dict / 字符串 / 序列）与非法值校验
    for res_val in (
        {"width": 1280, "height": 720},
        "1280x720",
        "1280×720",
        "1280*720",
        [1280, 720],
        (1280, 720),
    ):
        drv_cfg = type("D", (), {"_cfg": {"resolution": res_val}})()
        ch_cfg = make_channel("pure_touch", drv_cfg, "1-12", 10.0, 10.0)  # type: ignore[arg-type]
        assert isinstance(ch_cfg, PurePythonActionChannel)
        assert (ch_cfg._device_width, ch_cfg._device_height) == (1280, 720)
        assert ch_cfg._resolution_explicit is True

    for bad_res in (
        {"width": True, "height": 720},
        {"width": 0, "height": 720},
        "1280xabc",
        "-1280x720",
        [1280],
        [True, 720],
    ):
        drv_bad = type("D", (), {"_cfg": {"resolution": bad_res}})()
        ch_bad = make_channel("pure_touch", drv_bad, "1-12", 10.0, 10.0)  # type: ignore[arg-type]
        assert isinstance(ch_bad, PurePythonActionChannel)
        assert ch_bad._resolution_explicit is False
        assert (ch_bad._device_width, ch_bad._device_height) == (1920, 1080)

    # 2. adapt_resolution_from_frame 幂等性
    f720_plain = np.zeros((720, 1280, 3), dtype=np.uint8)
    f1080_plain = np.zeros((1080, 1920, 3), dtype=np.uint8)
    ch_idem = PurePythonActionChannel("1-12")
    assert ch_idem.adapt_resolution_from_frame(f720_plain) is True
    assert (ch_idem._device_width, ch_idem._device_height) == (1280, 720)
    assert ch_idem._resolution_adapted is True
    assert ch_idem._resolution_explicit is False
    assert ch_idem.adapt_resolution_from_frame(f1080_plain) is False
    assert (ch_idem._device_width, ch_idem._device_height) == (1280, 720)

    # 3. 无显式分辨率的 720p 设备首拍 Deploy（含暂停）全 4 步统一 1280x720 对称不分裂
    class _Drv720:
        def __init__(self, frame: np.ndarray) -> None:
            self._cfg: dict[str, object] = {}
            self._frame = frame
            self.ops: list[tuple[str, tuple[int, ...]]] = []
            self.cap_calls = 0

        def tap(self, x: int, y: int) -> None:
            self.ops.append(("tap", (x, y)))

        def swipe(
            self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 240
        ) -> None:
            del duration_ms
            self.ops.append(("swipe", (x1, y1, x2, y2)))

        def screencap(self) -> np.ndarray:
            self.cap_calls += 1
            return self._frame

    proj = _make_projector_1_12()
    proj_720 = proj.scale_to_resolution(1280, 720)
    exp_x, exp_y = proj_720.tile_to_pixel(5, 7, side=True, calibrate_highland_drop=True)
    cx, cy = int(round(exp_x)), int(round(exp_y))
    wheel_720 = np.full((720, 1280, 3), 38, dtype=np.uint8)
    yy, xx = np.mgrid[cy - 40 : cy + 40, cx - 40 : cx + 40]
    wheel_720[cy - 40 : cy + 40, cx - 40 : cx + 40][
        ((xx - cx) ** 2 + (yy - cy) ** 2) <= 32**2
    ] = (20, 20, 25)
    for ax, ay in ((cx, cy - 72), (cx, cy + 72), (cx - 72, cy), (cx + 72, cy)):
        wheel_720[ay - 12 : ay + 12, ax - 12 : ax + 12] = (245, 245, 245)

    drv_deploy = _Drv720(wheel_720)
    ch_deploy = make_channel(
        "pure_touch",
        drv_deploy,  # type: ignore[arg-type]
        "1-12",
        10.0,
        10.0,
        projector=proj,
        use_pause_for_deploy=True,
    )
    assert isinstance(ch_deploy, PurePythonActionChannel)
    ch_deploy.update_context({"hand": [{"name": "OpA", "index": 0}], "deployed": []})
    assert (
        ch_deploy.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "OpA",
                    "location": [7, 5],
                    "direction": "Right",
                }
            ]
        )
        is True
    )
    assert (ch_deploy._device_width, ch_deploy._device_height) == (1280, 720)
    assert ch_deploy._resolution_adapted is True
    assert [op[0] for op in drv_deploy.ops] == ["tap", "swipe", "swipe", "tap"]
    # 起手与收尾暂停点击必须在 720p 下对称（(1205, 52)），绝不分裂为 1080p
    assert drv_deploy.ops[0] == drv_deploy.ops[3] == ("tap", (1205, 52))
    for kind, coords in drv_deploy.ops:
        if kind == "tap":
            assert 0 <= coords[0] < 1280 and 0 <= coords[1] < 720
        else:
            assert 0 <= coords[0] < 1280 and 0 <= coords[1] < 720
            assert 0 <= coords[2] < 1280 and 0 <= coords[3] < 720

    # 4. 无显式分辨率的 720p 设备首拍 SpeedUp / Skill / Retreat 先自适应再下发
    drv_speed = _Drv720(f720_plain)
    ch_speed = make_channel(
        "pure_touch",
        drv_speed,
        "1-12",
        10.0,
        10.0,
        projector=proj,  # type: ignore[arg-type]
    )
    assert isinstance(ch_speed, PurePythonActionChannel)
    assert ch_speed.push_actions([{"type": "SpeedUp"}]) is True
    assert drv_speed.cap_calls == 1
    assert (ch_speed._device_width, ch_speed._device_height) == (1280, 720)
    assert drv_speed.ops == [("tap", (1108, 52))]

    drv_skill = _Drv720(f720_plain)
    ch_skill = make_channel(
        "pure_touch",
        drv_skill,
        "1-12",
        10.0,
        10.0,
        projector=proj,  # type: ignore[arg-type]
    )
    assert isinstance(ch_skill, PurePythonActionChannel)
    assert (
        ch_skill.push_actions([{"type": "Skill", "name": "OpA", "location": [7, 5]}])
        is True
    )
    assert drv_skill.cap_calls == 1
    assert (ch_skill._device_width, ch_skill._device_height) == (1280, 720)
    exp_720_skill = proj_720.skill_button_pixel()
    assert abs(drv_skill.ops[1][1][0] - exp_720_skill[0]) < 2.0
    assert abs(drv_skill.ops[1][1][1] - exp_720_skill[1]) < 2.0

    drv_retreat = _Drv720(f720_plain)
    ch_retreat = make_channel(
        "pure_touch",
        drv_retreat,
        "1-12",
        10.0,
        10.0,
        projector=proj,  # type: ignore[arg-type]
    )
    assert isinstance(ch_retreat, PurePythonActionChannel)
    assert (
        ch_retreat.push_actions(
            [{"type": "Retreat", "name": "OpA", "location": [7, 5]}]
        )
        is True
    )
    assert drv_retreat.cap_calls == 1
    exp_720_retreat = proj_720.retreat_button_pixel()
    assert abs(drv_retreat.ops[1][1][0] - exp_720_retreat[0]) < 2.0
    assert abs(drv_retreat.ops[1][1][1] - exp_720_retreat[1]) < 2.0


def test_pure_channel_screencap_probe_failure_does_not_lock_adaptation() -> None:
    """首拍 screencap 返回 None/退化帧/抛异常时不崩溃且不锁死 _resolution_adapted。"""
    f720 = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _SeqDrv:
        def __init__(self, seq: list[object]) -> None:
            self._cfg: dict[str, object] = {}
            self._seq = list(seq)
            self.ops: list[tuple[str, tuple[int, ...]]] = []

        def tap(self, x: int, y: int) -> None:
            self.ops.append(("tap", (x, y)))

        def swipe(
            self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 240
        ) -> None:
            del duration_ms
            self.ops.append(("swipe", (x1, y1, x2, y2)))

        def screencap(self) -> object:
            item = self._seq.pop(0) if self._seq else f720
            if isinstance(item, BaseException):
                raise item
            return item

    # 1. None / 0x0 / 1D 帧均不锁死，第 2 拍拿到 720p 帧立即自适应
    for bad_first in (
        None,
        np.zeros((0, 0, 3), dtype=np.uint8),
        np.zeros((10,), dtype=np.uint8),
    ):
        drv = _SeqDrv([bad_first, f720])
        ch = PurePythonActionChannel("1-12", driver=drv)
        assert ch.push_actions([{"type": "SpeedUp"}]) is True
        assert ch._resolution_adapted is False
        assert (ch._device_width, ch._device_height) == (1920, 1080)

        assert ch.push_actions([{"type": "SpeedUp"}]) is True
        assert ch._resolution_adapted is True
        assert (ch._device_width, ch._device_height) == (1280, 720)
        assert drv.ops[-1] == ("tap", (1108, 52))

    # 2. 首拍 screencap 抛 RuntimeError 时安全降级不崩溃，下一拍恢复正常帧可完成自适应
    drv_err = _SeqDrv([RuntimeError("adb screencap timeout"), f720])
    ch_err = PurePythonActionChannel("1-12", driver=drv_err)
    assert ch_err.push_actions([{"type": "SpeedUp"}]) is True
    assert ch_err._resolution_adapted is False
    assert ch_err.push_actions([{"type": "SpeedUp"}]) is True
    assert ch_err._resolution_adapted is True
    assert (ch_err._device_width, ch_err._device_height) == (1280, 720)
    assert drv_err.ops[-1] == ("tap", (1108, 52))

    # 3. Deploy 中首拍探针返回 None，二段抓帧获得 720p 轮盘帧后立即切换至 720p
    proj = _make_projector_1_12()
    proj_720 = proj.scale_to_resolution(1280, 720)
    exp_x, exp_y = proj_720.tile_to_pixel(5, 7, side=True, calibrate_highland_drop=True)
    cx, cy = int(round(exp_x)), int(round(exp_y))
    wheel_720 = np.full((720, 1280, 3), 38, dtype=np.uint8)
    yy, xx = np.mgrid[cy - 40 : cy + 40, cx - 40 : cx + 40]
    wheel_720[cy - 40 : cy + 40, cx - 40 : cx + 40][
        ((xx - cx) ** 2 + (yy - cy) ** 2) <= 32**2
    ] = (20, 20, 25)
    for ax, ay in ((cx, cy - 72), (cx, cy + 72), (cx - 72, cy), (cx + 72, cy)):
        wheel_720[ay - 12 : ay + 12, ax - 12 : ax + 12] = (245, 245, 245)

    drv_dep = _SeqDrv([None, wheel_720])
    ch_dep = PurePythonActionChannel("1-12", driver=drv_dep, projector=proj)
    ch_dep.update_context({"hand": [{"name": "OpA", "index": 0}], "deployed": []})
    assert (
        ch_dep.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "OpA",
                    "location": [7, 5],
                    "direction": "Right",
                }
            ]
        )
        is True
    )
    assert ch_dep._resolution_adapted is True
    assert (ch_dep._device_width, ch_dep._device_height) == (1280, 720)
    assert drv_dep.ops[-1] == ("tap", (1205, 52))


def test_pure_channel_external_controller_inherits_mapper_and_parse_isascii() -> None:
    """外部 controller 继承 mapper 分辨率且不耗多余帧；解析函数防上标数字。"""
    # 1. parse_resolution_value 对非 ASCII 上标数字安全返回 None
    assert parse_resolution_value("1280x720²") is None
    assert parse_resolution_value("1280x²") is None
    assert parse_resolution_value("1280×720") == (1280, 720)

    # 2. 外部 controller 带 1920x1080 / 1280x720 mapper（不传 device_wh）直接继承
    spy_1080 = _SpyTouchBackend()
    ctrl_1080 = ArknightsTouchController(
        spy_1080,
        mapper=CoordinateMapper(1280, 720, 1920, 1080),
        sleep_fn=lambda _s: None,
    )
    ch_1080 = PurePythonActionChannel("1-12", controller=ctrl_1080)
    assert (ch_1080._device_width, ch_1080._device_height) == (1920, 1080)
    assert ch_1080._resolution_explicit is True
    assert (
        ch_1080.adapt_resolution_from_frame(np.zeros((720, 1280, 3), dtype=np.uint8))
        is False
    )
    assert (ch_1080._device_width, ch_1080._device_height) == (1920, 1080)
    assert ch_1080.push_actions([{"type": "SpeedUp"}]) is True
    assert spy_1080.events == [("tap", (1662, 78))]

    # 3. 外部 controller 带 720p mapper + 序列帧 Deploy：零探针帧（失败含 1 次重采）
    proj = _make_projector_1_12()
    exp_720_x, exp_720_y = proj.scale_to_resolution(1280, 720).tile_to_pixel(
        5, 7, side=True, calibrate_highland_drop=True
    )
    cx, cy = int(round(exp_720_x)), int(round(exp_720_y))
    wheel_720 = np.full((720, 1280, 3), 38, dtype=np.uint8)
    yy, xx = np.mgrid[cy - 40 : cy + 40, cx - 40 : cx + 40]
    wheel_720[cy - 40 : cy + 40, cx - 40 : cx + 40][
        ((xx - cx) ** 2 + (yy - cy) ** 2) <= 32**2
    ] = (20, 20, 25)
    for ax, ay in ((cx, cy - 72), (cx, cy + 72), (cx - 72, cy), (cx + 72, cy)):
        wheel_720[ay - 12 : ay + 12, ax - 12 : ax + 12] = (245, 245, 245)
    dark_720 = np.full((720, 1280, 3), 20, dtype=np.uint8)

    frame_queue = [wheel_720, dark_720, dark_720]
    cap_count = {"n": 0}

    def _cap_seq() -> np.ndarray:
        cap_count["n"] += 1
        return frame_queue.pop(0)

    spy_720 = _SpyTouchBackend()
    ctrl_720 = ArknightsTouchController(
        spy_720,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch_720 = PurePythonActionChannel(
        "1-12",
        controller=ctrl_720,
        projector=proj,
        screencap_fn=_cap_seq,
    )
    assert (ch_720._device_width, ch_720._device_height) == (1280, 720)
    assert ch_720._resolution_explicit is True
    assert (
        ch_720.adapt_resolution_from_frame(np.zeros((1080, 1920, 3), dtype=np.uint8))
        is False
    )

    ch_720.update_context(
        {
            "hand": [{"name": "OpA", "index": 0}, {"name": "OpB", "index": 1}],
            "deployed": [],
        }
    )
    assert (
        ch_720.push_actions(
            [{"type": "Deploy", "name": "OpA", "location": [7, 5], "direction": "Left"}]
        )
        is True
    )
    assert cap_count["n"] == 1
    assert (
        ch_720.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "OpB",
                    "location": [7, 5],
                    "direction": "Right",
                }
            ]
        )
        is False
    )
    assert cap_count["n"] == 3


def test_compute_hand_slot_rect_720p_12_cards_and_left_scroll_deploy() -> None:
    """校准 10/11/12 卡 720p 槽位坐标，并验证 ScrollRect 左滚取卡与自动复位。"""
    # 1. 12 卡满屏（1-11 实测标定：单卡 1080p=160px -> 720p=106.67px，12 槽铺满 1280px）
    expected_12_centers = [1280.0 - (i + 0.5) * (1280.0 / 12.0) for i in range(12)]
    for slot_i, exp_cx in enumerate(expected_12_centers):
        rx, ry, rw, rh = compute_hand_slot_rect_720p(slot_i, 12)
        cx, cy = compute_hand_slot_center_720p(slot_i, 12)
        assert (ry, rh) == (598, 118)
        assert 106 <= rw <= 107
        assert cx == pytest.approx(exp_cx, abs=0.01)
        assert (rx + 0.5 * rw) == pytest.approx(exp_cx, abs=0.6)
        assert cy == pytest.approx(657.0)

    # 2. <=10 卡固定步长 178/1.5 = 118.67px，消除旧 102px 步长右偏错位
    cx_slot9_10, _ = compute_hand_slot_center_720p(9, 10)
    assert cx_slot9_10 == pytest.approx(1280.0 - 9.5 * (178.0 / 1.5), abs=0.05)

    # 3. ScrollRect 模式 A：10 槽固定步长视口下部署 slot 10（夜刀）与 slot 11（巡林者）
    spy = _SpyTouchBackend()
    ctrl = ArknightsTouchController(
        spy,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    squad_12 = [
        "炎熔",
        "史都华德",
        "米格鲁",
        "安赛尔",
        "芙蓉",
        "黑角",
        "玫兰莎",
        "杰西卡",
        "芬",
        "翎羽",
        "夜刀",
        "巡林者",
    ]
    # 未滚动时 slot 11 在 max_visible_slots=10 下完全位于左视口外 (w == 0)
    unscrolled_r11 = compute_hand_slot_rect_720p(11, 12, max_visible_slots=10)
    assert unscrolled_r11[2] == 0

    ch_10 = PurePythonActionChannel(
        "1-11",
        controller=ctrl,
        projector=BattleCameraModel.default_720p(rows=8, cols=11),
        device_width=1280,
        device_height=720,
        use_pause_for_deploy=False,
        require_diamond_detection=False,
        hand_max_visible_slots=10,
        enable_hand_scroll=True,
        reset_hand_scroll_after_deploy=True,
    )
    ch_10.update_context({"hand": [{"name": nm} for nm in squad_12], "deployed": []})
    assert (
        ch_10.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "夜刀",
                    "location": [3, 3],
                    "direction": "Right",
                }
            ]
        )
        is True
    )
    # 顺序：手牌向右滚动 swipe -> 拖拽落格 swipe -> 二段朝向 swipe -> 手牌复位 swipe
    swipes = [ev[1] for ev in spy.events if ev[0] == "swipe"]
    assert len(swipes) == 4
    # 第 1 条 swipe 为底部手牌栏 y≈657 向右水平拖动 (x2 > x1)
    assert swipes[0][1] == 657 and swipes[0][3] == 657 and swipes[0][2] > swipes[0][0]
    # 第 2 条 swipe 从滚入屏幕左侧可见区后的卡心拖向地图格
    assert 40 <= swipes[1][0] <= 320 and swipes[1][1] == 657
    # 第 4 条 swipe 为自动向左复位 (x2 < x1)，复位后偏移归零
    assert swipes[3][1] == 657 and swipes[3][3] == 657 and swipes[3][2] < swipes[3][0]
    assert ch_10.hand_scroll_offset_720p == pytest.approx(0.0)

    # 4. ScrollRect 模式 B：默认 12 槽视口下 14 张混排手牌部署 slot 13 并自动复位
    spy.events.clear()
    ch_14 = PurePythonActionChannel(
        "4-4",
        controller=ctrl,
        projector=BattleCameraModel.default_720p(rows=8, cols=11),
        device_width=1280,
        device_height=720,
        use_pause_for_deploy=False,
        require_diamond_detection=False,
    )
    ch_14.update_context(
        {
            "stage_tokens": [
                {"id": "trap_001_crate", "name": "障碍物", "count": 2},
                {"id": "trap_002_emp", "name": "干扰器", "count": 1},
            ],
            "hand": [{"name": nm} for nm in squad_12],
            "deployed": [],
        }
    )
    assert (
        ch_14.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "巡林者",
                    "location": [4, 5],
                    "direction": "Right",
                }
            ]
        )
        is True
    )
    swipes_14 = [ev[1] for ev in spy.events if ev[0] == "swipe"]
    assert len(swipes_14) == 4
    assert swipes_14[0][2] > swipes_14[0][0]
    assert swipes_14[3][2] < swipes_14[3][0]
    assert ch_14.hand_scroll_offset_720p == pytest.approx(0.0)


def test_pure_channel_cooldown_gate_virtual_slot_and_evidence_fields() -> None:
    """集成校验：PurePythonActionChannel 冷却节流（含跨格）与 7 证据字段。"""
    from ark_core.evaluation.attribution import (
        STANDARD_EVIDENCE_FIELDS,
        attribute_episode_failure,
    )
    from ark_core.protocol.action_cooldown import ActionCooldownGate

    now = {"t": 100.0}
    gate = ActionCooldownGate(
        min_deploy_cooldown_s=1.0,
        min_retreat_cooldown_s=1.5,
        clock_fn=lambda: now["t"],
    )
    proj = _make_projector_1_12()
    exp_720_x, exp_720_y = proj.scale_to_resolution(1280, 720).tile_to_pixel(
        5, 7, side=True, calibrate_highland_drop=True
    )
    cx, cy = int(round(exp_720_x)), int(round(exp_720_y))
    wheel_720 = np.full((720, 1280, 3), 38, dtype=np.uint8)
    yy, xx = np.mgrid[cy - 40 : cy + 40, cx - 40 : cx + 40]
    wheel_720[cy - 40 : cy + 40, cx - 40 : cx + 40][
        ((xx - cx) ** 2 + (yy - cy) ** 2) <= 32**2
    ] = (20, 20, 25)
    for ax, ay in ((cx, cy - 72), (cx, cy + 72), (cx - 72, cy), (cx + 72, cy)):
        wheel_720[ay - 12 : ay + 12, ax - 12 : ax + 12] = (245, 245, 245)
    dark_720 = np.full((720, 1280, 3), 20, dtype=np.uint8)

    frame_seq = [dark_720, dark_720, wheel_720]

    def _cap() -> np.ndarray:
        return frame_seq.pop(0) if frame_seq else wheel_720

    spy = _SpyTouchBackend()
    ctrl = ArknightsTouchController(
        spy,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch = PurePythonActionChannel(
        "1-12",
        controller=ctrl,
        projector=proj,
        screencap_fn=_cap,
        use_pause_for_deploy=False,
        cooldown_gate=gate,
    )

    # 1. 费用不足导致未弹出朝向菱形：不记冷却，记录 blocked + cost_or_block_changed
    ch.update_context(
        {
            "costs": 8,
            "remaining_slots": 5,
            "hand": [{"name": "克洛丝", "cost": 11, "index": 0}],
            "deployed": [],
            "in_speedup": False,
        }
    )
    ok_fail_cost = ch.push_actions(
        [{"type": "Deploy", "name": "克洛丝", "location": [7, 5], "direction": "Left"}]
    )
    assert ok_fail_cost is False
    ev1 = ch.last_action_execution
    assert ev1 is not None
    for f in STANDARD_EVIDENCE_FIELDS:
        assert f in ev1
    assert ev1["pre_action_costs"] == 8.0
    assert ev1["blocked_by_cost_or_limit"] is True
    assert ev1["diamond_detect_reason"] == "cost_or_block_changed"
    assert ev1["touch_dispatched"] is True
    assert ev1["touch_error"] is None
    assert ev1["action_cooldown_suppressed"] is False
    # 未成功生效，冷却门控必须为空，允许立刻重试
    assert gate.snapshot() == {}

    # 2. 费用足够后立刻重试并成功部署：记录冷却；0.2s 后同卡抑制，2x 下 0.6s 放行
    ch.update_context(
        {
            "costs": 15,
            "remaining_slots": 5,
            "hand": [{"name": "克洛丝", "cost": 11, "index": 0}],
            "deployed": [],
            "in_speedup": False,
        }
    )
    assert (
        ch.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "克洛丝",
                    "location": [7, 5],
                    "direction": "Left",
                }
            ]
        )
        is True
    )
    ev2 = ch.last_action_execution
    assert (
        ev2 is not None
        and ev2["success"] is True
        and ev2["post_action_costs"] == 4.0
    )

    # 模拟重入（手动把 克洛丝 放回手牌测试冷却抑制）
    ch.update_context(
        {
            "costs": 20,
            "remaining_slots": 5,
            "hand": [{"name": "克洛丝", "cost": 11, "index": 0}],
            "deployed": [],
            "in_speedup": False,
        }
    )
    now["t"] = 100.2
    spy.events.clear()
    assert (
        ch.push_actions(
            [
                {
                    "type": "Deploy",
                    "name": "克洛丝",
                    "location": [7, 5],
                    "direction": "Left",
                }
            ]
        )
        is False
    )
    assert spy.events == []  # 被冷却门控拦截，零触控下发
    assert ch.last_action_execution is not None
    assert ch.last_action_execution["action_cooldown_suppressed"] is True
    assert ch.last_action_execution["touch_dispatched"] is False

    # 3. virtual_slot 箱子：跨格连续投放放行，同格连点抑制
    ch.update_context(
        {
            "costs": 25,
            "remaining_slots": 0,
            "stage_tokens": [
                {"id": "trap_001_crate", "name": "障碍物", "cost": 5, "count": 3}
            ],
            "hand": [],
            "deployed": [],
            "in_speedup": False,
        }
    )
    crate_act_1 = {
        "type": "DeployToken",
        "id": "trap_001_crate",
        "name": "障碍物",
        "location": [3, 2],
    }
    crate_act_2 = {
        "type": "DeployToken",
        "id": "trap_001_crate",
        "name": "障碍物",
        "location": [4, 2],
    }
    now["t"] = 101.5
    assert ch.push_actions([crate_act_1]) is True
    now["t"] = 101.7
    # 同格 [3, 2] 被抑制
    assert ch.push_actions([crate_act_1]) is False
    assert ch.last_action_execution is not None
    assert ch.last_action_execution["action_cooldown_suppressed"] is True
    # 跨格 [4, 2] 连续投放立刻放行！
    assert ch.push_actions([crate_act_2]) is True

    # 4. 触控硬件异常捕获并正确归因至 hand；而前面的费用不足未出菱形归因至 brain
    lost_ep = {
        "battle_result": "lost",
        "fail_stage": "done",
        "model_loop": {"terminal_cause": "out_of_battle"},
    }
    attr_brain = attribute_episode_failure(lost_ep, action_records=[ev1])
    assert attr_brain.category == "brain"

    class _ErrorBackend(_SpyTouchBackend):
        def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
            del x, y, hold_ms
            raise RuntimeError("adb input timeout")

    err_ctrl = ArknightsTouchController(
        _ErrorBackend(),
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch_err = PurePythonActionChannel(
        "1-12",
        controller=err_ctrl,
        projector=proj,
        use_pause_for_deploy=False,
        cooldown_gate=ActionCooldownGate(clock_fn=lambda: now["t"]),
    )
    ch_err.update_context(
        {
            "costs": 25,
            "remaining_slots": 5,
            "deployed": [{"name": "克洛丝", "row": 5, "col": 7}],
        }
    )
    assert ch_err.push_actions([{"type": "Retreat", "name": "克洛丝"}]) is False
    ev_err = ch_err.last_action_execution
    assert ev_err is not None
    assert ev_err["touch_dispatched"] is True
    assert ev_err["touch_error"] == "RuntimeError: adb input timeout"
    assert ch_err.cooldown_gate is not None and ch_err.cooldown_gate.snapshot() == {}
    attr_hand = attribute_episode_failure(lost_ep, action_records=[ev_err])
    assert attr_hand.category == "hand"


def test_same_cost_diamond_missing_fallback_retries_peer_and_swaps_anchor() -> None:
    """回归 0-11：同费跨站位错抓未弹菱形时自动换试同费备选槽并纠偏锚定。"""
    from ark_core.perception.hand_bar import HandCardVisualSlot, VisualHandBarSnapshot

    proj = _make_projector_1_12()
    exp_720_x, exp_720_y = proj.scale_to_resolution(1280, 720).tile_to_pixel(
        5, 7, side=True, calibrate_highland_drop=True
    )
    cx, cy = int(round(exp_720_x)), int(round(exp_720_y))
    wheel_720 = np.full((720, 1280, 3), 38, dtype=np.uint8)
    yy, xx = np.mgrid[cy - 40 : cy + 40, cx - 40 : cx + 40]
    wheel_720[cy - 40 : cy + 40, cx - 40 : cx + 40][
        ((xx - cx) ** 2 + (yy - cy) ** 2) <= 32**2
    ] = (20, 20, 25)
    for ax, ay in ((cx, cy - 72), (cx, cy + 72), (cx - 72, cy), (cx + 72, cy)):
        wheel_720[ay - 12 : ay + 12, ax - 12 : ax + 12] = (245, 245, 245)
    dark_720 = np.full((720, 1280, 3), 20, dtype=np.uint8)

    # 首抓错槽(slot=3)连采 2 帧无菱形；回退拖 slot=2(真夜刀)弹出轮盘成功
    frames = [dark_720, dark_720, wheel_720, wheel_720]

    def _cap() -> np.ndarray:
        return frames.pop(0) if frames else wheel_720

    class _StubSameCostHandBar:
        def __init__(self) -> None:
            sl_yato_wrong = HandCardVisualSlot(
                slot_index=3,
                x1=808,
                y1=600,
                x2=927,
                y2=718,
                center_xy_720p=(867.5, 658.0),
                total_visible_cards=4,
                matched_name="夜刀",
            )
            sl_rangers_wrong = HandCardVisualSlot(
                slot_index=2,
                x1=927,
                y1=600,
                x2=1046,
                y2=718,
                center_xy_720p=(986.5, 658.0),
                total_visible_cards=4,
                matched_name="巡林者",
            )
            self.last_snapshot = VisualHandBarSnapshot(
                total_visible_cards=4,
                step_px=118.67,
                slots=(sl_rangers_wrong, sl_yato_wrong),
                by_name={"夜刀": sl_yato_wrong, "巡林者": sl_rangers_wrong},
                operator_names_r2l=("巡林者", "夜刀"),
            )
            self.swapped: list[tuple[int, str, str]] = []

        def needs_panel_identity_verify(self, op_name: str) -> bool:
            return op_name in ("夜刀", "巡林者") and not self.swapped

        def same_cost_candidates(self, op_name: str) -> tuple[str, ...]:
            del op_name
            return ("夜刀", "巡林者")

        def correct_operator_anchor_from_panel(
            self,
            *,
            dragged_slot_index: int,
            actual_name: str,
            expected_name: str,
        ) -> HandCardVisualSlot | None:
            self.swapped.append((dragged_slot_index, actual_name, expected_name))
            return self.last_snapshot.by_name.get(actual_name)

    hb = _StubSameCostHandBar()
    spy = _SpyTouchBackend()
    ctrl = ArknightsTouchController(
        spy,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch = PurePythonActionChannel(
        "1-12",
        controller=ctrl,
        projector=proj,
        screencap_fn=_cap,
        use_pause_for_deploy=False,
    )
    ch.attach_hand_bar_recognizer(hb)
    ch.update_context(
        {
            "costs": 11,
            "remaining_slots": 8,
            "hand": [
                {
                    "name": "夜刀",
                    "cost": 5,
                    "slot_index": 3,
                    "rect": [808, 600, 119, 118],
                },
                {
                    "name": "巡林者",
                    "cost": 5,
                    "slot_index": 2,
                    "rect": [927, 600, 119, 118],
                },
            ],
            "deployed": [],
        }
    )
    ok = ch.push_actions(
        [{"type": "Deploy", "name": "夜刀", "location": [7, 5], "direction": "Up"}]
    )
    assert ok is True
    assert hb.swapped == [(3, "巡林者", "夜刀")]
    assert len(ch.panel_identity_swaps) == 1
    assert ch.panel_identity_swaps[0]["old_slot"] == 3
    assert ch.panel_identity_swaps[0]["new_slot"] == 2
    assert ch.panel_identity_swaps[0]["reason"] == "same_cost_diamond_missing_fallback"


def test_detect_deploy_diamond_rejects_top_hud_and_distant_orange_clusters() -> None:
    """回归 0-11/1-11/2-5：顶栏 ENEMY 橙徽与远距场中橙块不得误判为菱形中心。"""
    from ark_core.perception.tile_map import detect_deploy_diamond_center

    frame_1080 = np.full((1080, 1920, 3), 42, dtype=np.uint8)
    # 顶栏中央橙色 ENEMY 准星徽标（y=16..76, x=710..810）
    frame_1080[16:76, 710:810] = (238, 122, 24)
    # 场中偏左远距橙色高亮干扰（x=1100..1240, y=420..540）
    frame_1080[420:540, 1100:1240] = (232, 128, 22)

    # 目标格在右侧 [1604, 375]（复现 2-5 安赛尔场景）
    hit = detect_deploy_diamond_center(
        frame_1080,
        expected_xy=(1604.0, 375.0),
        coord_space="frame",
    )
    assert hit is None


