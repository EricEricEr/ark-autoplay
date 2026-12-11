"""全 Boss 关实机摸底缺陷回归单测。

覆盖 PAUSE 自愈、孤儿红块清除、僵局早停、屏外/封锁格过滤、齿轮撤离与技能防狂点。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from ark_core.perception.tile_map import detect_deploy_cancel_button_720p
from client.input.controller import ArknightsTouchController, CoordinateMapper
from PIL import Image

from bridge.loop_runner import (
    LoopRunConfig,
    TickSample,
    battle_decision_loop,
)
from bridge.pure_action_channel import PurePythonActionChannel
from bridge.pure_post_battle import (
    BATTLE_GEAR_ABORT_720P,
    BATTLE_GEAR_BUTTON_720P,
    PostBattleScreenClassification,
    pure_abort_battle_via_gear,
)


def _make_red_cancel_frame_720p(cx: int = 924, cy: int = 70) -> np.ndarray:
    """构造含实心红底白字「× 点击取消」按钮的 720p RGB 帧。"""
    img = np.full((720, 1280, 3), 30, dtype=np.uint8)
    y0, y1 = cy - 32, cy + 32
    x0, x1 = cx - 42, cx + 42
    img[y0:y1, x0:x1] = (165, 34, 34)
    # 模拟内部白色 × 与文字像素（约 15% 面积）
    img[cy - 10 : cy + 10, cx - 22 : cx + 22 : 2] = (235, 235, 235)
    return img


def _make_hollow_red_gate_frame_720p() -> np.ndarray:
    """构造仅含空心红门细框（非实心红块）的 720p 负样本帧。"""
    img = np.full((720, 1280, 3), 45, dtype=np.uint8)
    img[180:184, 900:980] = (220, 30, 30)
    img[260:264, 900:980] = (220, 30, 30)
    img[180:264, 900:904] = (220, 30, 30)
    img[180:264, 976:980] = (220, 30, 30)
    return img


class _FakeTouchBackend:
    def __init__(self) -> None:
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        del hold_ms
        self.taps.append((int(x), int(y)))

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
        self.swipes.append((int(x1), int(y1), int(x2), int(y2)))


class _DummyProjector:
    def __init__(self, xy: tuple[float, float]) -> None:
        self._xy = xy

    def tile_to_pixel(self, row: int, col: int, **kwargs: Any) -> tuple[float, float]:
        del row, col, kwargs
        return self._xy


def test_detect_deploy_cancel_button_positive_and_negative() -> None:
    pos = _make_red_cancel_frame_720p(924, 70)
    hit = detect_deploy_cancel_button_720p(pos)
    assert hit is not None
    assert abs(hit[0] - 924.0) <= 16.0
    assert abs(hit[1] - 70.0) <= 16.0

    neg = _make_hollow_red_gate_frame_720p()
    assert detect_deploy_cancel_button_720p(neg) is None


def test_controller_cancel_deploy_targets_red_button_when_present() -> None:
    backend = _FakeTouchBackend()
    ctrl = ArknightsTouchController(
        backend,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _: None,
    )
    pos = _make_red_cancel_frame_720p(924, 70)
    ctrl.cancel_deploy(frame=pos)
    assert len(backend.taps) == 1
    assert abs(backend.taps[0][0] - 924) <= 16
    assert abs(backend.taps[0][1] - 70) <= 16

    neg = _make_hollow_red_gate_frame_720p()
    ctrl.cancel_deploy(frame=neg)
    assert backend.taps[1] == (
        int(ctrl.layout.cancel_point[0]),
        int(ctrl.layout.cancel_point[1]),
    )


def test_pure_action_channel_rejects_offscreen_tile_without_touch() -> None:
    backend = _FakeTouchBackend()
    ctrl = ArknightsTouchController(
        backend,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _: None,
    )
    ch = PurePythonActionChannel(
        "16-16",
        controller=ctrl,
        projector=_DummyProjector((2142.8, 403.8)),
        package_name="org.arkautoplay.arklocal",
    )
    ch.update_context(
        {
            "hand": [
                {"name": "乌尔比安", "cost": 22, "available": True, "slot_index": 0}
            ],
            "deployed": [],
        }
    )
    ok = ch.push_actions(
        [
            {
                "type": "Deploy",
                "name": "乌尔比安",
                "location": [22, 5],
                "direction": "Up",
            }
        ]
    )
    assert ok is False
    assert ch.last_deploy_reject_reason == "offscreen_tile_rejected"
    assert ch.last_deploy_reject_tile == (22, 5)
    assert backend.swipes == []
    assert backend.taps == []


def test_battle_loop_unpause_even_with_pause_deploy_and_clear_orphan_cancel() -> None:
    backend = _FakeTouchBackend()
    ctrl = ArknightsTouchController(
        backend,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _: None,
    )

    class _DummyChannel:
        _use_pause_for_deploy = True
        opens = 1

        def open_stage(self) -> int:
            return 1

        def _ensure_controller(self) -> Any:
            return ctrl

        def push_actions(self, actions: list[dict[str, Any]]) -> bool:
            del actions
            return True

    class _NoopPolicy:
        def decide(
            self, battle_state: dict[str, Any], history: list[dict[str, Any]], *, t: int
        ) -> None:
            del battle_state, history, t
            return None

    red_img = Image.fromarray(_make_red_cancel_frame_720p(924, 70), mode="RGB")
    samples = [
        TickSample(
            state={
                "in_battle": True,
                "costs": 10 + i,
                "kills": 0,
                "total_kills": 20,
                "life": 3,
                "paused": True,
            },
            heartbeat_ok=True,
            battle_active=True,
            frame=red_img if i >= 3 else None,
        )
        for i in range(6)
    ]
    cfg = LoopRunConfig(
        heartbeat_s=0.0,
        chain_timeout_s=60.0,
        shell_timeout_s=0.0,
        settle_timeout_s=10.0,
        pre_retry_attempts=1,
        pre_retry_idle_wait_s=0.0,
        no_state_timeout_ticks=100,
        max_model_actions=50,
        support_unit_usage=0,
        gate_change_ticks=1,
        freeze_ticks=99,
    )
    battle_decision_loop(
        channel=_DummyChannel(),  # type: ignore[arg-type]
        policy=_NoopPolicy(),  # type: ignore[arg-type]
        tick_samples=samples,
        cfg=cfg,
        squad_names=["山"],
        auto_unpause_streak=3,
    )
    # 至少触发一次 toggle_pause（右上角暂停键）+ 一次红块「× 点击取消」清除
    pause_xy = (int(ctrl.layout.pause_button[0]), int(ctrl.layout.pause_button[1]))
    assert pause_xy in backend.taps
    assert any(abs(tx - 924) <= 16 and abs(ty - 70) <= 16 for tx, ty in backend.taps)


def test_battle_loop_stalemate_timeout_and_tile_and_skill_guards() -> None:
    pushed: list[dict[str, Any]] = []

    class _RejectChannel:
        opens = 1
        last_deploy_reject_reason: str | None = None
        last_deploy_reject_tile: tuple[int, int] | None = None

        def open_stage(self) -> int:
            return 1

        def push_actions(self, actions: list[dict[str, Any]]) -> bool:
            act = actions[0]
            pushed.append(act)
            if act.get("type") == "Deploy":
                loc = act["location"]
                if loc == [22, 5]:
                    self.last_deploy_reject_reason = "offscreen_tile_rejected"
                    self.last_deploy_reject_tile = (22, 5)
                    return False
                if loc == [8, 2]:
                    self.last_deploy_reject_reason = "missing_aborted"
                    self.last_deploy_reject_tile = (8, 2)
                    return False
            self.last_deploy_reject_reason = None
            self.last_deploy_reject_tile = None
            return True

    class _RepeatPolicy:
        def __init__(self) -> None:
            self.calls = 0

        def decide(
            self, battle_state: dict[str, Any], history: list[dict[str, Any]], *, t: int
        ) -> dict[str, Any] | None:
            del battle_state, history, t
            self.calls += 1
            if self.calls <= 3:
                return {
                    "type": "Deploy",
                    "name": "乌尔比安",
                    "location": [22, 5],
                    "direction": "Up",
                }
            if self.calls <= 6:
                return {
                    "type": "Deploy",
                    "name": "遥",
                    "location": [8, 2],
                    "direction": "Left",
                }
            if self.calls == 7:
                return {
                    "type": "Deploy",
                    "name": "重岳",
                    "location": [5, 3],
                    "direction": "Left",
                }
            return {"type": "Skill", "name": "重岳"}

    now_val = [0.0]

    def _clock() -> float:
        now_val[0] += 10.0
        return now_val[0]

    samples = [
        TickSample(
            state={
                "in_battle": True,
                "costs": 99,
                "kills": 20,
                "total_kills": 20,
                "life": 1,
                "paused": False,
            },
            heartbeat_ok=True,
            battle_active=True,
        )
        for _ in range(30)
    ]
    cfg = LoopRunConfig(
        heartbeat_s=0.0,
        chain_timeout_s=9999.0,
        shell_timeout_s=0.0,
        settle_timeout_s=10.0,
        pre_retry_attempts=1,
        pre_retry_idle_wait_s=0.0,
        no_state_timeout_ticks=100,
        max_model_actions=200,
        support_unit_usage=0,
        gate_change_ticks=1,
        freeze_ticks=999,
    )
    stats = battle_decision_loop(
        channel=_RejectChannel(),  # type: ignore[arg-type]
        policy=_RepeatPolicy(),  # type: ignore[arg-type]
        tick_samples=samples,
        cfg=cfg,
        squad_names=["乌尔比安", "遥", "重岳"],
        clock=_clock,
        deploy_abort_backoff_ticks=0,
        stalemate_timeout_s=150.0,
        blocked_tile_cooldown_ticks=35,
        skill_repeat_window_ticks=10,
    )
    assert stats.terminal_cause == "battle_stalemate_timeout"
    # 屏外格 [22,5] 仅尝试 1 次即永久屏蔽；动态封锁格 [8,2] 仅尝试 1 次即进入 35 拍冷却
    assert sum(1 for a in pushed if a.get("location") == [22, 5]) == 1
    assert sum(1 for a in pushed if a.get("location") == [8, 2]) == 1
    # 重岳高频重复 Skill 被渐进冷却压制，远低于 10 次
    assert (
        sum(1 for a in pushed if a.get("type") == "Skill" and a.get("name") == "重岳")
        <= 2
    )


def test_pure_abort_battle_via_gear_exits_to_outside(monkeypatch: Any) -> None:
    taps: list[tuple[float, float]] = []
    states = iter(["in_battle", "mission_failed", "outside_battle", "outside_battle"])
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def _fake_classify(frame: Any, **kwargs: Any) -> PostBattleScreenClassification:
        del frame, kwargs
        st = next(states, "outside_battle")
        return PostBattleScreenClassification(state=st)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "bridge.pure_post_battle.classify_post_battle_screen", _fake_classify
    )

    out = pure_abort_battle_via_gear(
        screencap_fn=lambda: dummy_frame,
        tap_logical_fn=lambda x, y: taps.append((x, y)),
        sleep_fn=lambda _: None,
    )
    assert out.settled_outside_battle is True
    assert out.battle_result == "loss"
    assert (
        float(BATTLE_GEAR_BUTTON_720P[0]),
        float(BATTLE_GEAR_BUTTON_720P[1]),
    ) in taps
    assert (float(BATTLE_GEAR_ABORT_720P[0]), float(BATTLE_GEAR_ABORT_720P[1])) in taps


def test_pre_offscreen_tiles_fade_deferral_and_notify_action_result() -> None:
    """验证预计算屏外格透传 synth_state、部署过渡帧延后核验与失败回调。"""

    class _WideZoomProjector:
        rows = 8
        cols = 30

        def tile_to_pixel(
            self, row: int, col: int, *, side: bool = False
        ) -> tuple[float, float]:
            del side
            return (1300.0 if col >= 20 else 640.0, 120.0 + float(row) * 40.0)

    ch = PurePythonActionChannel(
        driver=None,
        stage_code="main_16-15",
        map_rows=8,
        map_cols=30,
        tile_pos_dirs=[],
        projector=_WideZoomProjector(),
    )
    off = ch.compute_offscreen_tiles()
    # 8x30 超宽透视下右半列 x>1264 均被预检入屏外集合
    assert len(off) == 8 * 10
    assert (20, 0) in off
    assert (19, 0) not in off

    class _PreOffChannel:
        opens = 1
        last_deploy_reject_reason: str | None = None
        last_deploy_reject_tile: tuple[int, int] | None = None

        def compute_offscreen_tiles(self) -> set[tuple[int, int]]:
            return {(29, 0)}

        def open_stage(self) -> int:
            return 1

        def push_actions(self, actions: list[dict[str, Any]]) -> bool:
            if any(a.get("location") == [8, 3] for a in actions):
                self.last_deploy_reject_reason = "missing_aborted"
                self.last_deploy_reject_tile = (8, 3)
                return False
            return True

        def stop_last(self) -> None:
            return None

    class _FakeHandRec:
        def __init__(self) -> None:
            self.verify_calls = 0

        def verify_operator_left_hand(
            self, *args: Any, **kwargs: Any
        ) -> tuple[bool, dict[str, Any]]:
            self.verify_calls += 1
            return True, {"cost_dropped_verified": kwargs.get("cost_dropped_verified")}

    seen_states: list[dict[str, Any]] = []
    notify_events: list[bool] = []

    class _FakePolicy:
        def __init__(self) -> None:
            self.step = 0

        def decide(
            self, state: dict[str, Any], history: list[Any], *, t: int
        ) -> dict[str, Any] | None:
            del history, t
            seen_states.append(dict(state))
            self.step += 1
            if self.step == 1:
                return {
                    "type": "Deploy",
                    "name": "推王",
                    "location": [8, 3],
                    "direction": "Right",
                }
            if self.step == 2:
                return {
                    "type": "Deploy",
                    "name": "推王",
                    "location": [4, 3],
                    "direction": "Right",
                }
            return None

        def notify_action_result(self, ok: bool) -> None:
            notify_events.append(bool(ok))

    dummy_frame = np.full((720, 1280, 3), 20, dtype=np.uint8)
    samples = [
        TickSample(
            state={
                "in_battle": True,
                "paused": False,
                "costs": 30,
                "life": 10,
                "kills": 0,
                "battle_seconds": 1.0,
            },
            heartbeat_ok=True,
            battle_active=True,
            frame=dummy_frame,
        ),
        TickSample(
            state={
                "in_battle": True,
                "paused": False,
                "costs": 30,
                "life": 10,
                "kills": 0,
                "battle_seconds": 2.0,
            },
            heartbeat_ok=True,
            battle_active=True,
            frame=dummy_frame,
        ),
        # 第 3 拍模拟部署瞬间淡入过渡帧（costs=520, life=None）
        TickSample(
            state={
                "in_battle": True,
                "paused": False,
                "costs": 520,
                "life": None,
                "kills": 0,
                "battle_seconds": 3.0,
            },
            heartbeat_ok=True,
            battle_active=True,
            frame=dummy_frame,
        ),
        # 第 4 拍 HUD 恢复（costs=16，正常扣费）
        TickSample(
            state={
                "in_battle": True,
                "paused": False,
                "costs": 16,
                "life": 10,
                "kills": 1,
                "battle_seconds": 4.0,
            },
            heartbeat_ok=True,
            battle_active=True,
            frame=dummy_frame,
        ),
        TickSample(
            state={
                "in_battle": True,
                "paused": True,
                "stage_result": "WIN",
                "costs": 20,
                "life": 10,
                "kills": 10,
            },
            heartbeat_ok=True,
            battle_active=True,
            frame=dummy_frame,
        ),
    ]
    cfg = LoopRunConfig(
        heartbeat_s=0.0,
        chain_timeout_s=9999.0,
        shell_timeout_s=0.0,
        settle_timeout_s=5.0,
        pre_retry_attempts=1,
        pre_retry_idle_wait_s=0.0,
        no_state_timeout_ticks=50,
        max_model_actions=20,
        support_unit_usage=0,
        gate_change_ticks=1,
        freeze_ticks=999,
        verify_deploy_dp=True,
    )
    hrec = _FakeHandRec()
    stats = battle_decision_loop(
        channel=_PreOffChannel(),  # type: ignore[arg-type]
        policy=_FakePolicy(),  # type: ignore[arg-type]
        tick_samples=samples,
        cfg=cfg,
        squad_names=["推王", "银灰"],
        stage_meta={"cost_by_name": {"推王": 14}},
        hand_bar_recognizer=hrec,  # type: ignore[arg-type]
        blocked_tile_cooldown_ticks=20,
        stalemate_timeout_s=0.0,
    )
    assert stats.terminal_cause == "stream_end"
    assert stats.unverified_deploys_reverted == 0
    # 首拍即透传预计算屏外格 [29, 0]；第 3 拍出现 blocked_tiles [[8, 3]]
    assert [29, 0] in (seen_states[0].get("offscreen_tiles") or [])
    assert [8, 3] in (seen_states[2].get("blocked_tiles") or [])
    # 第 3 拍为过渡帧未盲查；直到第 4 拍才核验 1 次；回调包含 [False, True]
    assert hrec.verify_calls == 1
    assert notify_events == [False, True]


def test_hud_dp_glitch_above_99_rejected_and_not_clamped() -> None:
    """回归：DP 三位数误识（如 518）在识别与滤波两层均被拒收，绝不钳位成 99。"""
    from dataclasses import replace

    from ark_core.perception.hud import (
        HudRecognizer,
        PureVisualHudTracker,
    )

    rec = HudRecognizer()

    class _GlitchOcr:
        def recognize_int(self, patch: np.ndarray) -> tuple[int | None, float]:
            return (518 if patch.shape[1] >= 70 else 18), 0.91

    rec.ocr = _GlitchOcr()  # type: ignore[assignment]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    val, conf = rec._recognize_cost_roi_clamped(frame, (1199, 494, 78, 44))
    assert val == 18
    assert conf > 0.8

    class _AlwaysGlitchOcr:
        def recognize_int(self, _patch: np.ndarray) -> tuple[int | None, float]:
            return 529, 0.95

    rec.ocr = _AlwaysGlitchOcr()  # type: ignore[assignment]
    assert rec._recognize_cost_roi_clamped(frame, (1199, 494, 78, 44)) == (None, 0.0)

    base_obs = rec.recognize(frame)
    tracker = PureVisualHudTracker(max_dp=99)
    obs1 = replace(base_obs, in_battle=True, cost=16, cost_confidence=0.9)
    st1 = tracker.update(obs1, now_s=1.0)
    assert st1.cost == 16
    obs_glitch = replace(base_obs, in_battle=True, cost=518, cost_confidence=0.95)
    st2 = tracker.update(obs_glitch, now_s=1.4)
    assert st2.cost == 16


def test_right_edge_clipped_pause_white_diamond_detected() -> None:
    """回归：14-18 极右缘部署格（x_720≈1220）右半纯白菱形被屏边裁切时仍能定位中心。"""
    from ark_core.perception.tile_map import detect_deploy_diamond_center

    h, w = 1080, 1920
    frame = np.full((h, w, 3), 30, dtype=np.uint8)
    cx, cy = 1831, 492
    a, b = 205.0, 200.0
    yy, xx = np.ogrid[:h, :w]
    l1 = np.abs(xx - cx) / a + np.abs(yy - cy) / b
    ring = (l1 >= 0.94) & (l1 <= 1.06)
    frame[ring] = (250, 250, 250)

    hit = detect_deploy_diamond_center(
        frame, expected_xy=(1220.8, 327.7), coord_space="720p"
    )
    assert hit is not None
    assert hit.mode == "pause_white_diamond"
    assert abs(hit.center_xy[0] - cx) <= 15.0
    assert abs(hit.center_xy[1] - cy) <= 15.0


def test_pure_action_channel_oob_rectless_slot_falls_back_to_merged_idx() -> None:
    """回归：无视觉像素框且显式 slot_index >= total 时回退压缩序 merged_idx。"""
    from bridge.pure_action_channel import PurePythonActionChannel

    ch = PurePythonActionChannel(
        stage_code="0-3",
        controller=object(),  # type: ignore[arg-type]
        projector=object(),  # type: ignore[arg-type]
    )
    ch._context_hand = [
        {"name": "A", "slot_index": 0},
        {"name": "B", "slot_index": 1},
        {"name": "C", "slot_index": 5},
    ]
    slot_idx, card_xy, total, _, _ = ch._find_hand_slot_and_rect_with_meta("C")
    assert total == 3
    assert card_xy is None
    assert slot_idx == 2
