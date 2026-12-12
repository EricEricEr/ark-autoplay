"""子弹时间调度器（TacticalScheduler）、默认 51 路编码器、超时兜底与异常日志测试。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ark_core.perception.hud import HudObservation, HudRecognizer

from client.capture.base import CaptureFrame
from client.input.base import InputError
from client.input.controller import ArknightsTouchController, CoordinateMapper
from client.runtime.onnx_policy import (
    ACTION_NAMES,
    FACING_NAMES,
    OnnxUnifiedPolicyRunner,
    PolicyDecision,
)
from client.scheduler import (
    AdaptiveDecisionGate,
    DefaultStaticContextEncoder,
    EncodedPolicyInputs,
    EpisodicMilestoneTracker,
    FrameToV11ContextEncoder,
    SchedulerConfig,
    TacticalScheduler,
)


class _StubCaptureBackend:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    @property
    def name(self) -> str:
        return "stub_capture"

    def is_available(self) -> bool:
        return True

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def get_size(self) -> tuple[int, int]:
        return (1280, 720)

    def capture(self) -> CaptureFrame:
        return CaptureFrame(
            image=self._frame,
            width=1280,
            height=720,
            timestamp_ns=123456,
            backend="stub_capture",
        )


class _StubTouchBackend:
    def __init__(self, *, fail_swipe: bool = False) -> None:
        self.fail_swipe = fail_swipe
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []

    @property
    def name(self) -> str:
        return "stub_touch"

    def is_available(self) -> bool:
        return True

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        del hold_ms
        self.taps.append((x, y))

    def touch_down(self, contact: int, x: int, y: int) -> None:
        del contact, x, y

    def touch_move(self, contact: int, x: int, y: int) -> None:
        del contact, x, y

    def touch_up(self, contact: int) -> None:
        del contact

    def key_press(self, android_keycode: int) -> None:
        del android_keycode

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
        if self.fail_swipe:
            raise InputError("模拟触控通道故障")
        self.swipes.append((x1, y1, x2, y2))

    def press_key(self, keycode: int) -> None:
        del keycode


class _StubPolicyRunner:
    def __init__(
        self,
        *,
        action_index: int = 0,
        delay_s: float = 0.0,
        action_logits: np.ndarray | None = None,
    ) -> None:
        self.action_index = action_index
        self.delay_s = delay_s
        self.action_logits = action_logits
        self.calls: int = 0

    def infer(
        self,
        state_tensors: Any,
        *,
        legal_action_mask: np.ndarray | None = None,
        legal_slot_mask: np.ndarray | None = None,
        legal_cell_mask: np.ndarray | None = None,
    ) -> PolicyDecision:
        del state_tensors, legal_slot_mask, legal_cell_mask
        self.calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        logits = (
            self.action_logits.copy()
            if self.action_logits is not None
            else np.array([2.0, 0.5, -1.0, 0.1], dtype=np.float32)
        )
        if legal_action_mask is not None and legal_action_mask.any():
            logits = np.where(legal_action_mask, logits, -1e9)
        if legal_action_mask is None or legal_action_mask[self.action_index]:
            idx = self.action_index
        else:
            idx = int(np.argmax(logits))
        return PolicyDecision(
            action_type=ACTION_NAMES[idx],
            action_index=idx,
            slot_index=0,
            cell_index=13,
            direction=FACING_NAMES[0],
            direction_index=0,
            trigger_type="none",
            trigger_threshold=0.0,
            latency_ms=self.delay_s * 1000.0,
            action_logits=logits,
            operator_logits=np.zeros((12,), dtype=np.float32),
            cell_logits=np.zeros((96,), dtype=np.float32),
            direction_logits=np.zeros((4,), dtype=np.float32),
        )


def test_default_static_encoder_produces_all_v10_4_inputs() -> None:
    encoder = DefaultStaticContextEncoder(grid_hw=(8, 12), squad_size=12)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hud = replace(
        HudRecognizer().recognize(frame),
        in_battle=True,
        cost=15,
        life=3,
        cost_confidence=0.9,
        life_confidence=0.9,
    )
    encoded = encoder(
        frame,
        hud,
        {
            "in_battle": True,
            "costs": 15.5,
            "max_dp": 99.0,
            "life": 3.0,
            "battle_seconds": 12.0,
            "unit_limit": 8,
            "remaining_slots": 7,
            "hand": [{"cost": 10}, {"cost": 20}],
            "deployed": [{"cell_index": 20, "direction_index": 1, "skill_ready": True}],
        },
    )
    assert encoded.grid_hw == (8, 12)
    assert encoded.legal_action_mask is not None and encoded.legal_action_mask.shape == (4,)
    assert encoded.state_tensors["cells"].shape == (1, 96, 37)
    assert encoded.state_tensors["coarse_vis_grid"].shape == (1, 96, 4)
    assert encoded.state_tensors["slot_cell"][0, 0] == 20
    assert encoded.state_tensors["slot_dir"][0, 0] == 1


def test_default_static_encoder_interoperates_with_real_v10_4_onnx_if_present() -> None:
    raw_onnx = os.environ.get("ARK_TEST_ONNX_V10_4", "").strip()
    if not raw_onnx:
        pytest.skip("未配置 ARK_TEST_ONNX_V10_4，跳过真实 ONNX 前向验证")
    default_onnx = Path(raw_onnx)
    if not default_onnx.is_file():
        pytest.skip("ARK_TEST_ONNX_V10_4 指向文件不存在，跳过真实 ONNX 前向验证")

    runner = OnnxUnifiedPolicyRunner(default_onnx, intra_op_num_threads=4, inter_op_num_threads=1)
    encoder = DefaultStaticContextEncoder()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(frame), in_battle=True, cost=20, life=3)
    encoded = encoder(frame, hud, {"in_battle": True, "costs": 20.0, "life": 3.0})
    decision = runner.infer(
        encoded.state_tensors,
        legal_action_mask=encoded.legal_action_mask,
        legal_slot_mask=encoded.legal_slot_mask,
        legal_cell_mask=encoded.legal_cell_mask,
    )
    assert decision.action_type in ACTION_NAMES


def test_scheduler_custom_encoder_and_normal_execution() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap = _StubCaptureBackend(frame)
    touch = _StubTouchBackend()
    ctrl = ArknightsTouchController(
        touch,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    runner = _StubPolicyRunner(action_index=0)

    called_custom = False

    def _custom_encoder(
        frame_rgb: np.ndarray, hud_observation: HudObservation, dynamic_raw: Any
    ) -> EncodedPolicyInputs:
        nonlocal called_custom
        called_custom = True
        base = DefaultStaticContextEncoder()(frame_rgb, hud_observation, dynamic_raw)
        return EncodedPolicyInputs(
            state_tensors=base.state_tensors,
            legal_action_mask=np.array([True, False, False, True], dtype=bool),
            legal_slot_mask=base.legal_slot_mask,
            legal_cell_mask=base.legal_cell_mask,
            grid_hw=(8, 12),
            total_hand_cards=4,
        )

    sched = TacticalScheduler(
        cap,
        runner,
        ctrl,
        config=SchedulerConfig(inference_budget_s=2.0, tick_interval_s=0.0, enable_speedup=True),
        state_encoder=_custom_encoder,
        sleep_fn=lambda _s: None,
    )
    try:
        res = sched.step()
        assert called_custom is True
        assert res.state == "EXECUTED"
        assert res.action_taken == "deploy"
        assert res.timed_out is False
        assert res.state_history == ("IDLE", "DECIDING", "EXECUTED")
        assert len(touch.taps) == 1  # speedup toggle
        assert len(touch.swipes) == 2  # deploy + direction
    finally:
        sched.close()


def test_scheduler_timeout_fallback_and_retry_anomaly_logging(tmp_path: Path) -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap = _StubCaptureBackend(frame)
    touch = _StubTouchBackend(fail_swipe=True)
    ctrl = ArknightsTouchController(
        touch,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    # 故意设置超过 inference_budget_s 的推理阻塞以触发超时兜底
    runner = _StubPolicyRunner(action_index=0, delay_s=0.25)
    anomaly_log = tmp_path / "anomaly.jsonl"

    sched = TacticalScheduler(
        cap,
        runner,
        ctrl,
        config=SchedulerConfig(
            inference_budget_s=0.05,
            max_retries=1,
            anomaly_log_path=anomaly_log,
            enable_speedup=False,
        ),
        sleep_fn=lambda _s: None,
    )
    try:
        res = sched.step()
        assert res.timed_out is True
        assert res.action_taken == "wait"
        assert res.state == "EXECUTED"  # 超时回退为合法 wait 后无需 swipe，执行成功

        # 改用未超时但强制需要 swipe 的 deploy，测试重试 1 次后写 JSONL 异常记录
        runner_fast = _StubPolicyRunner(action_index=0, delay_s=0.0)
        sched2 = TacticalScheduler(
            cap,
            runner_fast,
            ctrl,
            config=SchedulerConfig(
                inference_budget_s=2.0,
                max_retries=1,
                anomaly_log_path=anomaly_log,
                enable_speedup=False,
            ),
            state_encoder=lambda frm, hud, dyn: EncodedPolicyInputs(
                state_tensors=DefaultStaticContextEncoder()(frm, hud, dyn).state_tensors,
                legal_action_mask=np.array([True, False, False, False], dtype=bool),
                grid_hw=(8, 12),
            ),
            sleep_fn=lambda _s: None,
        )
        try:
            res2 = sched2.step()
            assert res2.state == "ANOMALY_WAIT"
            assert res2.action_taken == "wait"
            assert res2.retries == 1
            assert res2.state_history == ("IDLE", "DECIDING", "RETRY", "ANOMALY_WAIT")
            lines = anomaly_log.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 1
            rec = json.loads(lines[0])
            assert rec["state"] == "ANOMALY_WAIT"
            assert rec["fallback_action"] == "wait"
            assert rec["retries"] == 1
        finally:
            sched2.close()
    finally:
        sched.close()


def _locate_v11_lite_int8_onnx() -> Path | None:
    env_p = os.environ.get("ARK_TEST_ONNX_V11", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    dist_dir = os.environ.get("ARK_CLIENT_DIST_DIR", "").strip()
    if dist_dir:
        for sub in ("models", "dist/ArkClient/models", "_internal/models"):
            cand = Path(dist_dir) / sub / "v11_lite_int8.onnx"
            if cand.is_file():
                return cand
    return None


def test_scheduler_auto_detects_v11_context_mode_and_episodic_memory() -> None:
    class _V11StubRunner(_StubPolicyRunner):
        is_v11 = True
        is_causal_v11 = True
        model_variant = "v11_causal"

        def __init__(self) -> None:
            super().__init__(action_index=3)
            self.seen_keys: set[str] = set()
            self.seen_shapes: dict[str, tuple[int, ...]] = {}

        def infer(
            self,
            state_tensors: Any,
            *,
            legal_action_mask: np.ndarray | None = None,
            legal_slot_mask: np.ndarray | None = None,
            legal_cell_mask: np.ndarray | None = None,
        ) -> PolicyDecision:
            self.seen_keys = set(state_tensors.keys())
            self.seen_shapes = {
                k: tuple(np.asarray(v).shape) for k, v in state_tensors.items()
            }
            return super().infer(
                state_tensors,
                legal_action_mask=legal_action_mask,
                legal_slot_mask=legal_slot_mask,
                legal_cell_mask=legal_cell_mask,
            )

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap = _StubCaptureBackend(frame)
    touch = _StubTouchBackend()
    ctrl = ArknightsTouchController(
        touch,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    runner = _V11StubRunner()
    sched = TacticalScheduler(
        cap,
        runner,
        ctrl,
        config=SchedulerConfig(
            context_mode="auto",
            grid_hw=(6, 10),
            enable_speedup=False,
            enable_episodic_memory=True,
        ),
        sleep_fn=lambda _s: None,
    )
    try:
        assert isinstance(sched.state_encoder, FrameToV11ContextEncoder)
        assert sched.state_encoder.compat_mode == "v11"
        res = sched.step()
        assert res.state == "EXECUTED"
        assert "cell_mech_extras" in runner.seen_keys
        assert "range_route_cov" in runner.seen_keys
        assert runner.seen_shapes["cells"] == (1, 60, 45)
        assert runner.seen_shapes["roster"] == (1, 12, 269)
        assert runner.seen_shapes["roster_loadout"] == (1, 12, 368)
        assert runner.seen_shapes["state"] == (1, 21)
        assert runner.seen_shapes["range_route_cov"] == (1, 12, 60, 4)

        snap = sched.episodic_tracker.export_memory_snapshot()
        assert snap["schema"] == "dual_timescale_v1"
        assert len(snap["recent_window"]) == 1
    finally:
        sched.close()


def test_scheduler_action_cooldown_only_records_on_touch_success_and_masks_repeats() -> None:
    now_holder = [100.0]

    def _clock() -> float:
        return now_holder[0]

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap = _StubCaptureBackend(frame)

    # 1. 触控失败时严禁记录冷却
    bad_touch = _StubTouchBackend(fail_swipe=True)
    bad_ctrl = ArknightsTouchController(
        bad_touch, mapper=CoordinateMapper(1280, 720, 1280, 720), sleep_fn=lambda _s: None
    )
    bad_sched = TacticalScheduler(
        cap,
        _StubPolicyRunner(action_index=0),
        bad_ctrl,
        config=SchedulerConfig(
            enable_speedup=False,
            enable_action_cooldown=True,
            max_retries=0,
        ),
        state_encoder=lambda frm, hud, dyn: EncodedPolicyInputs(
            state_tensors=DefaultStaticContextEncoder()(frm, hud, dyn).state_tensors,
            legal_action_mask=np.array([True, False, False, True], dtype=bool),
            legal_slot_mask=np.array([True] + [False] * 11, dtype=bool),
            grid_hw=(8, 12),
        ),
        clock=_clock,
        sleep_fn=lambda _s: None,
    )
    try:
        res_fail = bad_sched.step()
        assert res_fail.state == "ANOMALY_WAIT"
        assert bad_sched.cooldown_gate.is_suppressed("deploy", 0, now_s=now_holder[0]) is False
    finally:
        bad_sched.close()

    # 2. 触控成功后记录冷却（2x 倍速下 deploy=0.5s），冷却窗内掩蔽并降级为 wait，过窗恢复
    good_touch = _StubTouchBackend()
    good_ctrl = ArknightsTouchController(
        good_touch, mapper=CoordinateMapper(1280, 720, 1280, 720), sleep_fn=lambda _s: None
    )
    runner = _StubPolicyRunner(action_index=0)
    sched = TacticalScheduler(
        cap,
        runner,
        good_ctrl,
        config=SchedulerConfig(
            enable_speedup=True,
            enable_action_cooldown=True,
            min_deploy_cooldown_s=1.0,
            min_retreat_cooldown_s=1.5,
        ),
        state_encoder=lambda frm, hud, dyn: EncodedPolicyInputs(
            state_tensors=DefaultStaticContextEncoder()(frm, hud, dyn).state_tensors,
            legal_action_mask=np.array([True, False, False, True], dtype=bool),
            legal_slot_mask=np.array([True] + [False] * 11, dtype=bool),
            grid_hw=(8, 12),
        ),
        clock=_clock,
        sleep_fn=lambda _s: None,
    )
    try:
        t1 = sched.step()
        assert t1.action_taken == "deploy"
        assert sched.cooldown_gate.is_suppressed("deploy", 0, now_s=now_holder[0]) is True

        # 仅推进 0.20s（2x 倍速冷却 0.50s 尚未结束），唯一合法槽位被屏蔽，自动走 wait
        now_holder[0] += 0.20
        t2 = sched.step()
        assert t2.action_taken == "wait"
        assert len(good_touch.swipes) == 2  # 仍只有第 1 拍的 deploy+dir

        # 再推进 0.40s（总计 0.60s > 0.50s），冷却解除恢复 deploy
        now_holder[0] += 0.40
        t3 = sched.step()
        assert t3.action_taken == "deploy"
        assert len(good_touch.swipes) == 4
    finally:
        sched.close()


def test_scheduler_adaptive_gate_skips_quiescent_and_wakes_on_visual_delta() -> None:
    frame_quiet = np.full((720, 1280, 3), (96, 108, 98), dtype=np.uint8)
    frame_enemy = frame_quiet.copy()
    frame_enemy[300:352, 585:645] = (48, 42, 62)
    frame_enemy[290:299, 592:642] = (12, 12, 12)
    frame_enemy[293:296, 594:626] = (236, 58, 32)

    class _SeqCap:
        def __init__(self, frames: list[np.ndarray]) -> None:
            self._frames = frames
            self._i = 0

        @property
        def name(self) -> str:
            return "seq"

        def is_available(self) -> bool:
            return True

        def connect(self) -> None:
            pass

        def close(self) -> None:
            pass

        def get_size(self) -> tuple[int, int]:
            return (1280, 720)

        def capture(self) -> CaptureFrame:
            img = self._frames[min(self._i, len(self._frames) - 1)]
            self._i += 1
            return CaptureFrame(img, 1280, 720, self._i, "seq")

    cap = _SeqCap([frame_quiet, frame_quiet, frame_quiet, frame_enemy])
    touch = _StubTouchBackend()
    ctrl = ArknightsTouchController(
        touch, mapper=CoordinateMapper(1280, 720, 1280, 720), sleep_fn=lambda _s: None
    )
    runner = _StubPolicyRunner(action_index=3)  # 第 1 拍返回 wait
    sched = TacticalScheduler(
        cap,  # type: ignore[arg-type]
        runner,
        ctrl,
        config=SchedulerConfig(
            enable_speedup=False,
            enable_adaptive_gate=True,
            adaptive_max_skip_ticks=6,
        ),
        sleep_fn=lambda _s: None,
    )
    try:
        r1 = sched.step()
        assert r1.adaptive_gate_skipped is False
        assert r1.adaptive_gate_reason == "first_tick"
        assert runner.calls == 1

        r2 = sched.step()
        assert r2.adaptive_gate_skipped is True
        assert r2.adaptive_gate_reason == "quiescent_wait"
        assert r2.action_taken == "wait"
        assert runner.calls == 1

        r3 = sched.step()
        assert r3.adaptive_gate_skipped is True
        assert runner.calls == 1

        # 第 4 拍出现敌情红血条，必须立即唤醒推理
        r4 = sched.step()
        assert r4.adaptive_gate_skipped is False
        assert r4.adaptive_gate_reason in ("enemy_visual_delta", "near_goal_alert")
        assert runner.calls == 2
    finally:
        sched.close()

    # 独立校验 AdaptiveDecisionGate 与 EpisodicMilestoneTracker 单元契约
    gate = AdaptiveDecisionGate(max_skip_ticks=2)
    assert gate.should_invoke_policy({"costs": 10.0, "in_speedup": True}) == (True, "first_tick")
    assert gate.should_invoke_policy({"costs": 10.0, "in_speedup": True}) == (
        False,
        "quiescent_wait",
    )
    tracker = EpisodicMilestoneTracker()
    snap = tracker.observe_tick(
        {"battle_seconds": 5.0, "costs": 12.0, "kills": 3, "total_kills": 10, "life": 3}
    )
    assert snap["episodic_milestones"][0]["type"] == "WaveProgress"


def test_real_v11_lite_int8_onnx_dynamic_grid_causal_and_scheduler() -> None:
    v11_onnx = _locate_v11_lite_int8_onnx()
    if v11_onnx is None:
        pytest.skip("本机未检测到 v11_lite_int8.onnx，跳过真实 M3 模型推理验证")

    runner = OnnxUnifiedPolicyRunner(v11_onnx, intra_op_num_threads=4, inter_op_num_threads=1)
    assert runner.is_v11 is True
    assert runner.is_causal_v11 is True
    assert runner.model_variant == "v11_causal"
    assert runner.expected_cell_count is None

    frame = np.full((720, 1280, 3), 82, dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(frame), in_battle=True, cost=20, life=3)
    for hw in ((6, 10), (8, 12)):
        enc = FrameToV11ContextEncoder(grid_hw=hw, squad_size=12, compat_mode="v11")
        out = enc(
            frame, hud, {"in_battle": True, "costs": 20.0, "life": 3.0, "hand": [{"cost": 10}]}
        )
        feed = runner.build_ort_feed(out.state_tensors)
        assert feed["cells"].shape == (1, hw[0] * hw[1], 45)
        assert feed["state"].shape == (1, 21)
        runner.warmup(out.state_tensors, runs=1)
        dec = runner.infer(
            out.state_tensors,
            legal_action_mask=np.array([True, False, False, True], dtype=bool),
            legal_slot_mask=np.array([False, True] + [False] * 10, dtype=bool),
            legal_cell_mask=out.legal_cell_mask,
        )
        assert dec.cell_logits.shape == (hw[0] * hw[1],)
        assert dec.latency_ms < 250.0  # 宽松 CI 保护；正常 4 核 CPU ~12ms

    # 串联 TacticalScheduler 跑通两拍
    cap = _StubCaptureBackend(frame)
    touch = _StubTouchBackend()
    ctrl = ArknightsTouchController(
        touch, mapper=CoordinateMapper(1280, 720, 1280, 720), sleep_fn=lambda _s: None
    )
    sched = TacticalScheduler(
        cap,
        runner,
        ctrl,
        config=SchedulerConfig(context_mode="auto", enable_speedup=False),
        sleep_fn=lambda _s: None,
    )
    try:
        assert isinstance(sched.state_encoder, FrameToV11ContextEncoder)
        assert sched.state_encoder.compat_mode == "v11"
        r1 = sched.step()
        assert r1.state == "EXECUTED"
        assert r1.decision is not None
    finally:
        sched.close()


def test_synthetic_hand_keys_use_slot_index_and_detect_slot_changes() -> None:
    """回归 [Major 1]：合成手牌仅含 slot_index 时不得全部冲突为 hand:slot:0。"""
    from client.scheduler import _extract_affordable_hand_keys

    keys = _extract_affordable_hand_keys(
        {
            "costs": 20.0,
            "remaining_slots": 5,
            "hand": [{"slot_index": 0, "cost": 0.0}, {"slot_index": 2, "cost": 0.0}],
        }
    )
    assert keys == frozenset({"hand:slot_idx:0", "hand:slot_idx:2"})

    gate = AdaptiveDecisionGate(max_skip_ticks=6, require_speedup_wakeup=False)
    # 第 1 拍槽位 0 可负担
    assert gate.should_invoke_policy(
        {"costs": 20.0, "hand": [{"slot_index": 0, "cost": 0.0}]}
    ) == (True, "first_tick")
    # 第 2 拍槽位 0 被用掉、换为槽位 2 可负担（即便仍位于列表下标 0，也必须识别为新槽位并唤醒）
    invoke, reason = gate.should_invoke_policy(
        {"costs": 20.0, "hand": [{"slot_index": 2, "cost": 0.0}]}
    )
    assert invoke is True
    assert reason == "new_affordable_card"


def test_deploy_cooldown_decoupled_from_skill_and_retreat_in_runner_and_scheduler() -> None:
    """回归 [Major 2 & Minor 2]：deploy 冷却绝不误屏蔽 skill/retreat，且因果重评估兼容新动作。"""
    from types import SimpleNamespace

    # 1. 构造轻量伪 v11_causal session，验证两段动作重评估 + legal_deploy_slot_mask 仅作用于 deploy
    class _FakeCausalSession:
        def __init__(self) -> None:
            self.recorded_feeds: list[tuple[int, int]] = []

        def run(self, _out_names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            a_t = int(feed["action_type"][0])
            c_s = int(feed["chosen_slot"][0])
            self.recorded_feeds.append((a_t, c_s))
            act_logits = np.array([[5.0, 2.0, 1.0, 0.0]], dtype=np.float32)
            # action_type=1 (skill) 时偏好槽位 0；默认/deploy 时偏好槽位 1
            if a_t == 1:
                op_logits = np.array([[9.0, 1.0, 0.0]], dtype=np.float32)
            else:
                op_logits = np.array([[2.0, 8.0, 0.5]], dtype=np.float32)
            cell_logits = np.zeros((1, 4), dtype=np.float32)
            cell_logits[0, max(0, min(3, c_s if c_s >= 0 else 0))] = 3.0
            return [
                act_logits,
                op_logits,
                cell_logits,
                np.zeros((1, 4), dtype=np.float32),
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
                np.zeros((1, 3), dtype=np.float32),
            ]

    runner = object.__new__(OnnxUnifiedPolicyRunner)
    fake_sess = _FakeCausalSession()
    runner.session = fake_sess  # type: ignore[assignment]
    runner.input_meta = tuple(
        SimpleNamespace(name=n, shape=[1, 4], type="tensor(float)")
        for n in ("cells", "roster", "cell_mech_extras", "action_type", "chosen_slot")
    )  # type: ignore[assignment]
    runner.input_names = ("cells", "roster", "cell_mech_extras", "action_type", "chosen_slot")
    runner.output_names = (
        "action",
        "operator",
        "cell",
        "cell_func",
        "direction",
        "trigger",
        "threshold",
    )
    runner.is_v11 = True
    runner.is_causal_v11 = True
    runner.is_v10_4 = False
    runner.is_causal_v10_4 = False
    runner.is_causal = True
    runner.model_variant = "v11_causal"
    runner.expected_cell_count = None

    dummy_tensors = {
        "cells": np.zeros((1, 4, 45), dtype=np.float32),
        "roster": np.zeros((1, 3, 269), dtype=np.float32),
        "cell_mech_extras": np.zeros((1, 4, 32), dtype=np.float32),
        "action_type": np.full((1,), -1, dtype=np.int64),
        "chosen_slot": np.full((1,), -1, dtype=np.int64),
    }

    # (a) 仅屏蔽 deploy 的槽位 1，动作仍是 deploy -> 选中槽位 0 并触发 Stage-2 重汇聚
    fake_sess.recorded_feeds.clear()
    dec_dep = runner.infer(
        dummy_tensors,
        legal_action_mask=np.array([True, True, False, True], dtype=bool),
        legal_slot_mask=np.array([True, True, False], dtype=bool),
        legal_deploy_slot_mask=np.array([True, False, False], dtype=bool),
    )
    assert dec_dep.action_type == "deploy"
    assert dec_dep.slot_index == 0
    assert (-1, -1) in fake_sess.recorded_feeds
    assert (0, 0) in fake_sess.recorded_feeds

    # (b) 屏蔽 deploy 动作本身、只许 skill/wait，同时传入全 False 的 deploy 冷却掩码
    # 必须先重评估 action_type=1 下的 operator 头（偏好槽位 0），且绝不被 deploy 冷却污染！
    fake_sess.recorded_feeds.clear()
    dec_sk = runner.infer(
        dummy_tensors,
        legal_action_mask=np.array([False, True, False, True], dtype=bool),
        legal_slot_mask=np.array([True, True, False], dtype=bool),
        legal_deploy_slot_mask=np.array([False, False, False], dtype=bool),
    )
    assert dec_sk.action_type == "skill"
    assert dec_sk.slot_index == 0
    assert (1, -1) in fake_sess.recorded_feeds

    # 2. TacticalScheduler 端到端校验：第 1 拍 deploy 槽位 0，冷却期内第 2 拍可执行 skill 槽位 0
    class _DeployThenSkillRunner:
        def __init__(self) -> None:
            self.step_no = 0
            self.seen_slot_masks: list[np.ndarray | None] = []
            self.seen_deploy_masks: list[np.ndarray | None] = []

        def infer(
            self,
            state_tensors: Any,
            *,
            legal_action_mask: np.ndarray | None = None,
            legal_slot_mask: np.ndarray | None = None,
            legal_cell_mask: np.ndarray | None = None,
            legal_deploy_slot_mask: np.ndarray | None = None,
        ) -> PolicyDecision:
            del state_tensors, legal_cell_mask
            self.step_no += 1
            self.seen_slot_masks.append(
                legal_slot_mask.copy() if legal_slot_mask is not None else None
            )
            self.seen_deploy_masks.append(
                legal_deploy_slot_mask.copy() if legal_deploy_slot_mask is not None else None
            )
            # 第 1 拍 deploy 槽位 0；第 2 拍请求 skill 槽位 0（需未被 deploy 冷却屏蔽）
            req_act = 0 if self.step_no == 1 else 1
            logits = np.array([2.0, 1.5, -1.0, 0.0], dtype=np.float32)
            if legal_action_mask is not None and not legal_action_mask[req_act]:
                req_act = int(np.argmax(np.where(legal_action_mask, logits, -1e9)))
            slot_m = legal_slot_mask if req_act != 0 else legal_deploy_slot_mask
            assert slot_m is not None and bool(slot_m[0]) is True
            return PolicyDecision(
                action_type=ACTION_NAMES[req_act],
                action_index=req_act,
                slot_index=0,
                cell_index=13,
                direction=FACING_NAMES[0],
                direction_index=0,
                trigger_type="none",
                trigger_threshold=0.0,
                latency_ms=1.0,
                action_logits=logits,
                operator_logits=np.zeros((12,), dtype=np.float32),
                cell_logits=np.zeros((96,), dtype=np.float32),
                direction_logits=np.zeros((4,), dtype=np.float32),
            )

    now_holder = [50.0]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap = _StubCaptureBackend(frame)
    touch = _StubTouchBackend()
    ctrl = ArknightsTouchController(
        touch, mapper=CoordinateMapper(1280, 720, 1280, 720), sleep_fn=lambda _s: None
    )
    ds_runner = _DeployThenSkillRunner()
    sched = TacticalScheduler(
        cap,
        ds_runner,  # type: ignore[arg-type]
        ctrl,
        config=SchedulerConfig(
            enable_speedup=False,
            enable_action_cooldown=True,
            min_deploy_cooldown_s=2.0,
        ),
        state_encoder=lambda frm, hud, dyn: EncodedPolicyInputs(
            state_tensors=DefaultStaticContextEncoder()(frm, hud, dyn).state_tensors,
            legal_action_mask=np.array([True, True, True, True], dtype=bool),
            legal_slot_mask=np.array([True] + [False] * 11, dtype=bool),
            grid_hw=(8, 12),
        ),
        clock=lambda: now_holder[0],
        sleep_fn=lambda _s: None,
    )
    try:
        r1 = sched.step()
        assert r1.action_taken == "deploy"
        now_holder[0] += 0.30  # 仍在 deploy 2.0s 冷却窗内
        r2 = sched.step()
        assert r2.action_taken == "skill"
        # 第 2 拍的 shared legal_slot_mask[0] 仍为 True，而 legal_deploy_slot_mask[0] 为 False
        assert bool(ds_runner.seen_slot_masks[1][0]) is True  # type: ignore[index]
        assert bool(ds_runner.seen_deploy_masks[1][0]) is False  # type: ignore[index]
    finally:
        sched.close()
