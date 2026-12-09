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
    DefaultStaticContextEncoder,
    EncodedPolicyInputs,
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
