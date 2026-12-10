"""子弹时间决策时序器与 ONNX 38 路因果状态编码适配器。

时序（见设计文档 §9 执行层设计）：
    抓帧（capture）→ HUD/状态感知（ark_core.perception）→ 状态张量编码
    → 本地 ONNX CPU 推理（预算 ≤ inference_budget_s，默认 2.0s；超时兜底取合法最高分动作）
    → 触控执行（input.ArknightsTouchController；失败最多重试 max_retries 次，
      再退化为 wait 并写 JSONL 异常记录）。

状态流转：
    ``IDLE -> DECIDING -> EXECUTED``
    ``IDLE -> DECIDING -> RETRY -> EXECUTED``
    ``IDLE -> DECIDING -> RETRY -> ANOMALY_WAIT``

铁律：本模块严禁导入 ``bridge``、``asst`` 或读取游戏进程内存。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from ark_core.perception.hud import HudObservation, HudRecognizer, normalize_frame_720p
from ark_core.perception.state_builder import PerceptionStateBuilder
from ark_core.perception.tile_map import BattleCameraModel

from client.capture.base import CaptureBackend
from client.input.controller import ArknightsTouchController
from client.perception_encoder import EncodedPolicyInputs, FrameToV10_4ContextEncoder
from client.runtime.onnx_policy import ACTION_NAMES, FACING_NAMES, PolicyDecision

SchedulerState = Literal["IDLE", "DECIDING", "EXECUTED", "RETRY", "ANOMALY_WAIT"]


@dataclass(frozen=True)
class SchedulerConfig:
    """战术调度时序器配置。"""

    inference_budget_s: float = 2.0
    tick_interval_s: float = 0.25
    max_retries: int = 1
    anomaly_log_path: Path | None = None
    enable_speedup: bool = True
    grid_hw: tuple[int, int] = (8, 12)
    squad_size: int = 12
    unit_limit: int = 8
    max_dp: float = 99.0
    stage_code: str = ""
    data_dir: Path | None = None
    squad: tuple[str, ...] = ()


@runtime_checkable
class StateEncoderFn(Protocol):
    """可注入状态编码回调协议：将图像帧与感知状态映射为策略张量包。"""

    def __call__(
        self,
        frame_rgb: np.ndarray,
        hud_observation: HudObservation,
        dynamic_raw: Mapping[str, Any],
        /,
    ) -> EncodedPolicyInputs: ...


@runtime_checkable
class BattleStateProvider(Protocol):
    """可注入战局上下文提供者协议（面向对象风格适配器）。"""

    def encode(
        self,
        frame_rgb: np.ndarray,
        hud_observation: HudObservation,
        dynamic_raw: Mapping[str, Any],
    ) -> EncodedPolicyInputs: ...


class PolicyRunnerProtocol(Protocol):
    """ONNX 推理器最小鸭子类型协议，便于单测注入桩对象。"""

    def infer(
        self,
        state_tensors: Mapping[str, Any],
        *,
        legal_action_mask: np.ndarray | None = None,
        legal_slot_mask: np.ndarray | None = None,
        legal_cell_mask: np.ndarray | None = None,
    ) -> PolicyDecision: ...


class DefaultStaticContextEncoder(FrameToV10_4ContextEncoder):
    """向后兼容别名（已弃用，请改用 ``FrameToV10_4ContextEncoder``）。

    内部复用真实粗视觉敌情与手牌扫描管线，同时额外保留旧非因果 52 路占位键以兼容历史调用方。
    """

    def __init__(
        self,
        *,
        grid_hw: tuple[int, int] = (8, 12),
        squad_size: int = 12,
        legal_cells: np.ndarray | None = None,
        highland_cells: frozenset[int] = frozenset(),
    ) -> None:
        super().__init__(
            grid_hw=grid_hw,
            squad_size=squad_size,
            legal_cells=legal_cells,
            highland_cells=highland_cells,
            include_legacy_keys=True,
        )


@dataclass(frozen=True)
class TickExecutionResult:
    """单拍调度执行结果与状态追踪记录。"""

    tick_index: int
    state: SchedulerState
    action_taken: str
    decision: PolicyDecision | None
    hud_observation: HudObservation
    timed_out: bool
    retries: int
    latency_ms: float
    error: str | None = None
    state_history: tuple[SchedulerState, ...] = ()


def _fallback_wait_decision(
    *,
    latency_ms: float,
    legal_action_mask: np.ndarray | None,
    legal_slot_mask: np.ndarray | None,
    legal_cell_mask: np.ndarray | None,
    squad_size: int,
    c_len: int,
) -> PolicyDecision:
    """当推理超时且无返回时，构造合法兜底决策（优先选取最高合法动作或 wait）。"""
    action_logits = np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32)
    if legal_action_mask is not None:
        mask_a = np.asarray(legal_action_mask, dtype=bool)
        if mask_a.any():
            action_logits = np.where(mask_a, action_logits, -1e9)
    act_idx = int(np.argmax(action_logits))
    op_logits = np.zeros((squad_size,), dtype=np.float32)
    if legal_slot_mask is not None:
        mask_s = np.asarray(legal_slot_mask, dtype=bool)
        if mask_s.any():
            op_logits = np.where(mask_s, op_logits, -1e9)
    cell_logits = np.zeros((c_len,), dtype=np.float32)
    if legal_cell_mask is not None:
        mask_c = np.asarray(legal_cell_mask, dtype=bool)
        if mask_c.any():
            cell_logits = np.where(mask_c, cell_logits, -1e9)
    dir_logits = np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32)
    return PolicyDecision(
        action_type=ACTION_NAMES[act_idx] if act_idx < len(ACTION_NAMES) else "wait",
        action_index=act_idx,
        slot_index=int(np.argmax(op_logits)),
        cell_index=int(np.argmax(cell_logits)),
        direction=FACING_NAMES[0],
        direction_index=0,
        trigger_type="none",
        trigger_threshold=0.0,
        latency_ms=latency_ms,
        action_logits=action_logits,
        operator_logits=op_logits,
        cell_logits=cell_logits,
        direction_logits=dir_logits,
    )


def _apply_timeout_highest_legal_action(
    decision: PolicyDecision,
    legal_action_mask: np.ndarray | None,
) -> PolicyDecision:
    """在超时场景下依据已得 logits 强制应用合法动作掩码并取最高分合法动作。"""
    logits = np.asarray(decision.action_logits, dtype=np.float32).copy()
    if legal_action_mask is not None:
        mask_a = np.asarray(legal_action_mask, dtype=bool)
        if mask_a.any():
            logits = np.where(mask_a, logits, -1e9)
    act_idx = int(np.argmax(logits))
    return PolicyDecision(
        action_type=ACTION_NAMES[act_idx] if act_idx < len(ACTION_NAMES) else "wait",
        action_index=act_idx,
        slot_index=decision.slot_index,
        cell_index=decision.cell_index,
        direction=decision.direction,
        direction_index=decision.direction_index,
        trigger_type=decision.trigger_type,
        trigger_threshold=decision.trigger_threshold,
        latency_ms=decision.latency_ms,
        action_logits=logits,
        operator_logits=decision.operator_logits,
        cell_logits=decision.cell_logits,
        direction_logits=decision.direction_logits,
    )


class TacticalScheduler:
    """子弹时间决策时序器：抓帧 → HUD 感知 → 状态编码 → 预算受控推理 → 触控执行与异常兜底。"""

    def __init__(
        self,
        capture: CaptureBackend,
        policy_runner: PolicyRunnerProtocol,
        controller: ArknightsTouchController,
        *,
        config: SchedulerConfig | None = None,
        hud_recognizer: HudRecognizer | None = None,
        state_builder: PerceptionStateBuilder | None = None,
        state_encoder: StateEncoderFn | BattleStateProvider | None = None,
        camera: BattleCameraModel | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.capture = capture
        self.policy_runner = policy_runner
        self.controller = controller
        self.config = config or SchedulerConfig()
        self.hud_recognizer = hud_recognizer or HudRecognizer()
        self.camera = camera or BattleCameraModel.default_720p(
            rows=self.config.grid_hw[0],
            cols=self.config.grid_hw[1],
        )
        self.state_builder = state_builder or PerceptionStateBuilder(camera=self.camera)
        self.state_encoder: StateEncoderFn | BattleStateProvider = (
            state_encoder
            if state_encoder is not None
            else FrameToV10_4ContextEncoder(
                grid_hw=(
                    None
                    if (self.config.stage_code and self.config.data_dir)
                    else self.config.grid_hw
                ),
                squad_size=self.config.squad_size,
                stage_code=self.config.stage_code,
                data_dir=self.config.data_dir,
                squad=self.config.squad,
                camera=self.camera,
            )
        )
        if state_encoder is None and isinstance(self.state_encoder, FrameToV10_4ContextEncoder):
            if camera is None:
                eh, ew = self.state_encoder.grid_hw
                if (eh, ew) != (self.camera.rows, self.camera.cols):
                    self.camera = BattleCameraModel.default_720p(rows=eh, cols=ew)
                    self.state_encoder.enemy_detector.camera = self.camera
                    self.state_builder.camera = self.camera
        self._clock = clock
        self._sleep = sleep_fn
        self.state: SchedulerState = "IDLE"
        self.tick_index: int = 0
        self._speedup_applied: bool = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ark-infer")
        self._start_time_s: float = float(self._clock())

    def close(self) -> None:
        """释放后台推理线程池资源。"""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _encode_inputs(
        self,
        frame_rgb: np.ndarray,
        hud: HudObservation,
        dynamic_raw: Mapping[str, Any],
    ) -> EncodedPolicyInputs:
        if isinstance(self.state_encoder, BattleStateProvider):
            return self.state_encoder.encode(frame_rgb, hud, dynamic_raw)
        return self.state_encoder(frame_rgb, hud, dynamic_raw)

    def _infer_with_budget(
        self,
        encoded: EncodedPolicyInputs,
    ) -> tuple[PolicyDecision, bool, float]:
        t0 = float(self._clock())
        budget = max(0.01, float(self.config.inference_budget_s))
        c_len = encoded.grid_hw[0] * encoded.grid_hw[1]

        def _call() -> PolicyDecision:
            return self.policy_runner.infer(
                encoded.state_tensors,
                legal_action_mask=encoded.legal_action_mask,
                legal_slot_mask=encoded.legal_slot_mask,
                legal_cell_mask=encoded.legal_cell_mask,
            )

        future = self._executor.submit(_call)
        try:
            decision = future.result(timeout=budget)
        except FuturesTimeoutError:
            future.cancel()
            elapsed_ms = (float(self._clock()) - t0) * 1000.0
            fallback = _fallback_wait_decision(
                latency_ms=elapsed_ms,
                legal_action_mask=encoded.legal_action_mask,
                legal_slot_mask=encoded.legal_slot_mask,
                legal_cell_mask=encoded.legal_cell_mask,
                squad_size=self.config.squad_size,
                c_len=c_len,
            )
            return fallback, True, elapsed_ms

        elapsed_s = float(self._clock()) - t0
        elapsed_ms = max(0.0, elapsed_s * 1000.0)
        if elapsed_s > budget or (decision.latency_ms / 1000.0) > budget:
            return (
                _apply_timeout_highest_legal_action(decision, encoded.legal_action_mask),
                True,
                max(elapsed_ms, float(decision.latency_ms)),
            )
        return decision, False, max(elapsed_ms, float(decision.latency_ms))

    def _execute_action(
        self,
        decision: PolicyDecision,
        encoded: EncodedPolicyInputs,
    ) -> str:
        act = decision.action_type
        cols = max(1, int(encoded.grid_hw[1]))
        row, col = divmod(max(0, int(decision.cell_index)), cols)
        is_highland = int(decision.cell_index) in encoded.highland_cells
        if act == "deploy":
            self.controller.deploy_operator_on_tile(
                slot_index=int(decision.slot_index),
                row=row,
                col=col,
                direction=decision.direction,
                camera=self.camera,
                is_highland=is_highland,
                total_hand_cards=encoded.total_hand_cards,
            )
            return "deploy"
        if act == "skill":
            tile_xy = self.camera.tile_to_pixel(row, col, is_highland=is_highland)
            self.controller.activate_skill(tile_xy)
            return "skill"
        if act == "retreat":
            tile_xy = self.camera.tile_to_pixel(row, col, is_highland=is_highland)
            self.controller.retreat_operator(tile_xy)
            return "retreat"
        return "wait"

    def _write_anomaly_record(self, payload: Mapping[str, Any]) -> None:
        if self.config.anomaly_log_path is None:
            return
        log_path = Path(self.config.anomaly_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")

    def step(self) -> TickExecutionResult:
        """执行单拍完整闭环（抓帧 -> 感知 -> 推理 -> 执行/重试/异常记录）。"""
        self.tick_index += 1
        history: list[SchedulerState] = ["IDLE", "DECIDING"]
        self.state = "DECIDING"

        if self.config.enable_speedup and not self._speedup_applied:
            self._speedup_applied = True
            try:
                self.controller.toggle_speed()
            except Exception:
                # 倍速切换失败不应阻断核心战术节拍
                pass

        cap_frame = self.capture.capture()
        frame_rgb = normalize_frame_720p(cap_frame.image)
        hud_obs = self.hud_recognizer.recognize(frame_rgb)
        battle_seconds = max(0.0, float(self._clock()) - self._start_time_s)
        dynamic_raw = self.state_builder.build_dynamic_raw(
            hud_obs,
            battle_seconds=battle_seconds,
            max_dp=self.config.max_dp,
            unit_limit=self.config.unit_limit,
        )
        encoded = self._encode_inputs(frame_rgb, hud_obs, dynamic_raw)
        decision, timed_out, latency_ms = self._infer_with_budget(encoded)

        retries = 0
        last_err: str | None = None
        action_taken = "wait"
        max_retries = max(0, int(self.config.max_retries))

        for attempt in range(max_retries + 1):
            try:
                action_taken = self._execute_action(decision, encoded)
                self.state = "EXECUTED"
                history.append("EXECUTED")
                self.state = "IDLE"
                return TickExecutionResult(
                    tick_index=self.tick_index,
                    state="EXECUTED",
                    action_taken=action_taken,
                    decision=decision,
                    hud_observation=hud_obs,
                    timed_out=timed_out,
                    retries=retries,
                    latency_ms=latency_ms,
                    error=None,
                    state_history=tuple(history),
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries:
                    retries += 1
                    self.state = "RETRY"
                    history.append("RETRY")
                    continue

        self.state = "ANOMALY_WAIT"
        history.append("ANOMALY_WAIT")
        self._write_anomaly_record(
            {
                "ts": datetime.now(UTC).isoformat(),
                "tick_index": self.tick_index,
                "state": "ANOMALY_WAIT",
                "attempted_action": decision.action_type,
                "fallback_action": "wait",
                "retries": retries,
                "timed_out": timed_out,
                "latency_ms": round(latency_ms, 3),
                "cost": hud_obs.cost,
                "life": hud_obs.life,
                "in_battle": hud_obs.in_battle,
                "error": last_err,
            }
        )
        return TickExecutionResult(
            tick_index=self.tick_index,
            state="ANOMALY_WAIT",
            action_taken="wait",
            decision=decision,
            hud_observation=hud_obs,
            timed_out=timed_out,
            retries=retries,
            latency_ms=latency_ms,
            error=last_err,
            state_history=tuple(history),
        )

    def run(
        self,
        *,
        max_ticks: int = 1,
        stop_check: Callable[[], bool] | None = None,
    ) -> list[TickExecutionResult]:
        """连续运行多个战术节拍，支持外部停止信号。"""
        results: list[TickExecutionResult] = []
        limit = max(0, int(max_ticks))
        while len(results) < limit:
            if stop_check is not None and stop_check():
                break
            results.append(self.step())
            if len(results) < limit and self.config.tick_interval_s > 0.0:
                if stop_check is not None and stop_check():
                    break
                self._sleep(float(self.config.tick_interval_s))
        return results


__all__ = [
    "BattleStateProvider",
    "DefaultStaticContextEncoder",
    "EncodedPolicyInputs",
    "FrameToV10_4ContextEncoder",
    "PolicyRunnerProtocol",
    "SchedulerConfig",
    "SchedulerState",
    "StateEncoderFn",
    "TacticalScheduler",
    "TickExecutionResult",
]
