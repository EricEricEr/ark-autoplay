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

import inspect
import json
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from ark_core.perception.hud import (
    HudObservation,
    HudRecognizer,
    PureVisualHudTracker,
    normalize_frame_720p,
)
from ark_core.perception.state_builder import PerceptionStateBuilder
from ark_core.perception.tile_map import BattleCameraModel
from ark_core.protocol.action_cooldown import (
    DEFAULT_DEPLOY_COOLDOWN_S,
    DEFAULT_RETREAT_COOLDOWN_S,
    ActionCooldownGate,
)
from ark_core.runtime.adaptive_decision import (
    DEFAULT_MAX_SKIP_TICKS,
    AdaptiveDecisionGate,
    EpisodicMilestoneTracker,
    _extract_affordable_hand_keys,  # noqa: F401  兼容旧测试的导入路径
)
from ark_core.runtime.battle_ledger import BattleLedger

from client.capture.base import CaptureBackend
from client.input.controller import ArknightsTouchController
from client.perception_encoder import (
    EncodedPolicyInputs,
    FrameToV10_4ContextEncoder,
    FrameToV11ContextEncoder,
    _scan_bottom_hand_bar_slots,
)
from client.runtime.onnx_policy import ACTION_NAMES, FACING_NAMES, PolicyDecision

SchedulerState = Literal["IDLE", "DECIDING", "EXECUTED", "RETRY", "ANOMALY_WAIT"]
ContextMode = Literal["auto", "v11", "v10_4"]

# 门控与情景追踪器的唯一实现位于 ark_core.runtime.adaptive_decision（与 bridge 共用），
# 此处仅导入，严禁在本模块再复制一份，以免两套闭环漂移。

_BUNDLED_POLICY_CANDIDATES: tuple[str, ...] = (
    "v11_lite_int8.onnx",
    "v11_lite_fp32.onnx",
    "retrain_v10_4_int8.onnx",
    "retrain_v10_4_fp32.onnx",
)


def _resolve_default_bundled_onnx(base_dir: Path | None = None) -> Path | None:
    """探测随包分发的战术 ONNX 模型（优先 ``v11_lite_int8``，向后兜底 ``retrain_v10_4_int8``）。"""
    roots: list[Path] = []
    if base_dir is not None:
        roots.append(Path(base_dir))
    elif getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)

    candidates: list[Path] = []
    for root in roots:
        for fn in _BUNDLED_POLICY_CANDIDATES:
            candidates.append(root / "models" / fn)
            candidates.append(root / "_internal" / "models" / fn)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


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
    context_mode: ContextMode = "auto"
    enable_action_cooldown: bool = True
    enable_adaptive_gate: bool = False
    enable_episodic_memory: bool = True
    enable_hud_tracker: bool = True
    enable_battle_ledger: bool = True
    min_deploy_cooldown_s: float = DEFAULT_DEPLOY_COOLDOWN_S
    min_retreat_cooldown_s: float = DEFAULT_RETREAT_COOLDOWN_S
    adaptive_max_skip_ticks: int = DEFAULT_MAX_SKIP_TICKS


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
    adaptive_gate_skipped: bool = False
    adaptive_gate_reason: str = ""
    cooldown_suppressed: bool = False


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
        self._resolved_context_mode: Literal["v11", "v10_4"] = self._resolve_context_mode()
        if state_encoder is not None:
            self.state_encoder: StateEncoderFn | BattleStateProvider = state_encoder
        else:
            enc_grid = (
                None if (self.config.stage_code and self.config.data_dir) else self.config.grid_hw
            )
            if self._resolved_context_mode == "v11":
                self.state_encoder = FrameToV11ContextEncoder(
                    grid_hw=enc_grid,
                    squad_size=self.config.squad_size,
                    stage_code=self.config.stage_code,
                    data_dir=self.config.data_dir,
                    squad=self.config.squad,
                    camera=self.camera,
                    compat_mode="v11",
                )
            else:
                self.state_encoder = FrameToV10_4ContextEncoder(
                    grid_hw=enc_grid,
                    squad_size=self.config.squad_size,
                    stage_code=self.config.stage_code,
                    data_dir=self.config.data_dir,
                    squad=self.config.squad,
                    camera=self.camera,
                )
        if state_encoder is None and isinstance(self.state_encoder, FrameToV11ContextEncoder):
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
        self._speedup_active: bool = False
        self._prev_action_sent: bool = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ark-infer")
        self._start_time_s: float = float(self._clock())
        self.cooldown_gate = ActionCooldownGate(
            min_deploy_cooldown_s=float(self.config.min_deploy_cooldown_s),
            min_retreat_cooldown_s=float(self.config.min_retreat_cooldown_s),
            speedup_scale=0.5 if self.config.enable_speedup else 1.0,
            clock_fn=self._clock,
        )
        self.adaptive_gate = AdaptiveDecisionGate(
            max_skip_ticks=int(self.config.adaptive_max_skip_ticks),
            require_speedup_wakeup=bool(self.config.enable_speedup),
        )
        self.episodic_tracker = EpisodicMilestoneTracker()
        self.battle_ledger = BattleLedger()
        self.hud_tracker = PureVisualHudTracker(max_dp=int(self.config.max_dp))
        self._runner_accepts_deploy_mask: bool = self._detect_runner_deploy_mask_support()

    def _detect_runner_deploy_mask_support(self) -> bool:
        infer_fn = getattr(self.policy_runner, "infer", None)
        if not callable(infer_fn):
            return False
        try:
            sig = inspect.signature(infer_fn)
        except (TypeError, ValueError):
            return False
        if "legal_deploy_slot_mask" in sig.parameters:
            return True
        return any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())

    def _resolve_context_mode(self) -> Literal["v11", "v10_4"]:
        raw = str(self.config.context_mode or "auto").strip().lower()
        if raw == "v11":
            return "v11"
        if raw == "v10_4":
            return "v10_4"
        return "v11" if bool(getattr(self.policy_runner, "is_v11", False)) else "v10_4"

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
        *,
        legal_action_mask: np.ndarray | None = None,
        legal_slot_mask: np.ndarray | None = None,
        legal_cell_mask: np.ndarray | None = None,
        legal_deploy_slot_mask: np.ndarray | None = None,
    ) -> tuple[PolicyDecision, bool, float]:
        t0 = float(self._clock())
        budget = max(0.01, float(self.config.inference_budget_s))
        c_len = encoded.grid_hw[0] * encoded.grid_hw[1]
        eff_action_mask = (
            legal_action_mask if legal_action_mask is not None else encoded.legal_action_mask
        )
        eff_slot_mask = (
            legal_slot_mask if legal_slot_mask is not None else encoded.legal_slot_mask
        )
        eff_cell_mask = (
            legal_cell_mask if legal_cell_mask is not None else encoded.legal_cell_mask
        )

        def _call() -> PolicyDecision:
            if self._runner_accepts_deploy_mask and legal_deploy_slot_mask is not None:
                infer_any: Any = self.policy_runner.infer
                return infer_any(
                    encoded.state_tensors,
                    legal_action_mask=eff_action_mask,
                    legal_slot_mask=eff_slot_mask,
                    legal_cell_mask=eff_cell_mask,
                    legal_deploy_slot_mask=legal_deploy_slot_mask,
                )
            fallback_slot_mask = eff_slot_mask
            if (
                legal_deploy_slot_mask is not None
                and eff_action_mask is not None
                and len(eff_action_mask) >= 3
                and bool(eff_action_mask[0])
                and not bool(eff_action_mask[1])
                and not bool(eff_action_mask[2])
            ):
                fallback_slot_mask = legal_deploy_slot_mask
            return self.policy_runner.infer(
                encoded.state_tensors,
                legal_action_mask=eff_action_mask,
                legal_slot_mask=fallback_slot_mask,
                legal_cell_mask=eff_cell_mask,
            )

        future = self._executor.submit(_call)
        try:
            decision = future.result(timeout=budget)
        except FuturesTimeoutError:
            future.cancel()
            elapsed_ms = (float(self._clock()) - t0) * 1000.0
            fallback = _fallback_wait_decision(
                latency_ms=elapsed_ms,
                legal_action_mask=eff_action_mask,
                legal_slot_mask=eff_slot_mask,
                legal_cell_mask=eff_cell_mask,
                squad_size=self.config.squad_size,
                c_len=c_len,
            )
            return fallback, True, elapsed_ms

        elapsed_s = float(self._clock()) - t0
        elapsed_ms = max(0.0, elapsed_s * 1000.0)
        if elapsed_s > budget or (decision.latency_ms / 1000.0) > budget:
            return (
                _apply_timeout_highest_legal_action(decision, eff_action_mask),
                True,
                max(elapsed_ms, float(decision.latency_ms)),
            )
        return decision, False, max(elapsed_ms, float(decision.latency_ms))

    def _apply_cooldown_to_masks(
        self,
        encoded: EncodedPolicyInputs,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
        """在推理前构造解耦的 deploy 冷却槽位掩码（不污染 skill/retreat 共享 slot_mask）。"""
        act_mask = (
            encoded.legal_action_mask.copy() if encoded.legal_action_mask is not None else None
        )
        shared_slot_mask = (
            encoded.legal_slot_mask.copy() if encoded.legal_slot_mask is not None else None
        )
        deploy_slot_mask = (
            encoded.legal_slot_mask.copy() if encoded.legal_slot_mask is not None else None
        )
        if not self.config.enable_action_cooldown:
            return act_mask, shared_slot_mask, deploy_slot_mask, False

        any_masked = False
        now_s = float(self._clock())
        if act_mask is not None and act_mask.shape[0] > 0 and bool(act_mask[0]):
            if (
                deploy_slot_mask is not None
                and deploy_slot_mask.size > 0
                and bool(deploy_slot_mask.any())
            ):
                for s_idx in range(len(deploy_slot_mask)):
                    if bool(deploy_slot_mask[s_idx]) and self.cooldown_gate.is_suppressed(
                        "deploy", s_idx, now_s=now_s
                    ):
                        deploy_slot_mask[s_idx] = False
                        any_masked = True
                if not deploy_slot_mask.any():
                    # 仅当冷却确实屏蔽了原本全部可部署槽位，且 wait 合法时屏蔽 deploy
                    if len(act_mask) > 3 and bool(act_mask[3]):
                        act_mask[0] = False
                        any_masked = True
        return act_mask, shared_slot_mask, deploy_slot_mask, any_masked

    @staticmethod
    def _resolve_retreat_slot_key(decision: PolicyDecision, encoded: EncodedPolicyInputs) -> int:
        slot_cell = encoded.state_tensors.get("slot_cell")
        if isinstance(slot_cell, np.ndarray) and slot_cell.ndim >= 2:
            row = slot_cell[0]
            matches = np.flatnonzero(row == int(decision.cell_index))
            if matches.size > 0:
                return int(matches[0])
        return int(decision.slot_index)

    def _is_decision_cooldown_suppressed(
        self,
        decision: PolicyDecision,
        encoded: EncodedPolicyInputs,
    ) -> bool:
        if not self.config.enable_action_cooldown:
            return False
        now_s = float(self._clock())
        act = decision.action_type
        if act == "deploy":
            return self.cooldown_gate.is_suppressed(
                "deploy",
                int(decision.slot_index),
                cell_idx=int(decision.cell_index),
                is_virtual_slot=False,
                now_s=now_s,
            )
        if act == "retreat":
            r_key = self._resolve_retreat_slot_key(decision, encoded)
            return self.cooldown_gate.is_suppressed(
                "retreat",
                r_key,
                cell_idx=int(decision.cell_index),
                is_virtual_slot=False,
                now_s=now_s,
            )
        return False

    @staticmethod
    def _downgrade_decision_to_wait(decision: PolicyDecision) -> PolicyDecision:
        return PolicyDecision(
            action_type="wait",
            action_index=3,
            slot_index=decision.slot_index,
            cell_index=decision.cell_index,
            direction=decision.direction,
            direction_index=decision.direction_index,
            trigger_type=decision.trigger_type,
            trigger_threshold=decision.trigger_threshold,
            latency_ms=decision.latency_ms,
            action_logits=decision.action_logits,
            operator_logits=decision.operator_logits,
            cell_logits=decision.cell_logits,
            direction_logits=decision.direction_logits,
        )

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
        """执行单拍完整闭环（抓帧 -> 感知 -> 记忆/门控 -> 推理 -> 冷却节流 -> 执行/重试）。"""
        self.tick_index += 1
        history: list[SchedulerState] = ["IDLE", "DECIDING"]
        self.state = "DECIDING"

        if self.config.enable_speedup and not self._speedup_applied:
            self._speedup_applied = True
            try:
                self.controller.toggle_speed()
                self._speedup_active = True
                self.cooldown_gate.set_speedup_scale(0.5)
            except Exception:
                # 倍速切换失败不应阻断核心战术节拍
                self._speedup_active = False
                self.cooldown_gate.set_speedup_scale(1.0)
        elif not self.config.enable_speedup:
            self.cooldown_gate.set_speedup_scale(1.0)

        cap_frame = self.capture.capture()
        frame_rgb = normalize_frame_720p(cap_frame.image)
        now_s = float(self._clock())
        raw_hud_obs = self.hud_recognizer.recognize(frame_rgb)
        if self.config.enable_hud_tracker:
            hud_obs = self.hud_tracker.update(raw_hud_obs, now_s=now_s)
        else:
            hud_obs = raw_hud_obs

        if self.config.enable_battle_ledger and self.battle_ledger.pending_deploy is not None:
            hand_cnt_now = len(_scan_bottom_hand_bar_slots(frame_rgb, self.config.squad_size))
            self.battle_ledger.verify_or_rollback_pending_deploy(
                dp_now=hud_obs.cost,
                hand_count_now=hand_cnt_now,
            )

        battle_seconds = max(0.0, now_s - self._start_time_s)
        deployed_records = (
            self.battle_ledger.deployed_records(cols=self.camera.cols)
            if self.config.enable_battle_ledger
            else []
        )
        dynamic_raw: dict[str, Any] = dict(
            self.state_builder.build_dynamic_raw(
                hud_obs,
                battle_seconds=battle_seconds,
                max_dp=self.config.max_dp,
                unit_limit=self.config.unit_limit,
                deployed=deployed_records,
            )
        )
        dynamic_raw["in_speedup"] = self._speedup_active
        dynamic_raw["step_count"] = self.tick_index
        if self.config.enable_episodic_memory:
            mem_snap = self.episodic_tracker.observe_tick(dynamic_raw, tick=self.tick_index)
            dynamic_raw["dual_timescale_memory"] = mem_snap

        encoded = self._encode_inputs(frame_rgb, hud_obs, dynamic_raw)

        gate_skipped = False
        gate_reason = ""
        if self.config.enable_adaptive_gate:
            gate_state = dict(dynamic_raw)
            if "coarse_vis_grid" in encoded.state_tensors:
                gate_state["coarse_vis_grid"] = encoded.state_tensors["coarse_vis_grid"]
            if "coarse_ally_hp" in encoded.state_tensors:
                gate_state["coarse_ally_hp"] = encoded.state_tensors["coarse_ally_hp"]
            if not gate_state.get("hand") and "slot_dyn" in encoded.state_tensors:
                sd = np.asarray(encoded.state_tensors["slot_dyn"])
                if sd.ndim == 3 and sd.shape[0] > 0:
                    synth_hand: list[dict[str, Any]] = []
                    for s_i in range(sd.shape[1]):
                        if float(sd[0, s_i, 3]) > 0.5 and float(sd[0, s_i, 4]) < 0.5:
                            synth_hand.append({"slot_index": s_i, "cost": 0.0})
                    if synth_hand:
                        gate_state["hand"] = synth_hand
            should_invoke, gate_reason = self.adaptive_gate.should_invoke_policy(
                gate_state,
                prev_action_sent=self._prev_action_sent,
            )
            if not should_invoke:
                gate_skipped = True
                c_len = encoded.grid_hw[0] * encoded.grid_hw[1]
                decision = _fallback_wait_decision(
                    latency_ms=0.0,
                    legal_action_mask=np.array([False, False, False, True], dtype=bool),
                    legal_slot_mask=encoded.legal_slot_mask,
                    legal_cell_mask=encoded.legal_cell_mask,
                    squad_size=self.config.squad_size,
                    c_len=c_len,
                )
                timed_out, latency_ms = False, 0.0
            else:
                act_mask, slot_mask, deploy_slot_mask, _ = self._apply_cooldown_to_masks(encoded)
                decision, timed_out, latency_ms = self._infer_with_budget(
                    encoded,
                    legal_action_mask=act_mask,
                    legal_slot_mask=slot_mask,
                    legal_cell_mask=encoded.legal_cell_mask,
                    legal_deploy_slot_mask=deploy_slot_mask,
                )
        else:
            act_mask, slot_mask, deploy_slot_mask, _ = self._apply_cooldown_to_masks(encoded)
            decision, timed_out, latency_ms = self._infer_with_budget(
                encoded,
                legal_action_mask=act_mask,
                legal_slot_mask=slot_mask,
                legal_cell_mask=encoded.legal_cell_mask,
                legal_deploy_slot_mask=deploy_slot_mask,
            )

        cooldown_suppressed = False
        if not gate_skipped and self._is_decision_cooldown_suppressed(decision, encoded):
            cooldown_suppressed = True
            decision = self._downgrade_decision_to_wait(decision)

        retries = 0
        last_err: str | None = None
        action_taken = "wait"
        max_retries = max(0, int(self.config.max_retries))

        for attempt in range(max_retries + 1):
            try:
                action_taken = self._execute_action(decision, encoded)
                cols_exec = max(1, int(encoded.grid_hw[1]))
                r_exec, c_exec = divmod(max(0, int(decision.cell_index)), cols_exec)
                if self.config.enable_battle_ledger:
                    if action_taken == "deploy":
                        s_idx_exec = int(decision.slot_index)
                        op_name_exec = (
                            str(self.config.squad[s_idx_exec])
                            if 0 <= s_idx_exec < len(self.config.squad)
                            else f"slot_{s_idx_exec}"
                        )
                        self.battle_ledger.record_deploy(
                            slot_index=s_idx_exec,
                            row=r_exec,
                            col=c_exec,
                            direction=decision.direction,
                            name=op_name_exec,
                            dp_before=hud_obs.cost,
                            hand_count_before=encoded.total_hand_cards,
                            tick_index=self.tick_index,
                        )
                    elif action_taken == "retreat":
                        r_key_ledger = self._resolve_retreat_slot_key(decision, encoded)
                        self.battle_ledger.record_retreat(
                            slot_index=r_key_ledger,
                            row=r_exec,
                            col=c_exec,
                        )
                if action_taken == "retreat" and self.config.enable_hud_tracker:
                    self.hud_tracker.notify_retreat(now_s=float(self._clock()))
                if action_taken in ("deploy", "retreat") and self.config.enable_action_cooldown:
                    if action_taken == "deploy":
                        self.cooldown_gate.record_executed(
                            "deploy",
                            int(decision.slot_index),
                            cell_idx=int(decision.cell_index),
                            is_virtual_slot=False,
                        )
                    else:
                        r_key = self._resolve_retreat_slot_key(decision, encoded)
                        self.cooldown_gate.record_executed(
                            "retreat",
                            r_key,
                            cell_idx=int(decision.cell_index),
                            is_virtual_slot=False,
                        )
                if self.config.enable_episodic_memory and action_taken != "wait":
                    cols = max(1, int(encoded.grid_hw[1]))
                    r_pos, c_pos = divmod(max(0, int(decision.cell_index)), cols)
                    self.episodic_tracker.record_action(
                        {
                            "type": action_taken.capitalize(),
                            "slot_key": int(decision.slot_index),
                            "location": [c_pos, r_pos],
                            "direction": decision.direction,
                        },
                        dynamic_raw,
                        tick=self.tick_index,
                    )
                self._prev_action_sent = action_taken != "wait"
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
                    adaptive_gate_skipped=gate_skipped,
                    adaptive_gate_reason=gate_reason,
                    cooldown_suppressed=cooldown_suppressed,
                )
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries:
                    retries += 1
                    self.state = "RETRY"
                    history.append("RETRY")
                    continue

        self._prev_action_sent = False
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
            adaptive_gate_skipped=gate_skipped,
            adaptive_gate_reason=gate_reason,
            cooldown_suppressed=cooldown_suppressed,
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
    "ActionCooldownGate",
    "AdaptiveDecisionGate",
    "BattleLedger",
    "BattleStateProvider",
    "ContextMode",
    "DefaultStaticContextEncoder",
    "EncodedPolicyInputs",
    "EpisodicMilestoneTracker",
    "FrameToV10_4ContextEncoder",
    "FrameToV11ContextEncoder",
    "PolicyRunnerProtocol",
    "PureVisualHudTracker",
    "SchedulerConfig",
    "SchedulerState",
    "StateEncoderFn",
    "TacticalScheduler",
    "TickExecutionResult",
    "_resolve_default_bundled_onnx",
]
