"""子弹时间决策时序器与 ONNX 51 路状态编码适配器。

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
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from ark_core.perception.hud import HudObservation, HudRecognizer, normalize_frame_720p
from ark_core.perception.state_builder import PerceptionStateBuilder
from ark_core.perception.tile_map import BattleCameraModel

from client.capture.base import CaptureBackend
from client.input.controller import ArknightsTouchController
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


@dataclass(frozen=True)
class EncodedPolicyInputs:
    """送入 ``OnnxUnifiedPolicyRunner.infer()`` 的完整张量与合法性掩码包。"""

    state_tensors: Mapping[str, Any]
    legal_action_mask: np.ndarray | None = None
    legal_slot_mask: np.ndarray | None = None
    legal_cell_mask: np.ndarray | None = None
    grid_hw: tuple[int, int] = (8, 12)
    total_hand_cards: int | None = None
    highland_cells: frozenset[int] = field(default_factory=frozenset)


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


class DefaultStaticContextEncoder:
    """轻量级默认编码器：构造与 ``retrain_v10_4`` 51 路 ONNX 输入契约对齐的张量字典。

    当客户端未挂载私有 ``StageBattleContext`` 时，
    基于 ``PerceptionStateBuilder.build_dynamic_raw()``
    与关卡基础网格尺寸 ``grid_hw`` 填充合法拓扑索引与动态标量，避免缺键触发 ``KeyError``。
    """

    def __init__(
        self,
        *,
        grid_hw: tuple[int, int] = (8, 12),
        squad_size: int = 12,
        legal_cells: np.ndarray | None = None,
        highland_cells: frozenset[int] = frozenset(),
    ) -> None:
        h, w = int(grid_hw[0]), int(grid_hw[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"grid_hw 必须为正整数二元组，收到 {grid_hw}")
        self.grid_hw = (h, w)
        self.c_len = h * w
        self.squad_size = max(1, int(squad_size))
        self.highland_cells = frozenset(int(c) for c in highland_cells)

        rr = np.arange(self.c_len, dtype=np.int64) // w
        cc = np.arange(self.c_len, dtype=np.int64) % w
        self._grid_index = np.arange(self.c_len, dtype=np.int64)[None, :]
        self._cell_rc = np.stack((rr, cc), axis=-1)[None, :, :]
        ray = np.full((1, self.c_len, 4, 3), self.c_len, dtype=np.int64)
        for d_idx, (dr, dc) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
            for step in range(1, 4):
                nr = rr + dr * step
                nc = cc + dc * step
                ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
                ray[0, :, d_idx, step - 1] = np.where(ok, nr * w + nc, self.c_len)
        self._ray_neighbors = ray

        if legal_cells is not None:
            lc = np.asarray(legal_cells, dtype=bool).reshape(-1)
            if lc.shape[0] != self.c_len:
                raise ValueError(f"legal_cells 长度应为 {self.c_len}，实际为 {lc.shape[0]}")
            self._default_legal = lc
        else:
            self._default_legal = np.ones((self.c_len,), dtype=bool)

    def __call__(
        self,
        frame_rgb: np.ndarray,
        hud_observation: HudObservation,
        dynamic_raw: Mapping[str, Any],
    ) -> EncodedPolicyInputs:
        del frame_rgb
        c_len = self.c_len
        s_len = self.squad_size

        costs = float(dynamic_raw.get("costs", 0.0) or 0.0)
        max_dp = max(1.0, float(dynamic_raw.get("max_dp", 99.0) or 99.0))
        life = float(dynamic_raw.get("life", 0.0) or 0.0)
        battle_seconds = float(dynamic_raw.get("battle_seconds", 0.0) or 0.0)
        unit_limit = max(1.0, float(dynamic_raw.get("unit_limit", 8) or 8))
        remaining_slots = float(dynamic_raw.get("remaining_slots", unit_limit) or 0.0)
        in_battle = bool(dynamic_raw.get("in_battle", hud_observation.in_battle))
        leak_detected = bool(dynamic_raw.get("leak_detected", hud_observation.leak_detected))

        hand_list = list(dynamic_raw.get("hand") or ())
        deployed_list = list(dynamic_raw.get("deployed") or ())

        state = np.zeros((1, 36), dtype=np.float32)
        state[0, 0] = np.clip(costs / max_dp, 0.0, 2.0)
        state[0, 1] = np.clip(life / 30.0, 0.0, 2.0)
        state[0, 2] = np.clip(battle_seconds / 300.0, 0.0, 2.0)
        state[0, 3] = np.clip(remaining_slots / unit_limit, 0.0, 1.0)
        state[0, 4] = 1.0 if in_battle else 0.0
        state[0, 5] = 1.0 if leak_detected else 0.0

        dyn_state = np.zeros((1, 12), dtype=np.float32)
        dyn_state[0, 0] = np.clip(costs / max_dp, 0.0, 2.0)
        dyn_state[0, 1] = np.clip(life / 30.0, 0.0, 2.0)
        dyn_state[0, 2] = np.clip(battle_seconds / 300.0, 0.0, 2.0)
        dyn_state[0, 3] = np.clip(remaining_slots / unit_limit, 0.0, 1.0)
        dyn_state[0, 4] = 1.0 if in_battle else 0.0
        dyn_state[0, 5] = 1.0 if leak_detected else 0.0

        roster_mask = np.zeros((1, s_len), dtype=bool)
        if hand_list or deployed_list:
            active_slots = min(s_len, max(len(hand_list), len(deployed_list)))
            roster_mask[0, :active_slots] = True
        else:
            roster_mask[0, : min(s_len, 4)] = True

        slot_cell = np.full((1, s_len), -1, dtype=np.int64)
        slot_dir = np.full((1, s_len), -1, dtype=np.int64)
        slot_dyn = np.zeros((1, s_len, 8), dtype=np.float32)
        for idx, dep in enumerate(deployed_list[:s_len]):
            if isinstance(dep, Mapping):
                cell_v = int(dep.get("cell_index", dep.get("cell", -1)))
                dir_v = int(dep.get("direction_index", dep.get("dir", 0)))
                if 0 <= cell_v < c_len:
                    slot_cell[0, idx] = cell_v
                    slot_dir[0, idx] = dir_v if 0 <= dir_v < 4 else 0
                slot_dyn[0, idx, 0] = 1.0
                if dep.get("skill_ready"):
                    slot_dyn[0, idx, 1] = 1.0

        for idx, card in enumerate(hand_list[:s_len]):
            if isinstance(card, Mapping):
                card_cost = float(card.get("cost", 0.0) or 0.0)
                slot_dyn[0, idx, 2] = np.clip(card_cost / max_dp, 0.0, 1.0)
                slot_dyn[0, idx, 3] = 1.0 if costs >= card_cost else 0.0

        legal_mask_1d = self._default_legal.copy()
        legal_2d = legal_mask_1d[None, :]

        op_feat = np.zeros((1, 205), dtype=np.float32)
        coarse_ally_hp = np.zeros((1, s_len, 2), dtype=np.float32)
        coarse_ally_hp[..., 0] = 1.0
        op_coarse_ally_hp = np.zeros((1, 2), dtype=np.float32)
        op_coarse_ally_hp[:, 0] = 1.0
        recent_summary = np.zeros((1, 8), dtype=np.float32)
        recent_summary[:, 7] = 1.0

        state_tensors: dict[str, Any] = {
            "cells": np.zeros((1, c_len, 37), dtype=np.float32),
            "cell_mask": np.ones((1, c_len), dtype=bool),
            "roster": np.zeros((1, s_len, 205), dtype=np.float32),
            "roster_mask": roster_mask,
            "squad_position": np.zeros((1, s_len, 3), dtype=np.float32),
            "state": state,
            "pair": np.zeros((1, c_len, 10), dtype=np.float32),
            "legal": legal_2d,
            "operator": op_feat,
            "chosen_operator": op_feat,
            "timing_operator": np.zeros((1, 205), dtype=np.float32),
            "grid_index": self._grid_index,
            "cell_rc": self._cell_rc,
            "ray_neighbors": self._ray_neighbors,
            "slot_cell": slot_cell,
            "slot_dir": slot_dir,
            "deploy_recency": np.zeros((1, c_len), dtype=np.float32),
            "roster_ids": np.arange(1, s_len + 1, dtype=np.int64)[None, :, None],
            "timing_ids": np.zeros((1, 1), dtype=np.int64),
            "range_id": np.zeros((1,), dtype=np.int64),
            "roster_range_id": np.zeros((1, s_len), dtype=np.int64),
            "chirality": np.zeros((1,), dtype=np.int64),
            "dyn_state": dyn_state,
            "slot_dyn": slot_dyn,
            "roster_loadout": np.zeros((1, s_len, 293), dtype=np.float32),
            "op_loadout": np.zeros((1, 293), dtype=np.float32),
            "timing_loadout": np.zeros((1, 293), dtype=np.float32),
            "skill_range_id": np.zeros((1,), dtype=np.int64),
            "roster_skill_range_id": np.zeros((1, s_len), dtype=np.int64),
            "combat_flags": np.zeros((1, 6), dtype=np.float32),
            "roster_combat_flags": np.zeros((1, s_len, 6), dtype=np.float32),
            "v8_cell_extras": np.zeros((1, c_len, 20), dtype=np.float32),
            "v8_stage_vec": np.zeros((1, 18), dtype=np.float32),
            "roster_v8_mech": np.zeros((1, s_len, 16), dtype=np.float32),
            "op_v8_mech": np.zeros((1, 16), dtype=np.float32),
            "timing_v8_mech": np.zeros((1, 16), dtype=np.float32),
            "roster_v8_matchup": np.zeros((1, s_len, 14), dtype=np.float32),
            "op_v8_matchup": np.zeros((1, 14), dtype=np.float32),
            "timing_v8_matchup": np.zeros((1, 14), dtype=np.float32),
            "v9_cell_extras": np.zeros((1, c_len, 14), dtype=np.float32),
            "v9_stage_vec": np.zeros((1, 12), dtype=np.float32),
            "roster_v9_slot": np.zeros((1, s_len, 36), dtype=np.float32),
            "op_v9_slot": np.zeros((1, 36), dtype=np.float32),
            "timing_v9_slot": np.zeros((1, 36), dtype=np.float32),
            "coarse_vis_grid": np.zeros((1, c_len, 4), dtype=np.float32),
            "coarse_ally_hp": coarse_ally_hp,
            "op_coarse_ally_hp": op_coarse_ally_hp,
            "ally_skill_active": np.zeros((1, s_len, 1), dtype=np.float32),
            "op_skill_active": np.zeros((1, 1), dtype=np.float32),
            "episodic_tokens": np.zeros((1, 16, 16), dtype=np.float32),
            "episodic_mask": np.zeros((1, 16), dtype=bool),
            "recent_summary": recent_summary,
            "has_stage_crates": np.zeros((1,), dtype=bool),
        }

        has_deployed = bool((slot_cell >= 0).any())
        has_legal_cells = bool(legal_mask_1d.any())
        can_deploy = in_battle and has_legal_cells and remaining_slots > 0
        legal_action_mask = np.array(
            [
                can_deploy,
                in_battle and has_deployed,
                in_battle and has_deployed,
                True,
            ],
            dtype=bool,
        )
        legal_slot_mask = roster_mask[0].copy()
        total_cards = len(hand_list) if hand_list else int(legal_slot_mask.sum())
        return EncodedPolicyInputs(
            state_tensors=state_tensors,
            legal_action_mask=legal_action_mask,
            legal_slot_mask=legal_slot_mask,
            legal_cell_mask=legal_mask_1d,
            grid_hw=self.grid_hw,
            total_hand_cards=max(1, total_cards),
            highland_cells=self.highland_cells,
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
            else DefaultStaticContextEncoder(
                grid_hw=self.config.grid_hw,
                squad_size=self.config.squad_size,
            )
        )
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
    "PolicyRunnerProtocol",
    "SchedulerConfig",
    "SchedulerState",
    "StateEncoderFn",
    "TacticalScheduler",
    "TickExecutionResult",
]
