"""runtime.onnx_policy：玩家端 ONNX CPU 实时战术推理运行时（零 `bridge` / `torch` 依赖）。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

ACTION_NAMES: tuple[str, ...] = ("deploy", "skill", "retreat", "wait")
TRIGGER_NAMES: tuple[str, ...] = ("none", "kills", "costs")
FACING_NAMES: tuple[str, ...] = ("RIGHT", "DOWN", "LEFT", "UP")

_V10_4_ALIASES: dict[str, tuple[str, ...]] = {
    "chosen_operator": ("operator", "chosen_operator"),
    "roster_loadout": ("roster_loadout", "loadout_feats"),
    "timing_loadout": ("timing_loadout", "op_loadout"),
    "timing_v8_mech": ("timing_v8_mech", "op_v8_mech"),
    "timing_v8_matchup": ("timing_v8_matchup", "op_v8_matchup"),
    "timing_v9_slot": ("timing_v9_slot", "op_v9_slot"),
}

_ORT_TYPE_TO_NP: dict[str, np.dtype[Any]] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(bool)": np.dtype(np.bool_),
}


@dataclass(frozen=True)
class PolicyDecision:
    """单帧离散战术决策及置信度/耗时信息。"""

    action_type: str
    action_index: int
    slot_index: int
    cell_index: int
    direction: str
    direction_index: int
    trigger_type: str
    trigger_threshold: float
    latency_ms: float
    action_logits: np.ndarray
    operator_logits: np.ndarray
    cell_logits: np.ndarray
    direction_logits: np.ndarray


class OnnxUnifiedPolicyRunner:
    """加载导出的 `UnifiedTacticalPolicy` ONNX 模型并在受限 CPU 线程下执行实时推理。"""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX 模型文件不存在: {self.onnx_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(intra_op_num_threads)
        opts.inter_op_num_threads = int(inter_op_num_threads)
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_meta = tuple(self.session.get_inputs())
        self.input_names = tuple(i.name for i in self.input_meta)
        self.output_names = tuple(o.name for o in self.session.get_outputs())
        self.is_v10_4: bool = "coarse_vis_grid" in self.input_names
        self.model_variant: str = "v10_4" if self.is_v10_4 else "v1"

    def warmup(self, state_tensors: Mapping[str, Any], *, runs: int = 3) -> None:
        """预热 ORT 内存分配器与线程池，消除首帧冷启动毛刺。"""
        feed = self._build_feed(state_tensors)
        for _ in range(max(1, int(runs))):
            self.session.run(list(self.output_names), feed)

    def _resolve_v10_4_input(
        self,
        name: str,
        state_tensors: Mapping[str, Any],
        batch_size: int,
        c_len: int,
        s_len: int,
    ) -> np.ndarray:
        for cand in _V10_4_ALIASES.get(name, (name,)):
            if cand in state_tensors and state_tensors[cand] is not None:
                val = state_tensors[cand]
                if isinstance(val, bool):
                    return np.full((batch_size,), val, dtype=np.bool_)
                return np.asarray(val)

        if name == "has_stage_crates":
            return np.zeros((batch_size,), dtype=np.bool_)
        if name == "episodic_tokens":
            return np.zeros((batch_size, 16, 16), dtype=np.float32)
        if name == "episodic_mask":
            return np.zeros((batch_size, 16), dtype=np.bool_)
        if name == "recent_summary":
            rec = np.zeros((batch_size, 8), dtype=np.float32)
            rec[:, 7] = 1.0
            return rec
        if name == "coarse_vis_grid":
            return np.zeros((batch_size, c_len, 4), dtype=np.float32)
        if name == "coarse_ally_hp":
            out = np.zeros((batch_size, s_len, 2), dtype=np.float32)
            out[..., 0] = 1.0
            return out
        if name == "op_coarse_ally_hp":
            out = np.zeros((batch_size, 2), dtype=np.float32)
            out[:, 0] = 1.0
            return out
        if name == "ally_skill_active":
            return np.zeros((batch_size, s_len, 1), dtype=np.float32)
        if name == "op_skill_active":
            return np.zeros((batch_size, 1), dtype=np.float32)
        raise KeyError(f"缺少 v10_4 ONNX 输入张量: {name}")

    def _build_feed(self, state_tensors: Mapping[str, Any]) -> dict[str, np.ndarray]:
        cells_raw = state_tensors.get("cells")
        roster_raw = state_tensors.get("roster")
        b_sz = int(np.asarray(cells_raw).shape[0]) if cells_raw is not None else 1
        c_len = int(np.asarray(cells_raw).shape[1]) if cells_raw is not None else 1
        s_len = int(np.asarray(roster_raw).shape[1]) if roster_raw is not None else 1

        feed: dict[str, np.ndarray] = {}
        for inp in self.input_meta:
            name_str = str(inp.name)
            if self.is_v10_4:
                arr = self._resolve_v10_4_input(name_str, state_tensors, b_sz, c_len, s_len)
            else:
                src_key = "operator" if name_str == "chosen_operator" else name_str
                if src_key not in state_tensors:
                    raise KeyError(f"缺少 ONNX 输入张量: {name_str} (mapped={src_key})")
                arr = np.asarray(state_tensors[src_key])

            exp_rank = len(inp.shape)
            if arr.ndim == exp_rank - 1 and name_str in (
                "roster_ids",
                "timing_ids",
                "ally_skill_active",
                "op_skill_active",
            ):
                arr = arr[..., None]
            elif arr.ndim == 0 and exp_rank == 1 and name_str == "has_stage_crates":
                arr = np.full((b_sz,), bool(arr.item()), dtype=np.bool_)

            exp_dt = _ORT_TYPE_TO_NP.get(str(inp.type))
            if exp_dt is not None and arr.dtype != exp_dt:
                arr = arr.astype(exp_dt, copy=False)
            feed[name_str] = arr
        return feed

    def infer_raw(self, state_tensors: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """执行批量原始 ONNX 前向推理，返回全部原始输出头字典。"""
        feed = self._build_feed(state_tensors)
        raw_outs = self.session.run(list(self.output_names), feed)
        return {k: np.asarray(v) for k, v in zip(self.output_names, raw_outs, strict=True)}

    def infer(
        self,
        state_tensors: Mapping[str, Any],
        *,
        legal_action_mask: np.ndarray | None = None,
        legal_slot_mask: np.ndarray | None = None,
        legal_cell_mask: np.ndarray | None = None,
    ) -> PolicyDecision:
        """执行单帧 ONNX 前向推理，并应用动作/手牌/格子合法掩码后解码输出。"""
        feed = self._build_feed(state_tensors)
        t0 = time.perf_counter()
        raw_outs = self.session.run(list(self.output_names), feed)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        out_map: dict[str, np.ndarray] = {
            k: np.asarray(v) for k, v in zip(self.output_names, raw_outs, strict=True)
        }

        act_logits = np.asarray(out_map["action"][0], dtype=np.float32).copy()
        op_logits = np.asarray(out_map["operator"][0], dtype=np.float32).copy()
        cell_logits = np.asarray(out_map["cell"][0], dtype=np.float32).copy()
        dir_logits = np.asarray(out_map["direction"][0], dtype=np.float32).copy()
        trig_logits = np.asarray(out_map["trigger"][0], dtype=np.float32)
        thresh_vals = np.asarray(out_map["threshold"][0], dtype=np.float32)

        if legal_action_mask is not None:
            mask_a = np.asarray(legal_action_mask, dtype=bool)
            if mask_a.any():
                act_logits = np.where(mask_a, act_logits, -1e9)
        if legal_slot_mask is not None:
            mask_s = np.asarray(legal_slot_mask, dtype=bool)
            if mask_s.any():
                op_logits = np.where(mask_s, op_logits, -1e9)
        if legal_cell_mask is not None:
            mask_c = np.asarray(legal_cell_mask, dtype=bool)
            if mask_c.any():
                cell_logits = np.where(mask_c, cell_logits, -1e9)

        act_idx = int(np.argmax(act_logits))
        slot_idx = int(np.argmax(op_logits))
        cell_idx = int(np.argmax(cell_logits))
        dir_idx = int(np.argmax(dir_logits))
        trig_idx = int(np.argmax(trig_logits))

        return PolicyDecision(
            action_type=ACTION_NAMES[act_idx] if act_idx < len(ACTION_NAMES) else "wait",
            action_index=act_idx,
            slot_index=slot_idx,
            cell_index=cell_idx,
            direction=FACING_NAMES[dir_idx] if dir_idx < len(FACING_NAMES) else "RIGHT",
            direction_index=dir_idx,
            trigger_type=TRIGGER_NAMES[trig_idx] if trig_idx < len(TRIGGER_NAMES) else "none",
            trigger_threshold=float(thresh_vals[trig_idx]) if trig_idx < len(thresh_vals) else 0.0,
            latency_ms=latency_ms,
            action_logits=act_logits,
            operator_logits=op_logits,
            cell_logits=cell_logits,
            direction_logits=dir_logits,
        )
