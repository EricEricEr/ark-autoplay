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

_V11_STATE36_ACTIVE_COLS: tuple[int, ...] = (
    0,
    1,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
)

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
        self.is_v11: bool = (
            "cell_mech_extras" in self.input_names or "range_route_cov" in self.input_names
        )
        self.is_causal_v11: bool = self.is_v11 and ("chosen_slot" in self.input_names)
        self.is_v10_4: bool = (not self.is_v11) and ("coarse_vis_grid" in self.input_names)
        self.is_causal_v10_4: bool = self.is_v10_4 and ("chosen_slot" in self.input_names)
        self.is_causal: bool = self.is_causal_v11 or self.is_causal_v10_4
        if self.is_causal_v11:
            self.model_variant: str = "v11_causal"
        elif self.is_v11:
            self.model_variant = "v11"
        elif self.is_causal_v10_4:
            self.model_variant = "v10_4_causal"
        elif self.is_v10_4:
            self.model_variant = "v10_4"
        else:
            self.model_variant = "v1"
        self.expected_cell_count: int | None = self._detect_expected_cell_count()

    def _detect_expected_cell_count(self) -> int | None:
        """读取静态 ONNX 图期望的空间格数 ``C``（动态维返回 ``None``）。"""
        for target_name in ("cells", "cell_mask"):
            for inp in self.input_meta:
                if str(inp.name) == target_name and len(inp.shape) >= 2:
                    dim = inp.shape[1]
                    if isinstance(dim, int) and dim > 0:
                        return int(dim)
        return None

    @staticmethod
    def _align_spatial_feed(
        feed: dict[str, np.ndarray],
        *,
        raw_c_len: int,
        target_c_len: int,
    ) -> dict[str, np.ndarray]:
        """将任意棋盘格数 ``raw_c_len`` 零填充（或安全裁剪）对齐到静态 ONNX 格数 ``target_c_len``。

        与 ``ark_core.export.to_onnx`` 的 ``_to_grid`` / ``ray_neighbors`` 契约一致：
        填充与越界索引统一指向哨兵位 ``target_c_len``（丢弃的 ``+1`` 零槽），
        ``cell_mask`` / ``legal`` 填充为 ``False``。
        """
        if raw_c_len <= 0 or target_c_len <= 0 or raw_c_len == target_c_len:
            return feed
        out = dict(feed)
        keep_c = min(raw_c_len, target_c_len)
        pad_c = max(0, target_c_len - raw_c_len)

        zero_pad_keys = (
            "cells",
            "pair",
            "deploy_recency",
            "v8_cell_extras",
            "v9_cell_extras",
            "cell_mech_extras",
            "coarse_vis_grid",
            "cell_rc",
        )
        raw_rc = out.get("cell_rc")
        for key in zero_pad_keys:
            arr = out.get(key)
            if arr is None or arr.ndim < 2 or arr.shape[1] != raw_c_len:
                continue
            sliced = arr[:, :keep_c]
            if pad_c > 0:
                pad_shape = (arr.shape[0], pad_c, *arr.shape[2:])
                sliced = np.concatenate((sliced, np.zeros(pad_shape, dtype=arr.dtype)), axis=1)
            out[key] = np.ascontiguousarray(sliced)

        for key in ("cell_mask", "legal"):
            arr = out.get(key)
            if arr is None or arr.ndim < 2 or arr.shape[1] != raw_c_len:
                continue
            sliced = arr[:, :keep_c]
            if pad_c > 0:
                pad_shape = (arr.shape[0], pad_c, *arr.shape[2:])
                sliced = np.concatenate((sliced, np.zeros(pad_shape, dtype=arr.dtype)), axis=1)
            out[key] = np.ascontiguousarray(sliced)

        gi = out.get("grid_index")
        if gi is not None and gi.ndim >= 2 and gi.shape[1] == raw_c_len:
            b_sz = gi.shape[0]
            aligned_gi = np.full((b_sz, target_c_len), target_c_len, dtype=gi.dtype)
            if target_c_len == 96 and raw_rc is not None and raw_rc.shape[:2] == (b_sz, raw_c_len):
                rc_keep = raw_rc[:, :keep_c]
                rr = rc_keep[..., 0]
                cc = rc_keep[..., 1]
                in_hw = (rr >= 0) & (rr < 8) & (cc >= 0) & (cc < 12)
                mapped = np.where(in_hw, rr * 12 + cc, target_c_len).astype(gi.dtype, copy=False)
                aligned_gi[:, :keep_c] = mapped
            else:
                gi_keep = gi[:, :keep_c]
                valid = (gi_keep >= 0) & (gi_keep < target_c_len)
                aligned_gi[:, :keep_c] = np.where(valid, gi_keep, target_c_len)
            out["grid_index"] = aligned_gi

        rays = out.get("ray_neighbors")
        if rays is not None and rays.ndim >= 2 and rays.shape[1] == raw_c_len:
            r_keep = rays[:, :keep_c]
            valid_r = (r_keep >= 0) & (r_keep < keep_c)
            r_mapped = np.where(valid_r, r_keep, target_c_len).astype(rays.dtype, copy=False)
            if pad_c > 0:
                pad_shape = (rays.shape[0], pad_c, *rays.shape[2:])
                pad_arr = np.full(pad_shape, target_c_len, dtype=rays.dtype)
                r_mapped = np.concatenate((r_mapped, pad_arr), axis=1)
            out["ray_neighbors"] = np.ascontiguousarray(r_mapped)

        if raw_c_len > target_c_len:
            sc = out.get("slot_cell")
            if sc is not None:
                out["slot_cell"] = np.where(sc < keep_c, sc, -1).astype(sc.dtype, copy=False)

        rrc = out.get("range_route_cov")
        if rrc is not None and rrc.ndim == 4 and rrc.shape[2] == raw_c_len:
            sliced_rrc = rrc[:, :, :keep_c, :]
            if pad_c > 0:
                pad_shape = (rrc.shape[0], rrc.shape[1], pad_c, rrc.shape[3])
                sliced_rrc = np.concatenate(
                    (sliced_rrc, np.zeros(pad_shape, dtype=rrc.dtype)), axis=2
                )
            out["range_route_cov"] = np.ascontiguousarray(sliced_rrc)

        return out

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
        if name in ("action_type", "chosen_slot"):
            return np.full((batch_size,), -1, dtype=np.int64)
        raise KeyError(f"缺少 v10_4 ONNX 输入张量: {name}")

    def _resolve_v11_input(
        self,
        name: str,
        state_tensors: Mapping[str, Any],
        batch_size: int,
        c_len: int,
        s_len: int,
    ) -> np.ndarray:
        if (
            name == "chosen_slot"
            and "chosen_slot" not in state_tensors
            and "from_roster_slot" in state_tensors
        ):
            val = state_tensors["from_roster_slot"]
            return np.asarray(val)
        for cand in _V10_4_ALIASES.get(name, (name,)):
            if cand in state_tensors and state_tensors[cand] is not None:
                val = state_tensors[cand]
                if isinstance(val, bool):
                    return np.full((batch_size,), val, dtype=np.bool_)
                arr = np.asarray(val)
                if name == "state" and arr.ndim == 2 and arr.shape[-1] == 36:
                    arr = np.ascontiguousarray(arr[:, _V11_STATE36_ACTIVE_COLS])
                return arr

        if name == "cell_mech_extras":
            return np.zeros((batch_size, c_len, 32), dtype=np.float32)
        if name == "roster_mech_matchup":
            return np.zeros((batch_size, s_len, 64), dtype=np.float32)
        if name == "range_route_cov":
            return np.zeros((batch_size, s_len, c_len, 4), dtype=np.float32)
        if name == "roster_loadout":
            return np.zeros((batch_size, s_len, 368), dtype=np.float32)
        if name == "v8_stage_vec":
            return np.zeros((batch_size, 18), dtype=np.float32)
        if name == "v9_stage_vec":
            return np.zeros((batch_size, 12), dtype=np.float32)
        if name == "pair":
            return np.zeros((batch_size, c_len, 10), dtype=np.float32)
        if name == "deploy_recency":
            return np.zeros((batch_size, c_len), dtype=np.float32)
        if name in ("roster_range_id", "roster_skill_range_id"):
            return np.zeros((batch_size, s_len), dtype=np.int64)
        if name == "roster_combat_flags":
            return np.zeros((batch_size, s_len, 6), dtype=np.float32)
        if name == "chirality":
            return np.zeros((batch_size,), dtype=np.int64)
        if name == "dyn_state":
            return np.zeros((batch_size, 12), dtype=np.float32)
        if name == "slot_dyn":
            return np.zeros((batch_size, s_len, 8), dtype=np.float32)
        if name in ("slot_cell", "slot_dir"):
            return np.full((batch_size, s_len), -1, dtype=np.int64)
        return self._resolve_v10_4_input(name, state_tensors, batch_size, c_len, s_len)

    def build_ort_feed(self, state_tensors: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """根据 ONNX Session 签名自适应构造喂入字典（支持 v11 动态 C / v10_4 / v1）。"""
        cells_raw = state_tensors.get("cells")
        roster_raw = state_tensors.get("roster")
        b_sz = int(np.asarray(cells_raw).shape[0]) if cells_raw is not None else 1
        c_len = int(np.asarray(cells_raw).shape[1]) if cells_raw is not None else 1
        s_len = int(np.asarray(roster_raw).shape[1]) if roster_raw is not None else 1

        feed: dict[str, np.ndarray] = {}
        for inp in self.input_meta:
            name_str = str(inp.name)
            if self.is_v11:
                arr = self._resolve_v11_input(name_str, state_tensors, b_sz, c_len, s_len)
                if name_str == "state" and arr.ndim == 2 and arr.shape[-1] == 36:
                    exp_last = inp.shape[-1] if len(inp.shape) >= 2 else None
                    if exp_last == 21:
                        arr = np.ascontiguousarray(arr[:, _V11_STATE36_ACTIVE_COLS])
            elif self.is_v10_4:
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
            elif name_str in ("action_type", "chosen_slot"):
                if arr.ndim == 0:
                    arr = np.full((b_sz,), int(arr.item()), dtype=np.int64)
                elif arr.ndim > 1:
                    arr = np.asarray(arr, dtype=np.int64).reshape(b_sz, -1)[:, 0]

            exp_dt = _ORT_TYPE_TO_NP.get(str(inp.type))
            if exp_dt is not None and arr.dtype != exp_dt:
                arr = arr.astype(exp_dt, copy=False)
            feed[name_str] = arr
        if self.expected_cell_count is not None and c_len != self.expected_cell_count:
            feed = self._align_spatial_feed(
                feed,
                raw_c_len=c_len,
                target_c_len=self.expected_cell_count,
            )
        return feed

    def _build_feed(self, state_tensors: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return self.build_ort_feed(state_tensors)

    def infer_raw(self, state_tensors: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """执行批量原始 ONNX 前向推理，返回全部原始输出头字典。"""
        feed = self._build_feed(state_tensors)
        raw_outs = self.session.run(list(self.output_names), feed)
        return {k: np.asarray(v) for k, v in zip(self.output_names, raw_outs, strict=True)}

    @staticmethod
    def _gather_legacy_slot_feed(
        feed: dict[str, np.ndarray],
        state_tensors: Mapping[str, Any],
        slot_idx: int,
    ) -> bool:
        """为旧版非自汇聚 ONNX 同步与选中槽位一致的干员/技能范围/激活态输入。"""
        roster_arr = state_tensors.get("roster")
        if roster_arr is None:
            return False
        s_len = int(np.asarray(roster_arr).shape[1])
        if s_len <= 0:
            return False
        s_clamped = max(0, min(s_len - 1, int(slot_idx)))
        pairs = (
            ("chosen_operator", "roster"),
            ("timing_operator", "roster"),
            ("op_loadout", "roster_loadout"),
            ("timing_loadout", "roster_loadout"),
            ("op_v8_mech", "roster_v8_mech"),
            ("timing_v8_mech", "roster_v8_mech"),
            ("op_v8_matchup", "roster_v8_matchup"),
            ("timing_v8_matchup", "roster_v8_matchup"),
            ("op_v9_slot", "roster_v9_slot"),
            ("timing_v9_slot", "roster_v9_slot"),
            ("op_coarse_ally_hp", "coarse_ally_hp"),
            ("op_skill_active", "ally_skill_active"),
            ("range_id", "roster_range_id"),
            ("skill_range_id", "roster_skill_range_id"),
            ("combat_flags", "roster_combat_flags"),
            ("timing_ids", "roster_ids"),
        )
        changed = False
        for dst_k, src_k in pairs:
            if dst_k not in feed or src_k not in state_tensors:
                continue
            src_np = np.asarray(state_tensors[src_k])
            if src_np.ndim < 2 or src_np.shape[1] <= s_clamped:
                continue
            gathered = src_np[:, s_clamped].astype(feed[dst_k].dtype, copy=False)
            if gathered.shape == feed[dst_k].shape and not np.array_equal(
                feed[dst_k], gathered
            ):
                feed[dst_k] = gathered
                changed = True
            elif (
                gathered.ndim == feed[dst_k].ndim - 1
                and dst_k in ("timing_ids", "op_skill_active")
            ):
                g2 = gathered[..., None]
                if not np.array_equal(feed[dst_k], g2):
                    feed[dst_k] = g2
                    changed = True
        return changed

    def infer(
        self,
        state_tensors: Mapping[str, Any],
        *,
        legal_action_mask: np.ndarray | None = None,
        legal_slot_mask: np.ndarray | None = None,
        legal_cell_mask: np.ndarray | None = None,
        legal_deploy_slot_mask: np.ndarray | None = None,
    ) -> PolicyDecision:
        """执行 causally-consistent ONNX 前向推理（支持图内自汇聚及掩码两段重汇聚）。"""
        cells_in = state_tensors.get("cells")
        raw_c_len = int(np.asarray(cells_in).shape[1]) if cells_in is not None else None
        feed = self._build_feed(state_tensors)
        t0 = time.perf_counter()
        raw_outs = self.session.run(list(self.output_names), feed)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        out_map: dict[str, np.ndarray] = {
            k: np.asarray(v) for k, v in zip(self.output_names, raw_outs, strict=True)
        }

        raw_act_logits = np.asarray(out_map["action"][0], dtype=np.float32).copy()
        raw_op_logits = np.asarray(out_map["operator"][0], dtype=np.float32).copy()
        raw_act_idx = int(np.argmax(raw_act_logits))
        raw_slot_idx = int(np.argmax(raw_op_logits))

        act_logits = raw_act_logits.copy()
        if legal_action_mask is not None:
            mask_a = np.asarray(legal_action_mask, dtype=bool)
            if mask_a.any():
                act_logits = np.where(mask_a, act_logits, -1e9)
        act_idx = int(np.argmax(act_logits))

        b_sz = int(np.asarray(next(iter(feed.values()))).shape[0]) if feed else 1
        # 若动作类别受 legal_action_mask 改变，先同步 action_type 重估条件化 operator 头
        if act_idx != 3 and self.is_causal and act_idx != raw_act_idx:
            feed["action_type"] = np.full((b_sz,), act_idx, dtype=np.int64)
            feed["chosen_slot"] = np.full((b_sz,), -1, dtype=np.int64)
            t_act = time.perf_counter()
            raw_outs_act = self.session.run(list(self.output_names), feed)
            latency_ms += (time.perf_counter() - t_act) * 1000.0
            out_map = {
                k: np.asarray(v) for k, v in zip(self.output_names, raw_outs_act, strict=True)
            }
            raw_op_logits = np.asarray(out_map["operator"][0], dtype=np.float32).copy()
            raw_slot_idx = int(np.argmax(raw_op_logits))

        op_logits = raw_op_logits.copy()
        if legal_slot_mask is not None:
            mask_s = np.asarray(legal_slot_mask, dtype=bool)
            if mask_s.any():
                op_logits = np.where(mask_s, op_logits, -1e9)
        if act_idx == 0 and legal_deploy_slot_mask is not None:
            mask_d = np.asarray(legal_deploy_slot_mask, dtype=bool)
            if mask_d.any():
                op_logits = np.where(mask_d, op_logits, -1e9)

        slot_idx = int(np.argmax(op_logits))

        # 若选定干员槽位受掩码（含 deploy 冷却掩码）影响而不同于当前图内汇聚槽位，
        # 或当前模型为旧版外部输入契约，则执行 Stage 2 因果重评估，消除因果倒置！
        if act_idx != 3:
            need_stage2 = False
            if self.is_causal:
                if slot_idx != raw_slot_idx:
                    feed["action_type"] = np.full((b_sz,), act_idx, dtype=np.int64)
                    feed["chosen_slot"] = np.full((b_sz,), slot_idx, dtype=np.int64)
                    need_stage2 = True
            else:
                if "action_type" in feed and act_idx != raw_act_idx:
                    feed["action_type"] = np.full((b_sz,), act_idx, dtype=np.int64)
                    need_stage2 = True
                if self._gather_legacy_slot_feed(feed, state_tensors, slot_idx):
                    need_stage2 = True
            if need_stage2:
                t1 = time.perf_counter()
                raw_outs2 = self.session.run(list(self.output_names), feed)
                latency_ms += (time.perf_counter() - t1) * 1000.0
                out_map = {
                    k: np.asarray(v)
                    for k, v in zip(self.output_names, raw_outs2, strict=True)
                }

        cell_logits = np.asarray(out_map["cell"][0], dtype=np.float32).copy()
        if raw_c_len is not None and raw_c_len > 0 and cell_logits.shape[0] != raw_c_len:
            if cell_logits.shape[0] > raw_c_len:
                cell_logits = cell_logits[:raw_c_len].copy()
            else:
                pad_n = raw_c_len - cell_logits.shape[0]
                cell_logits = np.concatenate(
                    (cell_logits, np.full((pad_n,), -1e9, dtype=np.float32)),
                    axis=0,
                )
        dir_logits = np.asarray(out_map["direction"][0], dtype=np.float32).copy()
        trig_logits = np.asarray(out_map["trigger"][0], dtype=np.float32)
        thresh_vals = np.asarray(out_map["threshold"][0], dtype=np.float32)

        if legal_cell_mask is not None:
            mask_c = np.asarray(legal_cell_mask, dtype=bool)
            if mask_c.any():
                cell_logits = np.where(mask_c, cell_logits, -1e9)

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
