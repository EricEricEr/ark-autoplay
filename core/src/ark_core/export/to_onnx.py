"""to_onnx：UnifiedTacticalPolicy 导出为 ONNX（OPSET 17）及精度/延迟校验。

核心设计：
1. 通过 `UnifiedPolicyExportWrapper` 将 `UnifiedTacticalPolicy.forward(data_dict)`
   适配为显式位置张量输入输出（7 个输出头：`action / operator / cell / cell_func /
   direction / trigger / threshold`），避免输入输出重名冲突。
2. 导出期上下文 `_onnx_export_compat` 修复两个真实导出隐患：
   - 将 `F.avg_pool2d(..., divisor_override=1)` 等价改写为
     `F.avg_pool2d(..., count_include_pad=True) * area`，消除
     `MultiScaleMaskedLocalConvBlock` 在 ONNX `AveragePool` 下高达 `~0.65` 的缩放误差，
     将 PyTorch vs FP32 ONNX 最大绝对误差压至 `~1e-6`；
   - 在未安装可选 `onnx` 包的轻量化客户端环境中，安全透传 PyTorch C++ `_export_onnx`
     已生成的标准 `ModelProto` 字节流。
3. 默认提供 4 核 CPU（`intra_op_num_threads=4, inter_op_num_threads=1`）下的
   ONNX Runtime 数值一致性校验与单次前向推理延迟基准测试。
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from torch import Tensor, nn
from torch.nn import functional as F

# 按真实模块签名排布的位置张量输入名（规避输入 `operator` 与输出头 `operator` 重名）
UNIFIED_ONNX_INPUT_NAMES: tuple[str, ...] = (
    "cells",
    "cell_mask",
    "roster",
    "roster_mask",
    "squad_position",
    "state",
    "pair",
    "legal",
    "chosen_operator",
    "timing_operator",
    "grid_index",
    "cell_rc",
    "ray_neighbors",
    "slot_cell",
    "slot_dir",
    "deploy_recency",
    "roster_ids",
    "timing_ids",
    "range_id",
    "roster_range_id",
    "chirality",
    "dyn_state",
    "slot_dyn",
)

UNIFIED_V10_4_ONNX_INPUT_NAMES: tuple[str, ...] = (
    *UNIFIED_ONNX_INPUT_NAMES,
    "roster_loadout",
    "op_loadout",
    "timing_loadout",
    "skill_range_id",
    "roster_skill_range_id",
    "combat_flags",
    "roster_combat_flags",
    "v8_cell_extras",
    "v8_stage_vec",
    "roster_v8_mech",
    "op_v8_mech",
    "timing_v8_mech",
    "roster_v8_matchup",
    "op_v8_matchup",
    "timing_v8_matchup",
    "v9_cell_extras",
    "v9_stage_vec",
    "roster_v9_slot",
    "op_v9_slot",
    "timing_v9_slot",
    "coarse_vis_grid",
    "coarse_ally_hp",
    "op_coarse_ally_hp",
    "ally_skill_active",
    "op_skill_active",
    "episodic_tokens",
    "episodic_mask",
    "recent_summary",
    "has_stage_crates",
)

# 无因果倒置 38 路契约：剔除全量预选占位输入，仅保留世界+全阵容状态及显式条件控制位；
# ``action_type / chosen_slot`` 传 ``< 0`` 表示在 ONNX 图内按 argmax 自动汇聚，``>= 0``
# 则支持运行时 Stage 2 掩码后重汇聚。
UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES: tuple[str, ...] = (
    "cells",
    "cell_mask",
    "roster",
    "roster_mask",
    "squad_position",
    "state",
    "pair",
    "legal",
    "grid_index",
    "cell_rc",
    "ray_neighbors",
    "slot_cell",
    "slot_dir",
    "deploy_recency",
    "roster_ids",
    "roster_range_id",
    "chirality",
    "dyn_state",
    "slot_dyn",
    "roster_loadout",
    "roster_skill_range_id",
    "roster_combat_flags",
    "v8_cell_extras",
    "v8_stage_vec",
    "roster_v8_mech",
    "roster_v8_matchup",
    "v9_cell_extras",
    "v9_stage_vec",
    "roster_v9_slot",
    "coarse_vis_grid",
    "coarse_ally_hp",
    "ally_skill_active",
    "episodic_tokens",
    "episodic_mask",
    "recent_summary",
    "has_stage_crates",
    "action_type",
    "chosen_slot",
)

UNIFIED_ONNX_OUTPUT_NAMES: tuple[str, ...] = (
    "action",
    "operator",
    "cell",
    "cell_func",
    "direction",
    "trigger",
    "threshold",
)

# v11 无因果倒置 36 路契约（SPEC §1.2）：对齐 UnifiedFeatureBuilder v11 输出 Schema
UNIFIED_V11_CAUSAL_ONNX_INPUT_NAMES: tuple[str, ...] = (
    "cells",
    "cell_mask",
    "roster",
    "roster_mask",
    "squad_position",
    "state",
    "pair",
    "legal",
    "grid_index",
    "cell_rc",
    "ray_neighbors",
    "slot_cell",
    "slot_dir",
    "deploy_recency",
    "roster_ids",
    "roster_range_id",
    "chirality",
    "dyn_state",
    "slot_dyn",
    "roster_loadout",
    "roster_skill_range_id",
    "roster_combat_flags",
    "cell_mech_extras",
    "roster_mech_matchup",
    "range_route_cov",
    "v8_stage_vec",
    "v9_stage_vec",
    "coarse_vis_grid",
    "coarse_ally_hp",
    "ally_skill_active",
    "episodic_tokens",
    "episodic_mask",
    "recent_summary",
    "has_stage_crates",
    "action_type",
    "chosen_slot",
)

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


@dataclass(frozen=True)
class HeadAccuracyMetrics:
    """单个输出头在 PyTorch 与 ONNX 之间的数值误差指标。"""

    name: str
    max_abs_diff: float
    mean_abs_diff: float
    cosine_similarity: float


@dataclass(frozen=True)
class LatencyMetrics:
    """ONNX Runtime CPU 单次前向推理延迟统计（毫秒）。"""

    intra_op_threads: int
    inter_op_threads: int
    runs: int
    median_ms: float
    mean_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


@dataclass(frozen=True)
class OnnxExportReport:
    """ONNX 导出与首轮校验完整报告。"""

    onnx_path: Path
    file_size_bytes: int
    opset_version: int
    grid_hw: tuple[int, int]
    max_legal: int
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    head_metrics: dict[str, HeadAccuracyMetrics]
    latency: LatencyMetrics


class UnifiedPolicyExportWrapper(nn.Module):
    """将字典输入/字典输出的 `UnifiedTacticalPolicy` 包装为纯张量位置签名。"""

    def __init__(
        self,
        policy: nn.Module,
        grid_hw: tuple[int, int],
        max_legal: int = 64,
        *,
        explicit_action_type: bool = False,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.max_legal = int(max_legal)
        self.explicit_action_type = bool(explicit_action_type)

    def forward(
        self,
        cells: Tensor,
        cell_mask: Tensor,
        roster: Tensor,
        roster_mask: Tensor,
        squad_position: Tensor,
        state: Tensor,
        pair: Tensor,
        legal: Tensor,
        chosen_operator: Tensor,
        timing_operator: Tensor,
        grid_index: Tensor,
        cell_rc: Tensor,
        ray_neighbors: Tensor,
        slot_cell: Tensor,
        slot_dir: Tensor,
        deploy_recency: Tensor,
        roster_ids: Tensor,
        timing_ids: Tensor,
        range_id: Tensor,
        roster_range_id: Tensor,
        chirality: Tensor,
        dyn_state: Tensor,
        slot_dyn: Tensor,
        action_type: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        data: dict[str, Any] = {
            "cells": cells,
            "cell_mask": cell_mask,
            "roster": roster,
            "roster_mask": roster_mask,
            "squad_position": squad_position,
            "state": state,
            "pair": pair,
            "legal": legal,
            "operator": chosen_operator,
            "timing_operator": timing_operator,
            "grid_index": grid_index,
            "grid_hw": self.grid_hw,
            "cell_rc": cell_rc,
            "ray_neighbors": ray_neighbors,
            "slot_cell": slot_cell,
            "slot_dir": slot_dir,
            "deploy_recency": deploy_recency,
            "roster_ids": roster_ids,
            "timing_ids": timing_ids,
            "range_id": range_id,
            "roster_range_id": roster_range_id,
            "chirality": chirality,
            "dyn_state": dyn_state,
            "slot_dyn": slot_dyn,
            "max_legal": self.max_legal,
        }
        if self.explicit_action_type and action_type is not None:
            data["action_type"] = action_type
        out = self.policy(data)
        return (
            out["action"],
            out["operator"],
            out["cell"],
            out["cell_func"],
            out["direction"],
            out["trigger"],
            out["threshold"],
        )


@contextlib.contextmanager
def _onnx_export_compat() -> Iterator[None]:
    """修复导出期 `avg_pool2d(..., divisor_override=1)` 精度偏差并兼容无 `onnx` 包环境。"""
    orig_avg_pool2d = F.avg_pool2d
    orig_where = torch.where

    def _safe_where(condition: Tensor, x: Any = None, y: Any = None) -> Any:
        if x is None and y is None:
            return orig_where(condition)
        if (
            isinstance(x, Tensor)
            and isinstance(y, Tensor)
            and x.dtype == torch.bool
            and y.dtype == torch.bool
        ):
            cond_b = condition.bool()
            return (cond_b & x) | ((~cond_b) & y)
        if isinstance(x, Tensor) and x.dtype == torch.bool and isinstance(y, bool):
            cond_b = condition.bool()
            return (cond_b & x) if not y else (cond_b & x) | (~cond_b)
        if isinstance(y, Tensor) and y.dtype == torch.bool and isinstance(x, bool):
            cond_b = condition.bool()
            return ((~cond_b) & y) if not x else cond_b | ((~cond_b) & y)
        return orig_where(condition, x, y)

    def _safe_avg_pool2d(
        input: Tensor,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        ceil_mode: bool = False,
        count_include_pad: bool = True,
        divisor_override: int | None = None,
    ) -> Tensor:
        if divisor_override == 1:
            if isinstance(kernel_size, int):
                area = float(kernel_size * kernel_size)
            else:
                area = float(kernel_size[0] * kernel_size[1])
            return (
                orig_avg_pool2d(
                    input,
                    kernel_size,
                    stride=stride,
                    padding=padding,
                    ceil_mode=ceil_mode,
                    count_include_pad=True,
                )
                * area
            )
        return orig_avg_pool2d(
            input,
            kernel_size,
            stride=stride,
            padding=padding,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
            divisor_override=divisor_override,
        )

    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils

    orig_add_fn = onnx_proto_utils._add_onnxscript_fn
    prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        import onnx  # type: ignore[import-not-found]  # noqa: F401

        has_onnx = True
    except ImportError:
        has_onnx = False

    def _passthrough_proto(model_bytes: bytes, custom_opsets: Mapping[str, int]) -> bytes:
        del custom_opsets
        return model_bytes

    F.avg_pool2d = _safe_avg_pool2d  # type: ignore[assignment]
    torch.where = _safe_where  # type: ignore[assignment]
    torch.backends.mha.set_fastpath_enabled(False)
    if not has_onnx:
        onnx_proto_utils._add_onnxscript_fn = _passthrough_proto
    try:
        yield
    finally:
        F.avg_pool2d = orig_avg_pool2d
        torch.where = orig_where
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)
        onnx_proto_utils._add_onnxscript_fn = orig_add_fn


def data_dict_to_wrapper_tuple(
    data: Mapping[str, Any],
    *,
    explicit_action_type: bool = False,
) -> tuple[Tensor, ...]:
    """将 `UnifiedTacticalPolicy` 字典输入转换为 `UnifiedPolicyExportWrapper` 位置张量元组。"""
    key_map = {
        "chosen_operator": "operator",
    }
    tensors: list[Tensor] = []
    for name in UNIFIED_ONNX_INPUT_NAMES:
        src_key = key_map.get(name, name)
        val = data[src_key]
        if not isinstance(val, Tensor):
            val = torch.as_tensor(val)
        tensors.append(val)
    if explicit_action_type:
        act = data["action_type"]
        if not isinstance(act, Tensor):
            act = torch.as_tensor(act)
        tensors.append(act)
    return tuple(tensors)


_V10_4_KEY_ALIASES: dict[str, tuple[str, ...]] = {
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


def _resolve_v10_4_field_raw(data: Mapping[str, Any], name: str) -> Any:
    """按别名优先顺序从输入字典读取字段，缺失时返回兼容默认张量。"""
    for cand in _V10_4_KEY_ALIASES.get(name, (name,)):
        if cand in data and data[cand] is not None:
            return data[cand]

    cells = data["cells"]
    b_sz = int(cells.shape[0])
    s_len = int(data["roster"].shape[1])
    c_len = int(cells.shape[1])
    dev = cells.device if isinstance(cells, Tensor) else None
    dt = cells.dtype if isinstance(cells, Tensor) else torch.float32

    def _zeros(shape: tuple[int, ...], dtype: torch.dtype | None = None) -> Tensor:
        return torch.zeros(shape, dtype=dtype or dt, device=dev)

    if name == "has_stage_crates":
        return torch.zeros((b_sz,), dtype=torch.bool, device=dev)
    if name == "episodic_tokens":
        return _zeros((b_sz, 16, 16))
    if name == "episodic_mask":
        return torch.zeros((b_sz, 16), dtype=torch.bool, device=dev)
    if name == "recent_summary":
        rec = _zeros((b_sz, 8))
        rec[:, 7] = 1.0
        return rec
    if name == "coarse_vis_grid":
        return _zeros((b_sz, c_len, 4))
    if name == "coarse_ally_hp":
        out = _zeros((b_sz, s_len, 2))
        out[..., 0] = 1.0
        return out
    if name == "op_coarse_ally_hp":
        out = _zeros((b_sz, 2))
        out[:, 0] = 1.0
        return out
    if name == "ally_skill_active":
        return _zeros((b_sz, s_len, 1))
    if name == "op_skill_active":
        return _zeros((b_sz, 1))
    if name in ("action_type", "chosen_slot"):
        return torch.full((b_sz,), -1, dtype=torch.long, device=dev)
    raise KeyError(f"输入字典缺少 v10_4 ONNX 模型所需字段: {name}")


def _normalize_v10_4_tensor(
    name: str, val: Any, batch_size: int, ref_dev: torch.device | None
) -> Tensor:
    """将输入值规范化为匹配 v10_4 ONNX 静态输入秩与数据类型的位置张量。"""
    if isinstance(val, bool):
        t = torch.full((batch_size,), val, dtype=torch.bool, device=ref_dev)
    elif isinstance(val, Tensor):
        t = val
    else:
        t = torch.as_tensor(val, device=ref_dev)

    if name == "has_stage_crates":
        if t.ndim == 0:
            t = t.view(1).expand(batch_size)
        return t.to(torch.bool)
    if name in ("action_type", "chosen_slot"):
        if t.ndim == 0:
            t = t.view(1).expand(batch_size)
        elif t.ndim > 1:
            t = t.reshape(batch_size, -1)[:, 0]
        return t.long()
    if name == "roster_ids" and t.ndim == 2:
        return t.unsqueeze(-1).long()
    if name == "timing_ids" and t.ndim == 1:
        return t.unsqueeze(-1).long()
    if name == "ally_skill_active" and t.ndim == 2:
        return t.unsqueeze(-1).float()
    if name == "op_skill_active" and t.ndim == 1:
        return t.unsqueeze(-1).float()
    return t


def data_dict_to_v10_4_wrapper_tuple(
    data: Mapping[str, Any],
    *,
    explicit_action_type: bool = False,
    causal_roster_gather: bool = False,
) -> tuple[Tensor, ...]:
    """将 `UnifiedTacticalPolicyV10_4` 字典输入转换为位置张量元组。"""
    cells = data["cells"]
    b_sz = int(cells.shape[0])
    ref_dev = cells.device if isinstance(cells, Tensor) else None
    if causal_roster_gather:
        return tuple(
            _normalize_v10_4_tensor(
                name,
                _resolve_v10_4_field_raw(
                    data,
                    "from_roster_slot"
                    if name == "chosen_slot"
                    and "chosen_slot" not in data
                    and "from_roster_slot" in data
                    else name,
                ),
                b_sz,
                ref_dev,
            )
            for name in UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES
        )
    tensors: list[Tensor] = []
    for name in UNIFIED_V10_4_ONNX_INPUT_NAMES:
        raw = _resolve_v10_4_field_raw(data, name)
        tensors.append(_normalize_v10_4_tensor(name, raw, b_sz, ref_dev))
    if explicit_action_type:
        act = data["action_type"]
        if not isinstance(act, Tensor):
            act = torch.as_tensor(act, device=ref_dev)
        tensors.append(act.long())
    return tuple(tensors)


def _resolve_v11_field_raw(data: Mapping[str, Any], name: str) -> Any:
    """按 v11 张量契约从输入字典读取字段，支持兼容默认值与 state 36->21 裁剪。"""
    if name == "chosen_slot" and "chosen_slot" not in data and "from_roster_slot" in data:
        return data["from_roster_slot"]
    for cand in _V10_4_KEY_ALIASES.get(name, (name,)):
        if cand in data and data[cand] is not None:
            return data[cand]

    cells = data["cells"]
    b_sz = int(cells.shape[0])
    s_len = int(data["roster"].shape[1])
    c_len = int(cells.shape[1])
    dev = cells.device if isinstance(cells, Tensor) else None
    dt = cells.dtype if isinstance(cells, Tensor) else torch.float32

    def _zeros(shape: tuple[int, ...], dtype: torch.dtype | None = None) -> Tensor:
        return torch.zeros(shape, dtype=dtype or dt, device=dev)

    if name == "cell_mech_extras":
        return _zeros((b_sz, c_len, 32))
    if name == "roster_mech_matchup":
        return _zeros((b_sz, s_len, 64))
    if name == "range_route_cov":
        return _zeros((b_sz, s_len, c_len, 4))
    if name == "roster_loadout":
        return _zeros((b_sz, s_len, 368))
    if name == "v8_stage_vec":
        return _zeros((b_sz, 18))
    if name == "v9_stage_vec":
        return _zeros((b_sz, 12))
    return _resolve_v10_4_field_raw(data, name)


def _normalize_v11_tensor(
    name: str, val: Any, batch_size: int, ref_dev: torch.device | None
) -> Tensor:
    t = _normalize_v10_4_tensor(name, val, batch_size, ref_dev)
    if name == "state" and t.ndim == 2 and t.shape[-1] == 36:
        idx = torch.tensor(_V11_STATE36_ACTIVE_COLS, dtype=torch.long, device=t.device)
        return t.index_select(-1, idx).contiguous()
    return t


def data_dict_to_v11_wrapper_tuple(data: Mapping[str, Any]) -> tuple[Tensor, ...]:
    """将 ``UnifiedTacticalPolicyV11`` 字典输入转换为 36 路位置张量元组。"""
    cells = data["cells"]
    b_sz = int(cells.shape[0])
    ref_dev = cells.device if isinstance(cells, Tensor) else None
    return tuple(
        _normalize_v11_tensor(name, _resolve_v11_field_raw(data, name), b_sz, ref_dev)
        for name in UNIFIED_V11_CAUSAL_ONNX_INPUT_NAMES
    )


def build_ort_feed(
    session: ort.InferenceSession,
    data: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """从策略输入字典中按 ONNX Session 实际输入名构造 numpy feed 字典（兼容 v1、v10_4 与 v11）。"""
    inputs = session.get_inputs()
    inp_names_set = {str(i.name) for i in inputs}
    is_v11 = ("cell_mech_extras" in inp_names_set) or ("range_route_cov" in inp_names_set)
    is_v10_4 = (not is_v11) and ("coarse_vis_grid" in inp_names_set)
    cells = data.get("cells")
    b_sz = int(cells.shape[0]) if cells is not None else 1

    feed: dict[str, np.ndarray] = {}
    for inp in inputs:
        inp_name = str(inp.name)
        if is_v11:
            val = _resolve_v11_field_raw(data, inp_name)
            if isinstance(val, Tensor):
                arr = val.detach().cpu().numpy()
            elif isinstance(val, bool):
                arr = np.full((b_sz,), val, dtype=np.bool_)
            else:
                arr = np.asarray(val)
            if inp_name == "state" and arr.ndim == 2 and arr.shape[-1] == 36:
                arr = np.ascontiguousarray(arr[:, _V11_STATE36_ACTIVE_COLS])
        elif is_v10_4:
            val = _resolve_v10_4_field_raw(data, inp_name)
            if isinstance(val, Tensor):
                arr = val.detach().cpu().numpy()
            elif isinstance(val, bool):
                arr = np.full((b_sz,), val, dtype=np.bool_)
            else:
                arr = np.asarray(val)
        else:
            src_key = "operator" if inp_name == "chosen_operator" else inp_name
            if src_key not in data:
                raise KeyError(f"输入字典缺少 ONNX 模型所需字段: {inp_name} (mapped={src_key})")
            val = data[src_key]
            arr = val.detach().cpu().numpy() if isinstance(val, Tensor) else np.asarray(val)

        exp_rank = len(inp.shape)
        if arr.ndim == exp_rank - 1 and inp_name in (
            "roster_ids",
            "timing_ids",
            "ally_skill_active",
            "op_skill_active",
        ):
            arr = arr[..., None]
        elif arr.ndim == 0 and exp_rank == 1 and inp_name == "has_stage_crates":
            arr = np.full((b_sz,), bool(arr.item()), dtype=np.bool_)
        elif inp_name in ("action_type", "chosen_slot"):
            if arr.ndim == 0:
                arr = np.full((b_sz,), int(arr.item()), dtype=np.int64)
            elif arr.ndim > 1:
                arr = np.asarray(arr, dtype=np.int64).reshape(b_sz, -1)[:, 0]

        exp_dt = _ORT_TYPE_TO_NP.get(str(inp.type))
        if exp_dt is not None and arr.dtype != exp_dt:
            arr = arr.astype(exp_dt, copy=False)
        feed[inp_name] = arr
    return feed


def create_ort_session(
    onnx_path: str | Path,
    *,
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
    providers: Sequence[str] = ("CPUExecutionProvider",),
) -> ort.InferenceSession:
    """创建受线程数约束的 ONNX Runtime CPU 推理会话。"""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(intra_op_num_threads)
    opts.inter_op_num_threads = int(inter_op_num_threads)
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=list(providers))


def cosine_similarity_np(a: np.ndarray, b: np.ndarray) -> float:
    """计算两张量展平后的余弦相似度（零范数时保护）。"""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def compute_head_metrics(
    reference: Mapping[str, np.ndarray | Tensor],
    candidate: Mapping[str, np.ndarray | Tensor],
    output_names: Sequence[str] = UNIFIED_ONNX_OUTPUT_NAMES,
) -> dict[str, HeadAccuracyMetrics]:
    """逐输出头计算最大绝对误差、平均绝对误差与余弦相似度。"""
    metrics: dict[str, HeadAccuracyMetrics] = {}
    for name in output_names:
        ref_v = reference[name]
        cand_v = candidate[name]
        if isinstance(ref_v, Tensor):
            ref_np = ref_v.detach().cpu().numpy()
        else:
            ref_np = np.asarray(ref_v)
        if isinstance(cand_v, Tensor):
            cand_np = cand_v.detach().cpu().numpy()
        else:
            cand_np = np.asarray(cand_v)
        diff = np.abs(ref_np.astype(np.float64) - cand_np.astype(np.float64))
        metrics[name] = HeadAccuracyMetrics(
            name=name,
            max_abs_diff=float(diff.max()),
            mean_abs_diff=float(diff.mean()),
            cosine_similarity=cosine_similarity_np(ref_np, cand_np),
        )
    return metrics


def measure_ort_latency(
    session: ort.InferenceSession,
    feed: Mapping[str, np.ndarray],
    *,
    warmup: int = 15,
    runs: int = 80,
    intra_op_threads: int = 4,
    inter_op_threads: int = 1,
) -> LatencyMetrics:
    """实测 ONNX Runtime 单次前向推理延迟（默认 4 核 CPU 线程）。"""
    out_names = [o.name for o in session.get_outputs()]
    feed_dict = dict(feed)
    for _ in range(max(warmup, 1)):
        session.run(out_names, feed_dict)
    lats: list[float] = []
    for _ in range(max(runs, 1)):
        t0 = time.perf_counter()
        session.run(out_names, feed_dict)
        lats.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lats, dtype=np.float64)
    return LatencyMetrics(
        intra_op_threads=intra_op_threads,
        inter_op_threads=inter_op_threads,
        runs=len(lats),
        median_ms=float(np.median(arr)),
        mean_ms=float(np.mean(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
    )


def export_unified_policy_to_onnx(
    policy: nn.Module,
    sample_data: Mapping[str, Any],
    output_path: str | Path,
    *,
    opset_version: int = 17,
    max_legal: int = 64,
    explicit_action_type: bool = False,
    dynamic_batch: bool = True,
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
    benchmark_runs: int = 60,
    max_fp32_diff_threshold: float = 1e-3,
) -> OnnxExportReport:
    """导出 `UnifiedTacticalPolicy` 到 ONNX 并完成数值校验与 4 核 CPU 延迟基准测试。

    注意：`sample_data["slot_cell"]` 中建议至少包含 1 个已部署干员（`>= 0`），
    以确保跟踪分支覆盖完整在场友军火力/医疗覆盖计算图。
    """
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    grid_hw = tuple(int(v) for v in sample_data["grid_hw"])
    if len(grid_hw) != 2:
        raise ValueError(f"grid_hw 必须为二元组，收到 {grid_hw!r}")
    grid_hw_2 = (grid_hw[0], grid_hw[1])

    was_training = policy.training
    policy.eval()
    wrapper = UnifiedPolicyExportWrapper(
        policy,
        grid_hw=grid_hw_2,
        max_legal=max_legal,
        explicit_action_type=explicit_action_type,
    ).eval()

    input_names = list(UNIFIED_ONNX_INPUT_NAMES)
    if explicit_action_type:
        input_names.append("action_type")
    input_tuple = data_dict_to_wrapper_tuple(
        sample_data, explicit_action_type=explicit_action_type
    )

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_batch:
        dynamic_axes = {name: {0: "batch"} for name in input_names}
        for out_name in UNIFIED_ONNX_OUTPUT_NAMES:
            dynamic_axes[out_name] = {0: "batch"}

    try:
        with torch.inference_mode(), _onnx_export_compat(), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            torch.onnx.export(
                wrapper,
                input_tuple,
                str(out_file),
                opset_version=opset_version,
                input_names=input_names,
                output_names=list(UNIFIED_ONNX_OUTPUT_NAMES),
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                dynamo=False,
            )

        session = create_ort_session(
            out_file,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )
        feed = build_ort_feed(session, sample_data)

        with torch.inference_mode():
            pt_tuple = wrapper(*input_tuple)
        pt_dict = dict(zip(UNIFIED_ONNX_OUTPUT_NAMES, pt_tuple, strict=True))

        ort_list = session.run(list(UNIFIED_ONNX_OUTPUT_NAMES), feed)
        ort_dict: dict[str, np.ndarray] = {
            k: np.asarray(v)
            for k, v in zip(UNIFIED_ONNX_OUTPUT_NAMES, ort_list, strict=True)
        }

        head_metrics = compute_head_metrics(pt_dict, ort_dict, UNIFIED_ONNX_OUTPUT_NAMES)
        for name, m in head_metrics.items():
            if not np.isfinite(m.max_abs_diff) or m.max_abs_diff > max_fp32_diff_threshold:
                raise RuntimeError(
                    f"ONNX 导出数值校验超阈值: head={name}, "
                    f"max_abs_diff={m.max_abs_diff:.6e} > {max_fp32_diff_threshold:.6e}"
                )

        latency = measure_ort_latency(
            session,
            feed,
            runs=benchmark_runs,
            intra_op_threads=intra_op_num_threads,
            inter_op_threads=inter_op_num_threads,
        )
        active_inputs = tuple(i.name for i in session.get_inputs())
        return OnnxExportReport(
            onnx_path=out_file,
            file_size_bytes=out_file.stat().st_size,
            opset_version=opset_version,
            grid_hw=grid_hw_2,
            max_legal=max_legal,
            input_names=active_inputs,
            output_names=UNIFIED_ONNX_OUTPUT_NAMES,
            head_metrics=head_metrics,
            latency=latency,
        )
    finally:
        if was_training:
            policy.train()


def _apply_zero_init_inj(inj: nn.Module | None, x: Tensor | None, ref: Tensor) -> Tensor:
    """无数据依赖分支地复现 ZeroInitBottleneckInjector，确保全零与非零工况走同一计算图。"""
    if inj is None or x is None:
        return torch.zeros_like(ref)
    down = getattr(inj, "down", None)
    up = getattr(inj, "up", None)
    gate_logit = getattr(inj, "gate_logit", None)
    if down is None or up is None or gate_logit is None:
        return torch.zeros_like(ref)
    max_gate = float(getattr(inj, "max_gate", 0.55))
    x_cast = x.to(device=ref.device, dtype=ref.dtype)
    active = (x_cast.abs().amax(dim=-1, keepdim=True) > 1e-6).to(ref.dtype)
    gate = (max_gate * torch.sigmoid(gate_logit)).to(ref.dtype)
    return active * gate * up(down(x_cast))


def _apply_v10_fast_legal_block_branchless(
    blk: nn.Module,
    cand_x: Tensor,
    cand_mask: Tensor,
    squad: Tensor,
    deployed: Tensor,
    roster_mask: Tensor,
    sq_dr: Tensor,
    sq_dc: Tensor,
    sq_dist: Tensor,
    cc_dr: Tensor,
    cc_dc: Tensor,
    cc_dist: Tensor,
) -> Tensor:
    """无 `.all().item()` 分支固化的 `_V10FastLegalBlock` 纯张量前向复现。"""
    b, k_len, d = cand_x.shape
    s_len = squad.shape[1]
    heads = int(getattr(blk, "heads"))
    head_dim = int(getattr(blk, "head_dim"))
    cm = cand_mask[..., None].to(cand_x.dtype)
    neg = -1e4

    q = blk.sq_q(blk.sq_q_norm(cand_x)).view(b, k_len, heads, head_dim).transpose(1, 2)
    kv = (
        blk.sq_kv(blk.sq_kv_norm(squad))
        .view(b, s_len, 2, heads, head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    dep_bias = (
        F.embedding(sq_dr, blk.sq_rel_row.weight)
        + F.embedding(sq_dc, blk.sq_rel_col.weight)
        + F.embedding(sq_dist, blk.sq_dist.weight)
    )
    sbias = (
        torch.where(deployed[:, None, :, None], dep_bias, blk.undeployed_bias)
        .permute(0, 3, 1, 2)
        .to(q.dtype)
    )
    safe_rm = torch.where(
        roster_mask.any(dim=-1, keepdim=True), roster_mask, torch.ones_like(roster_mask)
    )
    sbias = sbias.masked_fill(~safe_rm[:, None, None, :], neg)
    s_attn = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=sbias, dropout_p=0.0)
    cand_x = (cand_x + blk.sq_out(s_attn.transpose(1, 2).reshape(b, k_len, d))) * cm

    qkv = (
        blk.self_qkv(blk.self_norm(cand_x))
        .view(b, k_len, 3, heads, head_dim)
        .permute(2, 0, 3, 1, 4)
    )
    cbias = (
        F.embedding(cc_dr, blk.self_rel_row.weight)
        + F.embedding(cc_dc, blk.self_rel_col.weight)
        + F.embedding(cc_dist, blk.self_dist.weight)
    ).permute(0, 3, 1, 2).to(qkv.dtype)
    safe_cm = torch.where(
        cand_mask.any(dim=-1, keepdim=True), cand_mask, torch.ones_like(cand_mask)
    )
    cbias = cbias.masked_fill(~safe_cm[:, None, None, :], neg)
    c_attn = F.scaled_dot_product_attention(
        qkv[0], qkv[1], qkv[2], attn_mask=cbias, dropout_p=0.0
    )
    cand_x = (cand_x + blk.self_out(c_attn.transpose(1, 2).reshape(b, k_len, d))) * cm

    fv, fg = blk.ffn_in(blk.ffn_norm(cand_x)).chunk(2, dim=-1)
    return (cand_x + blk.ffn_out(F.silu(fg) * fv)) * cm


class UnifiedPolicyV10_4ExportWrapper(nn.Module):
    """将 `UnifiedTacticalPolicyV10_4` 包装为无分支固化的纯张量 ONNX 导出契约。

    消除模型源码中多处数据依赖 Python 控制流（如 `cell_mask.all().item()`、
    `ZeroInitBottleneckInjector` 阈值早退、`has_virtual_slot.any().item()`、
    `row_fell_back.any().item()`、`torch.equal` 与可变 `k_len`），确保单一导出
    `.onnx` 文件在空场/常规/机制/记忆/动态 batch 全工况下与原 PyTorch 模型严格对齐。
    """

    def __init__(
        self,
        policy: nn.Module,
        grid_hw: tuple[int, int],
        max_legal: int | None = None,
        *,
        explicit_action_type: bool = False,
        causal_roster_gather: bool = False,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        eff_ml = (
            int(max_legal)
            if max_legal is not None
            else int(getattr(policy, "eval_max_legal", 24))
        )
        self.max_legal = max(1, min(64, eff_ml))
        self.explicit_action_type = bool(explicit_action_type)
        self.causal_roster_gather = bool(causal_roster_gather)

    @staticmethod
    def _gather_slot_dim1(src: Tensor, slot_idx: Tensor) -> Tensor:
        """按 ``slot_idx [B]`` 从 ``src [B, S, ...]`` 在维 1 无分支汇聚选中槽位张量。"""
        s_col = slot_idx.long()[:, None]
        if src.ndim == 2:
            return src.gather(1, s_col).squeeze(1)
        idx_exp = s_col.view(-1, 1, *([1] * (src.ndim - 2))).expand(-1, 1, *src.shape[2:])
        return src.gather(1, idx_exp).squeeze(1)

    @staticmethod
    def _to_grid(values: Tensor, grid_index: Tensor, height: int, width: int) -> Tensor:
        b, _, d = values.shape
        size = height * width
        out = values.new_zeros(b, size + 1, d)
        out = out.scatter(1, grid_index[..., None].expand(-1, -1, d), values)
        return out[:, :size].view(b, height, width, d)

    @staticmethod
    def _from_grid(grid: Tensor, grid_index: Tensor) -> Tensor:
        b, h, w, d = grid.shape
        flat = grid.reshape(b, h * w, d)
        padded = torch.cat((flat, flat.new_zeros(b, 1, d)), dim=1)
        return padded.gather(1, grid_index[..., None].expand(-1, -1, d))

    def _identity_embedding(
        self, ids: Tensor, dtype: torch.dtype, expected_rank: int
    ) -> Tensor:
        p = self.policy
        vocab = int(getattr(p, "vocab"))
        ids_c = ids.long().clamp(0, vocab - 1)
        if ids_c.ndim == expected_rank - 1:
            return p.identity(ids_c).to(dtype)
        valid = (ids_c > 0).to(dtype)
        return (p.identity(ids_c).to(dtype) * valid[..., None]).sum(-2) / valid.sum(
            -1, keepdim=True
        ).clamp_min(1.0)

    def _encode_chosen_operator_branchless(
        self,
        op_vec: Tensor,
        loadout_vec: Tensor,
        op_v8_mech: Tensor,
        op_v8_matchup: Tensor,
        op_v9_slot: Tensor,
        op_coarse_ally_hp: Tensor,
        virt_gate: Tensor,
        op_skill_active: Tensor | None,
    ) -> Tensor:
        p = self.policy
        base_op = p.operator_in(op_vec)
        out = (
            base_op
            + p.loadout_inj(loadout_vec, base_op)
            + p.op_mech_inj(op_v8_mech, base_op)
            + p.op_matchup_inj(op_v8_matchup, base_op)
        )
        v_gate = virt_gate.to(device=base_op.device, dtype=base_op.dtype)
        while v_gate.ndim < base_op.ndim:
            v_gate = v_gate.unsqueeze(-1)
        mech = p.v10_mech_adapter
        out = out + v_gate * _apply_zero_init_inj(mech.v9_slot_inj, op_v9_slot, base_op)
        ally_def = mech.ally_hp_to_deficit(op_coarse_ally_hp, base_op)
        if ally_def is not None:
            out = out + v_gate * _apply_zero_init_inj(mech.coarse_ally_inj, ally_def, base_op)
        univ = getattr(p, "universal_vision_adapter", None)
        if univ is not None and ally_def is not None:
            u_feat = univ.build_ally_vision_stance_feat(ally_def, op_skill_active)
            out = out + _apply_zero_init_inj(univ.univ_ally_inj, u_feat, base_op)
        return out

    def forward(
        self,
        cells: Tensor,
        cell_mask: Tensor,
        roster: Tensor,
        roster_mask: Tensor,
        squad_position: Tensor,
        state: Tensor,
        pair: Tensor,
        legal: Tensor,
        chosen_operator: Tensor,
        timing_operator: Tensor,
        grid_index: Tensor,
        cell_rc: Tensor,
        ray_neighbors: Tensor,
        slot_cell: Tensor,
        slot_dir: Tensor,
        deploy_recency: Tensor,
        roster_ids: Tensor,
        timing_ids: Tensor,
        range_id: Tensor,
        roster_range_id: Tensor,
        chirality: Tensor,
        dyn_state: Tensor,
        slot_dyn: Tensor,
        roster_loadout: Tensor,
        op_loadout: Tensor,
        timing_loadout: Tensor,
        skill_range_id: Tensor,
        roster_skill_range_id: Tensor,
        combat_flags: Tensor,
        roster_combat_flags: Tensor,
        v8_cell_extras: Tensor,
        v8_stage_vec: Tensor,
        roster_v8_mech: Tensor,
        op_v8_mech: Tensor,
        timing_v8_mech: Tensor,
        roster_v8_matchup: Tensor,
        op_v8_matchup: Tensor,
        timing_v8_matchup: Tensor,
        v9_cell_extras: Tensor,
        v9_stage_vec: Tensor,
        roster_v9_slot: Tensor,
        op_v9_slot: Tensor,
        timing_v9_slot: Tensor,
        coarse_vis_grid: Tensor,
        coarse_ally_hp: Tensor,
        op_coarse_ally_hp: Tensor,
        ally_skill_active: Tensor,
        op_skill_active: Tensor,
        episodic_tokens: Tensor,
        episodic_mask: Tensor,
        recent_summary: Tensor,
        has_stage_crates: Tensor,
        action_type: Tensor | None = None,
        chosen_slot: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self._forward_impl(
            cells=cells,
            cell_mask=cell_mask,
            roster=roster,
            roster_mask=roster_mask,
            squad_position=squad_position,
            state=state,
            pair=pair,
            legal=legal,
            chosen_operator=chosen_operator,
            timing_operator=timing_operator,
            grid_index=grid_index,
            cell_rc=cell_rc,
            ray_neighbors=ray_neighbors,
            slot_cell=slot_cell,
            slot_dir=slot_dir,
            deploy_recency=deploy_recency,
            roster_ids=roster_ids,
            timing_ids=timing_ids,
            range_id=range_id,
            roster_range_id=roster_range_id,
            chirality=chirality,
            dyn_state=dyn_state,
            slot_dyn=slot_dyn,
            roster_loadout=roster_loadout,
            op_loadout=op_loadout,
            timing_loadout=timing_loadout,
            skill_range_id=skill_range_id,
            roster_skill_range_id=roster_skill_range_id,
            combat_flags=combat_flags,
            roster_combat_flags=roster_combat_flags,
            v8_cell_extras=v8_cell_extras,
            v8_stage_vec=v8_stage_vec,
            roster_v8_mech=roster_v8_mech,
            op_v8_mech=op_v8_mech,
            timing_v8_mech=timing_v8_mech,
            roster_v8_matchup=roster_v8_matchup,
            op_v8_matchup=op_v8_matchup,
            timing_v8_matchup=timing_v8_matchup,
            v9_cell_extras=v9_cell_extras,
            v9_stage_vec=v9_stage_vec,
            roster_v9_slot=roster_v9_slot,
            op_v9_slot=op_v9_slot,
            timing_v9_slot=timing_v9_slot,
            coarse_vis_grid=coarse_vis_grid,
            coarse_ally_hp=coarse_ally_hp,
            op_coarse_ally_hp=op_coarse_ally_hp,
            ally_skill_active=ally_skill_active,
            op_skill_active=op_skill_active,
            episodic_tokens=episodic_tokens,
            episodic_mask=episodic_mask,
            recent_summary=recent_summary,
            has_stage_crates=has_stage_crates,
            action_type=action_type,
            chosen_slot=chosen_slot,
        )

    def _forward_impl(
        self,
        *,
        cells: Tensor,
        cell_mask: Tensor,
        roster: Tensor,
        roster_mask: Tensor,
        squad_position: Tensor,
        state: Tensor,
        pair: Tensor,
        legal: Tensor,
        chosen_operator: Tensor | None,
        timing_operator: Tensor | None,
        grid_index: Tensor,
        cell_rc: Tensor,
        ray_neighbors: Tensor,
        slot_cell: Tensor,
        slot_dir: Tensor,
        deploy_recency: Tensor,
        roster_ids: Tensor,
        timing_ids: Tensor | None,
        range_id: Tensor | None,
        roster_range_id: Tensor,
        chirality: Tensor,
        dyn_state: Tensor,
        slot_dyn: Tensor,
        roster_loadout: Tensor,
        op_loadout: Tensor | None,
        timing_loadout: Tensor | None,
        skill_range_id: Tensor | None,
        roster_skill_range_id: Tensor,
        combat_flags: Tensor | None,
        roster_combat_flags: Tensor,
        v8_cell_extras: Tensor,
        v8_stage_vec: Tensor,
        roster_v8_mech: Tensor,
        op_v8_mech: Tensor | None,
        timing_v8_mech: Tensor | None,
        roster_v8_matchup: Tensor,
        op_v8_matchup: Tensor | None,
        timing_v8_matchup: Tensor | None,
        v9_cell_extras: Tensor,
        v9_stage_vec: Tensor,
        roster_v9_slot: Tensor,
        op_v9_slot: Tensor | None,
        timing_v9_slot: Tensor | None,
        coarse_vis_grid: Tensor,
        coarse_ally_hp: Tensor,
        op_coarse_ally_hp: Tensor | None,
        ally_skill_active: Tensor,
        op_skill_active: Tensor | None,
        episodic_tokens: Tensor,
        episodic_mask: Tensor,
        recent_summary: Tensor,
        has_stage_crates: Tensor,
        action_type: Tensor | None = None,
        chosen_slot: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        p = self.policy
        neg = -1e4
        facing_cnt = 4
        max_range_pts = int(p.range_offsets.shape[3])
        height, width = self.grid_hw
        size = height * width
        b, c_len, _ = cells.shape
        s_len = roster.shape[1]
        dev, dtype = cells.device, cells.dtype
        mod_width = int(p.width)
        num_r = int(p.range_offsets.shape[0])

        cell_mask_b = cell_mask.bool()
        roster_mask_b = roster_mask.bool()
        cm_f = cell_mask_b[..., None].to(dtype)
        rm_f = roster_mask_b[..., None].to(dtype)

        grid_idx = grid_index.long()
        rc = cell_rc.long()
        rays = ray_neighbors.long()
        slot_c = slot_cell.long()
        slot_d = slot_dir.long()
        chi = chirality.long().clamp(0, 1)
        r_rid = roster_range_id.long().clamp(0, num_r - 1)
        r_srid = roster_skill_range_id.long().clamp(0, num_r - 1)

        deployed = (slot_c >= 0) & (slot_c < c_len) & roster_mask_b
        dep_f = deployed.to(dtype)
        safe_slot = slot_c.clamp(0, c_len - 1)
        squad_rc = rc.gather(1, safe_slot[..., None].expand(-1, -1, 2))

        target_idx = torch.where(deployed, safe_slot, c_len)
        z_cell = cells.new_zeros(b, c_len + 1)
        slot_occ = z_cell.scatter(1, target_idx, dep_f)[:, :c_len, None]
        melee_occ = z_cell.scatter_add(1, target_idx, (roster[..., 8] * dep_f).to(dtype))[
            :, :c_len, None
        ].clamp_max(1.0)
        ranged_occ = z_cell.scatter_add(1, target_idx, (roster[..., 9] * dep_f).to(dtype))[
            :, :c_len, None
        ].clamp_max(1.0)
        recency = deploy_recency[..., None].to(dtype)

        walk = cells[..., 10:11] * cm_f
        traf = cells[..., 11:12] * cm_f
        walk_norm = walk / walk.amax(dim=1, keepdim=True).clamp_min(1e-3)
        traf_norm = traf / traf.amax(dim=1, keepdim=True).clamp_min(1e-3)

        v8_ce = v8_cell_extras.to(dtype)
        v8_sv = v8_stage_vec.to(dtype)
        r_v8_m = roster_v8_mech.to(dtype)
        r_v8_mat = roster_v8_matchup.to(dtype)
        r_lo = roster_loadout.to(dtype)
        v9_ce = v9_cell_extras.to(dtype)
        v9_sv = v9_stage_vec.to(dtype)
        r_v9_s = roster_v9_slot.to(dtype)

        c_vis = coarse_vis_grid.to(dtype) * cm_f
        c_ally = coarse_ally_hp.to(dtype)
        mech = p.v10_mech_adapter
        c_ally_def = mech.ally_hp_to_deficit(c_ally, cells)
        assert c_ally_def is not None
        sk_act = ally_skill_active.to(dtype)
        if sk_act.ndim == 2:
            sk_act = sk_act.unsqueeze(-1)

        r_cf = roster_combat_flags.to(dtype)
        is_pm_r = r_cf[..., 0] > 0.5

        # ---- 无分支在场队友火力/医疗覆盖场 ----
        can_be_healed = (
            (r_v8_m[..., 0] < 0.5) if r_v8_m.shape[-1] > 0 else torch.ones_like(deployed)
        )
        healable_dep = deployed & can_be_healed
        has_healable_ally = healable_dep.any(dim=1, keepdim=True)
        healable_occ = z_cell.scatter_add(1, target_idx, healable_dep.to(dtype))[
            :, :c_len, None
        ].clamp_max(1.0)
        heal_melee_f = (healable_dep & (roster[..., 8] > 0.5)).to(dtype)
        heal_mel_occ = z_cell.scatter_add(1, target_idx, heal_melee_f)[
            :, :c_len, None
        ].clamp_max(1.0)

        chi_exp = chi[:, None].expand(-1, s_len)
        sq_offs = p.range_offsets[r_rid, chi_exp]
        sq_val = p.range_valid[r_rid, chi_exp]
        known_dir = (slot_d >= 0) & (slot_d < facing_cnt)
        d_idx = torch.arange(facing_cnt, device=dev)[None, None, :]
        dir_w = torch.where(
            known_dir[:, :, None],
            (d_idx == slot_d.clamp(0, facing_cnt - 1)[:, :, None]).to(torch.float32),
            torch.full((1, 1, facing_cnt), 0.25, device=dev, dtype=torch.float32),
        )
        tr = squad_rc[:, :, None, None, 0] + sq_offs[..., 0]
        tc = squad_rc[:, :, None, None, 1] + sq_offs[..., 1]
        in_b = (
            deployed[:, :, None, None]
            & sq_val
            & (tr >= 0)
            & (tr < height)
            & (tc >= 0)
            & (tc < width)
        )
        t_gidx = torch.where(in_b, tr * width + tc, size).reshape(b, -1)
        has_hp_aura = r_v8_m[..., 2] > 0.5
        heal_source = is_pm_r | has_hp_aura
        is_medic_f = heal_source.to(torch.float32)[:, :, None, None]
        in_f = in_b.to(torch.float32) * dir_w[..., None]

        grid_dps = torch.zeros((b, size + 1), device=dev, dtype=torch.float32)
        grid_heal = torch.zeros((b, size + 1), device=dev, dtype=torch.float32)
        grid_dps = grid_dps.scatter_add(1, t_gidx, (in_f * (1.0 - is_medic_f)).reshape(b, -1))
        grid_heal = grid_heal.scatter_add(1, t_gidx, (in_f * is_medic_f).reshape(b, -1))

        own_gidx = torch.where(
            deployed, squad_rc[..., 0] * width + squad_rc[..., 1], size
        ).clamp(0, size)
        dep_f32 = deployed.to(torch.float32)
        pm_f32 = heal_source.to(torch.float32)
        grid_dps = grid_dps.scatter_add(1, own_gidx, dep_f32 * (1.0 - pm_f32))
        grid_heal = grid_heal.scatter_add(1, own_gidx, dep_f32 * pm_f32)
        # 用掩码置零越界槽位 size，避免原地 slice 赋值干扰 tracer
        keep_size = torch.arange(size + 1, device=dev)[None, :] < size
        grid_dps = torch.where(keep_size, grid_dps, torch.zeros_like(grid_dps))
        grid_heal = torch.where(keep_size, grid_heal, torch.zeros_like(grid_heal))
        ally_dps_cov = torch.log1p(grid_dps.gather(1, grid_idx))[..., None].to(dtype) * cm_f
        ally_heal_cov = torch.log1p(grid_heal.gather(1, grid_idx))[..., None].to(dtype) * cm_f

        uncov_walk = walk_norm * torch.exp(-ally_dps_cov)
        uncov_tank = heal_mel_occ * torch.exp(-ally_heal_cov)

        sq_pos_in = squad_position.to(dtype)
        is_virt = r_v9_s[..., 0] > 0.5
        has_virtual_slot = (is_virt & roster_mask_b).any(dim=1, keepdim=True)
        virt_gate_2d = has_virtual_slot.to(dtype)
        virt_gate_3d = virt_gate_2d.unsqueeze(-1)

        roster_base_op = p.operator_in(roster)
        lo_s3 = (
            p.loadout_inj(r_lo, roster_base_op)
            + p.op_mech_inj(r_v8_m, roster_base_op)
            + p.op_matchup_inj(r_v8_mat, roster_base_op)
            + virt_gate_3d
            * (
                _apply_zero_init_inj(mech.v9_slot_inj, r_v9_s, roster_base_op)
                + _apply_zero_init_inj(mech.coarse_ally_inj, c_ally_def, roster_base_op)
            )
        )
        univ = getattr(p, "universal_vision_adapter", None)
        if univ is not None:
            u_ally_feat = univ.build_ally_vision_stance_feat(c_ally_def, sk_act)
            lo_s3 = lo_s3 + _apply_zero_init_inj(univ.univ_ally_inj, u_ally_feat, roster_base_op)

        squad_pre = (roster_base_op + lo_s3 + p.squad_position(sq_pos_in)) * rm_f
        t_exp = target_idx[..., None].expand(-1, -1, mod_width)
        pre_occ = squad_pre.new_zeros(b, c_len + 1, mod_width).scatter_add(
            1, t_exp, p.pre_deployed_proj(squad_pre) * dep_f[..., None]
        )[:, :c_len]

        dyn_ch = (
            slot_occ,
            melee_occ,
            ranged_occ,
            recency,
            walk_norm,
            traf_norm,
            ally_dps_cov,
            ally_heal_cov,
            uncov_walk,
            uncov_tank,
        )
        base_map_tiles = (
            p.cell_in(torch.cat((cells, *dyn_ch), dim=-1))
            + p.cell_v8_inj(v8_ce, pre_occ)
            + pre_occ
            + virt_gate_3d
            * (
                _apply_zero_init_inj(mech.v9_cell_inj, v9_ce, pre_occ)
                + _apply_zero_init_inj(mech.coarse_cell_inj, c_vis, pre_occ)
            )
        )
        if univ is not None:
            base_map_tiles = base_map_tiles + _apply_zero_init_inj(
                univ.univ_cell_inj, c_vis, pre_occ
            )
        tiles = base_map_tiles * cm_f

        base_rm = roster_mask_b & (~is_virt)
        base_rm = torch.where(base_rm.any(dim=-1, keepdim=True), base_rm, roster_mask_b)
        active_combat_rm = base_rm | (roster_mask_b & deployed)
        undep_virt = roster_mask_b & (~active_combat_rm)

        grid_mask = self._to_grid(cm_f, grid_idx, height, width)[..., 0] > 0.5
        gm_f = grid_mask.to(dtype)[:, None, :, :]
        cnt1 = F.avg_pool2d(
            gm_f, kernel_size=3, stride=1, padding=1, divisor_override=1
        ).clamp_min(1.0)
        cnt2 = F.avg_pool2d(
            gm_f, kernel_size=5, stride=1, padding=2, divisor_override=1
        ).clamp_min(1.0)
        conv_scale1 = (3.0 / cnt1.sqrt()).to(dtype)
        conv_scale2 = (3.0 / cnt2.sqrt()).to(dtype)

        roster_cross = squad_pre
        n_map, n_cross = len(p.map_blocks), len(p.cross_blocks)
        stride = max(1, n_map // max(1, n_cross))
        c_ptr = 0
        grid = self._to_grid(tiles, grid_idx, height, width)
        for m_idx, m_blk in enumerate(p.map_blocks):
            grid = m_blk(grid, grid_mask, conv_scale1, conv_scale2, all_valid=False)
            if c_ptr < n_cross and ((m_idx + 1) % stride == 0 or m_idx == n_map - 1):
                t_seq = self._from_grid(grid, grid_idx) * cm_f
                t_seq, rc_next = p.cross_blocks[c_ptr](
                    t_seq,
                    cell_mask_b,
                    roster_cross,
                    active_combat_rm,
                    all_cells_valid=False,
                    all_roster_valid=False,
                )
                roster_cross = torch.where(undep_virt[..., None], roster_cross, rc_next)
                grid = self._to_grid(t_seq, grid_idx, height, width)
                c_ptr += 1
        tiles_seq = self._from_grid(grid, grid_idx) * cm_f
        while c_ptr < n_cross:
            tiles_seq, rc_next = p.cross_blocks[c_ptr](
                tiles_seq,
                cell_mask_b,
                roster_cross,
                active_combat_rm,
                all_cells_valid=False,
                all_roster_valid=False,
            )
            roster_cross = torch.where(undep_virt[..., None], roster_cross, rc_next)
            c_ptr += 1
        tiles = p.map_norm(tiles_seq) * cm_f

        tile_mean = tiles.sum(dim=1) / cell_mask_b.sum(dim=1, keepdim=True).clamp_min(1)
        tile_max = tiles.masked_fill(~cell_mask_b[..., None], neg).amax(dim=1)
        at = tiles.gather(1, safe_slot[..., None].expand(-1, -1, mod_width))

        base_dep = deployed & base_rm
        n_sq = base_rm.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        n_dep = base_dep.sum(dim=1, keepdim=True).float()
        n_undep = (base_rm & (~base_dep)).sum(dim=1, keepdim=True).float()
        n_mel = (base_dep & (roster[..., 8] > 0.5)).sum(dim=1, keepdim=True).float()
        n_rng = (base_dep & (roster[..., 9] > 0.5)).sum(dim=1, keepdim=True).float()
        board_sum = torch.cat(
            (
                n_dep / n_sq,
                torch.log1p(n_dep),
                torch.log1p(n_undep),
                (n_dep > 0).float(),
                n_mel / n_dep.clamp_min(1.0),
                n_rng / n_dep.clamp_min(1.0),
            ),
            dim=-1,
        ).to(dtype)

        ctx_base = p.context_in(
            torch.cat((tile_mean, tile_max, state.to(dtype), board_sum), dim=-1)
        )
        ctx_in = (
            ctx_base
            + p.stage_v8_inj(v8_sv, ctx_base)
            + virt_gate_2d * _apply_zero_init_inj(mech.v9_stage_inj, v9_sv, ctx_base)
        )

        dtm = getattr(p, "dual_timescale_memory", None)
        mem_delta: Tensor | None = None
        if bool(getattr(p, "use_dual_timescale_memory", False)) and dtm is not None:
            mem_delta = dtm(
                episodic_tokens.to(dtype),
                episodic_mask.bool(),
                recent_summary.to(dtype),
            ).to(dtype)
            ctx_in = ctx_in + mem_delta

        pad = torch.cat((roster_mask_b.new_zeros(b, 1), ~roster_mask_b), dim=1)
        non_virt_q = torch.cat((roster_mask_b.new_ones(b, 1), active_combat_rm), dim=1)
        virt_k = torch.cat((roster_mask_b.new_zeros(b, 1), undep_virt), dim=1)
        sq_block_mask = non_virt_q[:, :, None] & virt_k[:, None, :]
        sq_attn_bias = torch.zeros((b, 1, s_len + 1, s_len + 1), device=dev, dtype=dtype)
        sq_attn_bias = sq_attn_bias.masked_fill(sq_block_mask[:, None, :, :], neg)
        sq_attn_bias = sq_attn_bias.masked_fill(pad[:, None, None, :], neg)

        func_slot_in = roster_cross + p.squad_cell(at) * dep_f[..., None]
        func_toks = p.func_squad_encoder(
            torch.cat((ctx_in[:, None], func_slot_in), dim=1),
            attn_bias=sq_attn_bias,
        )
        context_func = p.func_context_norm(func_toks[:, 0])
        squad_func = p.func_squad_norm(func_toks[:, 1:]) * rm_f

        dyn_state_raw = dyn_state.to(dtype)
        slot_dyn_raw = slot_dyn.to(dtype)
        dyn_state_proj = p.dyn_state_proj(dyn_state_raw)
        if mem_delta is not None:
            dyn_state_proj = dyn_state_proj + mem_delta
        slot_dyn_proj = p.slot_dyn_proj(slot_dyn_raw) * rm_f

        ident = self._identity_embedding(roster_ids, dtype, expected_rank=roster.ndim)
        place_slot_in = (
            squad_func + (0.35 * torch.sigmoid(p.place_id_gate_logit)).to(dtype) * ident
        )
        place_toks = p.place_squad_encoder(
            torch.cat((context_func[:, None], place_slot_in), dim=1),
            attn_bias=sq_attn_bias,
        )
        context_place = p.place_context_norm(place_toks[:, 0])
        if mem_delta is not None:
            context_place = context_place + mem_delta
        squad_place = p.place_squad_norm(place_toks[:, 1:]) * rm_f

        id_slot_in = squad_place + ident + slot_dyn_proj + lo_s3
        id_toks = p.id_squad_encoder(
            torch.cat(((context_place + dyn_state_proj)[:, None], id_slot_in), dim=1),
            attn_bias=sq_attn_bias,
        )
        context_id = p.id_context_norm(id_toks[:, 0])
        if mem_delta is not None:
            context_id = context_id + mem_delta
        squad_id = p.id_squad_norm(id_toks[:, 1:]) * rm_f

        occupant_func = squad_func.new_zeros(b, c_len + 1, mod_width).scatter_add(
            1, t_exp, p.func_deployed_proj(squad_func)
        )[:, :c_len]
        occupant_place = squad_place.new_zeros(b, c_len + 1, mod_width).scatter_add(
            1, t_exp, p.deployed_proj(squad_place)
        )[:, :c_len]

        # ---- 动作与选人指针头（含零中心化机制残差 + 通用粗视觉残差） ----
        grid_mean = (c_vis * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
        grid_max = c_vis.masked_fill(~cell_mask_b[..., None], 0.0).amax(dim=1)
        max_ally_loss = (c_ally_def[..., 0] * dep_f).amax(dim=1, keepdim=True)
        pressured_ratio = (c_ally_def[..., 1] * dep_f).sum(dim=1, keepdim=True) / dep_f.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        special_dep_flag = ((r_v9_s[..., 26] > 0.5) & deployed).to(dtype).amax(dim=1, keepdim=True)
        micro_summary = torch.cat(
            (virt_gate_2d, max_ally_loss, pressured_ratio, special_dep_flag), dim=-1
        )
        h_bottleneck = mech.ctx_adapter_down(
            torch.cat((context_id, v9_sv, grid_mean, grid_max, micro_summary), dim=-1)
        )
        delta_ctx = virt_gate_2d * mech.ctx_adapter_up(h_bottleneck)
        delta_act = (
            virt_gate_2d
            * mech.action_delta_head(torch.cat((context_id + delta_ctx, h_bottleneck), dim=-1))
        ).float()

        base_action = p.action_type(torch.cat((context_id, dyn_state_proj), dim=-1)).float()
        action_logits = base_action + delta_act

        state_ns = SimpleNamespace(
            context_id=context_id,
            squad_id=squad_id,
            cell_mask=cell_mask_b,
            coarse_vis_grid=c_vis,
            deployed=deployed,
            roster_mask=roster_mask_b,
            coarse_ally_deficit=c_ally_def,
            ally_skill_active=sk_act,
            slot_dyn_raw=slot_dyn_raw,
        )
        if univ is not None:
            action_logits = action_logits + univ.compute_action_delta(state_ns)

        act_argmax = action_logits.argmax(dim=-1)
        if action_type is not None and (
            self.explicit_action_type or self.causal_roster_gather
        ):
            act_in_l = action_type.long()
            chosen_act = torch.where(act_in_l >= 0, act_in_l.clamp(0, 3), act_argmax)
        else:
            chosen_act = act_argmax
        act_emb = p.action_embed(chosen_act).to(context_id.dtype)

        pq = p.pointer_query(torch.cat((context_id, act_emb), dim=-1))
        pk = p.pointer_key(torch.cat((squad_id, slot_dyn_proj), dim=-1))
        base_ptr = (torch.einsum("bd,bsd->bs", pq, pk) / (mod_width**0.5)).float()

        sk_ready = (
            slot_dyn_raw[..., 6:7]
            if slot_dyn_raw.shape[-1] > 6
            else dep_f[..., None] * 0.0
        )
        q_ctx_ptr = (context_id + delta_ctx + act_emb)[:, None, :].expand(b, s_len, -1)
        ptr_in = torch.cat(
            (
                q_ctx_ptr,
                squad_id,
                r_v9_s,
                c_ally_def,
                dep_f[..., None],
                (r_v9_s[..., 26:27] > 0.5).to(dtype),
                (r_v9_s[..., 0:1] > 0.5).to(dtype),
                sk_ready,
            ),
            dim=-1,
        )
        delta_ptr = (
            virt_gate_2d.float() * mech.pointer_delta_head(ptr_in).squeeze(-1).float()
        ) * roster_mask_b.float()
        if univ is not None:
            delta_ptr = delta_ptr + univ.compute_pointer_delta(state_ns, act_emb, roster_mask_b)
        op_logits = (base_ptr + delta_ptr).masked_fill(~roster_mask_b, neg)

        # ---- 选中干员编码与部署防背敌/医疗掩码（支持图内从 roster* 无因果倒置汇聚） ----
        if self.causal_roster_gather:
            slot_argmax = op_logits.argmax(dim=-1)
            if chosen_slot is not None:
                slot_in_l = chosen_slot.long()
                s_safe = torch.where(
                    slot_in_l >= 0, slot_in_l.clamp(0, s_len - 1), slot_argmax
                )
            else:
                s_safe = slot_argmax
            op_vec = self._gather_slot_dim1(roster, s_safe).to(dtype)
            op_lo = self._gather_slot_dim1(r_lo, s_safe).to(dtype)
            op_m = self._gather_slot_dim1(r_v8_m, s_safe).to(dtype)
            op_mat = self._gather_slot_dim1(r_v8_mat, s_safe).to(dtype)
            op_v9 = self._gather_slot_dim1(r_v9_s, s_safe).to(dtype)
            op_c_hp = self._gather_slot_dim1(c_ally, s_safe).to(dtype)
            op_sk_a = self._gather_slot_dim1(sk_act, s_safe).to(dtype)
            rid_safe = self._gather_slot_dim1(r_rid, s_safe).long().clamp(0, num_r - 1)
            srid_safe = self._gather_slot_dim1(r_srid, s_safe).long().clamp(0, num_r - 1)
            cf = self._gather_slot_dim1(r_cf, s_safe).to(dtype)
            r_ids_3d = roster_ids if roster_ids.ndim == 3 else roster_ids.unsqueeze(-1)
            eff_timing_ids = self._gather_slot_dim1(r_ids_3d, s_safe).long()
            eff_timing_op = op_vec
            eff_timing_lo = op_lo
            eff_timing_m = op_m
            eff_timing_mat = op_mat
            eff_timing_v9 = op_v9
        else:
            assert chosen_operator is not None
            assert op_loadout is not None
            assert op_v8_mech is not None
            assert op_v8_matchup is not None
            assert op_v9_slot is not None
            assert op_coarse_ally_hp is not None
            assert op_skill_active is not None
            assert range_id is not None
            assert skill_range_id is not None
            assert combat_flags is not None
            assert timing_operator is not None
            assert timing_loadout is not None
            assert timing_v8_mech is not None
            assert timing_v8_matchup is not None
            assert timing_v9_slot is not None
            assert timing_ids is not None
            op_vec = chosen_operator.to(dtype)
            op_lo = op_loadout.to(dtype)
            op_m = op_v8_mech.to(dtype)
            op_mat = op_v8_matchup.to(dtype)
            op_v9 = op_v9_slot.to(dtype)
            op_c_hp = op_coarse_ally_hp.to(dtype)
            op_sk_a = op_skill_active.to(dtype)
            if op_sk_a.ndim == 1:
                op_sk_a = op_sk_a.unsqueeze(-1)
            rid_safe = range_id.long().clamp(0, num_r - 1)
            srid_safe = skill_range_id.long().clamp(0, num_r - 1)
            cf = combat_flags.to(dtype)
            eff_timing_ids = timing_ids
            eff_timing_op = timing_operator.to(dtype)
            eff_timing_lo = timing_loadout.to(dtype)
            eff_timing_m = timing_v8_mech.to(dtype)
            eff_timing_mat = timing_v8_matchup.to(dtype)
            eff_timing_v9 = timing_v9_slot.to(dtype)

        chosen_x = self._encode_chosen_operator_branchless(
            op_vec, op_lo, op_m, op_mat, op_v9, op_c_hp, virt_gate_2d, op_sk_a
        )
        is_pm = (cf[:, 0] > 0.5) | (op_m[:, 12] > 0.5)
        air_b = cf[:, 1] > 0.5
        air_s = cf[:, 2] > 0.5
        is_ex = cf[:, 4] > 0.5
        is_gd = cf[:, 5] > 0.5
        is_non_dir_virtual = (op_v9[:, 0] > 0.5) & ((rid_safe == 0) | (op_v9[:, 19] > 0.5))
        is_ex = is_ex | is_non_dir_virtual
        op_blk = (op_vec[..., 11] > 0.5) & (~(op_lo[..., 290] > 0.5)) & (~(op_lo[..., 291] > 0.5))
        is_blk = op_blk & (~(op_vec[:, 82] > 0.5)) & (~(op_vec[:, 25] > 0.5)) & (op_m[:, 3] < 0.5)
        is_wide_sup = (op_vec[:, 25] > 0.5) | (op_vec[:, 90] > 0.5) | (op_m[:, 2] > 0.5)

        legal_in = legal.bool()
        pair_in = pair.to(dtype)

        def _calc_soft_biases_branchless() -> tuple[Tensor, Tensor]:
            dir_flow = pair_in[..., 5:9].float() + 0.25 * pair_in[..., 1:5].float()
            has_any_flow = (dir_flow > 0.0).any(dim=-1)
            can_blk_walk = is_blk[:, None] & (cells[..., 10].float() > 0.0)
            ex_b = (is_ex & (~is_pm))[:, None]
            heur_good_cell = ex_b | can_blk_walk | has_any_flow
            d_sq = (rc[:, :, None, :] - squad_rc[:, None, :, :]).abs().sum(dim=-1)
            near_ally = ((d_sq <= 3) & deployed[:, None, :]).any(dim=-1)
            pm_good = torch.where(has_healable_ally, near_ally | has_any_flow, has_any_flow)
            heur_good_cell = torch.where(
                is_pm[:, None] & has_healable_ally, pm_good, heur_good_cell
            )
            c_sb = torch.where(
                legal_in & (~heur_good_cell),
                tiles.new_full(legal_in.shape, float(p.soft_cell_penalty), dtype=torch.float32),
                tiles.new_zeros(legal_in.shape, dtype=torch.float32),
            )
            heur_good_dir = torch.where(
                has_any_flow[..., None],
                dir_flow > 0.0,
                torch.ones_like(dir_flow, dtype=torch.bool),
            )
            d_sb = torch.where(
                ~heur_good_dir,
                tiles.new_full(
                    heur_good_dir.shape, float(p.soft_dir_penalty), dtype=torch.float32
                ),
                tiles.new_zeros(heur_good_dir.shape, dtype=torch.float32),
            )
            return c_sb, d_sb

        cell_soft_bias: Tensor | None = None
        dir_soft_bias: Tensor | None = None
        dir_hard_mask: Tensor | None = None
        if bool(getattr(p, "use_anti_back_mask", True)):
            if bool(getattr(p, "use_soft_tactical_bias", False)):
                eff_legal = legal_in
                cell_soft_bias, dir_soft_bias = _calc_soft_biases_branchless()
                cell_soft_bias = torch.where(
                    is_non_dir_virtual[:, None], torch.zeros_like(cell_soft_bias), cell_soft_bias
                )
                dir_soft_bias = torch.where(
                    is_non_dir_virtual[:, None, None],
                    torch.zeros_like(dir_soft_bias),
                    dir_soft_bias,
                )
            else:
                raw_f = cells.float()
                grid_mask_feats = torch.cat(
                    (
                        raw_f[..., 10:11],
                        raw_f[..., 11:12],
                        (healable_occ.float() > 0.5).float(),
                        (heal_mel_occ.float() > 0.5).float(),
                        (slot_occ.float() > 0.5).float(),
                        cm_f.float(),
                    ),
                    dim=-1,
                )
                padded_mask_grid = grid_mask_feats.new_zeros(b, size + 1, 6).scatter(
                    1, grid_idx[..., None].expand(-1, -1, 6), grid_mask_feats
                )
                padded_mask_grid = torch.where(
                    keep_size[..., None], padded_mask_grid, torch.zeros_like(padded_mask_grid)
                )

                def _gather_mask_stats(rid_t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
                    offs = p.range_offsets[rid_t, chi]
                    r_val = p.range_valid[rid_t, chi]
                    has_pts = r_val[:, 0, :].any(dim=-1)
                    has_near = (r_val[:, 0, :] & (offs[:, 0, :, :].abs().amax(dim=-1) <= 1)).any(
                        dim=-1
                    )
                    far_only = has_pts & (~has_near)
                    not_self = (offs[..., 0] != 0) | (offs[..., 1] != 0)
                    nr = rc[:, :, None, None, 0] + offs[:, None, :, :, 0]
                    nc = rc[:, :, None, None, 1] + offs[:, None, :, :, 1]
                    in_box = (
                        r_val[:, None, :, :] & (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
                    )
                    flat_i = torch.where(in_box, nr * width + nc, size).reshape(
                        b, c_len * facing_cnt * max_range_pts
                    )
                    gath = padded_mask_grid.gather(1, flat_i[..., None].expand(-1, -1, 6)).view(
                        b, c_len, facing_cnt, max_range_pts, 6
                    )
                    tot_s = (gath * in_box[..., None].float()).sum(dim=3)
                    excl_s = (gath * (in_box & not_self[:, None, :, :])[..., None].float()).sum(
                        dim=3
                    )
                    return tot_s, excl_s, far_only

                base_tot, base_excl, base_far = _gather_mask_stats(rid_safe)
                eff_s_rid_mask = torch.where(srid_safe > 0, srid_safe, rid_safe)
                skill_tot, skill_excl, skill_far = _gather_mask_stats(eff_s_rid_mask)
                is_far_only = base_far & skill_far

                air_bm, air_sm = air_b[:, None, None], air_s[:, None, None]
                eff_flow = torch.where(air_bm, base_tot[..., 1], base_tot[..., 0]) + torch.where(
                    air_sm, skill_tot[..., 1], skill_tot[..., 0]
                )
                excl_flow = torch.where(air_bm, base_excl[..., 1], base_excl[..., 0]) + torch.where(
                    air_sm, skill_excl[..., 1], skill_excl[..., 0]
                )
                walk_flow = base_tot[..., 0] + skill_tot[..., 0]
                healable_cov = base_excl[..., 2] + skill_excl[..., 2]
                wide_ally_cov = base_excl[..., 4] + skill_excl[..., 4]

                has_any_ally = (slot_occ.float() > 0.5).any(dim=(1, 2))[:, None]
                any_wide_cov = (
                    ((wide_ally_cov > 0.0) & legal_in[:, :, None]).any(dim=(1, 2))[:, None]
                )
                lock_wide = has_any_ally & any_wide_cov
                wide_dir_raw = torch.where(
                    lock_wide[:, :, None],
                    wide_ally_cov > 0.0,
                    (wide_ally_cov > 0.0) | (walk_flow > 0.0),
                )
                wide_cell = legal_in & wide_dir_raw.any(dim=-1)
                wide_dir = torch.where(
                    wide_dir_raw.any(dim=-1, keepdim=True),
                    wide_dir_raw,
                    torch.ones_like(wide_dir_raw),
                )

                has_any_heal = (healable_occ.float() > 0.5).any(dim=(1, 2))[:, None]
                any_heal_cov = (
                    ((healable_cov > 0.0) & legal_in[:, :, None]).any(dim=(1, 2))[:, None]
                )
                lock_heal = has_any_heal & any_heal_cov
                med_dir_raw = torch.where(
                    lock_heal[:, :, None],
                    healable_cov > 0.0,
                    (healable_cov > 0.0) | (walk_flow > 0.0),
                )
                med_cell = legal_in & med_dir_raw.any(dim=-1)
                med_dir = torch.where(
                    med_dir_raw.any(dim=-1, keepdim=True), med_dir_raw, torch.ones_like(med_dir_raw)
                )

                ex_dir = torch.where(
                    (eff_flow > 0.0).any(dim=-1, keepdim=True),
                    eff_flow > 0.0,
                    torch.ones_like(eff_flow, dtype=torch.bool),
                )
                can_blk_w = is_blk[:, None] & (~is_far_only[:, None]) & (raw_f[..., 10] > 0.0)
                crates_b = has_stage_crates.bool().view(b, 1)
                crate_keep = crates_b & is_blk[:, None] & (~is_far_only[:, None])
                far_or_eff = torch.where(is_far_only[:, None, None], excl_flow, eff_flow)
                cb_cell = legal_in & (can_blk_w | (far_or_eff > 0.0).any(dim=-1) | crate_keep)
                fwd = torch.where(is_gd[:, None, None], excl_flow + healable_cov, excl_flow)
                cb_dir_blk = torch.where(
                    (fwd > 0.0).any(dim=-1, keepdim=True),
                    fwd > 0.0,
                    torch.ones_like(fwd, dtype=torch.bool),
                )
                cb_dir_rng = torch.where(
                    (far_or_eff > 0.0).any(dim=-1, keepdim=True),
                    far_or_eff > 0.0,
                    torch.ones_like(far_or_eff, dtype=torch.bool),
                )
                cb_dir = torch.where(can_blk_w[:, :, None], cb_dir_blk, cb_dir_rng)

                ws1 = is_wide_sup[:, None]
                pm1 = (~is_wide_sup & is_pm)[:, None]
                ex1 = (~is_wide_sup & ~is_pm & is_ex)[:, None]
                raw_eff_legal = torch.where(
                    ws1,
                    wide_cell,
                    torch.where(pm1, med_cell, torch.where(ex1, legal_in, cb_cell)),
                )
                dir_hard_mask = torch.where(
                    ws1[:, :, None],
                    wide_dir,
                    torch.where(
                        pm1[:, :, None],
                        med_dir,
                        torch.where(ex1[:, :, None], ex_dir, cb_dir),
                    ),
                )
                row_has_strict = raw_eff_legal.any(dim=1, keepdim=True)
                row_fell_back = (~row_has_strict.squeeze(1)) & legal_in.any(dim=1)
                eff_legal = torch.where(row_has_strict, raw_eff_legal, legal_in)
                dir_hard_mask = torch.where(
                    dir_hard_mask.any(dim=-1, keepdim=True),
                    dir_hard_mask,
                    torch.ones_like(dir_hard_mask),
                )

                # 无朝向虚拟实体豁免与行级回退：完全无分支
                eff_legal = torch.where(is_non_dir_virtual[:, None], legal_in, eff_legal)
                dir_hard_mask = torch.where(
                    is_non_dir_virtual[:, None, None],
                    torch.ones_like(dir_hard_mask, dtype=torch.bool),
                    dir_hard_mask,
                )
                row_fell_back = row_fell_back & (~is_non_dir_virtual)
                eff_legal = torch.where(row_fell_back[:, None], legal_in, eff_legal)
                dir_hard_mask = torch.where(
                    row_fell_back[:, None, None],
                    torch.ones_like(dir_hard_mask, dtype=torch.bool),
                    dir_hard_mask,
                )
                fb_c_bias, fb_d_bias = _calc_soft_biases_branchless()
                cell_soft_bias = torch.where(
                    row_fell_back[:, None], fb_c_bias, torch.zeros_like(fb_c_bias)
                )
                dir_soft_bias = torch.where(
                    row_fell_back[:, None, None], fb_d_bias, torch.zeros_like(fb_d_bias)
                )
        else:
            eff_legal = legal_in

        # ---- 28 维阵型对特征 ----
        p_f = pair_in.float()
        p_counts, p_flow = p_f[..., 1:5], p_f[..., 5:9]
        max_count = p_counts.amax(dim=-1, keepdim=True)
        max_flow = p_flow.amax(dim=-1, keepdim=True)
        mean_count = p_counts.mean(dim=-1, keepdim=True)
        mean_flow = p_flow.mean(dim=-1, keepdim=True)
        legal_f = eff_legal[..., None].float()
        occupied_c = (cells[..., 23:24].float() > 0.5) | (slot_occ.float() > 0.5)
        free_legal_f = (eff_legal[..., None] & (~occupied_c)).float()

        best_count = (max_count * legal_f).amax(dim=1, keepdim=True).clamp_min(1e-3)
        best_flow = (max_flow * legal_f).amax(dim=1, keepdim=True).clamp_min(1e-3)
        rel_count = (max_count / best_count) * legal_f
        rel_flow = (max_flow / best_flow) * legal_f
        diff_count = (max_count - (max_count * legal_f).amax(dim=1, keepdim=True)) * legal_f
        diff_flow = (max_flow - (max_flow * legal_f).amax(dim=1, keepdim=True)) * legal_f

        best_free_c = (max_count * free_legal_f).amax(dim=1, keepdim=True).clamp_min(1e-3)
        best_free_f = (max_flow * free_legal_f).amax(dim=1, keepdim=True).clamp_min(1e-3)
        rel_free_c = (max_count / best_free_c) * free_legal_f
        rel_free_f = (max_flow / best_free_f) * free_legal_f

        dist_start = cells[..., 12:13].float()
        dist_end = cells[..., 13:14].float()
        walking_f = cells[..., 10:11].float()
        traffic_f = cells[..., 11:12].float()
        min_end = dist_end.masked_fill(~eff_legal[..., None], 10.0).amin(dim=1, keepdim=True)
        min_start = dist_start.masked_fill(~eff_legal[..., None], 10.0).amin(dim=1, keepdim=True)
        delta_end = (dist_end - min_end).clamp_min(0.0) * legal_f
        delta_start = (dist_start - min_start).clamp_min(0.0) * legal_f
        max_walk = (walking_f * legal_f).amax(dim=1, keepdim=True).clamp_min(1e-3)
        max_traf = (traffic_f * legal_f).amax(dim=1, keepdim=True).clamp_min(1e-3)
        rel_walk = (walking_f / max_walk) * legal_f
        rel_traf = (traffic_f / max_traf) * legal_f

        d_mat = (rc[:, :, None, :] - squad_rc[:, None, :, :]).abs().sum(dim=-1).float()
        dep_any = deployed[:, None, :]
        dep_melee = (deployed & (roster[..., 8] > 0.5))[:, None, :]
        dep_ranged = (deployed & (roster[..., 9] > 0.5))[:, None, :]
        has_any = dep_any.any(dim=-1, keepdim=True).float()
        has_melee = dep_melee.any(dim=-1, keepdim=True).float()
        has_ranged = dep_ranged.any(dim=-1, keepdim=True).float()
        d_any = d_mat.masked_fill(~dep_any, 50.0).amin(dim=-1, keepdim=True)
        d_melee = d_mat.masked_fill(~dep_melee, 50.0).amin(dim=-1, keepdim=True)
        d_ranged = d_mat.masked_fill(~dep_ranged, 50.0).amin(dim=-1, keepdim=True)

        extra = torch.cat(
            (
                legal_f,
                free_legal_f,
                max_count,
                max_flow,
                mean_count,
                mean_flow,
                rel_count,
                rel_flow,
                diff_count,
                diff_flow,
                rel_free_c,
                rel_free_f,
                delta_end,
                delta_start,
                rel_walk,
                rel_traf,
                torch.exp(-d_any / 1.5) * has_any,
                torch.exp(-d_any / 3.5) * has_any,
                torch.exp(-d_melee / 1.5) * has_melee,
                torch.exp(-d_melee / 3.0) * has_melee,
                torch.exp(-d_ranged / 2.0) * has_ranged,
                torch.log1p(((d_mat == 1.0) & dep_any).sum(dim=-1, keepdim=True).float()),
                torch.log1p(
                    ((d_mat <= 2.0) & (d_mat > 0.0) & dep_melee).sum(dim=-1, keepdim=True).float()
                ),
                torch.log1p(
                    ((d_mat <= 2.0) & (d_mat > 0.0) & dep_ranged).sum(dim=-1, keepdim=True).float()
                ),
                ally_dps_cov.float() * legal_f,
                ally_heal_cov.float() * legal_f,
                uncov_walk.float() * legal_f,
                uncov_tank.float() * legal_f,
            ),
            dim=-1,
        ).to(dtype)

        pair_base = p.pair_in(torch.cat((pair_in, extra), dim=-1))
        pair_feat = (
            pair_base
            + p.pair_v8_inj(v8_ce, pair_base)
            + virt_gate_3d
            * (
                _apply_zero_init_inj(mech.v9_pair_inj, v9_ce, pair_base)
                + _apply_zero_init_inj(mech.coarse_pair_inj, c_vis, pair_base)
            )
        )
        if univ is not None:
            pair_feat = pair_feat + _apply_zero_init_inj(univ.univ_pair_inj, c_vis, pair_base)

        func_q = p.func_place_query(torch.cat((context_func, chosen_x), dim=-1))
        f_sc, f_sh = p.func_film(func_q).chunk(2, dim=-1)
        func_loc = (
            (tiles + pair_feat + occupant_func) * (1.0 + f_sc[:, None]) + f_sh[:, None]
        ) * cm_f
        cell_func = (
            (
                torch.einsum("bd,bcd->bc", p.func_place_dot(func_q), func_loc)
                / (mod_width**0.5)
            ).float()
            + p.func_place_mlp(func_loc).squeeze(-1).float()
        ).masked_fill(~eff_legal, neg)

        query = p.place_query(torch.cat((context_place, chosen_x), dim=-1))
        sc, sh = p.film(query).chunk(2, dim=-1)
        local = (
            (tiles + pair_feat + occupant_place) * (1.0 + sc[:, None]) + sh[:, None]
        ) * cm_f
        local = (
            self._from_grid(
                p.place_local_conv(
                    self._to_grid(local, grid_idx, height, width), grid_mask
                ),
                grid_idx,
            )
            * cm_f
        )
        base_logits = (
            torch.einsum("bd,bcd->bc", p.place_base_dot(query), local) / (mod_width**0.5)
        ).float() + p.place_base_mlp(local).squeeze(-1).float()
        if cell_soft_bias is not None:
            base_logits = base_logits + cell_soft_bias
        base_logits = base_logits.masked_fill(~eff_legal, neg)

        # ---- 固定上界 K 候选合法格竞争与四向双范围稀疏池化（对 M<K 零填充严格数学等价） ----
        k_len = min(self.max_legal, 64, c_len)
        rank_s = base_logits.detach().masked_fill(~eff_legal, -1e9)
        order = rank_s.topk(k_len, dim=1).indices
        cand_mask = eff_legal.gather(1, order)

        cand_x0 = local.gather(1, order[..., None].expand(-1, -1, mod_width))
        cand_rc = rc.gather(1, order[..., None].expand(-1, -1, 2))
        rad = int(p.rel_radius)
        sq_dr_r = cand_rc[:, :, None, 0] - squad_rc[:, None, :, 0]
        sq_dc_r = cand_rc[:, :, None, 1] - squad_rc[:, None, :, 1]
        sq_dr = sq_dr_r.clamp(-rad, rad) + rad
        sq_dc = sq_dc_r.clamp(-rad, rad) + rad
        sq_dist = (sq_dr_r.abs() + sq_dc_r.abs()).clamp_max(16)
        cr, cc = cand_rc[..., 0], cand_rc[..., 1]
        cc_dr_r, cc_dc_r = cr[:, :, None] - cr[:, None, :], cc[:, :, None] - cc[:, None, :]
        cc_dr = cc_dr_r.clamp(-rad, rad) + rad
        cc_dc = cc_dc_r.clamp(-rad, rad) + rad
        cc_dist = (cc_dr_r.abs() + cc_dc_r.abs()).clamp_max(16)

        cand_x = cand_x0
        for blk in p.legal_blocks:
            cand_x = _apply_v10_fast_legal_block_branchless(
                blk,
                cand_x,
                cand_mask,
                squad_place,
                deployed,
                active_combat_rm,
                sq_dr,
                sq_dc,
                sq_dist,
                cc_dr,
                cc_dc,
                cc_dist,
            )
        local = (
            p.place_norm(
                local.scatter_add(
                    1,
                    order[..., None].expand(-1, -1, mod_width),
                    (cand_x - cand_x0) * cand_mask[..., None].to(local.dtype),
                )
            )
            * cm_f
        )

        refine_cand = (
            p.cand_refine_mlp(local.gather(1, order[..., None].expand(-1, -1, mod_width)))
            .squeeze(-1)
            .float()
            * cand_mask.float()
        )

        # ---- 稀疏 Gather 四向双范围联合打分 ----
        raw_s = cells.float()
        all_occ_s = ((raw_s[..., 23:24] > 0.5) | (slot_occ.float() > 0.5)).float()
        on_traf = (raw_s[..., 11:12] > 0.0).float()
        route_near_end = on_traf * (1.0 - raw_s[..., 13:14]).clamp(0.0, 1.0)
        route_near_start = on_traf * (1.0 - raw_s[..., 12:13]).clamp(0.0, 1.0)
        melee_route_spot = (
            ((raw_s[..., 3:4] > 0.5) | (raw_s[..., 5:6] > 0.5)).float()
            * (raw_s[..., 9:10] > 0.5).float()
        )
        tac_cells = torch.cat(
            (
                all_occ_s,
                melee_occ.float(),
                ranged_occ.float(),
                raw_s[..., 10:11],
                route_near_end,
                route_near_start,
                raw_s[..., 31:32],
                raw_s[..., 32:33],
                uncov_walk.float(),
                ally_heal_cov.float(),
                melee_route_spot,
                raw_s[..., 11:12],
                cm_f.float(),
            ),
            dim=-1,
        ).to(dtype)
        neural_cells = p.range_val_proj(local) * cm_f
        grid_feats = torch.cat((tac_cells, neural_cells), dim=-1)
        f_dim = int(grid_feats.shape[-1])

        padded_grid = grid_feats.new_zeros(b, size + 1, f_dim).scatter(
            1, grid_idx[..., None].expand(-1, -1, f_dim), grid_feats
        )
        padded_grid = torch.where(
            keep_size[..., None], padded_grid, torch.zeros_like(padded_grid)
        )

        def _gather_for_rid(rid_t: Tensor) -> tuple[Tensor, Tensor]:
            offs = p.range_offsets[rid_t, chi]
            r_val = p.range_valid[rid_t, chi]
            nr = cand_rc[:, :, None, None, 0] + offs[:, None, :, :, 0]
            nc = cand_rc[:, :, None, None, 1] + offs[:, None, :, :, 1]
            in_box = r_val[:, None, :, :] & (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
            g_i = torch.where(in_box, nr * width + nc, size).reshape(
                b, k_len * facing_cnt * max_range_pts
            )
            gath = padded_grid.gather(1, g_i[..., None].expand(-1, -1, f_dim)).view(
                b, k_len, facing_cnt, max_range_pts, f_dim
            )
            return (gath * in_box[..., None].to(dtype)).sum(dim=3), r_val

        pooled_base, r_valid_base = _gather_for_rid(rid_safe)
        eff_skill_rid = torch.where(srid_safe > 0, srid_safe, rid_safe)
        pooled_skill, r_valid_skill = _gather_for_rid(eff_skill_rid)

        cm4 = cand_mask[:, :, None, None].float()
        padded_local = torch.cat((local, local.new_zeros(b, 1, mod_width)), dim=1)
        padded_occ = torch.cat((slot_occ[..., 0], slot_occ.new_zeros(b, 1)), dim=1)
        cand_ray = rays.gather(1, order[..., None, None].expand(-1, -1, 4, 3))
        ray_in_b = (cand_ray < c_len).to(dtype)
        ray_occ = padded_occ.gather(1, cand_ray.reshape(b, k_len * 12)).view(b, k_len, 4, 3)

        ray_feat = local.new_zeros(b, k_len, 4, mod_width // 2)
        for step, proj in enumerate(p.ray_proj):
            step_idx = cand_ray[:, :, :, step].reshape(b, k_len * 4)
            step_local = padded_local.gather(1, step_idx[..., None].expand(-1, -1, mod_width)).view(
                b, k_len, 4, mod_width
            )
            ray_feat = ray_feat + proj(step_local)

        cand_x_out = local.gather(1, order[..., None].expand(-1, -1, mod_width))
        cand_pair = pair_in.gather(1, order[..., None].expand(-1, -1, 10)).to(dtype)
        counts_k = cand_pair[..., 1:5]
        flow_k = cand_pair[..., 5:9]
        pair_dir = torch.stack(
            (
                counts_k,
                flow_k,
                counts_k - counts_k.amax(dim=-1, keepdim=True),
                flow_k - flow_k.amax(dim=-1, keepdim=True),
            ),
            dim=-1,
        )
        cand_exp = cand_x_out[:, :, None, :].expand(-1, -1, 4, -1)
        q_exp = query[:, None, None, :].expand(-1, k_len, 4, -1)

        air_b_f = air_b.float()[:, None, None, None]
        air_s_f = air_s.float()[:, None, None, None]

        def _extract_dual_branch(
            pooled_x: Tensor, r_val_x: Tensor, air_gate: Tensor
        ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
            t_sum = pooled_x[..., :13].float()
            n_sum = pooled_x[..., 13:]
            r_tot = r_val_x.float().sum(dim=-1).clamp_min(1.0)[:, None, :, None]
            t_log = torch.log1p(t_sum[..., :12].clamp_min(0.0))
            in_br = (t_sum[..., 12:13] / r_tot).clamp(0.0, 1.0)
            t_feat = torch.cat((t_log, in_br), dim=-1)
            t_rel = t_feat - t_feat.amax(dim=2, keepdim=True)
            eff_rt = air_gate * t_log[..., 11:12] + (1.0 - air_gate) * t_log[..., 3:4]
            k_tac = torch.cat((t_feat[..., [0, 1, 4, 8, 9]], eff_rt), dim=-1)
            b_map = (k_tac * cm4).amax(dim=(1, 2), keepdim=True).clamp_min(1e-3)
            t_map_rel = (k_tac / b_map) * cm4
            in_c = t_sum[..., 12:13].clamp_min(1.0).to(dtype)
            return t_feat, t_rel, t_map_rel, n_sum / in_c, n_sum * (1.0 / 6.0)

        tf_b, tr_b, tmr_b, nm_b, ns_b = _extract_dual_branch(pooled_base, r_valid_base, air_b_f)
        tf_s, tr_s, tmr_s, nm_s, ns_s = _extract_dual_branch(pooled_skill, r_valid_skill, air_s_f)

        diff_range = eff_skill_rid != rid_safe
        diff_air = air_s != air_b
        has_r_diff = diff_range.to(dtype)[:, None, None, None]
        has_s_diff = (diff_range | diff_air).to(dtype)[:, None, None, None]
        has_diff = has_r_diff.expand(-1, k_len, facing_cnt, 1)
        d_tf = (tf_s - tf_b) * has_s_diff
        d_tr = (tr_s - tr_b) * has_s_diff
        d_tmr = (tmr_s - tmr_b) * has_s_diff
        d_nm = (nm_s - nm_b) * has_r_diff
        d_ns = (ns_s - ns_b) * has_r_diff

        air_flag = air_s_f.to(dtype).expand(-1, k_len, facing_cnt, 1)
        pm_flag = is_pm.to(dtype)[:, None, None, None].expand(-1, k_len, facing_cnt, 1)
        dir_scalars = torch.cat(
            (
                pair_dir,
                ray_in_b,
                ray_occ,
                tf_b.to(dtype),
                tr_b.to(dtype),
                tmr_b.to(dtype),
                d_tf.to(dtype),
                d_tr.to(dtype),
                d_tmr.to(dtype),
                has_diff,
                air_flag,
                pm_flag,
            ),
            dim=-1,
        )
        joint_in = torch.cat(
            (cand_exp, q_exp, nm_b, ns_b, d_nm, d_ns, ray_feat, dir_scalars), dim=-1
        )
        joint_cand = p.joint_dir_head(joint_in).squeeze(-1).float()
        if dir_soft_bias is not None:
            joint_cand = joint_cand + dir_soft_bias.gather(1, order[..., None].expand(-1, -1, 4))

        cm_k = cand_mask.float()
        j_pool = (
            joint_cand.masked_fill(
                ~dir_hard_mask.gather(1, order[..., None].expand(-1, -1, 4)), neg
            )
            if dir_hard_mask is not None
            else joint_cand
        )
        joint_full = local.new_zeros(b, c_len, 4, dtype=torch.float32).scatter(
            1, order[..., None].expand(-1, -1, 4), joint_cand * cm_k[..., None]
        )
        refine_full = local.new_zeros(b, c_len, dtype=torch.float32).scatter(
            1, order, refine_cand
        )
        lse_full = local.new_zeros(b, c_len, dtype=torch.float32).scatter(
            1, order, torch.logsumexp(j_pool, dim=-1) * cm_k
        )
        max_full = local.new_zeros(b, c_len, dtype=torch.float32).scatter(
            1, order, j_pool.amax(dim=-1) * cm_k
        )

        # ---- 无分支虚拟机制选格残差 ----
        is_virt_op = (op_v9[:, 0:1] > 0.5).to(torch.float32)
        q_v_exp = chosen_x.to(dtype)[:, None, :].expand(b, c_len, -1)
        v_cell_in = torch.cat((local, q_v_exp, v9_ce, c_vis), dim=-1)
        virt_cell_delta = (
            is_virt_op
            * mech.virtual_cell_delta_head(v_cell_in).squeeze(-1).float()
            * cell_mask_b.float()
        )

        cell_coop = (
            base_logits
            + refine_full
            + virt_cell_delta
            + p.lse_weight.float() * lse_full
            + p.max_weight.float() * max_full
        ).masked_fill(~eff_legal, neg)
        cell_logits = (
            cell_coop + p.func_branch_weight.clamp(0.05, 1.5).float() * cell_func
        ).masked_fill(~eff_legal, neg)

        chosen_cell = cell_logits.argmax(dim=1).clamp(0, c_len - 1)
        b_idx = torch.arange(b, device=dev)
        direction = (
            joint_full[b_idx, chosen_cell]
            + p.dir_refine(
                torch.cat(
                    (
                        local[b_idx, chosen_cell],
                        pair_in[b_idx, chosen_cell].to(local.dtype),
                        query,
                    ),
                    dim=-1,
                )
            ).float()
        )
        if dir_soft_bias is not None:
            direction = direction + dir_soft_bias[b_idx, chosen_cell]
        if dir_hard_mask is not None:
            direction = direction.masked_fill(~dir_hard_mask[b_idx, chosen_cell], neg)

        # ---- 触发时机头 ----
        t_chosen = self._encode_chosen_operator_branchless(
            eff_timing_op,
            eff_timing_lo,
            eff_timing_m,
            eff_timing_mat,
            eff_timing_v9,
            op_c_hp,
            virt_gate_2d,
            op_sk_a,
        )
        t_tok = t_chosen + self._identity_embedding(
            eff_timing_ids, dtype, expected_rank=eff_timing_op.ndim
        )
        one_hot = F.one_hot(chosen_act, 4).to(context_id.dtype)
        t_hidden = p.timing(torch.cat((context_id, dyn_state_proj, t_tok, one_hot), dim=-1))
        trig_logits = p.trigger(t_hidden)
        thresh_out = F.softplus(p.threshold(t_hidden))

        return (
            action_logits,
            op_logits,
            cell_logits,
            cell_func,
            direction,
            trig_logits,
            thresh_out,
        )


class UnifiedPolicyV10_4CausalExportWrapper(nn.Module):
    """无因果倒置 38 路输入包装器：图内按 `chosen_slot` 从 `roster*` 实时汇聚干员属性。"""

    def __init__(
        self,
        policy: nn.Module,
        grid_hw: tuple[int, int],
        max_legal: int | None = None,
    ) -> None:
        super().__init__()
        self.inner = UnifiedPolicyV10_4ExportWrapper(
            policy,
            grid_hw=grid_hw,
            max_legal=max_legal,
            explicit_action_type=True,
            causal_roster_gather=True,
        )

    def forward(
        self,
        cells: Tensor,
        cell_mask: Tensor,
        roster: Tensor,
        roster_mask: Tensor,
        squad_position: Tensor,
        state: Tensor,
        pair: Tensor,
        legal: Tensor,
        grid_index: Tensor,
        cell_rc: Tensor,
        ray_neighbors: Tensor,
        slot_cell: Tensor,
        slot_dir: Tensor,
        deploy_recency: Tensor,
        roster_ids: Tensor,
        roster_range_id: Tensor,
        chirality: Tensor,
        dyn_state: Tensor,
        slot_dyn: Tensor,
        roster_loadout: Tensor,
        roster_skill_range_id: Tensor,
        roster_combat_flags: Tensor,
        v8_cell_extras: Tensor,
        v8_stage_vec: Tensor,
        roster_v8_mech: Tensor,
        roster_v8_matchup: Tensor,
        v9_cell_extras: Tensor,
        v9_stage_vec: Tensor,
        roster_v9_slot: Tensor,
        coarse_vis_grid: Tensor,
        coarse_ally_hp: Tensor,
        ally_skill_active: Tensor,
        episodic_tokens: Tensor,
        episodic_mask: Tensor,
        recent_summary: Tensor,
        has_stage_crates: Tensor,
        action_type: Tensor,
        chosen_slot: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.inner._forward_impl(
            cells=cells,
            cell_mask=cell_mask,
            roster=roster,
            roster_mask=roster_mask,
            squad_position=squad_position,
            state=state,
            pair=pair,
            legal=legal,
            chosen_operator=None,
            timing_operator=None,
            grid_index=grid_index,
            cell_rc=cell_rc,
            ray_neighbors=ray_neighbors,
            slot_cell=slot_cell,
            slot_dir=slot_dir,
            deploy_recency=deploy_recency,
            roster_ids=roster_ids,
            timing_ids=None,
            range_id=None,
            roster_range_id=roster_range_id,
            chirality=chirality,
            dyn_state=dyn_state,
            slot_dyn=slot_dyn,
            roster_loadout=roster_loadout,
            op_loadout=None,
            timing_loadout=None,
            skill_range_id=None,
            roster_skill_range_id=roster_skill_range_id,
            combat_flags=None,
            roster_combat_flags=roster_combat_flags,
            v8_cell_extras=v8_cell_extras,
            v8_stage_vec=v8_stage_vec,
            roster_v8_mech=roster_v8_mech,
            op_v8_mech=None,
            timing_v8_mech=None,
            roster_v8_matchup=roster_v8_matchup,
            op_v8_matchup=None,
            timing_v8_matchup=None,
            v9_cell_extras=v9_cell_extras,
            v9_stage_vec=v9_stage_vec,
            roster_v9_slot=roster_v9_slot,
            op_v9_slot=None,
            timing_v9_slot=None,
            coarse_vis_grid=coarse_vis_grid,
            coarse_ally_hp=coarse_ally_hp,
            op_coarse_ally_hp=None,
            ally_skill_active=ally_skill_active,
            op_skill_active=None,
            episodic_tokens=episodic_tokens,
            episodic_mask=episodic_mask,
            recent_summary=recent_summary,
            has_stage_crates=has_stage_crates,
            action_type=action_type,
            chosen_slot=chosen_slot,
        )


def export_v10_4_policy_to_onnx(
    policy: nn.Module,
    sample_data: Mapping[str, Any],
    output_path: str | Path,
    *,
    opset_version: int = 17,
    max_legal: int | None = None,
    explicit_action_type: bool = False,
    causal_roster_gather: bool = True,
    dynamic_batch: bool = True,
    dynamic_squad: bool = True,
    dynamic_cell: bool = True,
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
    benchmark_runs: int = 60,
    max_fp32_diff_threshold: float = 1e-3,
) -> OnnxExportReport:
    """导出 `UnifiedTacticalPolicyV10_4` 到 ONNX 并完成数值校验与 4 核 CPU 延迟基准测试。"""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    grid_hw = tuple(int(v) for v in sample_data["grid_hw"])
    if len(grid_hw) != 2:
        raise ValueError(f"grid_hw 必须为二元组，收到 {grid_hw!r}")
    grid_hw_2 = (grid_hw[0], grid_hw[1])

    eff_max_legal = (
        int(max_legal)
        if max_legal is not None
        else (
            int(sample_data["max_legal"])
            if sample_data.get("max_legal") is not None
            else int(getattr(policy, "eval_max_legal", 24))
        )
    )

    was_training = policy.training
    policy.eval()
    wrapper: nn.Module
    if causal_roster_gather:
        wrapper = UnifiedPolicyV10_4CausalExportWrapper(
            policy,
            grid_hw=grid_hw_2,
            max_legal=eff_max_legal,
        ).eval()
        input_names = list(UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES)
        input_tuple = data_dict_to_v10_4_wrapper_tuple(
            sample_data, causal_roster_gather=True
        )
    else:
        wrapper = UnifiedPolicyV10_4ExportWrapper(
            policy,
            grid_hw=grid_hw_2,
            max_legal=eff_max_legal,
            explicit_action_type=explicit_action_type,
        ).eval()
        input_names = list(UNIFIED_V10_4_ONNX_INPUT_NAMES)
        if explicit_action_type:
            input_names.append("action_type")
        input_tuple = data_dict_to_v10_4_wrapper_tuple(
            sample_data, explicit_action_type=explicit_action_type
        )

    squad_axis_names = {
        "roster",
        "roster_mask",
        "squad_position",
        "slot_cell",
        "slot_dir",
        "deploy_recency",
        "roster_ids",
        "roster_range_id",
        "slot_dyn",
        "roster_loadout",
        "roster_skill_range_id",
        "roster_combat_flags",
        "roster_v8_mech",
        "roster_v8_matchup",
        "roster_v9_slot",
        "coarse_ally_hp",
        "ally_skill_active",
    }
    ep_axis_names = {"episodic_tokens", "episodic_mask"}

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_batch or dynamic_squad:
        dynamic_axes = {}
        for name in input_names:
            axes: dict[int, str] = {}
            if dynamic_batch:
                axes[0] = "batch"
            if dynamic_squad and name in squad_axis_names:
                axes[1] = "squad"
            if dynamic_batch and name in ep_axis_names:
                axes[1] = "episodes"
            if axes:
                dynamic_axes[name] = axes
        for out_name in UNIFIED_ONNX_OUTPUT_NAMES:
            out_ax: dict[int, str] = {}
            if dynamic_batch:
                out_ax[0] = "batch"
            if dynamic_squad and out_name == "operator":
                out_ax[1] = "squad"
            if out_ax:
                dynamic_axes[out_name] = out_ax

    try:
        with torch.inference_mode(), _onnx_export_compat(), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            torch.onnx.export(
                wrapper,
                input_tuple,
                str(out_file),
                opset_version=opset_version,
                input_names=input_names,
                output_names=list(UNIFIED_ONNX_OUTPUT_NAMES),
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                dynamo=False,
            )

        session = create_ort_session(
            out_file,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )
        feed = build_ort_feed(session, sample_data)

        with torch.inference_mode():
            pt_tuple = wrapper(*input_tuple)
        pt_dict = dict(zip(UNIFIED_ONNX_OUTPUT_NAMES, pt_tuple, strict=True))

        ort_list = session.run(list(UNIFIED_ONNX_OUTPUT_NAMES), feed)
        ort_dict: dict[str, np.ndarray] = {
            k: np.asarray(v)
            for k, v in zip(UNIFIED_ONNX_OUTPUT_NAMES, ort_list, strict=True)
        }

        head_metrics = compute_head_metrics(pt_dict, ort_dict, UNIFIED_ONNX_OUTPUT_NAMES)
        for name, m in head_metrics.items():
            if not np.isfinite(m.max_abs_diff) or m.max_abs_diff > max_fp32_diff_threshold:
                raise RuntimeError(
                    f"v10_4 ONNX 导出数值校验超阈值: head={name}, "
                    f"max_abs_diff={m.max_abs_diff:.6e} > {max_fp32_diff_threshold:.6e}"
                )

        latency = measure_ort_latency(
            session,
            feed,
            runs=benchmark_runs,
            intra_op_threads=intra_op_num_threads,
            inter_op_threads=inter_op_num_threads,
        )
        active_inputs = tuple(i.name for i in session.get_inputs())
        return OnnxExportReport(
            onnx_path=out_file,
            file_size_bytes=out_file.stat().st_size,
            opset_version=opset_version,
            grid_hw=grid_hw_2,
            max_legal=eff_max_legal,
            input_names=active_inputs,
            output_names=UNIFIED_ONNX_OUTPUT_NAMES,
            head_metrics=head_metrics,
            latency=latency,
        )
    finally:
        if was_training:
            policy.train()


class UnifiedPolicyV11CausalExportWrapper(nn.Module):
    """v11 无因果倒置 36 路输入包装器：图内按 `action_type / chosen_slot` 自动或显式重汇聚。"""

    def __init__(
        self,
        policy: nn.Module,
        grid_hw: tuple[int, int] | None = None,
        max_legal: int | None = None,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1])) if grid_hw is not None else None
        eff_ml = (
            int(max_legal)
            if max_legal is not None
            else int(getattr(policy, "eval_max_legal", 24))
        )
        self.max_legal = max(1, min(64, eff_ml))

    def forward(
        self,
        cells: Tensor,
        cell_mask: Tensor,
        roster: Tensor,
        roster_mask: Tensor,
        squad_position: Tensor,
        state: Tensor,
        pair: Tensor,
        legal: Tensor,
        grid_index: Tensor,
        cell_rc: Tensor,
        ray_neighbors: Tensor,
        slot_cell: Tensor,
        slot_dir: Tensor,
        deploy_recency: Tensor,
        roster_ids: Tensor,
        roster_range_id: Tensor,
        chirality: Tensor,
        dyn_state: Tensor,
        slot_dyn: Tensor,
        roster_loadout: Tensor,
        roster_skill_range_id: Tensor,
        roster_combat_flags: Tensor,
        cell_mech_extras: Tensor,
        roster_mech_matchup: Tensor,
        range_route_cov: Tensor,
        v8_stage_vec: Tensor,
        v9_stage_vec: Tensor,
        coarse_vis_grid: Tensor,
        coarse_ally_hp: Tensor,
        ally_skill_active: Tensor,
        episodic_tokens: Tensor,
        episodic_mask: Tensor,
        recent_summary: Tensor,
        has_stage_crates: Tensor,
        action_type: Tensor,
        chosen_slot: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        data: dict[str, Any] = {
            "cells": cells,
            "cell_mask": cell_mask,
            "roster": roster,
            "roster_mask": roster_mask,
            "squad_position": squad_position,
            "state": state,
            "pair": pair,
            "legal": legal,
            "grid_index": grid_index,
            "grid_hw": (
                None
                if torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
                else self.grid_hw
            ),
            "cell_rc": cell_rc,
            "ray_neighbors": ray_neighbors,
            "slot_cell": slot_cell,
            "slot_dir": slot_dir,
            "deploy_recency": deploy_recency,
            "roster_ids": roster_ids,
            "roster_range_id": roster_range_id,
            "chirality": chirality,
            "dyn_state": dyn_state,
            "slot_dyn": slot_dyn,
            "roster_loadout": roster_loadout,
            "roster_skill_range_id": roster_skill_range_id,
            "roster_combat_flags": roster_combat_flags,
            "cell_mech_extras": cell_mech_extras,
            "roster_mech_matchup": roster_mech_matchup,
            "range_route_cov": range_route_cov,
            "v8_stage_vec": v8_stage_vec,
            "v9_stage_vec": v9_stage_vec,
            "coarse_vis_grid": coarse_vis_grid,
            "coarse_ally_hp": coarse_ally_hp,
            "ally_skill_active": ally_skill_active,
            "episodic_tokens": episodic_tokens,
            "episodic_mask": episodic_mask,
            "recent_summary": recent_summary,
            "has_stage_crates": has_stage_crates,
            "action_type": action_type,
            "chosen_slot": chosen_slot,
            "max_legal": self.max_legal,
        }
        try:
            out = self.policy(data, export_mode=True)
        except TypeError:
            out = self.policy(data)
        return (
            out["action"],
            out["operator"],
            out["cell"],
            out["cell_func"],
            out["direction"],
            out["trigger"],
            out["threshold"],
        )


def export_v11_policy_to_onnx(
    policy: nn.Module,
    sample_data: Mapping[str, Any],
    output_path: str | Path,
    *,
    opset_version: int = 17,
    max_legal: int | None = None,
    dynamic_batch: bool = True,
    dynamic_squad: bool = True,
    dynamic_cell: bool = True,
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
    benchmark_runs: int = 60,
    max_fp32_diff_threshold: float = 1e-3,
) -> OnnxExportReport:
    """导出 ``UnifiedTacticalPolicyV11*`` 到 ONNX 并完成数值校验与 4 核 CPU 延迟基准测试。"""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    grid_hw = tuple(int(v) for v in sample_data["grid_hw"])
    if len(grid_hw) != 2:
        raise ValueError(f"grid_hw 必须为二元组，收到 {grid_hw!r}")
    grid_hw_2 = (grid_hw[0], grid_hw[1])

    eff_max_legal = (
        int(max_legal)
        if max_legal is not None
        else (
            int(sample_data["max_legal"])
            if sample_data.get("max_legal") is not None
            else int(getattr(policy, "eval_max_legal", 24))
        )
    )

    was_training = policy.training
    policy.eval()
    wrapper = UnifiedPolicyV11CausalExportWrapper(
        policy,
        grid_hw=None if dynamic_cell else grid_hw_2,
        max_legal=eff_max_legal,
    ).eval()
    input_names = list(UNIFIED_V11_CAUSAL_ONNX_INPUT_NAMES)
    input_tuple = data_dict_to_v11_wrapper_tuple(sample_data)

    squad_axis_names = {
        "roster",
        "roster_mask",
        "squad_position",
        "slot_cell",
        "slot_dir",
        "roster_ids",
        "roster_range_id",
        "slot_dyn",
        "roster_loadout",
        "roster_skill_range_id",
        "roster_combat_flags",
        "roster_mech_matchup",
        "range_route_cov",
        "coarse_ally_hp",
        "ally_skill_active",
    }
    cell_axis1_names = {
        "cells",
        "cell_mask",
        "pair",
        "legal",
        "grid_index",
        "cell_rc",
        "ray_neighbors",
        "deploy_recency",
        "cell_mech_extras",
        "coarse_vis_grid",
    }
    ep_axis_names = {"episodic_tokens", "episodic_mask"}

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_batch or dynamic_squad or dynamic_cell:
        dynamic_axes = {}
        for name in input_names:
            axes: dict[int, str] = {}
            if dynamic_batch:
                axes[0] = "batch"
            if dynamic_squad and name in squad_axis_names:
                axes[1] = "squad"
            if dynamic_cell and name in cell_axis1_names:
                axes[1] = "cell"
            if dynamic_cell and name == "range_route_cov":
                axes[2] = "cell"
            if dynamic_batch and name in ep_axis_names:
                axes[1] = "episodes"
            if axes:
                dynamic_axes[name] = axes
        for out_name in UNIFIED_ONNX_OUTPUT_NAMES:
            out_ax: dict[int, str] = {}
            if dynamic_batch:
                out_ax[0] = "batch"
            if dynamic_squad and out_name == "operator":
                out_ax[1] = "squad"
            if dynamic_cell and out_name in ("cell", "cell_func"):
                out_ax[1] = "cell"
            if out_ax:
                dynamic_axes[out_name] = out_ax

    try:
        with torch.inference_mode(), _onnx_export_compat(), warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            torch.onnx.export(
                wrapper,
                input_tuple,
                str(out_file),
                opset_version=opset_version,
                input_names=input_names,
                output_names=list(UNIFIED_ONNX_OUTPUT_NAMES),
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                dynamo=False,
            )

        session = create_ort_session(
            out_file,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )
        feed = build_ort_feed(session, sample_data)

        with torch.inference_mode():
            pt_tuple = wrapper(*input_tuple)
        pt_dict = dict(zip(UNIFIED_ONNX_OUTPUT_NAMES, pt_tuple, strict=True))

        ort_list = session.run(list(UNIFIED_ONNX_OUTPUT_NAMES), feed)
        ort_dict: dict[str, np.ndarray] = {
            k: np.asarray(v)
            for k, v in zip(UNIFIED_ONNX_OUTPUT_NAMES, ort_list, strict=True)
        }

        head_metrics = compute_head_metrics(pt_dict, ort_dict, UNIFIED_ONNX_OUTPUT_NAMES)
        for name, m in head_metrics.items():
            if not np.isfinite(m.max_abs_diff) or m.max_abs_diff > max_fp32_diff_threshold:
                raise RuntimeError(
                    f"v11 ONNX 导出数值校验超阈值: head={name}, "
                    f"max_abs_diff={m.max_abs_diff:.6e} > {max_fp32_diff_threshold:.6e}"
                )

        latency = measure_ort_latency(
            session,
            feed,
            runs=benchmark_runs,
            intra_op_threads=intra_op_num_threads,
            inter_op_threads=inter_op_num_threads,
        )
        active_inputs = tuple(i.name for i in session.get_inputs())
        return OnnxExportReport(
            onnx_path=out_file,
            file_size_bytes=out_file.stat().st_size,
            opset_version=opset_version,
            grid_hw=grid_hw_2,
            max_legal=eff_max_legal,
            input_names=active_inputs,
            output_names=UNIFIED_ONNX_OUTPUT_NAMES,
            head_metrics=head_metrics,
            latency=latency,
        )
    finally:
        if was_training:
            policy.train()
