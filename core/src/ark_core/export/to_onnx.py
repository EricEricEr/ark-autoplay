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

UNIFIED_ONNX_OUTPUT_NAMES: tuple[str, ...] = (
    "action",
    "operator",
    "cell",
    "cell_func",
    "direction",
    "trigger",
    "threshold",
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
    torch.backends.mha.set_fastpath_enabled(False)
    if not has_onnx:
        onnx_proto_utils._add_onnxscript_fn = _passthrough_proto
    try:
        yield
    finally:
        F.avg_pool2d = orig_avg_pool2d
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


def build_ort_feed(
    session: ort.InferenceSession,
    data: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """从策略输入字典中按 ONNX Session 实际输入名构造 numpy feed 字典。"""
    key_map = {"chosen_operator": "operator"}
    feed: dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        inp_name = str(inp.name)
        src_key = key_map.get(inp_name, inp_name)
        if src_key not in data:
            raise KeyError(f"输入字典缺少 ONNX 模型所需字段: {inp_name} (mapped={src_key})")
        val = data[src_key]
        arr = val.detach().cpu().numpy() if isinstance(val, Tensor) else np.asarray(val)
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
