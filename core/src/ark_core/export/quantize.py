"""quantize：ONNX 模型 INT8 量化（动态 INT8 / 静态校准 INT8 / 权重量化）与精度延迟评测。

特性：
- 基于 `onnx_schema.py` 直接改写 ONNX `ModelProto`，无需额外安装 `onnx` 包即可运行；
- 支持三种量化模式：
  1. `dynamic_int8`：每列对称 INT8 权重 + 运行期 `DynamicQuantizeLinear` + `MatMulInteger`；
  2. `static_int8`：利用校准样本在 ORT 中抓取真实激活分布（min/max），生成静态
     `QuantizeLinear` (uint8) + `MatMulInteger` (uint8 × int8 -> int32) 计算图；
  3. `weight_only_int8`：权重 INT8 压缩 + `DequantizeLinear`（高保真、体积大幅下降）；
- 内置与 PyTorch 原模型及 FP32 ONNX 的逐头误差校验（`max_abs_diff`、`mean_abs_diff`、
  `cosine_similarity`）与 4 核 CPU 延迟基准测试。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from ark_core.export.onnx_schema import (
    TENSOR_TYPE_FLOAT,
    get_onnx_proto_classes,
    make_int_attr,
    numpy_to_tensor,
    read_onnx,
    tensor_to_numpy,
    write_onnx,
)
from ark_core.export.to_onnx import (
    UNIFIED_ONNX_OUTPUT_NAMES,
    HeadAccuracyMetrics,
    LatencyMetrics,
    UnifiedPolicyExportWrapper,
    UnifiedPolicyV10_4CausalExportWrapper,
    UnifiedPolicyV10_4ExportWrapper,
    UnifiedPolicyV11CausalExportWrapper,
    build_ort_feed,
    compute_head_metrics,
    create_ort_session,
    data_dict_to_v10_4_wrapper_tuple,
    data_dict_to_v11_wrapper_tuple,
    data_dict_to_wrapper_tuple,
    measure_ort_latency,
)

QuantizeMode = Literal["dynamic_int8", "static_int8", "weight_only_int8"]


@dataclass(frozen=True)
class QuantizeReport:
    """ONNX INT8 量化结果、精度对比与 4 核 CPU 延迟报告。"""

    mode: QuantizeMode
    src_path: Path
    dst_path: Path
    src_size_bytes: int
    dst_size_bytes: int
    compression_ratio: float
    quantized_layers: int
    fp32_vs_quantized: dict[str, HeadAccuracyMetrics]
    pytorch_vs_quantized: dict[str, HeadAccuracyMetrics] | None
    latency: LatencyMetrics


def _extract_const_tensors(model_proto: Any) -> dict[str, Any]:
    """收集图中所有 Initializer 与 Constant 节点常量张量。"""
    tensors: dict[str, Any] = {t.name: t for t in model_proto.graph.initializer}
    for node in model_proto.graph.node:
        if node.op_type == "Constant" and node.output:
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    tensors[node.output[0]] = attr.t
    return tensors


def _parse_matmul_gemm_weight(
    node: Any,
    const_map: dict[str, Any],
    min_weight_elements: int,
    exclude_nodes: set[str],
) -> tuple[np.ndarray, bool] | None:
    """识别可量化的静态 2D FP32 权重 MatMul/Gemm 节点并返回 `(W_kn, has_bias)`。"""
    if node.op_type not in ("MatMul", "Gemm"):
        return None
    if node.name and node.name in exclude_nodes:
        return None
    if len(node.input) < 2:
        return None

    attrs = {a.name: a for a in node.attribute}
    trans_a = int(attrs["transA"].i) if "transA" in attrs else 0
    trans_b = int(attrs["transB"].i) if "transB" in attrs else 0
    alpha = float(attrs["alpha"].f) if "alpha" in attrs else 1.0
    beta = float(attrs["beta"].f) if "beta" in attrs else 1.0
    if trans_a != 0 or abs(alpha - 1.0) > 1e-6 or abs(beta - 1.0) > 1e-6:
        return None

    w_proto = const_map.get(node.input[1])
    if w_proto is None or int(w_proto.data_type) != TENSOR_TYPE_FLOAT:
        return None
    if len(w_proto.dims) != 2:
        return None

    weight = tensor_to_numpy(w_proto).astype(np.float32)
    if trans_b:
        weight = weight.T
    if weight.size < min_weight_elements:
        return None

    has_bias = node.op_type == "Gemm" and len(node.input) >= 3 and bool(node.input[2])
    return weight, has_bias


def _symmetric_per_col_int8(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对 `[K, N]` 浮点权重做每列对称 INT8 量化，返回 `(w_q, w_scale, w_zp)`。"""
    max_abs = np.max(np.abs(weight), axis=0)
    w_scale = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    w_q = np.clip(np.round(weight / w_scale[None, :]), -127, 127).astype(np.int8)
    w_zp = np.zeros((), dtype=np.int8)
    return w_q, w_scale, w_zp


def _calibrate_activation_ranges(
    src_model: Any,
    activation_names: list[str],
    calibration_feeds: Iterable[Mapping[str, np.ndarray]],
) -> dict[str, tuple[float, float]]:
    """通过临时暴露中间张量为图输出，在 ORT 中实测各线性层输入激活的 min/max 范围。"""
    import onnxruntime as ort

    proto = get_onnx_proto_classes()
    calib_model = proto.ModelProto()
    calib_model.CopyFrom(src_model)

    existing_outputs = {o.name for o in calib_model.graph.output}
    added_names: list[str] = []
    for name in dict.fromkeys(activation_names):
        if name not in existing_outputs:
            calib_model.graph.output.append(
                proto.ValueInfoProto(
                    name=name,
                    type=proto.TypeProto(
                        tensor_type=proto.TensorTypeProto(elem_type=TENSOR_TYPE_FLOAT)
                    ),
                )
            )
            added_names.append(name)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(
        calib_model.SerializeToString(),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    fetch_names = list(dict.fromkeys(activation_names))
    stats: dict[str, list[float]] = {}
    feed_count = 0
    for feed in calibration_feeds:
        feed_count += 1
        vals = sess.run(fetch_names, dict(feed))
        for name, arr in zip(fetch_names, vals, strict=True):
            a = np.asarray(arr, dtype=np.float32)
            if a.size == 0:
                continue
            lo = float(np.min(a))
            hi = float(np.max(a))
            if name not in stats:
                stats[name] = [lo, hi]
            else:
                stats[name][0] = min(stats[name][0], lo)
                stats[name][1] = max(stats[name][1], hi)

    if feed_count == 0:
        raise ValueError("static_int8 模式需要至少 1 条 calibration_feeds 校准样本")
    return {k: (v[0], v[1]) for k, v in stats.items()}


def _affine_uint8_params(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """根据激活 `[lo, hi]` 计算非对称 `uint8` 量化参数 `(scale, zero_point)`。"""
    r_min = min(0.0, float(lo))
    r_max = max(0.0, float(hi))
    if r_max - r_min < 1e-7:
        return np.array(1.0, dtype=np.float32), np.array(0, dtype=np.uint8)
    scale = float((r_max - r_min) / 255.0)
    zp = int(np.clip(round(-r_min / scale), 0, 255))
    return np.array(scale, dtype=np.float32), np.array(zp, dtype=np.uint8)


def quantize_onnx_graph(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    mode: QuantizeMode = "dynamic_int8",
    calibration_feeds: Iterable[Mapping[str, np.ndarray]] | None = None,
    min_weight_elements: int = 256,
    exclude_nodes: Sequence[str] = (),
) -> tuple[Path, int]:
    """对磁盘上的 ONNX 模型执行 INT8 量化改写并保存，返回 `(输出路径, 量化层数)`。"""
    proto = get_onnx_proto_classes()
    model = read_onnx(src_path)
    const_map = _extract_const_tensors(model)
    excl = set(exclude_nodes)

    targets: list[tuple[int, np.ndarray, bool]] = []
    act_names: list[str] = []
    for idx, node in enumerate(model.graph.node):
        parsed = _parse_matmul_gemm_weight(node, const_map, min_weight_elements, excl)
        if parsed is not None:
            w, has_bias = parsed
            targets.append((idx, w, has_bias))
            act_names.append(node.input[0])

    act_ranges: dict[str, tuple[float, float]] = {}
    if mode == "static_int8":
        if calibration_feeds is None:
            raise ValueError("static_int8 模式必须提供 calibration_feeds")
        act_ranges = _calibrate_activation_ranges(model, act_names, calibration_feeds)

    target_by_idx = {idx: (w, has_bias) for idx, w, has_bias in targets}
    new_nodes: list[Any] = []
    new_inits: list[Any] = []
    q_count = 0

    for idx, node in enumerate(model.graph.node):
        if idx not in target_by_idx:
            new_nodes.append(node)
            continue

        weight, has_bias = target_by_idx[idx]
        w_q, w_scale, w_zp = _symmetric_per_col_int8(weight)
        prefix = f"q_{mode}_{idx}_{q_count}"
        q_count += 1

        wq_name = f"{prefix}_wq"
        ws_name = f"{prefix}_ws"
        wzp_name = f"{prefix}_wzp"
        x_in = node.input[0]
        out_name = node.output[0]

        if mode == "weight_only_int8":
            new_inits.extend(
                [
                    numpy_to_tensor(w_q, wq_name),
                    numpy_to_tensor(w_scale, ws_name),
                    numpy_to_tensor(np.zeros_like(w_scale, dtype=np.int8), wzp_name),
                ]
            )
            w_deq = f"{prefix}_wdeq"
            n_deq = proto.NodeProto(
                op_type="DequantizeLinear",
                input=[wq_name, ws_name, wzp_name],
                output=[w_deq],
                name=f"{prefix}_deq",
                attribute=[make_int_attr("axis", 1)],
            )
            mm_out = f"{prefix}_mmout" if has_bias else out_name
            n_mm = proto.NodeProto(
                op_type="MatMul",
                input=[x_in, w_deq],
                output=[mm_out],
                name=f"{prefix}_mm",
            )
            new_nodes.extend([n_deq, n_mm])
            if has_bias:
                new_nodes.append(
                    proto.NodeProto(
                        op_type="Add",
                        input=[mm_out, node.input[2]],
                        output=[out_name],
                        name=f"{prefix}_add",
                    )
                )
            continue

        new_inits.extend(
            [
                numpy_to_tensor(w_q, wq_name),
                numpy_to_tensor(w_scale, ws_name),
                numpy_to_tensor(w_zp, wzp_name),
            ]
        )
        xq, xs, xzp = f"{prefix}_xq", f"{prefix}_xs", f"{prefix}_xzp"

        if mode == "dynamic_int8":
            new_nodes.append(
                proto.NodeProto(
                    op_type="DynamicQuantizeLinear",
                    input=[x_in],
                    output=[xq, xs, xzp],
                    name=f"{prefix}_dq",
                )
            )
        elif mode == "static_int8":
            lo, hi = act_ranges.get(x_in, (-1.0, 1.0))
            x_scale_arr, x_zp_arr = _affine_uint8_params(lo, hi)
            new_inits.extend(
                [
                    numpy_to_tensor(x_scale_arr, xs),
                    numpy_to_tensor(x_zp_arr, xzp),
                ]
            )
            new_nodes.append(
                proto.NodeProto(
                    op_type="QuantizeLinear",
                    input=[x_in, xs, xzp],
                    output=[xq],
                    name=f"{prefix}_ql",
                )
            )
        else:
            raise ValueError(f"未知量化模式: {mode!r}")

        mm_i32 = f"{prefix}_i32"
        mm_f32 = f"{prefix}_f32"
        comb_s = f"{prefix}_cs"
        scaled_out = f"{prefix}_sout" if has_bias else out_name

        new_nodes.extend(
            [
                proto.NodeProto(
                    op_type="MatMulInteger",
                    input=[xq, wq_name, xzp, wzp_name],
                    output=[mm_i32],
                    name=f"{prefix}_mmi",
                ),
                proto.NodeProto(
                    op_type="Cast",
                    input=[mm_i32],
                    output=[mm_f32],
                    name=f"{prefix}_cast",
                    attribute=[make_int_attr("to", TENSOR_TYPE_FLOAT)],
                ),
                proto.NodeProto(
                    op_type="Mul",
                    input=[xs, ws_name],
                    output=[comb_s],
                    name=f"{prefix}_muls",
                ),
                proto.NodeProto(
                    op_type="Mul",
                    input=[mm_f32, comb_s],
                    output=[scaled_out],
                    name=f"{prefix}_mul",
                ),
            ]
        )
        if has_bias:
            new_nodes.append(
                proto.NodeProto(
                    op_type="Add",
                    input=[scaled_out, node.input[2]],
                    output=[out_name],
                    name=f"{prefix}_add",
                )
            )

    used_inputs = {inp for nd in new_nodes for inp in nd.input}
    kept_inits = [t for t in model.graph.initializer if t.name in used_inputs]
    kept_inits.extend(new_inits)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)

    out_path = write_onnx(model, dst_path)
    return out_path, q_count


def quantize_and_evaluate(
    src_onnx: str | Path,
    dst_onnx: str | Path,
    eval_data: Mapping[str, Any],
    *,
    mode: QuantizeMode = "dynamic_int8",
    policy: nn.Module | None = None,
    calibration_data: Sequence[Mapping[str, Any]] | None = None,
    min_weight_elements: int = 256,
    exclude_nodes: Sequence[str] = (),
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
    benchmark_runs: int = 80,
) -> QuantizeReport:
    """执行 ONNX 量化并在 4 核 CPU 下实测精度误差（vs FP32 ONNX 与可选 PyTorch）与延迟。"""
    src_p = Path(src_onnx)
    fp_session = create_ort_session(
        src_p,
        intra_op_num_threads=intra_op_num_threads,
        inter_op_num_threads=inter_op_num_threads,
    )
    eval_feed = build_ort_feed(fp_session, eval_data)

    calib_feeds: list[dict[str, np.ndarray]] | None = None
    if mode == "static_int8":
        calib_samples = list(calibration_data) if calibration_data else [eval_data]
        calib_feeds = [build_ort_feed(fp_session, item) for item in calib_samples]

    out_p, q_layers = quantize_onnx_graph(
        src_p,
        dst_onnx,
        mode=mode,
        calibration_feeds=calib_feeds,
        min_weight_elements=min_weight_elements,
        exclude_nodes=exclude_nodes,
    )

    q_session = create_ort_session(
        out_p,
        intra_op_num_threads=intra_op_num_threads,
        inter_op_num_threads=inter_op_num_threads,
    )
    q_feed = build_ort_feed(q_session, eval_data)
    out_names = list(UNIFIED_ONNX_OUTPUT_NAMES)

    fp_list = fp_session.run(out_names, eval_feed)
    q_list = q_session.run(out_names, q_feed)
    fp_dict: dict[str, np.ndarray] = {
        k: np.asarray(v) for k, v in zip(out_names, fp_list, strict=True)
    }
    q_dict: dict[str, np.ndarray] = {
        k: np.asarray(v) for k, v in zip(out_names, q_list, strict=True)
    }

    fp32_vs_q = compute_head_metrics(fp_dict, q_dict, out_names)

    pt_vs_q: dict[str, HeadAccuracyMetrics] | None = None
    if policy is not None:
        was_training = policy.training
        policy.eval()
        grid_hw = (int(eval_data["grid_hw"][0]), int(eval_data["grid_hw"][1]))
        q_inp_names = {str(i.name) for i in q_session.get_inputs()}
        explicit_act = "action_type" in q_inp_names
        causal_gather = "chosen_slot" in q_inp_names
        is_v11 = ("cell_mech_extras" in q_inp_names) or ("range_route_cov" in q_inp_names)
        is_v10_4 = (not is_v11) and ("coarse_vis_grid" in q_inp_names)
        if is_v11:
            eff_ml = (
                int(eval_data["max_legal"])
                if eval_data.get("max_legal") is not None
                else int(getattr(policy, "eval_max_legal", 24))
            )
            wrapper = UnifiedPolicyV11CausalExportWrapper(
                policy,
                grid_hw=grid_hw,
                max_legal=eff_ml,
            ).eval()
            inp_tuple = data_dict_to_v11_wrapper_tuple(eval_data)
        elif is_v10_4:
            eff_ml = (
                int(eval_data["max_legal"])
                if eval_data.get("max_legal") is not None
                else int(getattr(policy, "eval_max_legal", 24))
            )
            if causal_gather:
                wrapper = UnifiedPolicyV10_4CausalExportWrapper(
                    policy,
                    grid_hw=grid_hw,
                    max_legal=eff_ml,
                ).eval()
                inp_tuple = data_dict_to_v10_4_wrapper_tuple(
                    eval_data, causal_roster_gather=True
                )
            else:
                wrapper = UnifiedPolicyV10_4ExportWrapper(
                    policy,
                    grid_hw=grid_hw,
                    max_legal=eff_ml,
                    explicit_action_type=explicit_act,
                ).eval()
                inp_tuple = data_dict_to_v10_4_wrapper_tuple(
                    eval_data, explicit_action_type=explicit_act
                )
        else:
            wrapper = UnifiedPolicyExportWrapper(
                policy,
                grid_hw=grid_hw,
                max_legal=int(eval_data.get("max_legal") or 64),
                explicit_action_type=explicit_act,
            ).eval()
            inp_tuple = data_dict_to_wrapper_tuple(
                eval_data, explicit_action_type=explicit_act
            )
        try:
            with torch.inference_mode():
                pt_tuple = wrapper(*inp_tuple)
        finally:
            if was_training:
                policy.train()
        pt_dict = dict(zip(out_names, pt_tuple, strict=True))
        pt_vs_q = compute_head_metrics(pt_dict, q_dict, out_names)

    latency = measure_ort_latency(
        q_session,
        q_feed,
        runs=benchmark_runs,
        intra_op_threads=intra_op_num_threads,
        inter_op_threads=inter_op_num_threads,
    )
    src_size = src_p.stat().st_size
    dst_size = out_p.stat().st_size
    return QuantizeReport(
        mode=mode,
        src_path=src_p,
        dst_path=out_p,
        src_size_bytes=src_size,
        dst_size_bytes=dst_size,
        compression_ratio=float(dst_size / max(src_size, 1)),
        quantized_layers=q_layers,
        fp32_vs_quantized=fp32_vs_q,
        pytorch_vs_quantized=pt_vs_q,
        latency=latency,
    )
