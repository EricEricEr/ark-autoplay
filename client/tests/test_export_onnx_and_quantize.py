"""UnifiedTacticalPolicy ONNX 导出、INT8 量化精度/4 核 <20ms 延迟与客户端运行时闭环测试。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ark_core.export import (
    UNIFIED_ONNX_OUTPUT_NAMES,
    build_ort_feed,
    create_ort_session,
    export_unified_policy_to_onnx,
    quantize_and_evaluate,
)
from ark_core.perception import BattleCameraModel, HudRecognizer

from client.input import ArknightsTouchController, CoordinateMapper, NemuTouchBackend
from client.runtime import OnnxUnifiedPolicyRunner


def _resolve_optional_path(env_name: str) -> Path | None:
    raw = os.environ.get(env_name, "").strip()
    return Path(raw) if raw else None


def _load_unified_policy_and_samples(
    *, seed: int = 42
) -> tuple[torch.nn.Module, list[dict[str, object]]]:
    private_dir = _resolve_optional_path("ARK_PRIVATE_DIR")
    battle_data = _resolve_optional_path("ARK_BATTLE_DATA")
    if (
        private_dir is None
        or battle_data is None
        or not private_dir.is_dir()
        or not battle_data.is_file()
    ):
        pytest.skip(
            "未配置 ARK_PRIVATE_DIR / ARK_BATTLE_DATA 或路径不存在，"
            "跳过 UnifiedTacticalPolicy 集成测试"
        )
    if str(private_dir) not in sys.path:
        sys.path.insert(0, str(private_dir))

    pytest.importorskip(
        "unified_policy",
        reason="未安装或未挂载 unified_policy，跳过跨仓 ONNX 导出集成测试",
    )
    up_features = pytest.importorskip("unified_policy.features")
    up_model = pytest.importorskip("unified_policy.model")
    DYN_STATE_DIM = up_features.DYN_STATE_DIM
    SLOT_DYN_DIM = up_features.SLOT_DYN_DIM
    SPAWN_CHANNELS = up_features.SPAWN_CHANNELS
    STAGE_OPT_DIM = up_features.STAGE_OPT_DIM
    build_elite_chirality_range_tables = up_features.build_elite_chirality_range_tables
    UnifiedTacticalPolicy = up_model.UnifiedTacticalPolicy

    offsets, valid, char_ranges, _ = build_elite_chirality_range_tables(battle_data)
    e2 = char_ranges["char_118_yuki"][2]
    torch.manual_seed(seed)
    model = UnifiedTacticalPolicy(
        cell_dim=23 + 6 + SPAWN_CHANNELS,
        operator_dim=135,
        state_dim=24 + 6 + STAGE_OPT_DIM,
        vocab=350,
        num_ranges=int(offsets.shape[0]),
        width=96,
        dropout=0.0,
        map_layers=2,
        legal_layers=2,
        heads=4,
        range_offsets=torch.from_numpy(offsets),
        range_valid=torch.from_numpy(valid),
    ).eval()

    h, w, s_len = 8, 12, 12
    c_len = h * w
    rr = torch.arange(c_len) // w
    cc = torch.arange(c_len) % w
    ray = torch.full((1, c_len, 4, 3), c_len, dtype=torch.long)
    for d_idx, (dr, dc) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
        for step in range(1, 4):
            nr, nc = rr + dr * step, cc + dc * step
            ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
            ray[0, :, d_idx, step - 1] = torch.where(ok, nr * w + nc, c_len)

    def _sample(s: int, *, deployed_cnt: int = 3) -> dict[str, object]:
        g = torch.Generator().manual_seed(s)
        legal = torch.zeros((1, c_len), dtype=torch.bool)
        legal[0, :40] = True
        slot_cell = torch.full((1, s_len), -1, dtype=torch.long)
        slot_dir = torch.full((1, s_len), -1, dtype=torch.long)
        if deployed_cnt > 0:
            slot_cell[0, :deployed_cnt] = torch.tensor([12, 25, 38][:deployed_cnt])
            slot_dir[0, :deployed_cnt] = torch.tensor([0, 2, 1][:deployed_cnt])
        return {
            "cells": torch.randn(1, c_len, 37, generator=g),
            "cell_mask": torch.ones(1, c_len, dtype=torch.bool),
            "roster": torch.randn(1, s_len, 135, generator=g),
            "roster_mask": torch.ones(1, s_len, dtype=torch.bool),
            "squad_position": torch.zeros(1, s_len, 3),
            "state": torch.randn(1, 36, generator=g),
            "pair": torch.randn(1, c_len, 10, generator=g),
            "legal": legal,
            "operator": torch.randn(1, 135, generator=g),
            "timing_operator": torch.randn(1, 135, generator=g),
            "grid_index": torch.arange(c_len)[None, :],
            "grid_hw": (h, w),
            "cell_rc": torch.stack((rr, cc), dim=-1)[None, :],
            "ray_neighbors": ray,
            "slot_cell": slot_cell,
            "slot_dir": slot_dir,
            "deploy_recency": torch.zeros(1, c_len),
            "roster_ids": torch.arange(1, s_len + 1)[None, :, None],
            "timing_ids": torch.tensor([[1]]),
            "range_id": torch.tensor([e2]),
            "roster_range_id": torch.full((1, s_len), e2, dtype=torch.long),
            "chirality": torch.tensor([0]),
            "dyn_state": torch.randn(1, DYN_STATE_DIM, generator=g),
            "slot_dyn": torch.randn(1, s_len, SLOT_DYN_DIM, generator=g),
            "max_legal": 64,
        }

    return model, [
        _sample(100, deployed_cnt=3),
        _sample(101, deployed_cnt=2),
        _sample(102, deployed_cnt=1),
        _sample(103, deployed_cnt=0),
    ]


def test_unified_policy_onnx_export_quantization_and_4core_latency(tmp_path: Path) -> None:
    torch.set_num_threads(4)
    model, samples = _load_unified_policy_and_samples(seed=42)
    s0, s1, s2, s_empty = samples

    fp32_path = tmp_path / "unified_fp32.onnx"
    export_rep = export_unified_policy_to_onnx(
        model,
        s0,
        fp32_path,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        benchmark_runs=60,
        max_fp32_diff_threshold=1e-4,
    )
    assert fp32_path.is_file()
    assert export_rep.latency.median_ms < 20.0
    print(
        f"\n[FP32] size={export_rep.file_size_bytes}B, "
        f"median={export_rep.latency.median_ms:.2f}ms, p95={export_rep.latency.p95_ms:.2f}ms, "
        f"max_abs={max(v.max_abs_diff for v in export_rep.head_metrics.values()):.3e}"
    )
    for head in UNIFIED_ONNX_OUTPUT_NAMES:
        m = export_rep.head_metrics[head]
        assert m.max_abs_diff < 1e-4
        assert m.cosine_similarity > 0.99999

    # 验证空场（deployed 全为 -1）样本在导出图下与 PyTorch 原模型同样严格一致
    sess_fp = create_ort_session(fp32_path, intra_op_num_threads=4, inter_op_num_threads=1)
    empty_feed = build_ort_feed(sess_fp, s_empty)
    ort_empty = dict(
        zip(
            UNIFIED_ONNX_OUTPUT_NAMES,
            sess_fp.run(list(UNIFIED_ONNX_OUTPUT_NAMES), empty_feed),
            strict=True,
        )
    )
    with torch.inference_mode():
        pt_empty = model(s_empty)
    for head in UNIFIED_ONNX_OUTPUT_NAMES:
        diff = float(np.max(np.abs(pt_empty[head].numpy() - ort_empty[head])))
        assert diff < 1e-4, f"空场分支 {head} 误差超阈值: {diff}"

    # 校验 dynamic_int8 / static_int8 / weight_only_int8 三种量化模式
    for mode in ("dynamic_int8", "static_int8", "weight_only_int8"):
        q_path = tmp_path / f"unified_{mode}.onnx"
        q_rep = quantize_and_evaluate(
            fp32_path,
            q_path,
            s0,
            mode=mode,  # type: ignore[arg-type]
            policy=model,
            calibration_data=[s0, s1, s2],
            intra_op_num_threads=4,
            inter_op_num_threads=1,
            benchmark_runs=60,
        )
        assert q_path.is_file()
        assert q_rep.quantized_layers >= 70
        assert q_rep.compression_ratio < 0.5
        if mode in ("dynamic_int8", "static_int8"):
            assert q_rep.latency.median_ms < 20.0, f"{mode} median={q_rep.latency.median_ms:.2f}ms"
        else:
            assert q_rep.latency.median_ms < 25.0, f"{mode} median={q_rep.latency.median_ms:.2f}ms"
        assert q_rep.pytorch_vs_quantized is not None
        for head in UNIFIED_ONNX_OUTPUT_NAMES:
            qm = q_rep.pytorch_vs_quantized[head]
            assert np.isfinite(qm.max_abs_diff)
            assert qm.cosine_similarity >= 0.99, (
                f"{mode} {head} cosine={qm.cosine_similarity:.6f} 过低"
            )
        max_err = max(v.max_abs_diff for v in q_rep.pytorch_vs_quantized.values())
        min_cos = min(v.cosine_similarity for v in q_rep.pytorch_vs_quantized.values())
        print(
            f"[{mode}] size={q_rep.dst_size_bytes}B ({q_rep.compression_ratio:.1%}), "
            f"median={q_rep.latency.median_ms:.2f}ms, p95={q_rep.latency.p95_ms:.2f}ms, "
            f"max_abs={max_err:.4f}, min_cos={min_cos:.6f}"
        )


def test_client_onnx_runtime_and_controller_offline_loop(tmp_path: Path) -> None:
    torch.set_num_threads(4)
    model, samples = _load_unified_policy_and_samples(seed=7)
    s0 = samples[0]

    fp32_path = tmp_path / "rt_fp32.onnx"
    q_path = tmp_path / "rt_int8.onnx"
    export_unified_policy_to_onnx(model, s0, fp32_path, benchmark_runs=10)
    quantize_and_evaluate(fp32_path, q_path, s0, mode="dynamic_int8", benchmark_runs=10)

    runner = OnnxUnifiedPolicyRunner(q_path, intra_op_num_threads=4, inter_op_num_threads=1)
    np_inputs: dict[str, object] = {
        k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in s0.items()
    }
    runner.warmup(np_inputs, runs=3)
    decision = runner.infer(
        np_inputs,
        legal_action_mask=np.array([True, False, False, True]),  # 只允许 deploy 或 wait
        legal_slot_mask=np.array([i < 4 for i in range(12)]),
        legal_cell_mask=np.asarray(np_inputs["legal"])[0],
    )
    assert decision.action_type in ("deploy", "wait")
    assert 0 <= decision.slot_index < 4
    assert 0 <= decision.cell_index < 40
    assert decision.direction in ("RIGHT", "DOWN", "LEFT", "UP")
    assert decision.latency_ms < 20.0

    # 将模型选格输出通过 720p 相机投影与触控控制器换算下发至模拟后端
    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    r, c = divmod(decision.cell_index, 12)
    px, py = cam.tile_to_pixel(r, c)
    assert 0.0 <= px <= 1280.0 and 0.0 <= py <= 720.0

    class _FakeTouchLib:
        def __init__(self) -> None:
            self.events: list[tuple[str, int, int, int]] = []

        def nemu_connect(self, _p: str, _i: int) -> int:
            return 1

        def nemu_disconnect(self, _h: int) -> None:
            pass

        def nemu_get_display_id(self, _h: int, _pkg: bytes, _a: int) -> int:
            return 0

        def nemu_capture_display(
            self, _h: int, _d: int, _bs: int, w: object, h: object, buf: object
        ) -> int:
            del buf
            w._obj.value = 1280  # type: ignore[attr-defined]
            h._obj.value = 720  # type: ignore[attr-defined]
            return 0

        def nemu_input_event_finger_touch_down(
            self, _h: int, _d: int, fid: int, x: int, y: int
        ) -> int:
            self.events.append(("down", fid, x, y))
            return 0

        def nemu_input_event_finger_touch_up(self, _h: int, _d: int, fid: int) -> int:
            self.events.append(("up", fid, -1, -1))
            return 0

    from client.capture import NemuIpcClient

    fake_lib = _FakeTouchLib()
    ipc = NemuIpcClient(tmp_path, ipc_lib=fake_lib)
    ctrl = ArknightsTouchController(
        NemuTouchBackend(ipc, sleep_fn=lambda _s: None),
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    deploy_info = ctrl.deploy_operator_on_tile(
        slot_index=decision.slot_index,
        row=r,
        col=c,
        direction=decision.direction,
        camera=cam,
    )
    assert deploy_info["direction"] == decision.direction
    assert fake_lib.events[-1][0] == "up"

    # 仅验证 HudRecognizer 与闭环模块协同可导入且无状态污染
    rec = HudRecognizer()
    rec.reset()
    assert rec.leak_detected is False
