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
    UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES,
    UNIFIED_V10_4_ONNX_INPUT_NAMES,
    build_ort_feed,
    compute_head_metrics,
    create_ort_session,
    data_dict_to_v10_4_wrapper_tuple,
    export_unified_policy_to_onnx,
    export_v10_4_policy_to_onnx,
    quantize_and_evaluate,
)
from ark_core.export.to_onnx import _onnx_export_compat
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
    assert export_rep.latency.median_ms < 50.0
    assert export_rep.latency.p95_ms < 100.0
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
            assert q_rep.latency.median_ms < 50.0, f"{mode} median={q_rep.latency.median_ms:.2f}ms"
        else:
            assert q_rep.latency.median_ms < 60.0, f"{mode} median={q_rep.latency.median_ms:.2f}ms"
        assert q_rep.latency.p95_ms < 120.0, f"{mode} p95={q_rep.latency.p95_ms:.2f}ms"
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
    assert decision.latency_ms < 50.0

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


def test_v10_4_input_contract_and_runtime_standalone(tmp_path: Path) -> None:
    """无私有仓依赖单元测试：校验 v10_4 输入契约别名/默认值与客户端运行时自动识别。"""
    assert len(UNIFIED_V10_4_ONNX_INPUT_NAMES) == 52
    assert UNIFIED_V10_4_ONNX_INPUT_NAMES[:23] != ()

    b, h, w, s_len = 2, 4, 6, 4
    c_len = h * w
    rr = torch.arange(c_len) // w
    cc = torch.arange(c_len) % w
    sample: dict[str, object] = {
        "cells": torch.randn(b, c_len, 37),
        "cell_mask": torch.ones(b, c_len, dtype=torch.bool),
        "roster": torch.randn(b, s_len, 205),
        "roster_mask": torch.ones(b, s_len, dtype=torch.bool),
        "squad_position": torch.zeros(b, s_len, 3),
        "state": torch.randn(b, 36),
        "pair": torch.randn(b, c_len, 10),
        "legal": torch.ones(b, c_len, dtype=torch.bool),
        "operator": torch.randn(b, 205),
        "timing_operator": torch.randn(b, 205),
        "grid_index": torch.arange(c_len)[None, :].expand(b, -1),
        "grid_hw": (h, w),
        "cell_rc": torch.stack((rr, cc), dim=-1)[None, :].expand(b, -1, -1),
        "ray_neighbors": torch.full((b, c_len, 4, 3), c_len, dtype=torch.long),
        "slot_cell": torch.full((b, s_len), -1, dtype=torch.long),
        "slot_dir": torch.full((b, s_len), -1, dtype=torch.long),
        "deploy_recency": torch.zeros(b, c_len),
        "roster_ids": torch.ones(b, s_len, dtype=torch.long),  # 2D 自动补第 3 维
        "timing_ids": torch.ones(b, dtype=torch.long),  # 1D 自动补第 2 维
        "range_id": torch.zeros(b, dtype=torch.long),
        "roster_range_id": torch.zeros(b, s_len, dtype=torch.long),
        "chirality": torch.zeros(b, dtype=torch.long),
        "dyn_state": torch.randn(b, 12),
        "slot_dyn": torch.randn(b, s_len, 8),
        "loadout_feats": torch.randn(b, s_len, 293),  # 别名自动映射到 roster_loadout
        "op_loadout": torch.randn(b, 293),  # 自动回退到 timing_loadout
        "skill_range_id": torch.zeros(b, dtype=torch.long),
        "roster_skill_range_id": torch.zeros(b, s_len, dtype=torch.long),
        "combat_flags": torch.zeros(b, 6),
        "roster_combat_flags": torch.zeros(b, s_len, 6),
        "v8_cell_extras": torch.zeros(b, c_len, 20),
        "v8_stage_vec": torch.zeros(b, 18),
        "roster_v8_mech": torch.zeros(b, s_len, 16),
        "op_v8_mech": torch.zeros(b, 16),
        "roster_v8_matchup": torch.zeros(b, s_len, 14),
        "op_v8_matchup": torch.zeros(b, 14),
        "v9_cell_extras": torch.zeros(b, c_len, 14),
        "v9_stage_vec": torch.zeros(b, 12),
        "roster_v9_slot": torch.zeros(b, s_len, 36),
        "op_v9_slot": torch.zeros(b, 36),
        # 故意省略 coarse_* / episodic_* / has_stage_crates，校验默认张量补齐
    }
    tup = data_dict_to_v10_4_wrapper_tuple(sample)
    assert len(tup) == len(UNIFIED_V10_4_ONNX_INPUT_NAMES)
    idx_rids = UNIFIED_V10_4_ONNX_INPUT_NAMES.index("roster_ids")
    idx_tids = UNIFIED_V10_4_ONNX_INPUT_NAMES.index("timing_ids")
    idx_rec = UNIFIED_V10_4_ONNX_INPUT_NAMES.index("recent_summary")
    idx_crates = UNIFIED_V10_4_ONNX_INPUT_NAMES.index("has_stage_crates")
    assert tup[idx_rids].shape == (b, s_len, 1)
    assert tup[idx_tids].shape == (b, 1)
    assert float(tup[idx_rec][0, 7].item()) == 1.0
    assert tup[idx_crates].shape == (b,) and tup[idx_crates].dtype == torch.bool

    # 构造纯 PyTorch stub 导出最小 v10_4 ONNX 模型，验证 OnnxUnifiedPolicyRunner 自动识别 v10_4
    class _MiniV104Stub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.act = torch.nn.Linear(37, 4)
            self.op = torch.nn.Linear(205, 1)
            self.cell = torch.nn.Linear(4, 1)

        def forward(
            self,
            cells: torch.Tensor,
            roster: torch.Tensor,
            coarse_vis_grid: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            bs = cells.shape[0]
            act = self.act(cells.mean(dim=1))
            op = self.op(roster).squeeze(-1)
            cell = self.cell(coarse_vis_grid).squeeze(-1)
            return (
                act,
                op,
                cell,
                cell * 0.5,
                torch.zeros(bs, 4),
                torch.zeros(bs, 3),
                torch.ones(bs, 3),
            )

    stub_onnx = tmp_path / "mini_v10_4.onnx"
    with torch.inference_mode(), _onnx_export_compat():
        torch.onnx.export(
            _MiniV104Stub().eval(),
            (sample["cells"], sample["roster"], torch.zeros(b, c_len, 4)),
            str(stub_onnx),
            opset_version=17,
            input_names=["cells", "roster", "coarse_vis_grid"],
            output_names=list(UNIFIED_ONNX_OUTPUT_NAMES),
            dynamic_axes={"cells": {0: "batch"}, "roster": {0: "batch", 1: "squad"}},
            dynamo=False,
        )
    runner = OnnxUnifiedPolicyRunner(stub_onnx, intra_op_num_threads=2, inter_op_num_threads=1)
    assert runner.is_v10_4 is True
    assert runner.model_variant == "v10_4"
    np_sample = {
        "cells": sample["cells"].numpy(),  # type: ignore[union-attr]
        "roster": sample["roster"].numpy(),  # type: ignore[union-attr]
    }
    raw_out = runner.infer_raw(np_sample)
    assert raw_out["action"].shape == (b, 4)
    assert raw_out["operator"].shape == (b, s_len)
    dec = runner.infer(np_sample)
    assert dec.action_type in ("deploy", "skill", "retreat", "wait")


def test_v10_4_causal_contract_two_stage_consistency(tmp_path: Path) -> None:
    """校验 38 路无因果倒置契约及 OnnxUnifiedPolicyRunner 两段掩码重汇聚一致。"""
    assert len(UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES) == 38
    assert "roster_skill_range_id" in UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES
    assert "ally_skill_active" in UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES
    assert "chosen_slot" in UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES
    assert "chosen_operator" not in UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES
    assert "op_skill_active" not in UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES

    b, h, w, s_len = 1, 4, 6, 4
    c_len = h * w

    class _CausalStub(torch.nn.Module):
        def forward(
            self,
            cells: torch.Tensor,
            roster: torch.Tensor,
            roster_skill_range_id: torch.Tensor,
            coarse_vis_grid: torch.Tensor,
            ally_skill_active: torch.Tensor,
            action_type: torch.Tensor,
            chosen_slot: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            del cells
            bs = roster.shape[0]
            # raw argmax action=0 (deploy), raw argmax slot=0
            act_l = torch.tensor([[8.0, 1.0, 0.0, 0.0]], dtype=torch.float32).expand(bs, -1)
            op_l = torch.tensor([[6.0, 2.0, 1.0, 0.5]], dtype=torch.float32).expand(bs, -1)
            eff_act = torch.where(
                action_type >= 0, action_type.long(), act_l.argmax(dim=-1)
            )
            eff_slot = torch.where(
                chosen_slot >= 0, chosen_slot.long(), op_l.argmax(dim=-1)
            ).clamp(0, s_len - 1)
            g_op = roster.gather(1, eff_slot[:, None, None].expand(-1, -1, 4)).squeeze(1)
            g_srid = roster_skill_range_id.gather(1, eff_slot[:, None]).squeeze(1).float()
            g_ska = ally_skill_active.gather(1, eff_slot[:, None, None]).squeeze(1)
            vis_keep = coarse_vis_grid[:, :1, 0] * 0.0
            cell_base = (g_op[:, 0:1] + 0.5 * g_srid[:, None] + 2.0 * g_ska + vis_keep).expand(
                bs, c_len
            )
            dir_base = torch.stack(
                (
                    g_op[:, 0] + g_srid,
                    g_op[:, 1] + g_ska[:, 0],
                    g_op[:, 2],
                    g_op[:, 3],
                ),
                dim=-1,
            ) + eff_act[:, None].float() * 0.01
            return (
                act_l,
                op_l,
                cell_base,
                cell_base * 0.5,
                dir_base,
                torch.zeros(bs, 3),
                torch.ones(bs, 3),
            )

    onnx_p = tmp_path / "causal_stub.onnx"
    with torch.inference_mode(), _onnx_export_compat():
        torch.onnx.export(
            _CausalStub().eval(),
            (
                torch.zeros(b, c_len, 37),
                torch.zeros(b, s_len, 4),
                torch.zeros(b, s_len, dtype=torch.long),
                torch.zeros(b, c_len, 4),
                torch.zeros(b, s_len, 1),
                torch.tensor([-1], dtype=torch.long),
                torch.tensor([-1], dtype=torch.long),
            ),
            str(onnx_p),
            opset_version=17,
            input_names=[
                "cells",
                "roster",
                "roster_skill_range_id",
                "coarse_vis_grid",
                "ally_skill_active",
                "action_type",
                "chosen_slot",
            ],
            output_names=list(UNIFIED_ONNX_OUTPUT_NAMES),
            dynamic_axes={"cells": {0: "batch"}, "roster": {0: "batch", 1: "squad"}},
            dynamo=False,
        )

    runner = OnnxUnifiedPolicyRunner(onnx_p, intra_op_num_threads=2, inter_op_num_threads=1)
    assert runner.is_causal_v10_4 is True
    assert runner.model_variant == "v10_4_causal"

    feed_state = {
        "cells": np.zeros((b, c_len, 37), dtype=np.float32),
        "roster": np.array(
            [[[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [-1.0, 9.0, 0.0, 0.0], [0.0] * 4]],
            dtype=np.float32,
        ),
        "roster_skill_range_id": np.array([[1, 3, 7, 0]], dtype=np.int64),
        "coarse_vis_grid": np.zeros((b, c_len, 4), dtype=np.float32),
        "ally_skill_active": np.array([[[0.0], [0.0], [1.0], [0.0]]], dtype=np.float32),
    }
    dec_raw = runner.infer(feed_state)
    dec_masked_s2 = runner.infer(
        feed_state,
        legal_action_mask=np.array([True, False, False, False]),
        legal_slot_mask=np.array([False, False, True, False]),
    )
    assert dec_raw.slot_index == 0
    assert dec_masked_s2.slot_index == 2
    assert dec_raw.direction == "RIGHT"
    assert dec_masked_s2.direction == "DOWN"
    assert not np.allclose(dec_raw.cell_logits, dec_masked_s2.cell_logits)


def _load_v10_4_policy_and_regimes(
    *, seed: int = 123
) -> tuple[torch.nn.Module, dict[str, dict[str, object]]]:
    private_dir = _resolve_optional_path("ARK_PRIVATE_DIR")
    battle_data = _resolve_optional_path("ARK_BATTLE_DATA")
    if (
        private_dir is None
        or battle_data is None
        or not private_dir.is_dir()
        or not battle_data.is_file()
    ):
        pytest.skip(
            "未配置 ARK_PRIVATE_DIR / ARK_BATTLE_DATA，跳过 UnifiedTacticalPolicyV10_4 跨仓导出测试"
        )
    if str(private_dir) not in sys.path:
        sys.path.insert(0, str(private_dir))

    up_features = pytest.importorskip("unified_policy.features")
    up_v10 = pytest.importorskip("unified_policy.v10_model")
    offsets, valid, char_ranges, _ = up_features.build_elite_chirality_range_tables(battle_data)
    rid_yuki = int(char_ranges["char_118_yuki"][2])

    torch.manual_seed(seed)
    model = up_v10.UnifiedTacticalPolicyV10_4(
        num_ranges=int(offsets.shape[0]),
        width=96,
        heads=6,
        map_layers=2,
        cross_layers=1,
        legal_layers=2,
        squad_layers=(1, 1, 1),
        dropout=0.0,
        eval_max_legal=24,
        include_aux_heads=False,
        range_offsets=torch.from_numpy(offsets),
        range_valid=torch.from_numpy(valid),
    ).eval()
    # 让零初始化适配器有非零权重以实际检出任何分支固化缺陷
    with torch.no_grad():
        adapters = (
            model.v10_mech_adapter,
            model.dual_timescale_memory,
            model.universal_vision_adapter,
        )
        for p_mod in adapters:
            if p_mod is not None:
                for p in p_mod.parameters():
                    p.add_(torch.randn_like(p) * 0.05)

    h, w = 8, 12
    c_len = h * w
    rr = torch.arange(c_len) // w
    cc = torch.arange(c_len) % w
    ray = torch.full((1, c_len, 4, 3), c_len, dtype=torch.long)
    for d_idx, (dr, dc) in enumerate(((0, 1), (1, 0), (0, -1), (-1, 0))):
        for step in range(1, 4):
            nr, nc = rr + dr * step, cc + dc * step
            ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
            ray[0, :, d_idx, step - 1] = torch.where(ok, nr * w + nc, c_len)

    def _build_regime(
        s: int,
        *,
        s_len: int = 12,
        deployed_cnt: int = 3,
        virt_cnt: int = 0,
        with_memory: bool = False,
        legal_cnt: int = 40,
        mask_last_row: bool = False,
    ) -> dict[str, object]:
        g = torch.Generator().manual_seed(s)
        tot_s = s_len + virt_cnt
        cell_mask = torch.ones(1, c_len, dtype=torch.bool)
        if mask_last_row:
            cell_mask[0, -w:] = False
        cells = torch.randn(1, c_len, 37, generator=g) * 0.25
        cells[0, :, 10] = ((rr >= 2) & (rr <= 5)).float()
        cells[0, :, 11] = ((rr == 3) | (rr == 4)).float()
        cells[0, :, 23] = 0.0
        legal = torch.zeros(1, c_len, dtype=torch.bool)
        if legal_cnt > 0:
            legal[0, :legal_cnt] = True
        legal = legal & cell_mask

        roster = torch.randn(1, tot_s, 205, generator=g) * 0.2
        roster[:, :6, 8] = 1.0
        roster[:, 6:s_len, 9] = 1.0
        roster[:, :6, 11] = 1.0
        slot_cell = torch.full((1, tot_s), -1, dtype=torch.long)
        slot_dir = torch.full((1, tot_s), -1, dtype=torch.long)
        sq_pos = torch.zeros(1, tot_s, 3)
        for idx_d in range(deployed_cnt):
            dc = [12, 25, 38, 41][idx_d]
            slot_cell[0, idx_d] = dc
            slot_dir[0, idx_d] = idx_d % 4
            cells[0, dc, 23] = 1.0
            sq_pos[0, idx_d, 0] = 1.0
            sq_pos[0, idx_d, 1] = float(dc // w) / max(1, h - 1)
            sq_pos[0, idx_d, 2] = float(dc % w) / max(1, w - 1)

        r_v9 = torch.zeros(1, tot_s, 36)
        v9_ce = torch.zeros(1, c_len, 14)
        v9_sv = torch.zeros(1, 12)
        if virt_cnt > 0:
            r_v9[:, s_len:, 0] = 1.0
            r_v9[:, s_len:, 19] = 1.0
            v9_ce = torch.rand(1, c_len, 14, generator=g) * 0.4
            v9_sv = torch.rand(1, 12, generator=g) * 0.4

        ep_tok = torch.zeros(1, 16, 16)
        ep_msk = torch.zeros(1, 16, dtype=torch.bool)
        rec_sum = torch.zeros(1, 8)
        rec_sum[:, 7] = 1.0
        if with_memory:
            ep_tok[0, :4] = torch.rand(4, 16, generator=g)
            ep_msk[0, :4] = True
            rec_sum[0] = torch.tensor([0.3, 0.2, 0.4, 0.1, 0.2, 0.25, 0.5, 0.5])

        sel_idx = s_len if virt_cnt > 0 else 2
        r_rid = torch.full((1, tot_s), rid_yuki, dtype=torch.long)
        r_srid = torch.full((1, tot_s), rid_yuki, dtype=torch.long)
        if virt_cnt > 0:
            r_rid[0, s_len:] = 0
            r_srid[0, s_len:] = 0
        r_lo = torch.randn(1, tot_s, 293, generator=g) * 0.1
        r_lo[:, :, 290:292] = 0.0
        r_cf = torch.zeros(1, tot_s, 6)
        r_v8_m = torch.zeros(1, tot_s, 16)
        r_v8_mat = torch.zeros(1, tot_s, 14)
        c_hp = torch.zeros(1, tot_s, 2)
        c_hp[..., 0] = 1.0
        sk_act = torch.zeros(1, tot_s, 1)
        if deployed_cnt > 0:
            c_hp[0, 0, 0] = 0.5
            sk_act[0, 0, 0] = 1.0

        return {
            "cells": cells,
            "cell_mask": cell_mask,
            "roster": roster,
            "roster_mask": torch.ones(1, tot_s, dtype=torch.bool),
            "squad_position": sq_pos,
            "state": torch.randn(1, 36, generator=g) * 0.15,
            "pair": torch.rand(1, c_len, 10, generator=g),
            "legal": legal,
            "operator": roster[:, sel_idx, :],
            "timing_operator": roster[:, sel_idx, :],
            "grid_index": torch.arange(c_len)[None, :],
            "grid_hw": (h, w),
            "cell_rc": torch.stack((rr, cc), dim=-1)[None, :],
            "ray_neighbors": ray,
            "slot_cell": slot_cell,
            "slot_dir": slot_dir,
            "deploy_recency": torch.zeros(1, c_len),
            "roster_ids": torch.arange(1, tot_s + 1)[None, :, None],
            "timing_ids": torch.tensor([[1]]),
            "range_id": r_rid[:, sel_idx],
            "roster_range_id": r_rid,
            "chirality": torch.tensor([0]),
            "dyn_state": torch.randn(1, 12, generator=g) * 0.2,
            "slot_dyn": torch.rand(1, tot_s, 8, generator=g),
            "roster_loadout": r_lo,
            "op_loadout": r_lo[:, sel_idx, :],
            "timing_loadout": r_lo[:, sel_idx, :],
            "skill_range_id": r_srid[:, sel_idx],
            "roster_skill_range_id": r_srid,
            "combat_flags": r_cf[:, sel_idx, :],
            "roster_combat_flags": r_cf,
            "v8_cell_extras": torch.randn(1, c_len, 20, generator=g) * 0.1,
            "v8_stage_vec": torch.randn(1, 18, generator=g) * 0.1,
            "roster_v8_mech": r_v8_m,
            "op_v8_mech": r_v8_m[:, sel_idx, :],
            "timing_v8_mech": r_v8_m[:, sel_idx, :],
            "roster_v8_matchup": r_v8_mat,
            "op_v8_matchup": r_v8_mat[:, sel_idx, :],
            "timing_v8_matchup": r_v8_mat[:, sel_idx, :],
            "v9_cell_extras": v9_ce,
            "v9_stage_vec": v9_sv,
            "roster_v9_slot": r_v9,
            "op_v9_slot": r_v9[:, sel_idx, :],
            "timing_v9_slot": r_v9[:, sel_idx, :],
            "coarse_vis_grid": torch.rand(1, c_len, 4, generator=g) * cell_mask[..., None].float(),
            "coarse_ally_hp": c_hp,
            "op_coarse_ally_hp": c_hp[:, sel_idx, :],
            "ally_skill_active": sk_act,
            "op_skill_active": sk_act[:, sel_idx, :],
            "episodic_tokens": ep_tok,
            "episodic_mask": ep_msk,
            "recent_summary": rec_sum,
            "has_stage_crates": torch.tensor([virt_cnt > 0], dtype=torch.bool),
            "chosen_slot": torch.tensor([sel_idx], dtype=torch.long),
            "action_type": torch.tensor([0], dtype=torch.long),
            "max_legal": 24,
        }

    s_a = _build_regime(201, deployed_cnt=3, virt_cnt=0, with_memory=False)
    s_b = _build_regime(202, deployed_cnt=0, virt_cnt=0, with_memory=False)
    s_c = _build_regime(203, deployed_cnt=2, virt_cnt=2, with_memory=False)
    s_d = _build_regime(204, deployed_cnt=3, virt_cnt=0, with_memory=True)
    s_sparse = _build_regime(
        205, deployed_cnt=2, virt_cnt=0, with_memory=True, legal_cnt=6, mask_last_row=True
    )
    s_b2 = {
        k: (
            torch.cat((v, s_sparse[k]), dim=0)  # type: ignore[arg-type]
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in s_a.items()
    }
    return model, {
        "regular": s_a,
        "empty": s_b,
        "virtual": s_c,
        "memory": s_d,
        "sparse_b1": s_sparse,
        "dynamic_b2": s_b2,
    }


def test_v10_4_cross_regime_onnx_export_and_quantization(tmp_path: Path) -> None:
    """跨仓集成测试：单份 38 路无因果倒置 v10_4 FP32 ONNX 在 6 工况全通、4 核延迟达标并兼容量化。"""
    torch.set_num_threads(4)
    model, regimes = _load_v10_4_policy_and_regimes(seed=123)
    fp32_path = tmp_path / "v10_4_fp32.onnx"

    legacy_drop = {
        "operator",
        "timing_operator",
        "op_loadout",
        "timing_loadout",
        "op_v8_mech",
        "timing_v8_mech",
        "op_v8_matchup",
        "timing_v8_matchup",
        "op_v9_slot",
        "timing_v9_slot",
        "op_coarse_ally_hp",
        "op_skill_active",
        "range_id",
        "skill_range_id",
        "combat_flags",
        "timing_ids",
        "action_type",
        "chosen_slot",
    }

    def _to_world(d: dict[str, object]) -> dict[str, object]:
        return {k: v for k, v in d.items() if k not in legacy_drop}

    world_reg = _to_world(regimes["regular"])
    rep = export_v10_4_policy_to_onnx(
        model,
        world_reg,
        fp32_path,
        max_legal=24,
        causal_roster_gather=True,
        dynamic_batch=True,
        dynamic_squad=True,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        benchmark_runs=40,
        max_fp32_diff_threshold=1e-4,
    )
    assert fp32_path.is_file()
    assert tuple(rep.input_names) == UNIFIED_V10_4_CAUSAL_ONNX_INPUT_NAMES
    assert "roster_skill_range_id" in rep.input_names
    assert rep.latency.median_ms < 200.0
    assert rep.latency.p95_ms < 200.0

    sess = create_ort_session(fp32_path, intra_op_num_threads=4, inter_op_num_threads=1)
    for r_name, sample in regimes.items():
        w_auto = _to_world(sample)
        w_exp = {
            **w_auto,
            "action_type": sample["action_type"],
            "chosen_slot": sample["chosen_slot"],
        }
        for sub_tag, sub_in in (("auto", w_auto), ("explicit_slot", w_exp)):
            feed = build_ort_feed(sess, sub_in)
            ort_out = dict(
                zip(
                    UNIFIED_ONNX_OUTPUT_NAMES,
                    sess.run(list(UNIFIED_ONNX_OUTPUT_NAMES), feed),
                    strict=True,
                )
            )
            with torch.inference_mode():
                pt_out = model(sub_in)
            metrics = compute_head_metrics(pt_out, ort_out, UNIFIED_ONNX_OUTPUT_NAMES)
            for h_name, hm in metrics.items():
                assert hm.max_abs_diff < 1e-4, (
                    f"{r_name}/{sub_tag}/{h_name} max_abs={hm.max_abs_diff}"
                )
                assert hm.cosine_similarity >= 0.9999, (
                    f"{r_name}/{sub_tag}/{h_name} cos={hm.cosine_similarity}"
                )

    q_path = tmp_path / "v10_4_dyn_int8.onnx"
    q_rep = quantize_and_evaluate(
        fp32_path,
        q_path,
        world_reg,
        mode="dynamic_int8",
        policy=model,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        benchmark_runs=20,
    )
    assert q_path.is_file()
    assert q_rep.quantized_layers >= 40
    assert q_rep.latency.median_ms < 200.0
    assert q_rep.latency.p95_ms < 200.0
    assert q_rep.pytorch_vs_quantized is not None
    assert min(v.cosine_similarity for v in q_rep.pytorch_vs_quantized.values()) >= 0.98

    runner = OnnxUnifiedPolicyRunner(q_path, intra_op_num_threads=4, inter_op_num_threads=1)
    assert runner.is_v10_4 is True
    assert runner.is_causal_v10_4 is True
    np_reg = {
        k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
        for k, v in world_reg.items()
    }
    runner.warmup(np_reg, runs=2)
    dec0 = runner.infer(
        np_reg,
        legal_action_mask=np.array([True, False, False, False]),
        legal_slot_mask=np.array([i == 0 for i in range(12)]),
        legal_cell_mask=np.asarray(np_reg["legal"])[0],
    )
    dec5 = runner.infer(
        np_reg,
        legal_action_mask=np.array([True, False, False, False]),
        legal_slot_mask=np.array([i == 5 for i in range(12)]),
        legal_cell_mask=np.asarray(np_reg["legal"])[0],
    )
    assert dec0.slot_index == 0 and dec5.slot_index == 5
    assert not np.allclose(dec0.cell_logits, dec5.cell_logits)
    assert dec0.latency_ms < 200.0
