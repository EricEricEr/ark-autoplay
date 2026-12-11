"""v11 统一战术模型 ONNX 导出与 INT8 动态量化单元测试（纯 CPU、零外部数据）。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ark_core.export.quantize import quantize_and_evaluate
from ark_core.export.to_onnx import (
    UNIFIED_ONNX_OUTPUT_NAMES,
    UNIFIED_V11_CAUSAL_ONNX_INPUT_NAMES,
    build_ort_feed,
    compute_head_metrics,
    create_ort_session,
    export_v11_policy_to_onnx,
)


class _DummyV11CausalPolicy(nn.Module):
    """覆盖 v11 36 路输入契约的自包含轻量测试策略（纯 CPU）。"""

    eval_max_legal = 16

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.width = int(width)
        self.cell_proj = nn.Linear(45 + 32 + 4, width)
        self.roster_proj_ext = nn.Linear(269 + 368 + 64 + 3, width)
        self.state_proj_ext = nn.Linear(21 + 18 + 12 + 8 + 12 + 16 + 2, width)
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.cov_proj = nn.Linear(4, 4)

        self.action_head = nn.Linear(width, 4)
        self.op_head = nn.Linear(width * 2, 1)
        self.cell_head = nn.Linear(width * 2, 1)
        self.cell_func_head = nn.Linear(width, 1)
        self.dir_head = nn.Linear(width + 4, 4)
        self.trig_head = nn.Linear(width * 2, 3)
        self.thresh_head = nn.Linear(width * 2, 1)

    def forward(
        self,
        data: dict[str, Any],
        *,
        export_mode: bool = False,
    ) -> dict[str, torch.Tensor]:
        del export_mode
        cells = data["cells"].float()
        cell_mask = data["cell_mask"].bool()
        cell_mech_extras = data["cell_mech_extras"].float()
        coarse_vis_grid = data["coarse_vis_grid"].float()

        roster = data["roster"].float()
        roster_mask = data["roster_mask"].bool()
        roster_loadout = data["roster_loadout"].float()
        roster_mech_matchup = data["roster_mech_matchup"].float()
        coarse_ally_hp = data["coarse_ally_hp"].float()
        ally_skill_active = data["ally_skill_active"].float()
        if ally_skill_active.ndim == 2:
            ally_skill_active = ally_skill_active.unsqueeze(-1)

        range_route_cov = data["range_route_cov"].float()
        state = data["state"].float()
        v8_stage = data["v8_stage_vec"].float()
        v9_stage = data["v9_stage_vec"].float()
        recent_summary = data["recent_summary"].float()
        dyn_state = data["dyn_state"].float()
        legal = data["legal"].bool()
        grid_hw = data["grid_hw"]
        if grid_hw is not None and not (torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()):
            gh: Any = int(grid_hw[0])
            gw: Any = int(grid_hw[1])
        else:
            rc_tmp = data["cell_rc"].long()
            valid_rc = torch.where(cell_mask[..., None], rc_tmp, torch.zeros_like(rc_tmp))
            gh = valid_rc[..., 0].amax().clamp_min(0) + 1
            gw = valid_rc[..., 1].amax().clamp_min(0) + 1

        b, c_len, _ = cells.shape
        _, s_len, _ = roster.shape

        c_in = torch.cat((cells, cell_mech_extras, coarse_vis_grid), dim=-1)
        c_tok = F.gelu(self.cell_proj(c_in))

        # 覆盖 _onnx_export_compat 中 avg_pool2d(divisor_override=1) 补丁路径
        c_2d = c_tok.transpose(1, 2).reshape(b, self.width, gh, gw)
        c_pool = F.avg_pool2d(c_2d, kernel_size=3, stride=1, padding=1, divisor_override=1)
        c_tok = c_tok + 0.1 * c_pool.reshape(b, self.width, c_len).transpose(1, 2)

        r_in = torch.cat(
            (
                roster,
                roster_loadout,
                roster_mech_matchup,
                coarse_ally_hp,
                ally_skill_active,
            ),
            dim=-1,
        )
        r_tok = F.gelu(self.roster_proj_ext(r_in))

        dep_rec_mean = data["deploy_recency"].float().mean(dim=-1, keepdim=True)
        ep_tok = data["episodic_tokens"].float()
        ep_mask = data["episodic_mask"].float().unsqueeze(-1)
        ep_pool = (ep_tok * ep_mask).sum(dim=1) / ep_mask.sum(dim=1).clamp_min(1.0)
        crate_f = data["has_stage_crates"].float().view(b, 1)
        s_in = torch.cat(
            (state, v8_stage, v9_stage, recent_summary, dyn_state, ep_pool, crate_f, dep_rec_mean),
            dim=-1,
        )
        s_ctx = F.gelu(self.state_proj_ext(s_in))

        # 覆盖 scaled_dot_product_attention 导出兼容路径
        q = self.q_proj(r_tok).view(b, s_len, 4, self.width // 4).transpose(1, 2)
        k = self.k_proj(c_tok).view(b, c_len, 4, self.width // 4).transpose(1, 2)
        v = self.v_proj(c_tok).view(b, c_len, 4, self.width // 4).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        r_ctx = r_tok + attn.transpose(1, 2).reshape(b, s_len, self.width)

        pooled_r = (r_ctx * roster_mask.float().unsqueeze(-1)).sum(dim=1) / (
            roster_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        )
        ctx = s_ctx + pooled_r
        action_logits = self.action_head(ctx)

        op_in = torch.cat((r_ctx, ctx.unsqueeze(1).expand(-1, s_len, -1)), dim=-1)
        op_logits = self.op_head(op_in).squeeze(-1)
        op_logits = torch.where(roster_mask, op_logits, torch.full_like(op_logits, -1e9))

        auto_slot = op_logits.argmax(dim=-1)
        chosen_slot_in = data["chosen_slot"].long().view(b)
        slot_idx = torch.where(chosen_slot_in >= 0, chosen_slot_in, auto_slot).clamp(0, s_len - 1)

        chosen_tok = r_ctx.gather(1, slot_idx.view(b, 1, 1).expand(-1, -1, self.width)).squeeze(1)
        chosen_cov = range_route_cov.gather(
            1, slot_idx.view(b, 1, 1, 1).expand(-1, -1, c_len, 4)
        ).squeeze(1)

        cell_in = torch.cat((c_tok, chosen_tok.unsqueeze(1).expand(-1, c_len, -1)), dim=-1)
        cov_bias = self.cov_proj(chosen_cov)
        cell_logits = self.cell_head(cell_in).squeeze(-1) + cov_bias.mean(dim=-1)
        cell_mask_eff = cell_mask & legal
        cell_logits = torch.where(cell_mask_eff, cell_logits, torch.full_like(cell_logits, -1e9))
        cell_func_logits = self.cell_func_head(c_tok).squeeze(-1)

        best_cell = cell_logits.argmax(dim=-1)
        best_c_tok = c_tok.gather(1, best_cell.view(b, 1, 1).expand(-1, -1, self.width)).squeeze(1)
        best_cov = chosen_cov.gather(1, best_cell.view(b, 1, 1).expand(-1, -1, 4)).squeeze(1)
        dir_logits = self.dir_head(torch.cat((best_c_tok + chosen_tok, best_cov), dim=-1))

        auto_act = action_logits.argmax(dim=-1)
        act_in = data["action_type"].long().view(b)
        eff_act = torch.where(act_in >= 0, act_in, auto_act).clamp(0, 3)
        act_bias = F.one_hot(eff_act, 4).float().mean(dim=-1, keepdim=True)
        t_in = torch.cat((ctx + act_bias, chosen_tok), dim=-1)
        trig_logits = self.trig_head(t_in)
        thresh = F.softplus(self.thresh_head(t_in))

        return {
            "action": action_logits,
            "operator": op_logits,
            "cell": cell_logits,
            "cell_func": cell_func_logits,
            "direction": dir_logits,
            "trigger": trig_logits,
            "threshold": thresh,
        }


def _make_v11_sample_data(
    *,
    batch: int = 1,
    squad: int = 8,
    grid_hw: tuple[int, int] = (4, 6),
    state_dim: int = 36,
    seed: int = 20261211,
    action_type: int = -1,
    chosen_slot: int = -1,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    gh, gw = grid_hw
    c_len = gh * gw

    cells = rng.normal(0.0, 0.5, size=(batch, c_len, 45)).astype(np.float32)
    cell_mask = np.ones((batch, c_len), dtype=np.bool_)
    roster = rng.normal(0.0, 0.5, size=(batch, squad, 269)).astype(np.float32)
    roster_mask = np.ones((batch, squad), dtype=np.bool_)
    if squad > 2:
        roster_mask[:, -1] = False

    legal = np.ones((batch, c_len), dtype=np.bool_)
    legal[:, 0] = False

    rr_indices = np.arange(c_len, dtype=np.int64)
    cell_rc = np.stack((rr_indices // gw, rr_indices % gw), axis=-1)
    cell_rc = np.broadcast_to(cell_rc[None, ...], (batch, c_len, 2)).copy()
    grid_index = np.broadcast_to(rr_indices[None, ...], (batch, c_len)).copy()

    return {
        "cells": torch.from_numpy(cells),
        "cell_mask": torch.from_numpy(cell_mask),
        "roster": torch.from_numpy(roster),
        "roster_mask": torch.from_numpy(roster_mask),
        "squad_position": torch.zeros((batch, squad, 3), dtype=torch.float32),
        "state": torch.from_numpy(rng.normal(0.0, 0.3, size=(batch, state_dim)).astype(np.float32)),
        "pair": torch.from_numpy(
            rng.normal(0.0, 0.2, size=(batch, c_len, 10)).astype(np.float32)
        ),
        "legal": torch.from_numpy(legal),
        "grid_index": torch.from_numpy(grid_index),
        "grid_hw": grid_hw,
        "cell_rc": torch.from_numpy(cell_rc),
        "ray_neighbors": torch.zeros((batch, c_len, 4, 3), dtype=torch.long),
        "slot_cell": torch.full((batch, squad), -1, dtype=torch.long),
        "slot_dir": torch.zeros((batch, squad), dtype=torch.long),
        "deploy_recency": torch.zeros((batch, c_len), dtype=torch.float32),
        "roster_ids": torch.arange(1, squad + 1, dtype=torch.long).view(1, squad, 1).expand(
            batch, -1, -1
        ),
        "roster_range_id": torch.zeros((batch, squad), dtype=torch.long),
        "chirality": torch.zeros((batch,), dtype=torch.long),
        "dyn_state": torch.zeros((batch, 12), dtype=torch.float32),
        "slot_dyn": torch.zeros((batch, squad, 8), dtype=torch.float32),
        "roster_loadout": torch.from_numpy(
            rng.normal(0.0, 0.2, size=(batch, squad, 368)).astype(np.float32)
        ),
        "roster_skill_range_id": torch.zeros((batch, squad), dtype=torch.long),
        "roster_combat_flags": torch.zeros((batch, squad, 6), dtype=torch.float32),
        "cell_mech_extras": torch.from_numpy(
            rng.normal(0.0, 0.2, size=(batch, c_len, 32)).astype(np.float32)
        ),
        "roster_mech_matchup": torch.from_numpy(
            rng.normal(0.0, 0.2, size=(batch, squad, 64)).astype(np.float32)
        ),
        "range_route_cov": torch.from_numpy(
            rng.uniform(0.0, 1.0, size=(batch, squad, c_len, 4)).astype(np.float32)
        ),
        "v8_stage_vec": torch.zeros((batch, 18), dtype=torch.float32),
        "v9_stage_vec": torch.zeros((batch, 12), dtype=torch.float32),
        "coarse_vis_grid": torch.zeros((batch, c_len, 4), dtype=torch.float32),
        "coarse_ally_hp": torch.ones((batch, squad, 2), dtype=torch.float32),
        "ally_skill_active": torch.zeros((batch, squad, 1), dtype=torch.float32),
        "episodic_tokens": torch.zeros((batch, 8, 16), dtype=torch.float32),
        "episodic_mask": torch.zeros((batch, 8), dtype=torch.bool),
        "recent_summary": torch.zeros((batch, 8), dtype=torch.float32),
        "has_stage_crates": torch.zeros((batch,), dtype=torch.bool),
        "action_type": torch.full((batch,), action_type, dtype=torch.long),
        "chosen_slot": torch.full((batch,), chosen_slot, dtype=torch.long),
    }


def test_v11_export_onnx_multi_regime_and_int8_quantize(tmp_path: Path) -> None:
    """验证 v11 36 路 ONNX 导出（state 裁剪、动态 batch/squad、重汇聚与 INT8 量化）。"""
    torch.manual_seed(42)
    policy = _DummyV11CausalPolicy(width=32).eval()
    sample_auto = _make_v11_sample_data(
        batch=1, squad=8, state_dim=36, action_type=-1, chosen_slot=-1
    )

    fp32_path = tmp_path / "v11_dummy_fp32.onnx"
    report = export_v11_policy_to_onnx(
        policy,
        sample_auto,
        fp32_path,
        dynamic_batch=True,
        dynamic_squad=True,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        benchmark_runs=8,
        max_fp32_diff_threshold=1e-4,
    )
    assert fp32_path.is_file()
    assert set(report.input_names).issubset(set(UNIFIED_V11_CAUSAL_ONNX_INPUT_NAMES))
    for req_name in (
        "cells",
        "roster",
        "state",
        "deploy_recency",
        "roster_loadout",
        "cell_mech_extras",
        "roster_mech_matchup",
        "range_route_cov",
        "coarse_vis_grid",
        "coarse_ally_hp",
        "ally_skill_active",
        "episodic_tokens",
        "episodic_mask",
        "has_stage_crates",
        "action_type",
        "chosen_slot",
    ):
        assert req_name in report.input_names, f"缺少关键 v11 输入: {req_name}"
    assert report.output_names == UNIFIED_ONNX_OUTPUT_NAMES
    for m in report.head_metrics.values():
        assert m.max_abs_diff < 1e-4

    # 验证多工况 ORT 一致性：显式槽位重汇聚、动态 batch=2、动态 squad=6、state=21 维
    sess = create_ort_session(fp32_path, intra_op_num_threads=4, inter_op_num_threads=1)
    assert dict(zip([i.name for i in sess.get_inputs()], [i.shape for i in sess.get_inputs()]))[
        "state"
    ][-1] == 21

    for case in (
        _make_v11_sample_data(batch=1, squad=8, state_dim=21, action_type=1, chosen_slot=3, seed=7),
        _make_v11_sample_data(
            batch=2, squad=8, state_dim=36, action_type=-1, chosen_slot=-1, seed=8
        ),
        _make_v11_sample_data(batch=1, squad=6, state_dim=36, action_type=0, chosen_slot=2, seed=9),
    ):
        with torch.inference_mode():
            pt_out = policy(
                {
                    **case,
                    "state": case["state"][:, [0, 1, 3, 4, 5, 6, 7, 8, 10, *range(24, 36)]]
                    if case["state"].shape[-1] == 36
                    else case["state"],
                },
                export_mode=True,
            )
        ort_feed = build_ort_feed(sess, case)
        ort_raw = sess.run(list(UNIFIED_ONNX_OUTPUT_NAMES), ort_feed)
        ort_out = dict(zip(UNIFIED_ONNX_OUTPUT_NAMES, ort_raw, strict=True))
        for k in UNIFIED_ONNX_OUTPUT_NAMES:
            diff = np.max(np.abs(pt_out[k].cpu().numpy() - np.asarray(ort_out[k])))
            assert math.isfinite(float(diff))
            assert diff < 1e-4, f"{k} max_abs_diff={diff}"

    # 验证 range_route_cov 变化确实影响 ORT 推理结果
    case_cov = _make_v11_sample_data(
        batch=1, squad=8, state_dim=21, action_type=0, chosen_slot=1, seed=11
    )
    out_cov_a = dict(
        zip(
            UNIFIED_ONNX_OUTPUT_NAMES,
            sess.run(list(UNIFIED_ONNX_OUTPUT_NAMES), build_ort_feed(sess, case_cov)),
            strict=True,
        )
    )
    case_cov["range_route_cov"] = case_cov["range_route_cov"] + 2.5
    out_cov_b = dict(
        zip(
            UNIFIED_ONNX_OUTPUT_NAMES,
            sess.run(list(UNIFIED_ONNX_OUTPUT_NAMES), build_ort_feed(sess, case_cov)),
            strict=True,
        )
    )
    assert np.max(np.abs(np.asarray(out_cov_a["cell"]) - np.asarray(out_cov_b["cell"]))) > 1e-2

    # 验证 INT8 动态量化及精度保留
    int8_path = tmp_path / "v11_dummy_int8.onnx"
    q_report = quantize_and_evaluate(
        fp32_path,
        int8_path,
        sample_auto,
        mode="dynamic_int8",
        policy=None,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
        benchmark_runs=8,
    )
    assert int8_path.is_file()
    assert q_report.dst_size_bytes <= 32 * 1024 * 1024
    for name, m in q_report.fp32_vs_quantized.items():
        if name in ("action", "operator", "cell", "direction"):
            assert m.cosine_similarity > 0.99, f"{name} cos={m.cosine_similarity}"


def test_v11_export_onnx_dynamic_cell_cross_grid_hw(tmp_path: Path) -> None:
    """回归：4x6 导出的 v11 ONNX（FP32 与 INT8）必须直接支持 7x11 / 8x12 等不同尺寸关卡。"""
    torch.manual_seed(7)
    policy = _DummyV11CausalPolicy(width=32).eval()
    sample_4x6 = _make_v11_sample_data(
        batch=1, squad=8, grid_hw=(4, 6), state_dim=21, action_type=-1, chosen_slot=-1
    )
    fp32_path = tmp_path / "v11_dyn_fp32.onnx"
    int8_path = tmp_path / "v11_dyn_int8.onnx"
    export_v11_policy_to_onnx(
        policy,
        sample_4x6,
        fp32_path,
        dynamic_batch=True,
        dynamic_squad=True,
        dynamic_cell=True,
        benchmark_runs=2,
        max_fp32_diff_threshold=1e-4,
    )
    quantize_and_evaluate(
        fp32_path,
        int8_path,
        sample_4x6,
        mode="dynamic_int8",
        policy=None,
        benchmark_runs=2,
    )
    fp32_sess = create_ort_session(fp32_path, intra_op_num_threads=2, inter_op_num_threads=1)
    int8_sess = create_ort_session(int8_path, intra_op_num_threads=2, inter_op_num_threads=1)
    cells_shape = next(i.shape for i in int8_sess.get_inputs() if i.name == "cells")
    assert not isinstance(cells_shape[1], int), f"期望动态 cell 维，收到 {cells_shape}"

    for hw, sq in (((7, 11), 10), ((8, 12), 12)):
        case = _make_v11_sample_data(
            batch=1, squad=sq, grid_hw=hw, state_dim=21, action_type=-1, chosen_slot=-1, seed=hw[0]
        )
        with torch.inference_mode():
            pt_out = policy({**case, "grid_hw": None}, export_mode=True)
        feed = build_ort_feed(fp32_sess, case)
        ort_fp32 = dict(
            zip(
                UNIFIED_ONNX_OUTPUT_NAMES,
                fp32_sess.run(list(UNIFIED_ONNX_OUTPUT_NAMES), feed),
                strict=True,
            )
        )
        ort_int8 = dict(
            zip(
                UNIFIED_ONNX_OUTPUT_NAMES,
                int8_sess.run(list(UNIFIED_ONNX_OUTPUT_NAMES), feed),
                strict=True,
            )
        )
        for k in UNIFIED_ONNX_OUTPUT_NAMES:
            diff = float(np.max(np.abs(pt_out[k].cpu().numpy() - np.asarray(ort_fp32[k]))))
            assert diff < 1e-4, f"{hw} {k} max_abs_diff={diff}"
        int8_m = compute_head_metrics(ort_fp32, ort_int8, UNIFIED_ONNX_OUTPUT_NAMES)
        assert int8_m["cell"].cosine_similarity > 0.99

