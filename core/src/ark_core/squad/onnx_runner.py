"""onnx_runner：M2 关卡自适应配队器纯 NumPy + ONNX Runtime 推理封装。

严格约束：
- 严禁导入 ``torch`` / ``transformers`` / ``cv2`` / ``pyarrow`` /
  ``polars`` / ``bridge`` / ``MaaCore``；
- 默认受 4 核 CPU 线程数约束（``intra_op_num_threads=4, inter_op_num_threads=1``）；
- 双重强约束：同 ``char_id`` 仅可选 1 套配置，``is_support`` 助战干员最多入选 1 名。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ark_core.squad.schema import (
    CANDIDATE_LOADOUT_DIM,
    MAX_SQUAD_SLOTS,
    STAGE_PROFILE_DIM,
    SquadCandidateLoadout,
    SquadMemberChoice,
    SquadRecommendation,
    StageSquadProfile,
    compute_diversity_coverage,
)


def create_squad_ort_session(
    onnx_path: str | Path,
    *,
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
    providers: Sequence[str] = ("CPUExecutionProvider",),
) -> ort.InferenceSession:
    """创建受 4 核 CPU 线程数约束的配队器 ONNX Runtime 推理会话。"""
    path = Path(onnx_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到配队器 ONNX 模型文件: {path}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(intra_op_num_threads)
    opts.inter_op_num_threads = int(inter_op_num_threads)
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=list(providers))


def build_squad_ort_feed(
    stage_profile: StageSquadProfile,
    candidates: Sequence[SquadCandidateLoadout],
) -> dict[str, np.ndarray]:
    """将 ``StageSquadProfile`` 与动态长度 ``candidates`` 打包为 ONNX feed 字典。"""
    n_cand = len(candidates)
    if n_cand == 0:
        raise ValueError("candidates 不能为空")

    stage_vec = stage_profile.stage_profile_vec.reshape(1, STAGE_PROFILE_DIM).astype(
        np.float32, copy=False
    )
    cand_vec = np.stack([c.loadout_vec for c in candidates], axis=0).reshape(
        1, n_cand, CANDIDATE_LOADOUT_DIM
    ).astype(np.float32, copy=False)
    cand_mask = np.ones((1, n_cand), dtype=np.bool_)

    char_to_idx: dict[str, int] = {}
    char_indices = np.zeros((1, n_cand), dtype=np.int64)
    is_support = np.zeros((1, n_cand), dtype=np.bool_)
    for i, cand in enumerate(candidates):
        c_idx = char_to_idx.get(cand.char_id)
        if c_idx is None:
            c_idx = len(char_to_idx)
            char_to_idx[cand.char_id] = c_idx
        char_indices[0, i] = c_idx
        is_support[0, i] = bool(cand.is_support)

    return {
        "stage_vec": stage_vec,
        "cand_vec": cand_vec,
        "cand_mask": cand_mask,
        "cand_char_idx": char_indices,
        "cand_is_support": is_support,
    }


class SquadBuilderRunner:
    """``SquadBuilder v1`` 纯 NumPy + ONNX Runtime 推理器（支持动态名册长度 ``N_cand``）。"""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.inter_op_num_threads = int(inter_op_num_threads)
        self.session = create_squad_ort_session(
            self.onnx_path,
            intra_op_num_threads=self.intra_op_num_threads,
            inter_op_num_threads=self.inter_op_num_threads,
            providers=providers,
        )
        self._input_names = {inp.name for inp in self.session.get_inputs()}
        self._output_names = [out.name for out in self.session.get_outputs()]

    def run_raw(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """执行单次 ORT 前向推理并返回输出字典。"""
        filtered_feed = {k: v for k, v in feed.items() if k in self._input_names}
        outputs = self.session.run(self._output_names, filtered_feed)
        return {
            name: np.asarray(val)
            for name, val in zip(self._output_names, outputs, strict=True)
        }

    def recommend(
        self,
        stage_profile: StageSquadProfile,
        candidates: Sequence[SquadCandidateLoadout],
        *,
        max_slots: int | None = None,
        min_slots: int = 1,
        stop_threshold: float = 0.5,
    ) -> SquadRecommendation:
        """为指定关卡与可用名册生成去重、助战受限且带职能诊断的配队推荐。"""
        n_cand = len(candidates)
        slot_cap = stage_profile.effective_max_slots
        if max_slots is not None:
            slot_cap = max(1, min(slot_cap, int(max_slots)))
        slot_cap = min(MAX_SQUAD_SLOTS, slot_cap)

        if n_cand == 0:
            return SquadRecommendation(
                stage_id=stage_profile.stage_id,
                selected_members=(),
                diversity_coverage=compute_diversity_coverage((), stage_profile),
                predicted_tolerance_score=0.0,
                candidate_count=0,
                stopped_by_model=False,
            )

        feed = build_squad_ort_feed(stage_profile, candidates)
        raw = self.run_raw(feed)

        sel_indices = np.asarray(raw["selected_indices"], dtype=np.int64).reshape(-1)
        sel_scores = np.asarray(raw["selected_scores"], dtype=np.float32).reshape(-1)
        stop_probs = np.asarray(raw["stop_probs"], dtype=np.float32).reshape(-1)
        cand_compat = np.asarray(raw["cand_compat"], dtype=np.float32).reshape(-1)
        tol_score = float(np.asarray(raw["tolerance_score"], dtype=np.float32).reshape(-1)[0])

        eff_min_slots = max(1, min(slot_cap, int(min_slots)))
        chosen_members: list[SquadMemberChoice] = []
        chosen_cands: list[SquadCandidateLoadout] = []
        used_chars: set[str] = set()
        support_used = 0
        stopped_by_model = False

        max_steps = min(len(sel_indices), slot_cap)
        for step in range(max_steps):
            if step >= eff_min_slots and step < len(stop_probs):
                if float(stop_probs[step]) >= float(stop_threshold):
                    stopped_by_model = True
                    break

            idx = int(sel_indices[step])
            if not (0 <= idx < n_cand):
                continue
            cand = candidates[idx]
            if cand.char_id in used_chars:
                continue
            if cand.is_support and support_used >= 1:
                continue

            used_chars.add(cand.char_id)
            if cand.is_support:
                support_used += 1

            r_score = float(sel_scores[step]) if step < len(sel_scores) else 0.0
            c_score = float(cand_compat[idx]) if idx < len(cand_compat) else 0.0
            chosen_cands.append(cand)
            chosen_members.append(
                SquadMemberChoice(
                    char_id=cand.char_id,
                    name=cand.name,
                    skill_index=cand.skill_index,
                    skill_id=cand.skill_id,
                    skill_level=cand.skill_level,
                    module_id=cand.module_id,
                    module_stage=cand.module_stage,
                    is_support=cand.is_support,
                    role_score=r_score,
                    predicted_compatibility=c_score,
                    elite=cand.elite,
                    level=cand.level,
                    potential=cand.potential,
                    trust=cand.trust,
                )
            )

        # 若因输入候选极少或边界情况出现 0 选出，兜底至少选 1 名最高 compat 合法干员
        if not chosen_members:
            order = np.argsort(-cand_compat[:n_cand])
            for idx_np in order:
                idx = int(idx_np)
                cand = candidates[idx]
                if cand.char_id in used_chars:
                    continue
                if cand.is_support and support_used >= 1:
                    continue
                chosen_cands.append(cand)
                chosen_members.append(
                    SquadMemberChoice(
                        char_id=cand.char_id,
                        name=cand.name,
                        skill_index=cand.skill_index,
                        skill_id=cand.skill_id,
                        skill_level=cand.skill_level,
                        module_id=cand.module_id,
                        module_stage=cand.module_stage,
                        is_support=cand.is_support,
                        role_score=float(cand_compat[idx]),
                        predicted_compatibility=float(cand_compat[idx]),
                        elite=cand.elite,
                        level=cand.level,
                        potential=cand.potential,
                        trust=cand.trust,
                    )
                )
                break

        div_cov = compute_diversity_coverage(chosen_cands, stage_profile)
        return SquadRecommendation(
            stage_id=stage_profile.stage_id,
            selected_members=tuple(chosen_members),
            diversity_coverage=div_cov,
            predicted_tolerance_score=tol_score,
            candidate_count=n_cand,
            stopped_by_model=stopped_by_model,
        )


__all__: list[str] = [
    "SquadBuilderRunner",
    "build_squad_ort_feed",
    "create_squad_ort_session",
]
