"""阶段 4.5 通关率估计器：纯 NumPy 校准模型推理（零 torch / 零 pyarrow / 零内存读取）。"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ark_core.stage45.ref_pack import (
    NormalizedRosterOp,
    ReferenceJob,
    ReferenceLineupMember,
    StageReferencePack,
    build_char_id_index,
    lookup_operator,
    normalize_roster,
)

FEATURE_NAMES: tuple[str, ...] = (
    "coverage_ratio",
    "exact_meet_ratio",
    "missing_count_norm",
    "has_unfilled_missing",
    "support_used_flag",
    "mean_elite_deficit",
    "max_elite_deficit",
    "mean_level_deficit",
    "max_level_deficit",
    "mean_skill_deficit",
    "max_skill_deficit",
    "unknown_skill_ratio",
    "job_rating_score",
    "tier_hardness",
    "stage_difficulty",
    "n_slots_norm",
)

# 确定性启发式默认权重（无外部模型文件时使用，保证单调性与 0.70 门槛语义一致）
_DEFAULT_WEIGHTS = np.array(
    [
        2.10,   # coverage_ratio
        1.65,   # exact_meet_ratio
        -3.20,  # missing_count_norm
        -2.40,  # has_unfilled_missing
        -0.35,  # support_used_flag
        -2.20,  # mean_elite_deficit
        -2.60,  # max_elite_deficit
        -1.50,  # mean_level_deficit
        -1.80,  # max_level_deficit
        -1.25,  # mean_skill_deficit
        -1.45,  # max_skill_deficit
        -0.95,  # unknown_skill_ratio
        0.95,   # job_rating_score
        -0.25,  # tier_hardness
        -0.30,  # stage_difficulty
        0.10,   # n_slots_norm
    ],
    dtype=np.float32,
)
_DEFAULT_BIAS = -1.65


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


@dataclass
class PassRatePrediction:
    """单条作业或整关的通关率评估结果。"""

    prob: float
    confidence: float
    best_job_id: str | int | None
    coverage_ratio: float
    missing_count: int
    support_used: str | None
    deficit_summary: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class JobFeatureReport:
    """单条作业特征抽取与缺口明细中间结果。"""

    features: np.ndarray
    coverage_ratio: float
    missing_count: int
    support_used: str | None
    unknown_skill_count: int
    deficit_summary: list[dict[str, Any]]
    job_rating_score: float
    skill_req_count: int = 0
    unknown_skill_req_max: int = 0


def _stage_difficulty_score(stage_meta: Mapping[str, Any] | None) -> float:
    if not stage_meta:
        return 0.35
    ch = stage_meta.get("chapter")
    has_boss = bool(stage_meta.get("has_boss", False))
    diff = str(stage_meta.get("difficulty") or "NORMAL").upper()
    score = 0.25
    if ch is not None:
        try:
            score = min(0.85, max(0.10, 0.15 + 0.045 * float(ch)))
        except (TypeError, ValueError):
            score = 0.35
    if has_boss:
        score = min(1.0, score + 0.15)
    if diff in ("TOUGH", "FOUR_STAR", "SIX_STAR"):
        score = min(1.0, score + 0.10)
    return float(score)


def _evaluate_member_against_op(
    member: ReferenceLineupMember,
    op: NormalizedRosterOp,
) -> tuple[float, float, float, bool, list[str]]:
    """计算已有干员相对作业需求的 (elite_def, level_def, skill_def, skill_unknown, reasons)。"""
    reasons: list[str] = []
    elite_def = 0.0
    level_def = 0.0
    skill_def = 0.0
    skill_unknown = False

    if op.elite < member.req_elite:
        elite_def = float(member.req_elite - op.elite)
        reasons.append("elite_low")
        if member.req_level > 0:
            # 精英阶不足时按等级进度折算残差
            level_def = max(0.25, float(member.req_level) / 90.0)
    elif op.elite == member.req_elite and member.req_level > 0 and op.level < member.req_level:
        denom = max(30.0, float(member.req_level))
        level_def = min(1.5, float(member.req_level - op.level) / denom)
        reasons.append("level_low")

    if member.req_skill_level > 0:
        if op.skill_level is None:
            skill_unknown = True
            reasons.append("skill_unknown")
        elif op.skill_level < member.req_skill_level:
            skill_def = float(member.req_skill_level - op.skill_level) / 10.0
            reasons.append("skill_low")

    return elite_def, level_def, skill_def, skill_unknown, reasons


def pick_best_group_candidate(
    slot: ReferenceLineupMember,
    roster_map: Mapping[str, NormalizedRosterOp],
    by_id: Mapping[str, NormalizedRosterOp],
) -> tuple[ReferenceLineupMember, NormalizedRosterOp | None]:
    """为可替换干员组选择名册中缺口最小的候选；若全无则返回优先级最高选项与 None。"""
    candidates = slot.options if slot.options else [slot]
    best_opt = candidates[0]
    best_op: NormalizedRosterOp | None = None
    best_score: tuple[float, float, float, int, int] | None = None

    for opt in candidates:
        op = lookup_operator(roster_map, name=opt.name, char_id=opt.char_id, by_id=by_id)
        if op is None:
            continue
        ed, ld, sd, sk_unk, _ = _evaluate_member_against_op(opt, op)
        # 优先完全达标，其次总惩罚最小，其次等级/精英高
        score = (
            ed * 4.0 + ld * 2.0 + sd * 2.5 + (0.45 if sk_unk else 0.0),
            ed,
            ld,
            -op.elite,
            -op.level,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_opt = opt
            best_op = op
    return best_opt, best_op


_pick_best_group_candidate = pick_best_group_candidate


def extract_job_features(
    job: ReferenceJob,
    roster_map: Mapping[str, NormalizedRosterOp],
    *,
    allow_support: int = 1,
    stage_meta: Mapping[str, Any] | None = None,
) -> JobFeatureReport:
    """为单条参考作业和当前名册提取纯数值特征与详细缺口说明。"""
    by_id = build_char_id_index(roster_map)
    slots = job.resolved_slots()
    n_slots = len(slots)

    if n_slots == 0:
        feats = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        return JobFeatureReport(
            features=feats,
            coverage_ratio=0.0,
            missing_count=0,
            support_used=None,
            unknown_skill_count=0,
            deficit_summary=[],
            job_rating_score=0.0,
        )

    matched: list[tuple[ReferenceLineupMember, NormalizedRosterOp | None, bool, list[str]]] = []
    missing_indices: list[int] = []

    for idx, slot in enumerate(slots):
        if slot.options:
            chosen_opt, op = pick_best_group_candidate(slot, roster_map, by_id)
            is_group = True
            opt_names = [o.name or o.char_id for o in slot.options if (o.name or o.char_id)]
        else:
            chosen_opt = slot
            op = lookup_operator(
                roster_map, name=slot.name, char_id=slot.char_id, by_id=by_id
            )
            is_group = False
            opt_names = []
        matched.append((chosen_opt, op, is_group, opt_names))
        if op is None:
            missing_indices.append(idx)

    # 优先将有限助战位分配给需求最高的缺失槽位（假设助战干员为满练度）
    missing_indices_sorted = sorted(
        missing_indices,
        key=lambda i: (
            matched[i][0].req_elite,
            matched[i][0].req_level,
            matched[i][0].req_skill_level,
            -i,
        ),
        reverse=True,
    )
    support_budget = max(0, int(allow_support))
    support_covered_indices = set(missing_indices_sorted[:support_budget])
    support_names: list[str] = []
    for i in missing_indices_sorted[:support_budget]:
        m = matched[i][0]
        support_names.append(m.name or m.char_id or "support")
    support_used = support_names[0] if support_names else None

    missing_count = max(0, len(missing_indices) - len(support_covered_indices))

    elite_defs: list[float] = []
    level_defs: list[float] = []
    skill_defs: list[float] = []
    skill_req_count = 0
    unknown_skill_count = 0
    unknown_skill_req_max = 0
    covered_slots = 0
    exact_meet_slots = 0
    deficit_summary: list[dict[str, Any]] = []

    for idx, (member, op, is_group, opt_names) in enumerate(matched):
        disp_name = member.name or member.char_id or member.group_name or f"slot_{idx}"
        req_dict = {
            "elite": member.req_elite,
            "level": member.req_level,
            "skill_level": member.req_skill_level,
            "skill": member.skill,
        }
        if op is None:
            if idx in support_covered_indices:
                covered_slots += 1
                exact_meet_slots += 1
                deficit_summary.append(
                    {
                        "name": disp_name,
                        "char_id": member.char_id,
                        "status": "support",
                        "reasons": ["covered_by_support"],
                        "req": req_dict,
                        "own": None,
                        "is_group": is_group,
                        "options": opt_names,
                    }
                )
            else:
                deficit_summary.append(
                    {
                        "name": disp_name,
                        "char_id": member.char_id,
                        "status": "missing",
                        "reasons": ["missing"],
                        "req": req_dict,
                        "own": None,
                        "is_group": is_group,
                        "options": opt_names,
                    }
                )
            continue

        ed, ld, sd, sk_unk, reasons = _evaluate_member_against_op(member, op)
        elite_defs.append(ed)
        level_defs.append(ld)
        if member.req_skill_level > 0:
            skill_req_count += 1
        if sk_unk:
            unknown_skill_count += 1
            unknown_skill_req_max = max(unknown_skill_req_max, int(member.req_skill_level))
        elif member.req_skill_level > 0:
            skill_defs.append(sd)

        if ed == 0.0 and ld <= 0.15:
            covered_slots += 1
        if not reasons:
            exact_meet_slots += 1
        else:
            primary_status = reasons[0]
            deficit_summary.append(
                {
                    "name": op.name or disp_name,
                    "char_id": op.char_id or member.char_id,
                    "status": primary_status,
                    "reasons": reasons,
                    "req": req_dict,
                    "own": {
                        "elite": op.elite,
                        "level": op.level,
                        "skill_level": op.skill_level,
                        "skill_verified": op.skill_verified,
                    },
                    "is_group": is_group,
                    "options": opt_names,
                }
            )

    coverage_ratio = float(covered_slots) / float(n_slots)
    exact_meet_ratio = float(exact_meet_slots) / float(n_slots)

    # 作业质量先验：若存在实测/模拟校准胜率则优先使用，否则基于赞踩比与浏览量
    if job.calibrated_sim_win_rate is not None:
        rating_score = float(np.clip(job.calibrated_sim_win_rate, 0.0, 1.0))
    else:
        views_boost = min(1.0, math.log1p(max(0, job.views)) / 11.0)
        rating_score = float(
            np.clip(0.55 * float(job.rating_ratio) + 0.45 * views_boost, 0.15, 0.98)
        )

    tier_hardness = {
        "low_spec": 0.25,
        "budget": 0.25,
        "standard": 0.50,
        "high_spec": 0.85,
    }.get(job.tier_tag, 0.50)

    feats = np.array(
        [
            coverage_ratio,
            exact_meet_ratio,
            min(float(missing_count), 5.0) / 5.0,
            1.0 if missing_count > 0 else 0.0,
            1.0 if support_used is not None else 0.0,
            float(np.mean(elite_defs)) if elite_defs else 0.0,
            float(np.max(elite_defs)) if elite_defs else 0.0,
            float(np.mean(level_defs)) if level_defs else 0.0,
            float(np.max(level_defs)) if level_defs else 0.0,
            float(np.mean(skill_defs)) if skill_defs else 0.0,
            float(np.max(skill_defs)) if skill_defs else 0.0,
            float(unknown_skill_count) / float(n_slots),
            rating_score,
            float(tier_hardness),
            _stage_difficulty_score(stage_meta),
            min(float(n_slots), 13.0) / 13.0,
        ],
        dtype=np.float32,
    )
    return JobFeatureReport(
        features=feats,
        coverage_ratio=coverage_ratio,
        missing_count=missing_count,
        support_used=support_used,
        unknown_skill_count=unknown_skill_count,
        deficit_summary=deficit_summary,
        job_rating_score=rating_score,
        skill_req_count=skill_req_count,
        unknown_skill_req_max=unknown_skill_req_max,
    )


class PassRateEstimator:
    """纯 NumPy 校准通关率估计器（支持加载模型产物与启发式默认兜底）。"""

    def __init__(
        self,
        *,
        model_type: str = "logistic",
        weights: np.ndarray | None = None,
        bias: float = _DEFAULT_BIAS,
        temperature: float = 1.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        mlp_params: Mapping[str, np.ndarray] | None = None,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
    ) -> None:
        self.model_type = model_type
        self.weights = (
            np.asarray(weights, dtype=np.float32)
            if weights is not None
            else _DEFAULT_WEIGHTS.copy()
        )
        self.bias = float(bias)
        self.temperature = max(0.05, float(temperature))
        self.mean = np.asarray(mean, dtype=np.float32) if mean is not None else None
        self.std = np.asarray(std, dtype=np.float32) if std is not None else None
        self.mlp_params = dict(mlp_params) if mlp_params is not None else None
        self.feature_names = tuple(feature_names)

    @classmethod
    def heuristic_default(cls) -> PassRateEstimator:
        """内置确定性启发式校准模型（无需外部模型文件）。"""
        return cls(
            model_type="logistic",
            weights=_DEFAULT_WEIGHTS.copy(),
            bias=_DEFAULT_BIAS,
            temperature=1.0,
        )

    @classmethod
    def load(cls, model_dir: Path | str) -> PassRateEstimator:
        """从 `pass_rate_model.npz` + `pass_rate_schema.json` 加载纯 NumPy 校准模型。"""
        root = Path(model_dir)
        npz_path = root / "pass_rate_model.npz"
        schema_path = root / "pass_rate_schema.json"
        if not npz_path.is_file():
            raise FileNotFoundError(f"缺少通关率模型文件: {npz_path}")
        if not schema_path.is_file():
            raise FileNotFoundError(f"缺少通关率模型 schema: {schema_path}")

        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        feature_names = tuple(schema.get("feature_names") or FEATURE_NAMES)
        if len(feature_names) != len(FEATURE_NAMES):
            raise ValueError(
                f"特征维度不匹配: expected={len(FEATURE_NAMES)}, got={len(feature_names)}"
            )
        model_type = str(schema.get("model_type") or "logistic")
        temperature = float(schema.get("temperature") or 1.0)

        with np.load(npz_path, allow_pickle=False) as data:
            mean = data["mean"] if "mean" in data else None
            std = data["std"] if "std" in data else None
            if model_type == "mlp":
                mlp_params = {
                    k: data[k].astype(np.float32)
                    for k in ("w1", "b1", "w2", "b2")
                    if k in data
                }
                return cls(
                    model_type="mlp",
                    temperature=temperature,
                    mean=mean,
                    std=std,
                    mlp_params=mlp_params,
                    feature_names=feature_names,
                )
            weights = data["weights"].astype(np.float32)
            bias = float(np.asarray(data["bias"]).reshape(-1)[0])
            return cls(
                model_type="logistic",
                weights=weights,
                bias=bias,
                temperature=temperature,
                mean=mean,
                std=std,
                feature_names=feature_names,
            )

    def _raw_logit(self, feats: np.ndarray) -> float:
        x = feats.astype(np.float32)
        if self.mean is not None and self.std is not None:
            denom = np.where(np.abs(self.std) > 1e-6, self.std, 1.0)
            x = (x - self.mean) / denom

        if self.model_type == "mlp" and self.mlp_params:
            h = np.maximum(0.0, x @ self.mlp_params["w1"] + self.mlp_params["b1"])
            logit = float((h @ self.mlp_params["w2"] + self.mlp_params["b2"]).reshape(-1)[0])
        else:
            logit = float(np.dot(self.weights, x) + self.bias)
        return float(logit / self.temperature)

    def _score_features(self, feats: np.ndarray) -> float:
        return _sigmoid(self._raw_logit(feats))

    def score_job_with_diagnostics(
        self,
        job: ReferenceJob,
        roster: Mapping[str, Any] | Iterable[Mapping[str, Any]],
        *,
        allow_support: int = 1,
        stage_meta: Mapping[str, Any] | None = None,
    ) -> tuple[PassRatePrediction, float, float]:
        """评估作业并返回 `(prediction, raw_logit, deficit_score)` 供建议器衡量极低概率区改善。"""
        roster_map = normalize_roster(roster)
        rep = extract_job_features(
            job,
            roster_map,
            allow_support=allow_support,
            stage_meta=stage_meta,
        )
        if len(job.resolved_slots()) == 0:
            empty_pred = PassRatePrediction(
                prob=0.0,
                confidence=0.2,
                best_job_id=job.job_id,
                coverage_ratio=0.0,
                missing_count=0,
                support_used=None,
                deficit_summary=[],
            )
            return empty_pred, -60.0, 100.0

        logit = self._raw_logit(rep.features)
        prob = _sigmoid(logit)
        if rep.missing_count >= 2:
            prob = min(prob, 0.35)
        elif rep.missing_count == 1:
            prob = min(prob, 0.55)
        sparse_mastery_gap = 0.0
        if rep.unknown_skill_count > 0:
            unk_ratio = float(rep.features[11])
            unk_req_ratio = float(rep.unknown_skill_count) / float(max(1, rep.skill_req_count))
            mastery_gap = max(0, int(rep.unknown_skill_req_max) - 7) / 3.0
            # 作业仅对少数槽位标注专精要求时，避免未知技能惩罚被其余无要求槽位稀释
            sparse_unk_excess = max(0.0, unk_req_ratio - unk_ratio)
            sparse_mastery_gap = mastery_gap * sparse_unk_excess
            unk_penalty = min(0.28, 0.22 * unk_ratio + 0.22 * sparse_mastery_gap)
            floor_prob = min(prob, 0.01)
            prob = max(floor_prob, prob - unk_penalty)

        confidence = float(
            np.clip(
                0.55
                + 0.35 * rep.job_rating_score
                - 0.25 * float(rep.features[11])
                - 0.12 * sparse_mastery_gap,
                0.25,
                0.98,
            )
        )
        pred = PassRatePrediction(
            prob=float(np.clip(prob, 0.0, 1.0)),
            confidence=confidence,
            best_job_id=job.job_id,
            coverage_ratio=rep.coverage_ratio,
            missing_count=rep.missing_count,
            support_used=rep.support_used,
            deficit_summary=rep.deficit_summary,
        )
        # 综合缺口惩罚分：越低越接近满足要求
        deficit_score = (
            float(rep.missing_count) * 5.0
            + float(rep.features[5]) * 3.0
            + float(rep.features[7]) * 2.0
            + float(rep.features[9]) * 2.0
            + float(rep.features[11]) * 1.5
            - float(rep.features[0]) * 2.0
        )
        return pred, logit, deficit_score

    def predict_job(
        self,
        job: ReferenceJob,
        roster: Mapping[str, Any] | Iterable[Mapping[str, Any]],
        *,
        allow_support: int = 1,
        stage_meta: Mapping[str, Any] | None = None,
    ) -> PassRatePrediction:
        """估计单个参考作业在当前名册下的通关率。"""
        pred, _, _ = self.score_job_with_diagnostics(
            job,
            roster,
            allow_support=allow_support,
            stage_meta=stage_meta,
        )
        return pred

    def predict_stage(
        self,
        pack: StageReferencePack,
        roster: Mapping[str, Any] | Iterable[Mapping[str, Any]],
        *,
        allow_support: int = 1,
    ) -> PassRatePrediction:
        """在关卡参考包所有作业中择优估计当前名册的最高通关率。"""
        if not pack.jobs:
            return PassRatePrediction(
                prob=0.0,
                confidence=0.1,
                best_job_id=None,
                coverage_ratio=0.0,
                missing_count=0,
                support_used=None,
                deficit_summary=[],
            )

        roster_map = normalize_roster(roster)
        stage_meta = {
            "chapter": pack.chapter,
            "has_boss": pack.has_boss,
            "difficulty": pack.difficulty,
            "character_limit": pack.character_limit,
        }
        best_pred: PassRatePrediction | None = None
        for job in pack.jobs:
            pred = self.predict_job(
                job,
                roster_map,
                allow_support=allow_support,
                stage_meta=stage_meta,
            )
            if best_pred is None or (
                pred.prob,
                pred.coverage_ratio,
                -pred.missing_count,
            ) > (
                best_pred.prob,
                best_pred.coverage_ratio,
                -best_pred.missing_count,
            ):
                best_pred = pred
        assert best_pred is not None
        return best_pred
