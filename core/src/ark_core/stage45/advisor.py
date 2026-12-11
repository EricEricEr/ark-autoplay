"""阶段 4.5 本机卡关建议计算器（一次改一处反事实重估 + 社区作业佐证）。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ark_core.stage45.pass_rate import PassRateEstimator, pick_best_group_candidate
from ark_core.stage45.ref_pack import (
    NormalizedRosterOp,
    ReferenceJob,
    ReferenceLineupMember,
    StageReferencePack,
    build_char_id_index,
    lookup_operator,
    normalize_roster,
)

AdviceKind = Literal[
    "upgrade_elite",
    "upgrade_level",
    "upgrade_skill",
    "acquire_operator",
    "use_support",
]


@dataclass
class AdviceAction:
    """单条“一次改一处”可操作建议。"""

    kind: AdviceKind
    operator_name: str
    from_state: dict[str, Any]
    to_state: dict[str, Any]
    current_prob: float
    projected_prob: float
    prob_gain: float
    cost_score: float
    reference_job_id: str | int | None
    reason: str


@dataclass
class AdviceReport:
    """单关诊断与练度/获取建议报告。"""

    stage_id: str
    stage_code: str
    can_clear_now: bool
    current_best_prob: float
    target_threshold: float
    suggestions: list[AdviceAction] = field(default_factory=list)
    community_evidence: list[dict[str, Any]] = field(default_factory=list)


def _clone_roster(
    roster_map: Mapping[str, NormalizedRosterOp],
) -> dict[str, NormalizedRosterOp]:
    return {k: v.clone() for k, v in roster_map.items()}


def _build_community_evidence(
    stage_pack: StageReferencePack,
    best_job_id: str | int | None,
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    jobs_sorted = sorted(
        stage_pack.jobs,
        key=lambda j: (
            1 if j.job_id == best_job_id else 0,
            float(j.calibrated_sim_win_rate) if j.calibrated_sim_win_rate is not None else -1.0,
            float(j.rating_ratio),
            int(j.like),
            int(j.views),
        ),
        reverse=True,
    )
    evidence: list[dict[str, Any]] = []
    for job in jobs_sorted[:limit]:
        slots = job.resolved_slots()
        names = [
            s.name or s.char_id or s.group_name or ""
            for s in slots
            if (s.name or s.char_id or s.group_name)
        ]
        evidence.append(
            {
                "job_id": job.job_id,
                "source": job.source,
                "tier_tag": job.tier_tag,
                "views": job.views,
                "like": job.like,
                "dislike": job.dislike,
                "rating_ratio": round(float(job.rating_ratio), 4),
                "calibrated_sim_win_rate": job.calibrated_sim_win_rate,
                "lineup_names": names,
                "title": job.title,
            }
        )
    return evidence


def _is_effective_improvement(
    prob_gain: float,
    global_logit_gain: float,
    local_deficit_drop: float,
    projected_prob: float,
    current_best_prob: float,
) -> bool:
    """严格杜绝负增益：必须不低于全局当前最优，并在常规区看概率增量、极低区看全局对数几率增益。"""
    if projected_prob < current_best_prob or prob_gain < 0.0:
        return False
    return (
        prob_gain > 1e-4
        or global_logit_gain > 1e-3
        or (projected_prob > current_best_prob and local_deficit_drop > 1e-3)
    )


class StageAdvisor:
    """本机卡关建议计算器：基于反事实单点改动重估通关率并给出最小代价建议。"""

    def __init__(self, estimator: PassRateEstimator | None = None) -> None:
        self.estimator = estimator or PassRateEstimator.heuristic_default()

    def _enumerate_job_candidates(
        self,
        job: ReferenceJob,
        roster_map: Mapping[str, NormalizedRosterOp],
        stage_meta: Mapping[str, Any],
        *,
        current_best_prob: float,
        current_best_logit: float,
        allow_support: int,
    ) -> list[tuple[AdviceAction, float, float]]:
        by_id = build_char_id_index(roster_map)
        slots = job.resolved_slots()
        candidates: list[tuple[AdviceAction, float, float]] = []
        _, _, base_deficit = self.estimator.score_job_with_diagnostics(
            job,
            roster_map,
            allow_support=allow_support,
            stage_meta=stage_meta,
        )

        # 统计缺失槽位，便于区分借用助战 vs 获取干员
        missing_members: list[ReferenceLineupMember] = []
        owned_pairs: list[tuple[ReferenceLineupMember, NormalizedRosterOp]] = []

        for slot in slots:
            if slot.options:
                # 复用与 PassRateEstimator 完全一致的最优组内候选选择逻辑
                best_opt, best_op = pick_best_group_candidate(slot, roster_map, by_id)
                if best_op is not None:
                    owned_pairs.append((best_opt, best_op))
                else:
                    missing_members.append(best_opt)
            else:
                op = lookup_operator(
                    roster_map, name=slot.name, char_id=slot.char_id, by_id=by_id
                )
                if op is not None:
                    owned_pairs.append((slot, op))
                else:
                    missing_members.append(slot)

        # 1) 若允许助战为 0 但存在缺失干员，尝试“开启助战”单一改动
        if allow_support == 0 and missing_members:
            sup_member = max(
                missing_members,
                key=lambda m: (m.req_elite, m.req_level, m.req_skill_level),
            )
            sup_name = sup_member.name or sup_member.char_id or "助战干员"
            new_pred, new_logit, new_deficit = self.estimator.score_job_with_diagnostics(
                job,
                roster_map,
                allow_support=1,
                stage_meta=stage_meta,
            )
            gain = new_pred.prob - current_best_prob
            logit_gain = new_logit - current_best_logit
            deficit_drop = base_deficit - new_deficit
            if _is_effective_improvement(
                gain, logit_gain, deficit_drop, new_pred.prob, current_best_prob
            ):
                candidates.append(
                    (
                        AdviceAction(
                            kind="use_support",
                            operator_name=sup_name,
                            from_state={"allow_support": 0, "owned": False},
                            to_state={"allow_support": 1, "support_operator": sup_name},
                            current_prob=current_best_prob,
                            projected_prob=new_pred.prob,
                            prob_gain=gain,
                            cost_score=0.4,
                            reference_job_id=job.job_id,
                            reason=f"借用助战干员「{sup_name}」补齐空缺位（参考作业 {job.job_id}）",
                        ),
                        logit_gain,
                        deficit_drop,
                    )
                )

        # 2) 对缺失干员构造“获取并练至参考要求”的反事实候选
        #    注：若已有 allow_support >= 1 且仅缺 1 名干员，助战已覆盖它；
        #    仅当缺员超过助战额度时才必须获取
        for m in missing_members:
            op_name = m.name or m.char_id
            if not op_name:
                continue
            cf = _clone_roster(roster_map)
            target_elite = m.req_elite
            target_level = max(1, m.req_level)
            target_skill = m.req_skill_level if m.req_skill_level > 0 else 7
            cf[op_name] = NormalizedRosterOp(
                name=op_name,
                char_id=m.char_id,
                elite=target_elite,
                level=target_level,
                potential=max(1, m.req_potential),
                skill_level=target_skill,
                skill_verified=True,
                provenance="counterfactual",
            )
            new_pred, new_logit, new_deficit = self.estimator.score_job_with_diagnostics(
                job, cf, allow_support=allow_support, stage_meta=stage_meta
            )
            gain = new_pred.prob - current_best_prob
            logit_gain = new_logit - current_best_logit
            deficit_drop = base_deficit - new_deficit
            if _is_effective_improvement(
                gain, logit_gain, deficit_drop, new_pred.prob, current_best_prob
            ):
                cost = 8.0 + 1.5 * float(target_elite) + 0.02 * float(target_level)
                candidates.append(
                    (
                        AdviceAction(
                            kind="acquire_operator",
                            operator_name=op_name,
                            from_state={"owned": False},
                            to_state={
                                "owned": True,
                                "elite": target_elite,
                                "level": target_level,
                                "skill_level": target_skill,
                            },
                            current_prob=current_best_prob,
                            projected_prob=new_pred.prob,
                            prob_gain=gain,
                            cost_score=cost,
                            reference_job_id=job.job_id,
                            reason=(
                                f"获取干员「{op_name}」并培养至精{target_elite} Lv.{target_level}"
                                f"（参考作业 {job.job_id}）"
                            ),
                        ),
                        logit_gain,
                        deficit_drop,
                    )
                )

        # 3) 对已有干员执行“一次改一处”练度提升（精英阶段 / 等级 / 技能等级）
        for m, op in owned_pairs:
            op_key = ""
            if op.name and op.name in roster_map:
                op_key = op.name
            elif op.char_id and op.char_id in roster_map:
                op_key = op.char_id
            else:
                for rk, rv in roster_map.items():
                    if rv is op or (
                        (op.name and rv.name == op.name)
                        or (op.char_id and rv.char_id == op.char_id)
                    ):
                        op_key = rk
                        break
            if not op_key:
                continue

            # 3a) 精英化阶段不足
            if op.elite < m.req_elite:
                cf = _clone_roster(roster_map)
                target_op = cf[op_key]
                target_level = (
                    max(target_op.level, m.req_level) if m.req_level > 0 else target_op.level
                )
                target_op.elite = m.req_elite
                target_op.level = max(1, target_level)
                new_pred, new_logit, new_deficit = self.estimator.score_job_with_diagnostics(
                    job, cf, allow_support=allow_support, stage_meta=stage_meta
                )
                gain = new_pred.prob - current_best_prob
                logit_gain = new_logit - current_best_logit
                deficit_drop = base_deficit - new_deficit
                if _is_effective_improvement(
                    gain, logit_gain, deficit_drop, new_pred.prob, current_best_prob
                ):
                    delta_e = m.req_elite - op.elite
                    cost = 3.5 * float(delta_e) + 0.02 * float(max(0, target_level - op.level))
                    candidates.append(
                        (
                            AdviceAction(
                                kind="upgrade_elite",
                                operator_name=op.name or op_key,
                                from_state={"elite": op.elite, "level": op.level},
                                to_state={"elite": m.req_elite, "level": target_op.level},
                                current_prob=current_best_prob,
                                projected_prob=new_pred.prob,
                                prob_gain=gain,
                                cost_score=cost,
                                reference_job_id=job.job_id,
                                reason=(
                                    f"将「{op.name or op_key}」晋升至精{m.req_elite}"
                                    + (f" Lv.{target_op.level}" if m.req_level > 0 else "")
                                ),
                            ),
                            logit_gain,
                            deficit_drop,
                        )
                    )

            # 3b) 同精英阶等级不足
            if op.elite == m.req_elite and m.req_level > 0 and op.level < m.req_level:
                cf = _clone_roster(roster_map)
                target_op = cf[op_key]
                target_op.level = m.req_level
                new_pred, new_logit, new_deficit = self.estimator.score_job_with_diagnostics(
                    job, cf, allow_support=allow_support, stage_meta=stage_meta
                )
                gain = new_pred.prob - current_best_prob
                logit_gain = new_logit - current_best_logit
                deficit_drop = base_deficit - new_deficit
                if _is_effective_improvement(
                    gain, logit_gain, deficit_drop, new_pred.prob, current_best_prob
                ):
                    delta_lvl = m.req_level - op.level
                    cost = 0.4 + 0.03 * float(delta_lvl)
                    candidates.append(
                        (
                            AdviceAction(
                                kind="upgrade_level",
                                operator_name=op.name or op_key,
                                from_state={"elite": op.elite, "level": op.level},
                                to_state={"elite": op.elite, "level": m.req_level},
                                current_prob=current_best_prob,
                                projected_prob=new_pred.prob,
                                prob_gain=gain,
                                cost_score=cost,
                                reference_job_id=job.job_id,
                                reason=(
                                    f"将「{op.name or op_key}」从精{op.elite} "
                                    f"Lv.{op.level} 提升至 Lv.{m.req_level}"
                                ),
                            ),
                            logit_gain,
                            deficit_drop,
                        )
                    )

            # 3c) 技能等级不足或未知（遵守明日方舟精英化技能等级上限：精0<=4 / 精1<=7 / 精2<=10）
            max_skill_for_elite = 4 if op.elite <= 0 else (7 if op.elite == 1 else 10)
            target_skill = min(m.req_skill_level, max_skill_for_elite)
            if target_skill > 0 and (
                op.skill_level is None or op.skill_level < target_skill
            ):
                cf = _clone_roster(roster_map)
                target_op = cf[op_key]
                target_op.skill_level = target_skill
                target_op.skill_verified = True
                new_pred, new_logit, new_deficit = self.estimator.score_job_with_diagnostics(
                    job, cf, allow_support=allow_support, stage_meta=stage_meta
                )
                gain = new_pred.prob - current_best_prob
                logit_gain = new_logit - current_best_logit
                deficit_drop = base_deficit - new_deficit
                if _is_effective_improvement(
                    gain, logit_gain, deficit_drop, new_pred.prob, current_best_prob
                ):
                    if op.skill_level is None:
                        cost = 1.6
                        reason = (
                            f"核实并确保「{op.name or op_key}」技能等级达到 Lv.{target_skill}"
                            "（当前名册技能等级未知 skill_unknown）"
                        )
                    else:
                        delta_sk = target_skill - op.skill_level
                        cost = 1.0 + 0.45 * float(delta_sk)
                        reason = (
                            f"将「{op.name or op_key}」技能从 Lv.{op.skill_level} "
                            f"提升至 Lv.{target_skill}"
                        )
                    candidates.append(
                        (
                            AdviceAction(
                                kind="upgrade_skill",
                                operator_name=op.name or op_key,
                                from_state={"skill_level": op.skill_level},
                                to_state={"skill_level": target_skill},
                                current_prob=current_best_prob,
                                projected_prob=new_pred.prob,
                                prob_gain=gain,
                                cost_score=cost,
                                reference_job_id=job.job_id,
                                reason=reason,
                            ),
                            logit_gain,
                            deficit_drop,
                        )
                    )

        return candidates

    def advise(
        self,
        stage_pack: StageReferencePack,
        roster: Mapping[str, Any] | Iterable[Mapping[str, Any]],
        *,
        target_prob: float = 0.70,
        allow_support: int = 1,
        max_suggestions: int = 5,
        observed_failure: bool = False,
    ) -> AdviceReport:
        """为指定关卡与玩家名册计算通关率与最小代价“一次改一处”建议。

        当 ``observed_failure=True``（模拟或实机对局已确认未通关）时，即使静态先验通关率
        ``current_best_prob >= target_prob``，也会强制枚举合法的单点练度/助战补强建议。
        """
        roster_map = normalize_roster(roster)
        stage_meta = {
            "chapter": stage_pack.chapter,
            "has_boss": stage_pack.has_boss,
            "difficulty": stage_pack.difficulty,
            "character_limit": stage_pack.character_limit,
        }
        best_pred = self.estimator.predict_stage(
            stage_pack, roster_map, allow_support=allow_support
        )
        current_best_logit = -60.0
        for job in stage_pack.jobs:
            jp, jl, _ = self.estimator.score_job_with_diagnostics(
                job, roster_map, allow_support=allow_support, stage_meta=stage_meta
            )
            if jp.best_job_id == best_pred.best_job_id:
                current_best_logit = jl
                break
        evidence = _build_community_evidence(stage_pack, best_pred.best_job_id)

        if best_pred.prob >= target_prob and not observed_failure:
            suggestions: list[AdviceAction] = []
            if best_pred.support_used:
                suggestions.append(
                    AdviceAction(
                        kind="use_support",
                        operator_name=best_pred.support_used,
                        from_state={"allow_support": allow_support},
                        to_state={"support_operator": best_pred.support_used},
                        current_prob=best_pred.prob,
                        projected_prob=best_pred.prob,
                        prob_gain=0.0,
                        cost_score=0.1,
                        reference_job_id=best_pred.best_job_id,
                        reason=(
                            f"使用助战「{best_pred.support_used}」即可按参考作业 "
                            f"{best_pred.best_job_id} 通关"
                        ),
                    )
                )
            return AdviceReport(
                stage_id=stage_pack.stage_id,
                stage_code=stage_pack.stage_code,
                can_clear_now=True,
                current_best_prob=best_pred.prob,
                target_threshold=float(target_prob),
                suggestions=suggestions[:max_suggestions],
                community_evidence=evidence,
            )

        all_candidates: list[tuple[AdviceAction, float, float]] = []
        for job in stage_pack.jobs:
            all_candidates.extend(
                self._enumerate_job_candidates(
                    job,
                    roster_map,
                    stage_meta,
                    current_best_prob=best_pred.prob,
                    current_best_logit=current_best_logit,
                    allow_support=allow_support,
                )
            )

        # 按 (kind, operator_name, sorted to_state) 去重，保留最高达标度 / 对数几率增益 / 最小代价
        dedup: dict[
            tuple[str, str, tuple[tuple[str, Any], ...]],
            tuple[AdviceAction, float, float],
        ] = {}
        for act, lg, dd in all_candidates:
            if act.projected_prob < best_pred.prob or act.prob_gain < 0.0:
                continue
            key = (
                act.kind,
                act.operator_name,
                tuple(sorted(act.to_state.items())),
            )
            prev_item = dedup.get(key)
            if prev_item is None:
                dedup[key] = (act, lg, dd)
                continue
            prev_act, prev_lg, _ = prev_item
            cur_hit = act.projected_prob >= target_prob
            prev_hit = prev_act.projected_prob >= target_prob
            if (cur_hit and not prev_hit) or (
                cur_hit == prev_hit
                and (act.cost_score, -act.projected_prob, -lg)
                < (prev_act.cost_score, -prev_act.projected_prob, -prev_lg)
            ):
                dedup[key] = (act, lg, dd)

        # 先验 >= target_prob 却已实测失败时，原门槛已被证伪，优先推荐增益最大的改动
        prior_falsified = bool(observed_failure and best_pred.prob >= target_prob)

        def _sort_key(item: tuple[AdviceAction, float, float]) -> tuple[Any, ...]:
            a, lg, dd = item
            reaches = (not prior_falsified) and (a.projected_prob >= target_prob)
            if reaches:
                return (0, a.cost_score, -round(a.prob_gain, 6), -round(lg, 4), -a.projected_prob)
            return (
                1,
                -round(max(a.prob_gain, 0.0), 6),
                -round(max(lg, 0.0), 4),
                -round(max(dd, 0.0), 4),
                a.cost_score,
            )

        ranked = [item[0] for item in sorted(dedup.values(), key=_sort_key)]

        return AdviceReport(
            stage_id=stage_pack.stage_id,
            stage_code=stage_pack.stage_code,
            can_clear_now=False,
            current_best_prob=best_pred.prob,
            target_threshold=float(target_prob),
            suggestions=ranked[: max(0, int(max_suggestions))],
            community_evidence=evidence,
        )
