"""阶段 4.5 参考包读取、通关率估计、反事实建议与零重型依赖离线单测。"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ark_core.stage45 import (
    FEATURE_NAMES,
    NormalizedRosterOp,
    PackManifest,
    PassRateEstimator,
    ReferenceGroup,
    ReferenceJob,
    ReferenceLineupMember,
    ReferencePackReader,
    StageAdvisor,
    StageReferencePack,
)


def _sample_stage_pack() -> StageReferencePack:
    job1 = ReferenceJob(
        job_id=88001,
        stage_id="main_05-06",
        source="copilot",
        tier_tag="low_spec",
        views=12500,
        like=320,
        dislike=12,
        rating_ratio=320 / 332,
        calibrated_sim_win_rate=0.92,
        title="精一低配稳过 5-6",
        lineup=[
            ReferenceLineupMember(
                char_id="char_151_myrtle",
                name="桃金娘",
                skill=1,
                skill_usage=1,
                req_elite=1,
                req_level=55,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_293_thorns",
                name="棘刺",
                skill=3,
                skill_usage=1,
                req_elite=2,
                req_level=60,
                req_skill_level=10,
                req_potential=1,
            ),
            ReferenceLineupMember(
                char_id="",
                name="单法备选组",
                group_name="单法备选组",
                req_elite=1,
                req_level=50,
                req_skill_level=7,
            ),
        ],
        groups=[
            ReferenceGroup(
                name="单法备选组",
                options=[
                    ReferenceLineupMember(char_id="char_002_amiya", name="阿米娅"),
                    ReferenceLineupMember(char_id="char_180_amgoat", name="艾雅法拉"),
                ],
            )
        ],
    )
    return StageReferencePack(
        stage_id="main_05-06",
        stage_code="5-6",
        name="疑兵之计",
        category="MAIN",
        chapter=5,
        character_limit=8,
        ap_cost=18,
        has_boss=False,
        jobs=[job1],
    )


def test_stage45_zero_heavy_or_forbidden_imports() -> None:
    """确认 ark_core.stage45 不引入 pyarrow / polars / torch / bridge / MaaCore / datapipe。"""
    code = (
        "import sys, ark_core.stage45\n"
        "forbidden = ('pyarrow', 'polars', 'torch', 'bridge', 'asst', "
        "'MaaCore', 'ark_core.datapipe')\n"
        "hits = [m for m in forbidden if any(k == m or k.startswith(m + '.') "
        "for k in sys.modules)]\n"
        "assert not hits, f'forbidden imports loaded: {hits}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_reference_pack_reader_sha256_validation(tmp_path: Path) -> None:
    pack = _sample_stage_pack()
    gz_path = tmp_path / "stages_ref_pack.json.gz"
    payload = {"stages": [pack.to_dict()]}
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()

    manifest = PackManifest(
        pack_version="1.0.0",
        created_at="2026-12-09T00:00:00Z",
        stage_count=1,
        job_count=1,
        sha256=sha,
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    reader = ReferencePackReader.load(tmp_path)
    assert len(reader.list_stages()) == 1
    assert reader.get_stage("main_05-06") is not None
    assert reader.get_stage("5-6") is not None

    # 破坏 manifest sha256 必须立即报错拒绝加载
    bad_manifest = PackManifest(
        pack_version="1.0.0",
        created_at="2026-12-09T00:00:00Z",
        stage_count=1,
        job_count=1,
        sha256="0" * 64,
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(bad_manifest.to_dict()), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA-256"):
        ReferencePackReader.load(tmp_path)


def test_pass_rate_estimator_save_load_and_skill_unknown(tmp_path: Path) -> None:
    pack = _sample_stage_pack()
    est_default = PassRateEstimator.heuristic_default()

    # 名册完全达标（含 group 候选阿米娅 + 助战覆盖棘刺）
    roster_ok = {
        "schema": "roster_state/1.0",
        "own_opers": [
            {
                "name": "桃金娘",
                "char_id": "char_151_myrtle",
                "elite": 1,
                "level": 55,
                "potential": 6,
                "skill_level": 7,
            },
            {
                "name": "阿米娅",
                "char_id": "char_002_amiya",
                "elite": 2,
                "level": 1,
                "potentiality": 6,
                "skill_level": 7,
            },
        ],
    }
    pred_ok = est_default.predict_stage(pack, roster_ok, allow_support=1)
    assert pred_ok.prob >= 0.70
    assert pred_ok.support_used == "棘刺"
    assert pred_ok.missing_count == 0

    # 不允许助战时缺 1 名核心干员，通关率应显著下降至 < 0.70
    pred_no_sup = est_default.predict_stage(pack, roster_ok, allow_support=0)
    assert pred_no_sup.prob < 0.70
    assert pred_no_sup.missing_count == 1

    # skill_level=None（截图列表未验证技能）不猜测，标记 skill_unknown 且置信度下降
    roster_unk_skill = {
        "schema": "roster_state/1.0",
        "own_opers": [
            {"name": "桃金娘", "elite": 1, "level": 55, "skill_level": None},
            {"name": "棘刺", "elite": 2, "level": 60, "skill_level": None},
            {"name": "阿米娅", "elite": 1, "level": 50, "skill_level": None},
        ],
    }
    pred_unk = est_default.predict_stage(pack, roster_unk_skill, allow_support=1)
    statuses = [d["status"] for d in pred_unk.deficit_summary]
    assert "skill_unknown" in statuses
    assert pred_unk.confidence < pred_ok.confidence

    # 保存/加载模型产物一致性校验
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    np.savez(
        model_dir / "pass_rate_model.npz",
        weights=est_default.weights,
        bias=np.array([est_default.bias], dtype=np.float32),
    )
    (model_dir / "pass_rate_schema.json").write_text(
        json.dumps(
            {
                "model_type": "logistic",
                "feature_names": list(FEATURE_NAMES),
                "temperature": 1.0,
            }
        ),
        encoding="utf-8",
    )
    est_loaded = PassRateEstimator.load(model_dir)
    pred_loaded = est_loaded.predict_stage(pack, roster_ok, allow_support=1)
    assert abs(pred_loaded.prob - pred_ok.prob) < 1e-6


def test_stage_advisor_single_change_counterfactuals() -> None:
    pack = _sample_stage_pack()
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())

    # 1) 精英化阶段不足 -> 首选 upgrade_elite
    roster_low_elite = [
        {"name": "桃金娘", "elite": 1, "level": 55, "skill_level": 7},
        {"name": "棘刺", "elite": 1, "level": 50, "skill_level": 7},
        {"name": "阿米娅", "elite": 1, "level": 50, "skill_level": 7},
    ]
    rep_elite = advisor.advise(pack, roster_low_elite, target_prob=0.70, allow_support=1)
    assert rep_elite.can_clear_now is False
    assert rep_elite.current_best_prob < 0.70
    assert len(rep_elite.suggestions) >= 1
    assert any(
        s.kind == "upgrade_elite" and s.operator_name == "棘刺"
        for s in rep_elite.suggestions
    )
    top_e = next(
        s for s in rep_elite.suggestions if s.kind == "upgrade_elite" and s.operator_name == "棘刺"
    )
    assert top_e.projected_prob >= 0.70
    assert len(rep_elite.community_evidence) == 1
    assert rep_elite.community_evidence[0]["job_id"] == 88001

    # 2) 等级不足 -> 首选 upgrade_level（代价低于升精英）
    roster_low_lvl = [
        {"name": "桃金娘", "elite": 1, "level": 10, "skill_level": 7},
        {"name": "棘刺", "elite": 2, "level": 60, "skill_level": 10},
        {"name": "阿米娅", "elite": 1, "level": 50, "skill_level": 7},
    ]
    rep_lvl = advisor.advise(pack, roster_low_lvl, target_prob=0.70, allow_support=1)
    assert rep_lvl.can_clear_now is False
    assert rep_lvl.suggestions[0].kind == "upgrade_level"
    assert rep_lvl.suggestions[0].operator_name == "桃金娘"
    assert rep_lvl.suggestions[0].projected_prob >= 0.70

    # 3) 仅缺 1 人且 allow_support=0 -> 首选 use_support
    roster_need_sup = [
        {"name": "桃金娘", "elite": 1, "level": 55, "skill_level": 7},
        {"name": "阿米娅", "elite": 1, "level": 50, "skill_level": 7},
    ]
    rep_sup = advisor.advise(pack, roster_need_sup, target_prob=0.70, allow_support=0)
    assert rep_sup.can_clear_now is False
    assert rep_sup.suggestions[0].kind == "use_support"
    assert rep_sup.suggestions[0].operator_name == "棘刺"
    assert rep_sup.suggestions[0].projected_prob >= 0.70

    # 4) 缺失 2 人且仅能借 1 助战 -> 给出 acquire_operator 建议
    roster_missing_two = [
        {"name": "桃金娘", "elite": 1, "level": 55, "skill_level": 7},
    ]
    rep_acq = advisor.advise(pack, roster_missing_two, target_prob=0.70, allow_support=1)
    assert rep_acq.can_clear_now is False
    assert any(
        s.kind == "acquire_operator" and s.projected_prob >= 0.70
        for s in rep_acq.suggestions
    )


def test_advisor_group_candidate_alignment_and_char_id_keyed_mapping() -> None:
    """验证多候选组择优一致性与 char_id 键名 Mapping[str, NormalizedRosterOp] 无 KeyError。"""
    pack = _sample_stage_pack()
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())

    # 1) 多候选替补组共存：第一候选阿米娅未练 (E0 Lv.1)，第二候选艾雅法拉半练 (E1 Lv.10，缺等级至50)
    roster_multi_group = [
        {"name": "桃金娘", "char_id": "char_151_myrtle", "elite": 1, "level": 55, "skill_level": 7},
        {"name": "棘刺", "char_id": "char_293_thorns", "elite": 2, "level": 60, "skill_level": 10},
        {"name": "阿米娅", "char_id": "char_002_amiya", "elite": 0, "level": 1, "skill_level": 1},
        {
            "name": "艾雅法拉",
            "char_id": "char_180_amgoat",
            "elite": 1,
            "level": 10,
            "skill_level": 7,
        },
    ]
    rep_group = advisor.advise(pack, roster_multi_group, target_prob=0.70, allow_support=1)
    assert rep_group.can_clear_now is False
    assert len(rep_group.suggestions) >= 1
    assert rep_group.suggestions[0].kind == "upgrade_level"
    assert rep_group.suggestions[0].operator_name == "艾雅法拉"
    assert rep_group.suggestions[0].projected_prob >= 0.70

    # 2) 以 char_id 为字典键传入 Mapping[str, NormalizedRosterOp] 绝不触发 KeyError
    roster_by_char_id = {
        "char_151_myrtle": NormalizedRosterOp(
            name="桃金娘",
            char_id="char_151_myrtle",
            elite=1,
            level=55,
            skill_level=7,
            skill_verified=True,
        ),
        "char_293_thorns": NormalizedRosterOp(
            name="棘刺",
            char_id="char_293_thorns",
            elite=1,
            level=50,
            skill_level=10,
            skill_verified=True,
        ),
        "char_002_amiya": NormalizedRosterOp(
            name="阿米娅",
            char_id="char_002_amiya",
            elite=1,
            level=50,
            skill_level=7,
            skill_verified=True,
        ),
    }
    rep_cid = advisor.advise(pack, roster_by_char_id, target_prob=0.70, allow_support=1)
    assert rep_cid.can_clear_now is False
    assert any(
        s.kind == "upgrade_elite" and s.operator_name == "棘刺" and s.projected_prob >= 0.70
        for s in rep_cid.suggestions
    )


def test_advisor_extreme_low_prob_empty_roster_never_empty_suggestions() -> None:
    """验证在 current_best_prob ~ 1e-16 极端多缺口/空名册下仍返回高价值建议（不返回 []）。"""
    members = [
        ReferenceLineupMember(
            char_id=f"char_{i:03d}_op",
            name=f"干员{i}",
            req_elite=2,
            req_level=90,
            req_skill_level=10,
        )
        for i in range(8)
    ]
    hard_pack = StageReferencePack(
        stage_id="main_10-17",
        stage_code="10-17",
        name="高难测试关",
        category="MAIN",
        chapter=10,
        has_boss=True,
        jobs=[
            ReferenceJob(
                job_id=99001,
                stage_id="main_10-17",
                source="copilot",
                tier_tag="high_spec",
                views=50000,
                like=1000,
                rating_ratio=0.98,
                lineup=members,
            )
        ],
    )
    # 模拟强惩罚 + temperature=0.5 挤压后的极端低概率校准模型（空名册 prob ~ 1e-16）
    steep_weights = np.array(
        [
            4.0, 3.0, -8.0, -6.0, -0.5,
            -4.5, -5.0, -3.0, -3.5, -2.5,
            -3.0, -2.0, 1.0, -0.5, -0.8, 0.2,
        ],
        dtype=np.float32,
    )
    steep_estimator = PassRateEstimator(
        model_type="logistic",
        weights=steep_weights,
        bias=-3.0,
        temperature=0.5,
    )
    advisor = StageAdvisor(steep_estimator)

    # 1) 空名册场景：current_best_prob 极小 (< 1e-10)，但对数几率/缺口改善必须保留候选建议
    rep_empty = advisor.advise(hard_pack, {}, target_prob=0.70, allow_support=1, max_suggestions=5)
    assert rep_empty.can_clear_now is False
    assert rep_empty.current_best_prob < 1e-10
    assert len(rep_empty.suggestions) >= 1
    assert all(s.kind == "acquire_operator" for s in rep_empty.suggestions)

    # 2) 多干员练度极低的多缺口场景：同样不得因 prob 绝对增量 < 1e-4 丢弃升级建议
    low_roster = [
        {"name": f"干员{i}", "elite": 0, "level": 1, "skill_level": 1}
        for i in range(6)
    ]
    rep_low = advisor.advise(
        hard_pack, low_roster, target_prob=0.70, allow_support=1, max_suggestions=5
    )
    assert rep_low.can_clear_now is False
    assert rep_low.current_best_prob < 1e-10
    assert len(rep_low.suggestions) >= 1
    assert any(s.kind in ("upgrade_elite", "acquire_operator") for s in rep_low.suggestions)


def test_advisor_never_emits_negative_gain_from_suboptimal_job() -> None:
    """验证多作业共存时，次优作业改动后仍低于全局 current_best_prob 绝不会产生负增益建议。"""
    # 最优作业：只需 2 人（已有 1 人，缺 1 人且 allow_support=0），当前概率中等偏低但高于次优作业
    good_job = ReferenceJob(
        job_id=1001,
        stage_id="main_05-06",
        source="copilot",
        tier_tag="low_spec",
        views=10000,
        like=300,
        rating_ratio=0.95,
        lineup=[
            ReferenceLineupMember(
                char_id="char_151_myrtle",
                name="桃金娘",
                req_elite=1,
                req_level=55,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_293_thorns",
                name="棘刺",
                req_elite=2,
                req_level=60,
                req_skill_level=10,
            ),
        ],
    )
    # 次优作业：需要 6 名完全未持有的干员，哪怕借 1 助战或获取 1 人，概率仍远低于 good_job
    bad_job = ReferenceJob(
        job_id=82871,
        stage_id="main_05-06",
        source="copilot",
        tier_tag="high_spec",
        views=500,
        like=10,
        rating_ratio=0.60,
        lineup=[
            ReferenceLineupMember(
                char_id=f"char_{900 + i}_missing",
                name=f"未持有{i}",
                req_elite=2,
                req_level=90,
                req_skill_level=10,
            )
            for i in range(6)
        ],
    )
    pack = StageReferencePack(
        stage_id="main_05-06",
        stage_code="5-6",
        name="疑兵之计",
        category="MAIN",
        chapter=5,
        jobs=[bad_job, good_job],
    )
    roster = [
        {"name": "桃金娘", "char_id": "char_151_myrtle", "elite": 1, "level": 55, "skill_level": 7}
    ]
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())
    report = advisor.advise(pack, roster, target_prob=0.70, allow_support=0, max_suggestions=10)
    assert report.can_clear_now is False
    assert len(report.suggestions) >= 1
    for act in report.suggestions:
        assert act.prob_gain >= 0.0
        assert act.projected_prob >= report.current_best_prob
        assert act.reference_job_id != 82871


def test_advisor_observed_failure_and_elite_skill_cap() -> None:
    """验证 observed_failure=True 强制给建议及精英化技能等级上限约束（精0<=4 / 精1<=7）。"""
    pack = _sample_stage_pack()
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())

    # 1) 轻度等级缺口：先验 >= target_prob 时默认判可通过，observed_failure=True 必须给建议
    roster_mild = [
        {"name": "桃金娘", "elite": 1, "level": 45, "skill_level": 7},
        {"name": "棘刺", "elite": 2, "level": 60, "skill_level": 10},
        {"name": "阿米娅", "elite": 1, "level": 50, "skill_level": 7},
    ]
    rep_prior = advisor.advise(pack, roster_mild, target_prob=0.50, allow_support=1)
    assert rep_prior.can_clear_now is True
    assert rep_prior.suggestions == []

    rep_obs = advisor.advise(
        pack,
        roster_mild,
        target_prob=0.50,
        allow_support=1,
        observed_failure=True,
    )
    assert rep_obs.can_clear_now is False
    assert any(
        s.kind == "upgrade_level" and s.operator_name == "桃金娘" for s in rep_obs.suggestions
    )

    # 2) 精 0 干员绝不得建议直升 Lv.10 技能
    roster_e0 = [
        {"name": "桃金娘", "elite": 1, "level": 55, "skill_level": 7},
        {"name": "棘刺", "elite": 0, "level": 1, "skill_level": 1},
        {"name": "阿米娅", "elite": 1, "level": 50, "skill_level": 7},
    ]
    rep_e0 = advisor.advise(pack, roster_e0, target_prob=0.70, allow_support=1, max_suggestions=10)
    for act in rep_e0.suggestions:
        if act.kind == "upgrade_skill" and act.operator_name == "棘刺":
            assert int(act.to_state["skill_level"]) <= 4


def test_pass_rate_sparse_mastery_unknown_skill_not_diluted() -> None:
    """仅少数核心槽位要求专三 (10) 且技能未知时，惩罚不得被无技能要求的其余槽位过度稀释。"""
    members = [
        ReferenceLineupMember(char_id=f"char_00{i}_pad", name=f"辅助{i}") for i in range(6)
    ]
    members.append(
        ReferenceLineupMember(
            char_id="char_999_carry",
            name="专三核心",
            req_elite=2,
            req_level=60,
            req_skill_level=10,
        )
    )
    job = ReferenceJob(job_id="sparse_m3", stage_id="stage_gt2", lineup=members)
    est = PassRateEstimator.heuristic_default()

    roster_full = [
        {"name": m.name, "elite": 2, "level": 60, "skill_level": 10 if m.req_skill_level else 7}
        for m in members
    ]
    roster_unk = [
        {"name": m.name, "elite": 2, "level": 60, "skill_level": None if m.req_skill_level else 7}
        for m in members
    ]
    pred_full = est.predict_job(job, roster_full, allow_support=1)
    pred_unk = est.predict_job(job, roster_unk, allow_support=1)
    assert pred_full.prob - pred_unk.prob >= 0.15
    assert pred_unk.confidence < pred_full.confidence
    assert any(d["status"] == "skill_unknown" for d in pred_unk.deficit_summary)


def test_advisor_recommends_swap_owned_operator_when_active_squad_fails() -> None:
    """玩家名册已持有核心干员但本次出战队漏带且实打失败时，优先给出零养成代价的换人建议。"""
    pack = _sample_stage_pack()
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())
    full_roster = [
        {"name": "桃金娘", "char_id": "char_151_myrtle", "elite": 1, "level": 55, "skill_level": 7},
        {"name": "棘刺", "char_id": "char_293_thorns", "elite": 2, "level": 60, "skill_level": 10},
        {"name": "阿米娅", "char_id": "char_002_amiya", "elite": 1, "level": 50, "skill_level": 7},
    ]
    # 本次出战队未带棘刺，且实打失败
    rep = advisor.advise(
        pack,
        full_roster,
        active_squad=["桃金娘", "阿米娅"],
        observed_failure=True,
        observed_attempts=2,
        allow_support=0,
        target_prob=0.70,
        impossible_threshold=0.35,
    )
    assert rep.can_clear_now is False
    # 账号箱子本身能过（只是当前带错队），不得误判整账号 confirmed_impossible
    assert rep.confirmed_impossible is False
    assert rep.active_squad_prob is not None
    assert rep.active_squad_prob < rep.current_best_prob
    assert rep.suggestions
    assert rep.suggestions[0].kind == "swap_owned_operator"
    assert rep.suggestions[0].operator_name == "棘刺"
    assert rep.evidence_summary["observed_attempts"] == 2
    assert rep.to_dict()["suggestions"][0]["kind"] == "swap_owned_operator"


def test_advisor_two_evidence_confirmed_impossible() -> None:
    """仅在计算预估低于 impossible_threshold 且实打失败两类证据齐全时，确认做不到。"""
    pack = _sample_stage_pack()
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())
    weak_roster = [
        {"name": "桃金娘", "char_id": "char_151_myrtle", "elite": 0, "level": 1, "skill_level": 1},
    ]
    rep_no_obs = advisor.advise(
        pack, weak_roster, observed_failure=False, allow_support=0, impossible_threshold=0.35
    )
    assert rep_no_obs.current_best_prob < 0.35
    assert rep_no_obs.confirmed_impossible is False

    rep_two_ev = advisor.advise(
        pack,
        weak_roster,
        observed_failure=True,
        observed_attempts=3,
        allow_support=0,
        impossible_threshold=0.35,
        failure_attribution={"module": "brain", "subreason": "tank_or_dps_overwhelmed"},
    )
    assert rep_two_ev.confirmed_impossible is True
    assert rep_two_ev.evidence_summary["two_evidence_confirmed"] is True
    assert rep_two_ev.evidence_summary["failure_attribution"]["module"] == "brain"


def test_stage45_bundle_manifest_build_verify_and_tamper_detection(tmp_path: Path) -> None:
    """分版本资产包清单校验：正常通过、篡改 SHA-256 拒绝、违规上传/原数据声明拒绝。"""
    from ark_core.stage45 import build_stage45_bundle_manifest, verify_stage45_bundle_dir

    model_dir = tmp_path / "pass_rate_model"
    pack_dir = tmp_path / "reference_pack"
    model_dir.mkdir()
    pack_dir.mkdir()
    np.savez(
        model_dir / "pass_rate_model.npz",
        weights=np.zeros(len(FEATURE_NAMES), dtype=np.float32),
        bias=np.array([0.0], dtype=np.float32),
        mean=np.zeros(len(FEATURE_NAMES), dtype=np.float32),
        std=np.ones(len(FEATURE_NAMES), dtype=np.float32),
    )
    (model_dir / "pass_rate_schema.json").write_text(
        json.dumps({"feature_names": list(FEATURE_NAMES), "temperature": 1.0}),
        encoding="utf-8",
    )
    gz_path = pack_dir / "stages_ref_pack.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump({"stages": [_sample_stage_pack().to_dict()]}, f, ensure_ascii=False)
    sha_gz = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    (pack_dir / "manifest.json").write_text(
        json.dumps(
            PackManifest(
                pack_version="2.0.0",
                created_at="2026-12-15T00:00:00Z",
                stage_count=1,
                job_count=1,
                sha256=sha_gz,
            ).to_dict()
        ),
        encoding="utf-8",
    )

    bm = build_stage45_bundle_manifest(
        tmp_path,
        bundle_version="2.0.0",
        created_at="2026-12-15T00:00:00Z",
        notes="unit test bundle",
    )
    (tmp_path / "bundle_manifest.json").write_text(
        json.dumps(bm.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    verified = verify_stage45_bundle_dir(tmp_path)
    assert verified.bundle_version == "2.0.0"
    assert verified.contains_game_raw_assets is False
    assert verified.roster_upload_enabled is False

    # 篡改文件必须拦截
    (model_dir / "pass_rate_schema.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="校验失败"):
        verify_stage45_bundle_dir(tmp_path)


def test_advisor_prefers_multi_op_forgiving_job_over_solo_stunt() -> None:
    """当关卡同时存在 1 人极限单核作业与多人高容错作业时，默认优先多人高容错作业。"""
    solo_job = ReferenceJob(
        job_id=50602,
        stage_id="main_02-03",
        source="copilot",
        tier_tag="low_spec",
        views=50000,
        like=800,
        dislike=5,
        rating_ratio=800 / 805,
        calibrated_sim_win_rate=0.95,
        lineup=[
            ReferenceLineupMember(
                char_id="char_4138_narant",
                name="娜仁图亚",
                skill=1,
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            )
        ],
    )
    multi_job = ReferenceJob(
        job_id=82733,
        stage_id="main_02-03",
        source="copilot",
        tier_tag="standard",
        views=10000,
        like=300,
        dislike=2,
        rating_ratio=300 / 302,
        calibrated_sim_win_rate=0.95,
        lineup=[
            ReferenceLineupMember(
                char_id="char_4138_narant",
                name="娜仁图亚",
                skill=1,
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_002_amiya",
                name="阿米娅",
                skill=1,
                req_elite=1,
                req_level=50,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_124_kroos",
                name="克洛丝",
                skill=1,
                req_elite=1,
                req_level=50,
                req_skill_level=7,
            ),
        ],
    )
    pack = StageReferencePack(
        stage_id="main_02-03",
        stage_code="2-3",
        name="预设防线",
        category="MAIN",
        chapter=2,
        jobs=[solo_job, multi_job],
    )
    roster = [
        {"name": "夜刀", "char_id": "char_502_nblade", "elite": 0, "level": 30, "skill_level": 1},
        {
            "name": "娜仁图亚",
            "char_id": "char_4138_narant",
            "elite": 2,
            "level": 90,
            "skill_level": 10,
        },
        {"name": "阿米娅", "char_id": "char_002_amiya", "elite": 2, "level": 80, "skill_level": 7},
        {"name": "克洛丝", "char_id": "char_124_kroos", "elite": 1, "level": 55, "skill_level": 7},
    ]
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())
    rep = advisor.advise(
        pack,
        roster,
        active_squad=["夜刀"],
        observed_failure=True,
        allow_support=0,
        target_prob=0.70,
    )
    assert rep.suggestions
    # 首选必须是多人高容错作业 82733，而非 1 人极限单核 50602
    assert rep.suggestions[0].kind == "swap_owned_operator"
    assert rep.suggestions[0].reference_job_id == 82733
    assert set(rep.suggestions[0].to_state["recommended_owned_lineup"]) == {
        "娜仁图亚",
        "阿米娅",
        "克洛丝",
    }
    assert rep.community_evidence[0]["job_id"] == 82733
    assert rep.community_evidence[0]["is_solo_stunt"] is False
    # 若存在 1 人极限单核候选，必须带低容错提示且排在多人作业之后
    solo_sugs = [s for s in rep.suggestions if s.reference_job_id == 50602]
    if solo_sugs:
        assert "单人极限作业" in solo_sugs[0].reason


def test_advisor_prefers_forgiving_balanced_over_2op_speedrun() -> None:
    """当关卡同时含 4 人高容错常规队、2 人无重装速通队与 1 人极限单核时，首选 4 人高容错常规队。"""
    solo_job = ReferenceJob(
        job_id=50602,
        stage_id="main_02-03",
        source="copilot",
        tier_tag="low_spec",
        views=50000,
        like=800,
        rating_ratio=0.99,
        calibrated_sim_win_rate=0.95,
        lineup=[
            ReferenceLineupMember(
                char_id="char_4138_narant",
                name="娜仁图亚",
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            )
        ],
    )
    two_op_job = ReferenceJob(
        job_id=88537,
        stage_id="main_02-03",
        source="copilot",
        tier_tag="standard",
        views=20000,
        like=400,
        rating_ratio=0.98,
        calibrated_sim_win_rate=0.95,
        lineup=[
            ReferenceLineupMember(
                char_id="char_4138_narant",
                name="娜仁图亚",
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_002_amiya",
                name="阿米娅",
                req_elite=1,
                req_level=50,
                req_skill_level=7,
            ),
        ],
    )
    forgiving_job = ReferenceJob(
        job_id=20854,
        stage_id="main_02-03",
        source="copilot",
        tier_tag="forgiving_balanced",
        views=500,
        like=20,
        rating_ratio=0.95,
        calibrated_sim_win_rate=0.95,
        lineup=[
            ReferenceLineupMember(
                char_id="char_017_huang",
                name="煌",
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_202_demkni",
                name="塞雷娅",
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_140_whitew",
                name="拉普兰德",
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_369_bena",
                name="贝娜",
                req_elite=2,
                req_level=60,
                req_skill_level=7,
            ),
        ],
    )
    pack = StageReferencePack(
        stage_id="main_02-03",
        stage_code="2-3",
        name="预设防线",
        category="MAIN",
        chapter=2,
        jobs=[solo_job, two_op_job, forgiving_job],
    )
    roster = [
        {"name": "夜刀", "char_id": "char_502_nblade", "elite": 0, "level": 30, "skill_level": 1},
        {
            "name": "娜仁图亚",
            "char_id": "char_4138_narant",
            "elite": 2,
            "level": 90,
            "skill_level": 10,
        },
        {"name": "阿米娅", "char_id": "char_002_amiya", "elite": 2, "level": 80, "skill_level": 7},
        {"name": "煌", "char_id": "char_017_huang", "elite": 2, "level": 90, "skill_level": 10},
        {
            "name": "塞雷娅",
            "char_id": "char_202_demkni",
            "elite": 2,
            "level": 90,
            "skill_level": 10,
        },
        {
            "name": "拉普兰德",
            "char_id": "char_140_whitew",
            "elite": 2,
            "level": 80,
            "skill_level": 10,
        },
        {"name": "贝娜", "char_id": "char_369_bena", "elite": 2, "level": 80, "skill_level": 7},
    ]
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())
    rep = advisor.advise(
        pack,
        roster,
        active_squad=["夜刀"],
        observed_failure=True,
        allow_support=0,
        target_prob=0.70,
    )
    assert rep.suggestions
    assert rep.suggestions[0].kind == "swap_owned_operator"
    assert rep.suggestions[0].reference_job_id == 20854
    assert set(rep.suggestions[0].to_state["recommended_owned_lineup"]) == {
        "煌",
        "塞雷娅",
        "拉普兰德",
        "贝娜",
    }
    assert rep.community_evidence[0]["job_id"] == 20854
    assert rep.community_evidence[0]["is_forgiving_balanced"] is True
