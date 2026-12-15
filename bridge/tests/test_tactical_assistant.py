"""bridge.tactical_assistant 离线单测：M2 配队桥接、阶段 4.5 战败诊断与零重型依赖。"""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from ark_core.squad import (
    CANDIDATE_LOADOUT_DIM,
    SquadCandidateLoadout,
    SquadMemberChoice,
    SquadRecommendation,
    StageSquadProfile,
)
from ark_core.stage45 import (
    FEATURE_NAMES,
    PackManifest,
    ReferenceJob,
    ReferenceLineupMember,
    StageReferencePack,
    build_stage45_bundle_manifest,
)

from bridge.roster_state import RosterOp, RosterState
from bridge.tactical_assistant import (
    BridgeTacticalAssistant,
    extract_available_modules_from_roster,
    roster_to_normalized,
)
from bridge.tactical_assistant import (
    main as assistant_main,
)


def _make_stage45_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "stage45_bundle"
    model_dir = bundle / "pass_rate_model"
    pack_dir = bundle / "reference_pack"
    model_dir.mkdir(parents=True)
    pack_dir.mkdir(parents=True)

    # 确定性单调权重，满足全达标高分、缺核心低分
    weights = np.array(
        [
            2.10,
            1.65,
            -3.20,
            -2.40,
            -0.35,
            -2.20,
            -2.60,
            -1.50,
            -1.80,
            -1.25,
            -1.45,
            -0.95,
            0.95,
            -0.25,
            -0.30,
            0.10,
        ],
        dtype=np.float32,
    )
    np.savez(
        model_dir / "pass_rate_model.npz",
        weights=weights,
        bias=np.array([-1.65], dtype=np.float32),
        mean=np.zeros(len(FEATURE_NAMES), dtype=np.float32),
        std=np.ones(len(FEATURE_NAMES), dtype=np.float32),
    )
    (model_dir / "pass_rate_schema.json").write_text(
        json.dumps({"feature_names": list(FEATURE_NAMES), "temperature": 1.0}),
        encoding="utf-8",
    )

    job = ReferenceJob(
        job_id=99001,
        stage_id="main_05-06",
        source="copilot",
        tier_tag="low_spec",
        views=5000,
        like=120,
        dislike=2,
        rating_ratio=120 / 122,
        calibrated_sim_win_rate=0.95,
        title="稳过 5-6",
        lineup=[
            ReferenceLineupMember(
                char_id="char_151_myrtle",
                name="桃金娘",
                skill=1,
                req_elite=1,
                req_level=50,
                req_skill_level=7,
            ),
            ReferenceLineupMember(
                char_id="char_293_thorns",
                name="棘刺",
                skill=3,
                req_elite=2,
                req_level=60,
                req_skill_level=10,
            ),
            ReferenceLineupMember(
                char_id="char_002_amiya",
                name="阿米娅",
                skill=2,
                req_elite=1,
                req_level=50,
                req_skill_level=7,
            ),
        ],
    )
    pack = StageReferencePack(
        stage_id="main_05-06",
        stage_code="5-6",
        name="疑兵之计",
        category="MAIN",
        chapter=5,
        character_limit=8,
        ap_cost=18,
        has_boss=False,
        jobs=[job],
    )
    gz_path = pack_dir / "stages_ref_pack.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump({"stages": [pack.to_dict()]}, f, ensure_ascii=False)
    sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    (pack_dir / "manifest.json").write_text(
        json.dumps(
            PackManifest(
                pack_version="2.0.0",
                created_at="2026-12-15T00:00:00Z",
                stage_count=1,
                job_count=1,
                sha256=sha,
            ).to_dict(),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    bm = build_stage45_bundle_manifest(
        bundle,
        bundle_version="2.0.0",
        created_at="2026-12-15T00:00:00Z",
        notes="test bundle",
    )
    (bundle / "bundle_manifest.json").write_text(
        json.dumps(bm.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bundle


def test_bridge_tactical_assistant_zero_heavy_imports() -> None:
    """确认导入 bridge.tactical_assistant 不拉起 torch / MaaCore / asst / pyarrow。"""
    code = (
        "import sys, bridge.tactical_assistant\n"
        "forbidden = ('torch', 'MaaCore', 'asst', 'pyarrow', 'polars')\n"
        "hits = [m for m in forbidden if any(k == m or k.startswith(m + '.') "
        "for k in sys.modules)]\n"
        "assert not hits, f'forbidden imports loaded: {hits}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_roster_state_conversion_preserves_modules_and_honest_unknown_skill() -> None:
    """验证 RosterState 转换保留 skland 模组与 char_id，且不猜填 operbox 未知技能。"""
    rs = RosterState()
    rs.merge_in(
        RosterOp(
            name="棘刺",
            elite=2,
            level=60,
            potential=2,
            skill_level=10,
            provenance="skland",
            skill_verified=True,
            extra={
                "opId": "char_293_thorns",
                "equip": {
                    "uniequip_002_thorns": {"locked": 0, "level": 3},
                    "uniequip_003_locked": {"locked": 1, "level": 1},
                },
            },
        )
    )
    rs.merge_in(
        RosterOp(
            name="桃金娘",
            elite=1,
            level=50,
            potential=6,
            skill_level=None,
            provenance="operbox",
            skill_verified=False,
        )
    )
    norm = roster_to_normalized(rs, name_to_char_id={"桃金娘": "char_151_myrtle"})
    assert norm["棘刺"].char_id == "char_293_thorns"
    assert norm["棘刺"].skill_level == 10
    assert norm["桃金娘"].char_id == "char_151_myrtle"
    assert norm["桃金娘"].skill_level is None
    assert norm["桃金娘"].skill_verified is False

    mods = extract_available_modules_from_roster(rs)
    assert mods == {"char_293_thorns": {"uniequip_002_thorns": 3}}


def test_bridge_assistant_diagnose_swap_and_confirmed_impossible(
    tmp_path: Path,
) -> None:
    """端到端测试：漏带已有干员给换人建议；低练度双证据确认做不到并落盘本地 JSON。"""
    bundle = _make_stage45_bundle(tmp_path)
    assistant = BridgeTacticalAssistant.from_paths(stage45_bundle_dir=bundle)

    # 1) 完整名册但本次没带棘刺
    rs_full = RosterState()
    rs_full.merge_in(
        RosterOp("桃金娘", elite=1, level=50, skill_level=7, provenance="skland")
    )
    rs_full.merge_in(
        RosterOp("棘刺", elite=2, level=60, skill_level=10, provenance="skland")
    )
    rs_full.merge_in(
        RosterOp("阿米娅", elite=1, level=50, skill_level=7, provenance="skland")
    )
    advice_path = tmp_path / "out" / "advice_swap.json"
    rep_swap = assistant.diagnose_failure(
        "5-6",
        rs_full,
        active_squad=["桃金娘", "阿米娅"],
        observed_failure=True,
        observed_attempts=2,
        allow_support=0,
        out_path=advice_path,
    )
    assert rep_swap is not None
    assert rep_swap.confirmed_impossible is False
    assert rep_swap.suggestions[0].kind == "swap_owned_operator"
    assert rep_swap.suggestions[0].operator_name == "棘刺"
    saved = json.loads(advice_path.read_text(encoding="utf-8"))
    assert saved["privacy_guarantee"] == "local_only_no_roster_upload"
    assert saved["bundle_version"] == "2.0.0"

    # 2) 极弱名册 + 实打失败 -> 两类证据确认做不到
    roster_json = tmp_path / "weak_roster.json"
    roster_json.write_text(
        json.dumps(
            {
                "own_opers": [
                    {"name": "桃金娘", "elite": 0, "level": 1, "skill_level": 1}
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cli_out = tmp_path / "cli_advice.json"
    rc = assistant_main(
        [
            "--stage",
            "main_05-06",
            "--stage45-bundle",
            str(bundle),
            "--roster",
            str(roster_json),
            "--observed-failure",
            "--attempts",
            "2",
            "--allow-support",
            "0",
            "--out",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_doc = json.loads(cli_out.read_text(encoding="utf-8"))
    assert cli_doc["report"]["confirmed_impossible"] is True
    assert cli_doc["report"]["evidence_summary"]["two_evidence_confirmed"] is True


def test_bridge_assistant_recommend_squad_wires_runner_and_pre_prob(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """验证 M2 推荐路径串联 RosterState、SquadBuilderRunner 与战前通关率预估。"""
    bundle = _make_stage45_bundle(tmp_path)

    class _FakeRunner:
        def recommend(
            self,
            stage_profile: StageSquadProfile,
            candidates: list[SquadCandidateLoadout],
            *,
            max_slots: int | None = None,
            min_slots: int = 1,
            stop_threshold: float = 0.5,
        ) -> SquadRecommendation:
            assert min_slots == 11 and max_slots == 12
            return SquadRecommendation(
                stage_id=stage_profile.stage_id,
                selected_members=(
                    SquadMemberChoice(
                        char_id="char_293_thorns",
                        name="棘刺",
                        skill_index=2,
                        skill_id="skchr_thorns_3",
                        skill_level=10,
                        module_id="uniequip_002_thorns",
                        module_stage=3,
                        is_support=False,
                        role_score=0.96,
                        predicted_compatibility=0.94,
                    ),
                ),
                diversity_coverage={"vanguard": 0.0, "guard": 1.0},
                predicted_tolerance_score=0.91,
                candidate_count=len(candidates),
                stopped_by_model=True,
            )

    fake_profile = StageSquadProfile(
        stage_id="main_05-06",
        stage_code="5-6",
        stage_max_slot=12,
        unit_limit=8,
    )
    fake_cand = SquadCandidateLoadout(
        char_id="char_293_thorns",
        name="棘刺",
        profession="WARRIOR",
        sub_profession="lord",
        position="MELEE",
        rarity_tier=6,
        elite=2,
        level=60,
        potential=2,
        trust=100.0,
        skill_index=2,
        skill_id="skchr_thorns_3",
        skill_level=10,
        module_id="uniequip_002_thorns",
        module_stage=3,
        is_support=False,
        cost=20.0,
        block_cnt=2.0,
        can_anti_stealth=False,
        loadout_vec=np.zeros(CANDIDATE_LOADOUT_DIM, dtype=np.float32),
        role_probs_16=np.zeros(16, dtype=np.float32),
        combat_flags_6=np.zeros(6, dtype=np.float32),
        damage_type_5=np.zeros(5, dtype=np.float32),
    )

    monkeypatch.setattr(
        "bridge.tactical_assistant.expand_roster_to_candidates",
        lambda *args, **kwargs: [fake_cand],
    )
    assistant = BridgeTacticalAssistant.from_paths(stage45_bundle_dir=bundle)
    assistant.squad_runner = _FakeRunner()  # type: ignore[assignment]
    assistant.feature_builder = SimpleNamespace(
        character_table={"char_293_thorns": {"name": "棘刺"}}
    )

    rs = RosterState()
    rs.merge_in(
        RosterOp("桃金娘", elite=1, level=50, skill_level=7, provenance="skland")
    )
    rs.merge_in(
        RosterOp("棘刺", elite=2, level=60, skill_level=10, provenance="skland")
    )
    rs.merge_in(
        RosterOp("阿米娅", elite=1, level=50, skill_level=7, provenance="skland")
    )

    plan = assistant.recommend_squad("5-6", rs, stage_profile=fake_profile)
    assert plan.stage_id == "main_05-06"
    assert plan.squad_names == ["棘刺"]
    assert plan.to_copilot_opers()[0]["skill"] == 3
    assert plan.to_copilot_opers()[0]["module_id"] == "uniequip_002_thorns"
    assert plan.pre_battle_pass_prob is not None and plan.pre_battle_pass_prob >= 0.70


def test_bridge_assistant_from_synced_cache_offline(tmp_path: Path) -> None:
    """验证 BridgeTacticalAssistant.from_synced_cache 离线拉取、验签并诊断。"""
    src_bundle = _make_stage45_bundle(tmp_path / "src")
    manifest_bytes = (src_bundle / "bundle_manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    latest_bytes = json.dumps(
        {
            "schema": "stage45_release_index/1.0",
            "latest_version": "2.0.0",
            "bundle_relpath": "bundles/2.0.0",
            "manifest_relpath": "bundles/2.0.0/bundle_manifest.json",
            "manifest_sha256": manifest_sha,
            "contains_game_raw_assets": False,
            "roster_upload_enabled": False,
        }
    ).encode("utf-8")

    def _fetcher(url: str, _timeout: float) -> bytes:
        rel = url.removeprefix("https://mirror.example.invalid/")
        if rel == "latest.json":
            return latest_bytes
        prefix = "bundles/2.0.0/"
        if rel.startswith(prefix):
            return (src_bundle / rel.removeprefix(prefix)).read_bytes()
        raise FileNotFoundError(url)

    assistant = BridgeTacticalAssistant.from_synced_cache(
        cache_dir=tmp_path / "cache",
        mirrors=["https://mirror.example.invalid"],
        include_public_defaults=False,
        fetcher=_fetcher,
    )
    assert assistant.bundle_manifest is not None
    assert assistant.bundle_manifest.bundle_version == "2.0.0"
    assert assistant.pack_reader is not None
    assert assistant.pack_reader.get_stage("5-6") is not None
