"""M2 关卡自适应配队器公开仓契约单测（纯 NumPy/ORT 推理、展开适配器、去重与助战约束）。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ark_core.features import UnifiedFeatureBuilder
from ark_core.squad import (
    CANDIDATE_LOADOUT_DIM,
    DIVERSITY_ROLE_NAMES,
    STAGE_PROFILE_DIM,
    SquadBuilderRunner,
    build_stage_squad_profile,
    compute_diversity_coverage,
    default_fallback_skill_level,
    expand_roster_to_candidates,
    resolve_effective_skill_level,
)
from ark_core.stage45.ref_pack import NormalizedRosterOp


def _synth_tables() -> dict[str, Any]:
    def _make_phase(
        range_id: str, max_lvl: int, atk0: float, atk1: float, cost: int, blk: int
    ) -> dict[str, Any]:
        return {
            "rangeId": range_id,
            "attributesKeyFrames": [
                {
                    "level": 1,
                    "data": {
                        "maxHp": 1200,
                        "atk": atk0,
                        "def": 200,
                        "magicResistance": 0.0,
                        "cost": cost,
                        "blockCnt": blk,
                        "baseAttackTime": 1.0,
                        "attackSpeed": 100.0,
                        "respawnTime": 70,
                    },
                },
                {
                    "level": max_lvl,
                    "data": {
                        "maxHp": 1800,
                        "atk": atk1,
                        "def": 300,
                        "magicResistance": 0.0,
                        "cost": cost,
                        "blockCnt": blk,
                        "baseAttackTime": 1.0,
                        "attackSpeed": 100.0,
                        "respawnTime": 70,
                    },
                },
            ],
        }

    char_table = {
        "char_vg": {
            "name": "测试先锋",
            "profession": "PIONEER",
            "subProfessionId": "pioneer",
            "position": "MELEE",
            "rarity": "TIER_5",
            "description": "阻挡两个敌人，回复部署费用",
            "phases": [
                _make_phase("1-1", 50, 200, 300, 10, 2),
                _make_phase("1-1", 70, 300, 420, 12, 2),
                _make_phase("1-1", 80, 420, 560, 12, 2),
            ],
            "skills": [
                {"skillId": "sk_vg_1", "unlockCondition": {"phase": "PHASE_0", "level": 1}},
                {"skillId": "sk_vg_2", "unlockCondition": {"phase": "PHASE_1", "level": 1}},
            ],
        },
        "char_sniper": {
            "name": "测试对空狙",
            "profession": "SNIPER",
            "subProfessionId": "fastshot",
            "position": "RANGED",
            "rarity": "TIER_6",
            "description": "优先攻击空中单位，使隐匿失效",
            "phases": [
                _make_phase("3-1", 50, 220, 350, 12, 1),
                _make_phase("3-3", 80, 350, 500, 14, 1),
                _make_phase("3-3", 90, 500, 680, 14, 1),
            ],
            "skills": [
                {"skillId": "sk_sn_1", "unlockCondition": {"phase": "PHASE_0", "level": 1}},
                {"skillId": "sk_sn_2", "unlockCondition": {"phase": "PHASE_1", "level": 1}},
                {"skillId": "sk_sn_3", "unlockCondition": {"phase": "PHASE_2", "level": 1}},
            ],
        },
        "char_medic": {
            "name": "测试医疗",
            "profession": "MEDIC",
            "subProfessionId": "physician",
            "position": "RANGED",
            "rarity": "TIER_4",
            "description": "恢复友方单位生命",
            "phases": [
                _make_phase("3-1", 45, 180, 280, 15, 1),
                _make_phase("3-3", 60, 280, 400, 17, 1),
                _make_phase("3-3", 70, 400, 520, 17, 1),
            ],
            "skills": [
                {"skillId": "sk_md_1", "unlockCondition": {"phase": "PHASE_0", "level": 1}},
                {"skillId": "sk_md_2", "unlockCondition": {"phase": "PHASE_1", "level": 1}},
            ],
        },
        "char_caster": {
            "name": "测试术师",
            "profession": "CASTER",
            "subProfessionId": "corecaster",
            "position": "RANGED",
            "rarity": "TIER_6",
            "description": "造成法术伤害",
            "phases": [
                _make_phase("3-1", 50, 260, 400, 18, 1),
                _make_phase("3-3", 80, 400, 580, 20, 1),
                _make_phase("3-3", 90, 580, 760, 20, 1),
            ],
            "skills": [
                {"skillId": "sk_ca_1", "unlockCondition": {"phase": "PHASE_0", "level": 1}},
                {"skillId": "sk_ca_2", "unlockCondition": {"phase": "PHASE_1", "level": 1}},
                {"skillId": "sk_ca_3", "unlockCondition": {"phase": "PHASE_2", "level": 1}},
            ],
        },
    }
    def _sk(
        name: str, stype: str, desc: str, bb: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        lv = {
            "name": name,
            "skillType": stype,
            "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 25, "initSp": 10},
            "duration": 15,
            "description": desc,
            "blackboard": bb or [],
        }
        return {"levels": [lv] * 10}

    skill_table = {
        "sk_vg_1": _sk("冲锋号令", "AUTO", "立即获得部署费用"),
        "sk_vg_2": _sk(
            "强力冲锋", "MANUAL", "攻击力提升并回复部署费用", [{"key": "atk", "value": 0.5}]
        ),
        "sk_sn_1": _sk(
            "强力击", "AUTO", "下次攻击造成物理伤害", [{"key": "atk_scale", "value": 1.6}]
        ),
        "sk_sn_2": _sk("连射", "MANUAL", "连击", [{"key": "times", "value": 2}]),
        "sk_sn_3": _sk("过载", "MANUAL", "侦测隐匿", [{"key": "atk_scale", "value": 1.2}]),
        "sk_md_1": _sk("治疗强化", "MANUAL", "恢复生命", [{"key": "atk", "value": 0.4}]),
        "sk_md_2": _sk("群体治疗", "MANUAL", "同时恢复生命", [{"key": "atk", "value": 0.3}]),
        "sk_ca_1": _sk("魔力强化", "MANUAL", "法术伤害", [{"key": "atk", "value": 0.5}]),
        "sk_ca_2": _sk("点燃", "AUTO", "群体法术伤害", [{"key": "atk_scale", "value": 3.0}]),
        "sk_ca_3": _sk("火山", "MANUAL", "范围内所有敌人法术伤害", [{"key": "atk", "value": 1.0}]),
    }
    uniequip_table = {
        "charEquip": {
            "char_sniper": ["uniequip_001_sn", "uniequip_002_sn"],
            "char_caster": ["uniequip_001_ca", "uniequip_002_ca"],
        },
        "equipDict": {
            "uniequip_001_sn": {"typeName1": "ORIGINAL"},
            "uniequip_002_sn": {"typeName1": "ADVANCED"},
            "uniequip_001_ca": {"typeName1": "ORIGINAL"},
            "uniequip_002_ca": {"typeName1": "ADVANCED"},
        },
    }
    battle_equip_table = {
        "uniequip_002_sn": {
            "phases": [
                {"equipLevel": 1, "attributeBlackboard": [{"key": "atk", "value": 30}]},
                {"equipLevel": 2, "attributeBlackboard": [{"key": "atk", "value": 50}]},
                {"equipLevel": 3, "attributeBlackboard": [{"key": "atk", "value": 70}]},
            ]
        },
        "uniequip_002_ca": {
            "phases": [
                {"equipLevel": 1, "attributeBlackboard": [{"key": "atk", "value": 40}]},
            ]
        },
    }
    range_table = {
        "1-1": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}]},
        "3-1": {"grids": [{"row": r, "col": c} for r in (-1, 0, 1) for c in (0, 1, 2)]},
        "3-3": {"grids": [{"row": r, "col": c} for r in (-1, 0, 1) for c in (0, 1, 2, 3)]},
    }
    stage_obj = {
        "stage_id": "main_00-01",
        "code": "0-1",
        "rows": 5,
        "cols": 7,
        "options": {"characterLimit": 8, "initialCost": 10, "maxCost": 99, "costIncreaseTime": 1.0},
        "grid": [
            [
                {
                    "key": (
                        "tile_start"
                        if c == 0
                        else (
                            "tile_end"
                            if c == 6
                            else ("tile_wall" if r in (0, 4) else "tile_road")
                        )
                    ),
                    "h": "HIGHLAND" if r in (0, 4) else "LOWLAND",
                    "build": "RANGED" if r in (0, 4) else "MELEE",
                }
                for c in range(7)
            ]
            for r in range(5)
        ],
        "routes": [{"mode": "WALK", "start": [2, 0], "end": [2, 6]}],
        "spawns": [{"enemy_id": "enemy_1001_slime", "route": 0, "count": 5, "t": 1.0}],
    }
    enemy_db = {
        "enemies": [
            {
                "Key": "enemy_1001_slime",
                "Value": [
                    {
                        "level": 0,
                        "enemyData": {
                            "levelType": {"m_value": "NORMAL"},
                            "motion": {"m_value": "WALK"},
                            "attributes": {
                                "maxHp": {"m_value": 1500},
                                "atk": {"m_value": 200},
                                "def": {"m_value": 100},
                                "magicResistance": {"m_value": 10},
                            },
                        },
                    }
                ],
            }
        ]
    }
    return {
        "character_table": char_table,
        "skill_table": skill_table,
        "uniequip_table": uniequip_table,
        "battle_equip_table": battle_equip_table,
        "range_table": range_table,
        "stages_by_id": {"main_00-01": stage_obj},
        "enemy_database": enemy_db,
    }


def test_squad_module_has_zero_heavy_or_forbidden_imports() -> None:
    code = (
        "import sys, ark_core.squad; "
        "bad = [m for m in ('torch', 'transformers', 'cv2', 'pyarrow', "
        "'polars', 'bridge', 'MaaCore') if m in sys.modules]; "
        "assert not bad, f'禁止导入的重型/隔离模块: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_squad_candidate_loadout_expander_and_fallbacks() -> None:
    assert default_fallback_skill_level(0) == 4
    assert default_fallback_skill_level(1) == 7
    assert default_fallback_skill_level(2) == 7
    assert resolve_effective_skill_level(0, None) == 4
    assert resolve_effective_skill_level(1, None) == 7
    assert resolve_effective_skill_level(2, None) == 7
    assert resolve_effective_skill_level(2, 10) == 10
    assert resolve_effective_skill_level(0, 10) == 4

    builder = UnifiedFeatureBuilder(**_synth_tables())
    profile = build_stage_squad_profile(builder, "main_00-01", stage_max_slot=10)
    assert profile.stage_profile_vec.shape == (STAGE_PROFILE_DIM,)
    assert profile.effective_max_slots == 10

    roster = [
        NormalizedRosterOp(name="测试先锋", char_id="char_vg", elite=0, level=30, skill_level=None),
        NormalizedRosterOp(
            name="测试对空狙", char_id="char_sniper", elite=1, level=50, skill_level=None
        ),
        NormalizedRosterOp(name="测试医疗", char_id="char_medic", elite=2, level=60, skill_level=8),
    ]
    support = [
        NormalizedRosterOp(
            name="测试术师", char_id="char_caster", elite=2, level=90, skill_level=10
        ),
    ]

    cands = expand_roster_to_candidates(
        roster,
        builder,
        support_roster=support,
        stage_profile=profile,
    )
    assert len(cands) > 0
    for c in cands:
        assert c.loadout_vec.shape == (CANDIDATE_LOADOUT_DIM,)
        assert np.all(np.isfinite(c.loadout_vec))

    # 验证 elite=0 只解锁 1 技能，skill_level 兜底 4，不展开模组
    vg_cands = [c for c in cands if c.char_id == "char_vg"]
    assert [(c.skill_index, c.skill_level, c.module_id) for c in vg_cands] == [(1, 4, "")]

    # 验证 elite=1 解锁 1/2 技能，skill_level 兜底 7，且 elite < 2 绝不展开模组
    sn_cands = [c for c in cands if c.char_id == "char_sniper"]
    assert {(c.skill_index, c.skill_level, c.module_id, c.module_stage) for c in sn_cands} == {
        (1, 7, "", 0),
        (2, 7, "", 0),
    }

    # 验证 elite=2 助战干员过滤 ORIGINAL 模组并展开合法模组 + 标记 is_support=True
    ca_cands = [c for c in cands if c.char_id == "char_caster"]
    assert all(c.is_support for c in ca_cands)
    assert all(c.module_id != "uniequip_001_ca" for c in ca_cands)
    assert any(c.module_id == "uniequip_002_ca" and c.module_stage == 1 for c in ca_cands)
    assert any(c.skill_index == 3 and c.skill_level == 10 for c in ca_cands)

    # 验证 8 维职能诊断输出完备
    cov = compute_diversity_coverage([vg_cands[0], sn_cands[0], ca_cands[0]], profile)
    assert set(cov.keys()) == set(DIVERSITY_ROLE_NAMES)
    assert all(0.0 <= v <= 1.0 for v in cov.values())


def test_squad_builder_runner_dedup_support_cap_and_dynamic_ncand(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn

    from ark_core.export.to_onnx import _onnx_export_compat

    class _DummySquadOnnx(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(CANDIDATE_LOADOUT_DIM, 1, bias=False)
            nn.init.constant_(self.proj.weight, 0.01)
            self.stage_bias = nn.Linear(STAGE_PROFILE_DIM, 1, bias=False)
            nn.init.constant_(self.stage_bias.weight, 0.01)

        def forward(
            self,
            stage_vec: Any,
            cand_vec: Any,
            cand_mask: Any,
            cand_char_idx: Any,
            cand_is_support: Any,
        ) -> tuple[Any, Any, Any, Any, Any]:
            b_sz, n_cand, _ = cand_vec.shape
            dev = cand_vec.device
            base_logits = self.proj(cand_vec).squeeze(-1) + self.stage_bias(stage_vec)
            # 故意让不同步倾向重复/助战，检验图内掩蔽逻辑
            valid_char = cand_mask.clone()
            support_used = torch.zeros((b_sz, 1), dtype=torch.bool, device=dev)

            sel_indices = []
            sel_scores = []
            stop_probs = []
            for step in range(12):
                avail = valid_char & (~(cand_is_support & support_used))
                any_avail = avail.any(dim=-1, keepdim=True)
                eff_mask = torch.where(any_avail, avail, cand_mask)
                step_logits = base_logits.masked_fill(~eff_mask, -1e4)
                probs = torch.softmax(step_logits, dim=-1)
                idx = torch.argmax(step_logits, dim=-1)
                score = probs.gather(1, idx.unsqueeze(-1)).squeeze(-1)

                chosen_char = cand_char_idx.gather(1, idx.unsqueeze(-1))
                valid_char = valid_char & (cand_char_idx != chosen_char)
                chosen_sup = cand_is_support.gather(1, idx.unsqueeze(-1))
                support_used = support_used | chosen_sup

                sel_indices.append(idx)
                sel_scores.append(score)
                stop_p = torch.full(
                    (b_sz,), 0.8 if step >= 3 else 0.1, dtype=torch.float32, device=dev
                )
                stop_probs.append(stop_p)

            return (
                torch.stack(sel_indices, dim=1),
                torch.stack(sel_scores, dim=1),
                torch.stack(stop_probs, dim=1),
                torch.sigmoid(base_logits),
                torch.full((b_sz, 1), 0.85, dtype=torch.float32, device=dev),
            )

    onnx_path = tmp_path / "dummy_squad.onnx"
    dummy = _DummySquadOnnx().eval()
    sample_in = (
        torch.zeros((1, STAGE_PROFILE_DIM), dtype=torch.float32),
        torch.zeros((1, 8, CANDIDATE_LOADOUT_DIM), dtype=torch.float32),
        torch.ones((1, 8), dtype=torch.bool),
        torch.arange(8, dtype=torch.long).unsqueeze(0),
        torch.zeros((1, 8), dtype=torch.bool),
    )
    with torch.inference_mode(), _onnx_export_compat():
        torch.onnx.export(
            dummy,
            sample_in,
            str(onnx_path),
            opset_version=17,
            input_names=["stage_vec", "cand_vec", "cand_mask", "cand_char_idx", "cand_is_support"],
            output_names=[
                "selected_indices",
                "selected_scores",
                "stop_probs",
                "cand_compat",
                "tolerance_score",
            ],
            dynamic_axes={
                "stage_vec": {0: "batch"},
                "cand_vec": {0: "batch", 1: "n_cand"},
                "cand_mask": {0: "batch", 1: "n_cand"},
                "cand_char_idx": {0: "batch", 1: "n_cand"},
                "cand_is_support": {0: "batch", 1: "n_cand"},
                "selected_indices": {0: "batch"},
                "selected_scores": {0: "batch"},
                "stop_probs": {0: "batch"},
                "cand_compat": {0: "batch", 1: "n_cand"},
                "tolerance_score": {0: "batch"},
            },
            dynamo=False,
        )

    builder = UnifiedFeatureBuilder(**_synth_tables())
    profile = build_stage_squad_profile(builder, "main_00-01", stage_max_slot=12)
    roster = [
        NormalizedRosterOp(name="测试先锋", char_id="char_vg", elite=2, level=80, skill_level=7),
        NormalizedRosterOp(
            name="测试对空狙", char_id="char_sniper", elite=2, level=90, skill_level=10
        ),
        NormalizedRosterOp(name="测试医疗", char_id="char_medic", elite=2, level=70, skill_level=7),
    ]
    support = [
        NormalizedRosterOp(
            name="测试术师", char_id="char_caster", elite=2, level=90, skill_level=10
        ),
    ]
    cands = expand_roster_to_candidates(
        roster, builder, support_roster=support, stage_profile=profile
    )
    assert len(cands) >= 7  # 动态 N_cand != 导出 sample 的 8

    runner = SquadBuilderRunner(onnx_path, intra_op_num_threads=4)
    rec = runner.recommend(profile, cands, min_slots=1, stop_threshold=0.5)
    assert 1 <= len(rec.selected_members) <= 3  # step=3 时 stop_prob=0.8 触发停止
    assert len({m.char_id for m in rec.selected_members}) == len(rec.selected_members)
    assert sum(1 for m in rec.selected_members if m.is_support) <= 1

    # 强制不早停（stop_threshold=1.1），验证选满所有 4 个不重复 char_id
    rec_full = runner.recommend(profile, cands, min_slots=1, stop_threshold=1.1)
    assert len(rec_full.selected_members) == 4
    assert len({m.char_id for m in rec_full.selected_members}) == 4
    assert sum(1 for m in rec_full.selected_members if m.is_support) <= 1

    # 边界 1：空名册 candidates=[]
    rec_empty = runner.recommend(profile, [])
    assert rec_empty.selected_members == ()
    assert rec_empty.candidate_count == 0
    assert rec_empty.predicted_tolerance_score == 0.0
    assert all(v == 0.0 for v in rec_empty.diversity_coverage.values())

    # 边界 2：unique_chars < 12 且包含多名助战（仅 3 名唯一干员，其中 2 名为助战 -> 最多入选 2 人）
    sup_heavy_roster = [
        NormalizedRosterOp(name="测试先锋", char_id="char_vg", elite=2, level=80, skill_level=7),
    ]
    sup_heavy_supports = [
        NormalizedRosterOp(
            name="测试对空狙", char_id="char_sniper", elite=2, level=90, skill_level=10
        ),
        NormalizedRosterOp(
            name="测试术师", char_id="char_caster", elite=2, level=90, skill_level=10
        ),
    ]
    cands_sup_heavy = expand_roster_to_candidates(
        sup_heavy_roster, builder, support_roster=sup_heavy_supports, stage_profile=profile
    )
    rec_sup = runner.recommend(profile, cands_sup_heavy, min_slots=1, stop_threshold=1.1)
    assert len(rec_sup.selected_members) == 2
    assert len({m.char_id for m in rec_sup.selected_members}) == 2
    assert sum(1 for m in rec_sup.selected_members if m.is_support) <= 1


def test_expand_roster_invalid_char_id_fallback_and_available_modules_filter() -> None:
    builder = UnifiedFeatureBuilder(**_synth_tables())
    profile = build_stage_squad_profile(builder, "main_00-01", stage_max_slot=12)

    roster = [
        # 非空无效 char_id 必须回退到 op.name 解析
        NormalizedRosterOp(
            name="测试先锋", char_id="invalid_char_id_999", elite=2, level=80, skill_level=None
        ),
        NormalizedRosterOp(
            name="测试对空狙", char_id="char_sniper", elite=2, level=90, skill_level=10
        ),
    ]
    cands = expand_roster_to_candidates(
        roster,
        builder,
        stage_profile=profile,
        available_modules={
            "char_sniper": {
                "uniequip_001_sn": 3,  # ORIGINAL 初始证章必须被过滤
                "uniequip_002_sn": 2,
            }
        },
        include_no_module=True,
    )
    vg_cands = [c for c in cands if c.char_id == "char_vg"]
    assert len(vg_cands) >= 2
    sn_mods = {(c.module_id, c.module_stage) for c in cands if c.char_id == "char_sniper"}
    assert ("uniequip_001_sn", 3) not in sn_mods
    assert ("uniequip_002_sn", 2) in sn_mods
    assert ("", 0) in sn_mods

