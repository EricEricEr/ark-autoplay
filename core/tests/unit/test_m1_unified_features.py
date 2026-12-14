"""M1 统一表示层、精确数值锚点、通用机制映射、几何先验与双端同构零偏差单测。

说明：
- 纯离线合成测试覆盖全部 M1 契约，不依赖外部数据即可 100% 通过；
- 若环境变量 ``ARK_OFFICIAL_EXCEL_DIR`` / ``ARK_M1_ARTIFACTS_DIR`` 存在，
  额外对真实官方全量干员/装置/关卡与 M1 产物的覆盖率及双端误差进行硬断言校验。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ark_core.features import (
    SP_ATTACK_CONTACT_FACTOR,
    SP_AUTO_RATE,
    SP_TAKEN_HIT_RATE_HZ,
    STATE36_COMPACT_DIM,
    V10_4_CELL_DIM,
    V10_4_LOADOUT_DIM,
    V10_4_ROSTER_DIM,
    V11_CELL_DIM,
    V11_CELL_MECH_DIM,
    V11_LOADOUT_DIM,
    V11_ROSTER_DIM,
    V11_ROSTER_MECH_MATCHUP_DIM,
    ContrastiveSubPack,
    MechanicsRegistry,
    RosterSlotRequest,
    TextSemPack,
    UnifiedFeatureBuilder,
    compute_operator_loadout_stats,
    compute_operator_pair_features_10,
    compute_range_route_coverage_4,
    compute_stage_geometry_priors,
    encode_special_tile,
    parse_runes_and_blackboard,
)


def _synth_tables() -> dict[str, Any]:
    char_table = {
        "char_test_sniper": {
            "name": "测试狙击",
            "profession": "SNIPER",
            "subProfessionId": "fastshot",
            "position": "RANGED",
            "rarity": "TIER_6",
            "description": "优先攻击空中单位",
            "phases": [
                {
                    "rangeId": "3-1",
                    "attributesKeyFrames": [
                        {
                            "level": 1,
                            "data": {
                                "maxHp": 600,
                                "atk": 200,
                                "def": 60,
                                "magicResistance": 0.0,
                                "cost": 12,
                                "blockCnt": 1,
                                "baseAttackTime": 1.0,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        },
                        {
                            "level": 50,
                            "data": {
                                "maxHp": 1000,
                                "atk": 350,
                                "def": 100,
                                "magicResistance": 0.0,
                                "cost": 12,
                                "blockCnt": 1,
                                "baseAttackTime": 1.0,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        },
                    ],
                },
                {
                    "rangeId": "3-3",
                    "attributesKeyFrames": [
                        {
                            "level": 1,
                            "data": {
                                "maxHp": 1000,
                                "atk": 350,
                                "def": 100,
                                "magicResistance": 0.0,
                                "cost": 14,
                                "blockCnt": 1,
                                "baseAttackTime": 1.0,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        },
                        {
                            "level": 80,
                            "data": {
                                "maxHp": 1400,
                                "atk": 510,
                                "def": 130,
                                "magicResistance": 0.0,
                                "cost": 14,
                                "blockCnt": 1,
                                "baseAttackTime": 1.0,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        },
                    ],
                },
                {
                    "rangeId": "3-3",
                    "attributesKeyFrames": [
                        {
                            "level": 1,
                            "data": {
                                "maxHp": 1400,
                                "atk": 510,
                                "def": 130,
                                "magicResistance": 0.0,
                                "cost": 14,
                                "blockCnt": 1,
                                "baseAttackTime": 1.0,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        },
                        {
                            "level": 90,
                            "data": {
                                "maxHp": 1700,
                                "atk": 620,
                                "def": 160,
                                "magicResistance": 0.0,
                                "cost": 14,
                                "blockCnt": 1,
                                "baseAttackTime": 1.0,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        },
                    ],
                },
            ],
            "favorKeyFrames": [
                {"level": 0, "data": {"maxHp": 0, "atk": 0, "def": 0}},
                {"level": 50, "data": {"maxHp": 200, "atk": 80, "def": 0}},
            ],
            "potentialRanks": [
                {
                    "buff": {
                        "attributes": {
                            "attributeModifiers": [
                                {"attributeType": "COST", "formulaItem": "ADDITION", "value": -1.0}
                            ]
                        }
                    }
                },
                {
                    "buff": {
                        "attributes": {
                            "attributeModifiers": [
                                {"attributeType": "ATK", "formulaItem": "ADDITION", "value": 30.0}
                            ]
                        }
                    }
                },
                {
                    "buff": {
                        "attributes": {
                            "attributeModifiers": [
                                {
                                    "attributeType": "MAX_HP",
                                    "formulaItem": "ADDITION",
                                    "value": 150.0,
                                }
                            ]
                        }
                    }
                },
            ],
            "skills": [{"skillId": "sk_test_s1"}, {"skillId": "sk_test_s2"}],
        },
        "char_test_guard": {
            "name": "测试近卫",
            "profession": "WARRIOR",
            "subProfessionId": "librator",
            "position": "MELEE",
            "rarity": "TIER_6",
            "description": "通常不攻击且阻挡数为0，技能期间造成法术伤害并附带沉默",
            "phases": [
                {
                    "rangeId": "1-1",
                    "attributesKeyFrames": [
                        {
                            "level": 1,
                            "data": {
                                "maxHp": 2500,
                                "atk": 400,
                                "def": 450,
                                "magicResistance": 15.0,
                                "cost": 12,
                                "blockCnt": 0,
                                "baseAttackTime": 1.2,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        }
                    ],
                }
            ],
            "skills": [{"skillId": "sk_test_g1"}],
        },
        # 未知自定义陷阱/平台，检验零硬编码泛化
        "trap_999_custom_canoe": {
            "name": "测试水上踏板",
            "profession": "TRAP",
            "position": "NONE",
            "phases": [
                {
                    "rangeId": None,
                    "attributesKeyFrames": [{"level": 1, "data": {"blockCnt": 0, "maxHp": 100}}],
                }
            ],
            "skills": [{"skillId": "sk_custom_canoe"}],
        },
        "trap_998_custom_bomb": {
            "name": "测试定向炸弹",
            "profession": "TRAP",
            "position": "NONE",
            "description": "部署后立即爆炸，对前方一格造成伤害并晕眩",
            "phases": [
                {
                    "rangeId": "1-1",
                    "attributesKeyFrames": [{"level": 1, "data": {"blockCnt": 0, "maxHp": 100}}],
                }
            ],
            "skills": [],
        },
    }
    skill_table = {
        "sk_test_s1": {
            "levels": [
                {
                    "name": "连射",
                    "description": "攻击力提升",
                    "skillType": "AUTO",
                    "duration": 0.0,
                    "spData": {"spType": "INCREASE_WHEN_ATTACK", "spCost": 4, "initSp": 0},
                    "blackboard": [
                        {"key": "atk_scale", "value": 1.8},
                        {"key": "times", "value": 2},
                    ],
                }
            ]
        },
        "sk_test_s2": {
            "levels": [
                {
                    "name": "疾风射击",
                    "description": "攻速提升，物理伤害",
                    "skillType": "MANUAL",
                    "duration": 20.0,
                    "rangeId": "x-5",
                    "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 30, "initSp": 10},
                    "blackboard": [
                        {"key": "atk", "value": 0.5},
                        {"key": "attack_speed", "value": 50.0},
                        {"key": "def_penetrate", "value": 0.2},
                    ],
                }
            ]
        },
        "sk_test_g1": {
            "levels": [
                {
                    "name": "真银解放",
                    "description": "造成法术伤害并使目标失去特殊能力（沉默）",
                    "skillType": "MANUAL",
                    "duration": 15.0,
                    "spData": {"spType": "INCREASE_WHEN_TAKEN_DAMAGE", "spCost": 20, "initSp": 5},
                    "blackboard": [{"key": "atk", "value": 1.5}],
                }
            ]
        },
        "sk_custom_canoe": {
            "levels": [
                {
                    "name": "水上平台",
                    "description": "在水上建立可以部署任意单位的平台",
                    "blackboard": [],
                }
            ]
        },
    }
    uniequip_table = {
        "charEquip": {"char_test_sniper": ["uniequip_001_s", "uniequip_002_s"]},
        "equipDict": {
            "uniequip_001_s": {"typeName1": "ORIGINAL"},
            "uniequip_002_s": {"typeName1": "MAR"},
        },
    }
    battle_equip_table = {
        "uniequip_002_s": {
            "phases": [
                {
                    "equipLevel": 1,
                    "attributeBlackboard": [{"key": "atk", "value": 40}],
                    "parts": [],
                },
                {
                    "equipLevel": 2,
                    "attributeBlackboard": [
                        {"key": "atk", "value": 80},
                        {"key": "attack_speed", "value": 10},
                    ],
                    "parts": [{"overrideTraitDataBundle": {"candidates": [{"rangeId": "x-5"}]}}],
                },
            ]
        }
    }
    range_table = {
        "1-1": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}]},
        "3-1": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}, {"row": 0, "col": 2}]},
        "3-3": {"grids": [{"row": 0, "col": c} for c in range(4)]},
        "x-5": {
            "grids": [
                {"row": 0, "col": 0},
                {"row": 1, "col": 0},
                {"row": -1, "col": 0},
                {"row": 0, "col": 1},
                {"row": 0, "col": -1},
            ]
        },
    }
    enemy_db = {
        "enemies": [
            {
                "Key": "enemy_test_armor",
                "Value": [
                    {
                        "level": 0,
                        "enemyData": {
                            "name": {"m_defined": True, "m_value": "重甲测试怪"},
                            "levelType": {"m_defined": True, "m_value": "ELITE"},
                            "motion": {"m_defined": True, "m_value": "WALK"},
                            "applyWay": {"m_defined": True, "m_value": "MELEE"},
                            "attributes": {
                                "maxHp": {"m_defined": True, "m_value": 12000},
                                "atk": {"m_defined": True, "m_value": 800},
                                "def": {"m_defined": True, "m_value": 900},
                                "magicResistance": {"m_defined": True, "m_value": 10.0},
                            },
                        },
                    }
                ],
            }
        ]
    }
    enemy_hb = {
        "enemy_test_armor": {
            "name": "重甲测试怪",
            "ability": "拥有高额防御与隐匿",
            "description": "隐匿单位",
        }
    }
    grid = []
    for r in range(5):
        row = []
        for c in range(7):
            if r == 2 and c == 0:
                row.append({"key": "tile_start", "h": "LOWLAND", "build": "NONE"})
            elif r == 2 and c == 6:
                row.append({"key": "tile_end", "h": "LOWLAND", "build": "NONE"})
            elif r in (1, 3) and c in (2, 3, 4):
                row.append({"key": "tile_wall", "h": "HIGHLAND", "build": "RANGED"})
            elif r == 2:
                row.append({"key": "tile_road", "h": "LOWLAND", "build": "MELEE"})
            else:
                row.append({"key": "tile_forbidden", "h": "LOWLAND", "build": "NONE"})
        grid.append(row)
    stage_obj = {
        "stage_id": "main_02-01",
        "code": "2-1",
        "name": "合成测试关",
        "rows": 5,
        "cols": 7,
        "options": {
            "characterLimit": 8,
            "maxLifePoint": 3,
            "initialCost": 10,
            "maxCost": 99,
            "costIncreaseTime": 1.0,
        },
        "grid": grid,
        "routes": [
            {
                "mode": "WALK",
                "start": [2, 0],
                "end": [2, 6],
                "checkpoints": [{"type": "MOVE", "pos": [2, 3]}, {"type": "MOVE", "pos": [2, 6]}],
            }
        ],
        "spawns": [{"t": 2.0, "wave": 0, "route": 0, "enemy_id": "enemy_test_armor", "count": 5}],
        "passive_stage_devices": [{"key": "trap_999_custom_canoe", "row": 0, "col": 1}],
        "runes": [
            {
                "key": "enemy_attribute_mul",
                "difficultyMask": "ALL",
                "blackboard": [{"key": "max_hp", "value": 1.2}],
            }
        ],
    }
    return {
        "character_table": char_table,
        "skill_table": skill_table,
        "uniequip_table": uniequip_table,
        "battle_equip_table": battle_equip_table,
        "range_table": range_table,
        "enemy_database": enemy_db,
        "enemy_handbook_table": enemy_hb,
        "stages_by_id": {"main_02-01": stage_obj},
    }


def test_zero_heavy_dependencies_in_ark_core_features() -> None:
    """公开仓 ark_core.features 严禁导入 torch/transformers/pyarrow/polars/bridge/MaaCore/cv2。"""
    code = (
        "import sys; import ark_core.features; "
        "bad = {'torch','transformers','pyarrow','polars','bridge','MaaCore','cv2'} "
        "& set(sys.modules); "
        "assert not bad, f'禁止导入重型依赖: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_operator_stats_interpolation_trust_potential_module_and_cycle_dps() -> None:
    """精确面板线性插值、信赖上限 100%、1-based 潜能、模组加成及周期输出/破甲公式。"""
    t = _synth_tables()

    # 1. 精 1 等级 41 中点插值：level 1..80 -> alpha = 40/79; trust=150 必须截断为 100% (favor=1.0)
    # potential=1 严禁误加 potentialRanks[0] (-1 cost)!
    st_p1 = compute_operator_loadout_stats(
        "char_test_sniper",
        elite=1,
        level=41,
        skill_index=2,
        skill_level=1,
        module_id="",
        module_stage=0,
        trust=150.0,
        potential=1,
        character_table=t["character_table"],
        skill_table=t["skill_table"],
        uniequip_table=t["uniequip_table"],
        battle_equip_table=t["battle_equip_table"],
        range_table=t["range_table"],
    )
    alpha = 40.0 / 79.0
    exp_atk_p1 = (350.0 + alpha * (510.0 - 350.0)) + 80.0
    assert abs(st_p1.stats["atk"] - exp_atk_p1) < 1e-4
    assert st_p1.stats["cost"] == pytest.approx(14.0)  # 1潜不减费

    # 2. 潜能=3：累加 potentialRanks[0] (-1 cost) 与 potentialRanks[1] (+30 atk)，不加 [2]
    st_p3 = compute_operator_loadout_stats(
        "char_test_sniper",
        elite=2,
        level=90,
        skill_index=2,
        skill_level=1,
        module_id="uniequip_002_s",
        module_stage=2,
        trust=100.0,
        potential=3,
        character_table=t["character_table"],
        skill_table=t["skill_table"],
        uniequip_table=t["uniequip_table"],
        battle_equip_table=t["battle_equip_table"],
        range_table=t["range_table"],
    )
    assert st_p3.stats["cost"] == pytest.approx(13.0)
    # 精2满级 atk=620 + 信赖80 + 2~3潜30 + 模组lv2 80 = 810
    assert st_p3.stats["atk"] == pytest.approx(810.0)
    assert st_p3.stats["attackSpeed"] == pytest.approx(110.0)
    assert st_p3.base_range_id == "x-5"
    assert st_p3.base_interval == pytest.approx(1.0 / 1.1)
    assert st_p3.skill_interval == pytest.approx(1.0 / 1.6)
    assert st_p3.sp_regen_rate == pytest.approx(SP_AUTO_RATE)
    # 技能周期 T = 30/1.0 + 20 = 50s；破甲 20%
    assert st_p3.cycle_period_s == pytest.approx(50.0)
    assert (
        st_p3.penetration_curve_def[0]
        > st_p3.penetration_curve_def[1]
        > st_p3.penetration_curve_def[2]
    )

    # 3. 攻回与受击回常量及解放者常态0输出校验
    st_s1 = compute_operator_loadout_stats(
        "char_test_sniper",
        elite=2,
        level=90,
        skill_index=1,
        skill_level=1,
        character_table=t["character_table"],
        skill_table=t["skill_table"],
        range_table=t["range_table"],
    )
    assert st_s1.sp_regen_rate == pytest.approx(SP_ATTACK_CONTACT_FACTOR / st_s1.base_interval)
    assert st_s1.hits == 2

    st_lib = compute_operator_loadout_stats(
        "char_test_guard",
        elite=0,
        level=1,
        skill_index=1,
        skill_level=1,
        character_table=t["character_table"],
        skill_table=t["skill_table"],
        range_table=t["range_table"],
    )
    assert st_lib.base_dph == 0.0
    assert st_lib.sp_regen_rate == pytest.approx(SP_TAKEN_HIT_RATE_HZ)
    assert st_lib.damage_type_5[1] == 1.0  # 法术伤害
    assert st_lib.tactical_role_labels_16[10] == 1.0  # 沉默


def test_mechanics_registry_generalizes_unseen_traps_and_tiles() -> None:
    """废除硬编码 trap_id：通用属性驱动必须识别未见陷阱/水上平台/特殊地块。"""
    t = _synth_tables()
    reg = MechanicsRegistry.from_tables(t["character_table"], t["skill_table"], t["range_table"])
    assert reg.is_water_platform({"id": "trap_999_custom_canoe"}) is True
    assert reg.is_free_slot({"id": "trap_999_custom_canoe"}) == 0
    assert reg.infer_choose_facing({"id": "trap_998_custom_bomb"}, is_stage_token=True) is True
    bomb_spec = reg.lookup_unit("trap_998_custom_bomb")
    assert bomb_spec is not None
    assert bomb_spec.is_instant_consume is True

    # 未知活动地形泛化
    assert encode_special_tile("tile_event_lava_burn")[0] == 1.0
    assert encode_special_tile("tile_event_ice_floor")[1] == 1.0
    assert encode_special_tile("tile_rcm_special")[6] == 1.0

    # runes 解析
    r_info = parse_runes_and_blackboard(
        [
            {
                "key": "enemy_attribute_mul",
                "difficultyMask": "ALL",
                "blackboard": [{"key": "max_hp", "value": 1.3}],
            }
        ]
    )
    assert r_info["hp_mul"] == pytest.approx(1.3)


def test_stage_geometry_priors_must_pass_chokepoint_and_highland_coverage() -> None:
    """路径必经度、咽喉分数、高台覆盖度与 45 维张量必须准确且非零。"""
    t = _synth_tables()
    st = t["stages_by_id"]["main_02-01"]
    geom = compute_stage_geometry_priors(st, devices=st["passive_stage_devices"])
    assert geom.static_cells_37.shape == (35, V10_4_CELL_DIM)
    assert geom.static_cells_45.shape == (35, V11_CELL_DIM)
    # 中心直路 (2, 1..5) 必经且无可替代绕行，咽喉分应为 1.0
    for c in range(1, 6):
        assert geom.route_must_pass[2 * 7 + c] > 0.5
        assert geom.critical_chokepoint_score[2 * 7 + c] == pytest.approx(1.0)
    # 高台 (1, 3) 覆盖路 (2, 3) 应有正高台覆盖度
    assert geom.highland_coverage_prior[1 * 7 + 3] > 0.0
    assert geom.highland_coverage_prior[0] == 0.0

    cov4 = compute_range_route_coverage_4(
        {(0, 0), (0, 1), (0, 2)},
        rows=5,
        cols=7,
        route_must_pass=geom.route_must_pass,
        chokepoint_score=geom.critical_chokepoint_score,
        highland_coverage=geom.highland_coverage_prior,
        walkable_grid=geom.walkable_grid,
    )
    assert cov4.shape == (35, 4)
    assert float(cov4.max()) > 0.0


def test_client_vs_training_zero_drift_50_stages_x_12_loadouts(tmp_path: Path) -> None:
    """客户端编码器 vs 训练端对 50 关 × 12 名干员配置逐元素 max_abs_diff < 1e-5。"""
    from client.bootstrap.data_init import BootstrapConfig, initialize_public_game_data
    from client.perception_encoder import FrameToV11ContextEncoder, PublicGameDataBundle

    from ark_core.perception.hud import HudRecognizer

    t = _synth_tables()
    raw_dir = tmp_path / "raw_src"
    raw_dir.mkdir(parents=True)
    (raw_dir / "character_table.json").write_text(
        json.dumps(t["character_table"], ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "skill_table.json").write_text(
        json.dumps(t["skill_table"], ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "uniequip_table.json").write_text(
        json.dumps(t["uniequip_table"], ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "battle_equip_table.json").write_text(
        json.dumps(t["battle_equip_table"], ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "range_table.json").write_text(
        json.dumps(t["range_table"], ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "enemy_database.json").write_text(
        json.dumps(t["enemy_database"], ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "enemy_handbook_table.json").write_text(
        json.dumps(t["enemy_handbook_table"], ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "operators.jsonl").write_text("", encoding="utf-8")
    (raw_dir / "copilot.jsonl").write_text("", encoding="utf-8")

    # 构造 50 个不同尺寸与地形的关卡
    stages_by_id: dict[str, dict[str, Any]] = {}
    with (raw_dir / "stages.jsonl").open("w", encoding="utf-8") as sf:
        for i in range(50):
            sid = f"act99_stage_{i:02d}"
            rows = 5 + (i % 3)
            cols = 7 + (i % 4)
            g = []
            for r in range(rows):
                row_l = []
                for c in range(cols):
                    if r == 1 and c == 0:
                        row_l.append({"key": "tile_start", "h": "LOWLAND", "build": "NONE"})
                    elif r == 1 and c == cols - 1:
                        row_l.append({"key": "tile_end", "h": "LOWLAND", "build": "NONE"})
                    elif r == 2:
                        row_l.append({"key": "tile_wall", "h": "HIGHLAND", "build": "RANGED"})
                    else:
                        row_l.append({"key": "tile_road", "h": "LOWLAND", "build": "MELEE"})
                g.append(row_l)
            st_row = {
                "stage_id": sid,
                "code": f"T-{i}",
                "name": f"Test-{i}",
                "rows": rows,
                "cols": cols,
                "options": {
                    "characterLimit": 8,
                    "maxLifePoint": 3,
                    "initialCost": 10 + i % 5,
                    "maxCost": 99,
                },
                "grid": g,
                "routes": [
                    {
                        "mode": "WALK",
                        "start": [rows - 2, 0],
                        "end": [rows - 2, cols - 1],
                        "checkpoints": [],
                    }
                ],
                "spawns": [
                    {"t": 3.0, "wave": 0, "route": 0, "enemy_id": "enemy_test_armor", "count": 2}
                ],
            }
            stages_by_id[sid] = st_row
            sf.write(json.dumps(st_row, ensure_ascii=False) + "\n")

    np.savez_compressed(
        raw_dir / "text_sem_pack.npz",
        op_keys=np.asarray(
            ["char_test_sniper#s2#muniequip_002_s", "char_test_guard#s1#mnone"], dtype=np.str_
        ),
        op_emb=np.asarray([[0.25] * 64, [-0.125] * 64], dtype=np.float16),
        meta_json=np.asarray(json.dumps({"dim": 64})),
    )

    data_dir = tmp_path / "client_data"
    initialize_public_game_data(BootstrapConfig(data_dir=data_dir, local_source_dir=raw_dir))
    bundle = PublicGameDataBundle(data_dir)
    train_builder = UnifiedFeatureBuilder.from_official_dir(
        raw_dir,
        stages_jsonl=raw_dir / "stages.jsonl",
        text_pack_path=raw_dir / "text_sem_pack.npz",
    )

    # 12 名干员配置（含精 0/1/2、不同技能、不同模组 0/1/2、潜能/信赖）
    squad_12 = [
        RosterSlotRequest(
            "char_test_sniper",
            elite=0,
            level=25,
            skill_index=1,
            skill_level=1,
            module_id="",
            module_stage=0,
            trust=50,
            potential=1,
        ),
        RosterSlotRequest(
            "char_test_sniper",
            elite=1,
            level=60,
            skill_index=1,
            skill_level=1,
            module_id="",
            module_stage=0,
            trust=80,
            potential=2,
        ),
        RosterSlotRequest(
            "char_test_sniper",
            elite=2,
            level=90,
            skill_index=2,
            skill_level=1,
            module_id="uniequip_002_s",
            module_stage=1,
            trust=100,
            potential=3,
        ),
        RosterSlotRequest(
            "char_test_sniper",
            elite=2,
            level=90,
            skill_index=2,
            skill_level=1,
            module_id="uniequip_002_s",
            module_stage=2,
            trust=100,
            potential=4,
        ),
        RosterSlotRequest(
            "char_test_guard",
            elite=0,
            level=1,
            skill_index=1,
            skill_level=1,
            trust=100,
            potential=1,
        ),
        RosterSlotRequest(
            "char_test_sniper",
            elite=2,
            level=45,
            skill_index=1,
            skill_level=1,
            trust=100,
            potential=1,
        ),
        RosterSlotRequest(
            "char_test_sniper",
            elite=2,
            level=70,
            skill_index=2,
            skill_level=1,
            module_id="uniequip_002_s",
            module_stage=2,
            trust=100,
            potential=2,
        ),
        RosterSlotRequest(
            "char_test_guard", elite=0, level=1, skill_index=1, skill_level=1, trust=50, potential=1
        ),
        RosterSlotRequest(
            "char_test_sniper", elite=1, level=1, skill_index=1, skill_level=1, trust=0, potential=1
        ),
        RosterSlotRequest(
            "char_test_sniper",
            elite=2,
            level=1,
            skill_index=2,
            skill_level=1,
            trust=100,
            potential=1,
        ),
        RosterSlotRequest(
            "char_test_sniper",
            elite=2,
            level=90,
            skill_index=1,
            skill_level=1,
            module_id="uniequip_002_s",
            module_stage=1,
            trust=100,
            potential=3,
        ),
        RosterSlotRequest(
            "char_test_guard",
            elite=0,
            level=1,
            skill_index=1,
            skill_level=1,
            trust=100,
            potential=1,
        ),
    ]
    squad_dicts = [
        {
            "char_id": r.char_id,
            "elite": r.elite,
            "level": r.level,
            "skill_index": r.skill_index,
            "skill_level": r.skill_level,
            "module_id": r.module_id,
            "module_stage": r.module_stage,
            "trust": r.trust,
            "potential": r.potential,
        }
        for r in squad_12
    ]

    # 空黑帧以隔离静态+公共动态张量比对
    f0 = np.full((720, 1280, 3), 80, dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(f0), in_battle=True, cost=15, life=3)
    shared_keys = (
        "cells",
        "state",
        "roster",
        "roster_loadout",
        "roster_range_id",
        "roster_skill_range_id",
        "roster_combat_flags",
        "roster_mech_matchup",
        "range_route_cov",
        "cell_mech_extras",
        "v8_stage_vec",
        "v9_stage_vec",
        "pair",
        "legal",
    )

    for i in range(50):
        sid = f"act99_stage_{i:02d}"
        enc = FrameToV11ContextEncoder(
            stage_code=sid,
            data_bundle=bundle,
            squad=squad_dicts,
            compat_mode="v11",
        )
        c_out = enc(
            f0, hud, {"in_battle": True, "costs": 15.0, "life": 3.0, "remaining_slots": 8.0}
        )
        t_out = train_builder.build_frame_tensors(
            stage_id=sid,
            roster_requests=squad_12,
            dynamic_raw={"in_battle": True, "costs": 15.0, "life": 3.0, "remaining_slots": 8.0},
            squad_size=12,
            output_format="v11",
        )
        assert c_out.state_tensors["cells"].shape[-1] == V11_CELL_DIM
        assert c_out.state_tensors["roster"].shape[-1] == V11_ROSTER_DIM
        assert c_out.state_tensors["roster_loadout"].shape[-1] == V11_LOADOUT_DIM
        assert c_out.state_tensors["state"].shape[-1] == STATE36_COMPACT_DIM
        assert c_out.state_tensors["cell_mech_extras"].shape[-1] == V11_CELL_MECH_DIM
        assert c_out.state_tensors["roster_mech_matchup"].shape[-1] == V11_ROSTER_MECH_MATCHUP_DIM

        for k in shared_keys:
            diff = float(
                np.max(
                    np.abs(c_out.state_tensors[k].astype(np.float32) - t_out[k].astype(np.float32))
                )
            )
            assert diff < 1e-5, f"stage={sid}, key={k}, max_abs_diff={diff}"

        # 同时核验 to_v10_4_compat 维度精确性
        v10_c = UnifiedFeatureBuilder.to_v10_4_compat(t_out)
        assert v10_c["cells"].shape[-1] == V10_4_CELL_DIM
        assert v10_c["roster"].shape[-1] == V10_4_ROSTER_DIM
        assert v10_c["roster_loadout"].shape[-1] == V10_4_LOADOUT_DIM
        assert v10_c["state"].shape[-1] == 36


def test_real_official_tables_and_m1_artifacts_if_available() -> None:
    """若本机存在官方解包表与 M1 产物，核验全量干员/装置/关卡零报错及关键关非零先验。"""
    excel_raw = os.environ.get("ARK_OFFICIAL_EXCEL_DIR", "").strip()
    art_raw = os.environ.get("ARK_M1_ARTIFACTS_DIR", "").strip()
    if not excel_raw or not Path(excel_raw).is_dir():
        pytest.skip("未配置 ARK_OFFICIAL_EXCEL_DIR，跳过真实全量表核验")

    excel_dir = Path(excel_raw)
    art_dir = Path(art_raw) if art_raw else None
    tp_path = (
        (art_dir / "text_sem_pack.npz")
        if art_dir and (art_dir / "text_sem_pack.npz").is_file()
        else None
    )
    cp_path = (
        (art_dir / "m1_contrastive_pack.npz")
        if art_dir and (art_dir / "m1_contrastive_pack.npz").is_file()
        else None
    )
    st_jsonl = (
        (art_dir / "stages_enriched.jsonl")
        if art_dir and (art_dir / "stages_enriched.jsonl").is_file()
        else None
    )

    if tp_path is not None:
        assert tp_path.stat().st_size <= 4 * 1024 * 1024
        tp = TextSemPack.load(tp_path)
        assert tp.is_loaded
    if cp_path is not None:
        cp = ContrastiveSubPack.load(cp_path)
        assert cp.is_loaded

    builder = UnifiedFeatureBuilder.from_official_dir(
        excel_dir,
        stages_jsonl=st_jsonl,
        text_pack_path=tp_path,
        contrastive_pack_path=cp_path,
    )
    # 1. 全量玩家干员 + 装置零报错
    assert len(builder.playable_char_ids) >= 460
    assert len(builder.mechanics_registry.specs_by_id) >= 900
    for cid in builder.playable_char_ids:
        v = builder.get_operator_v11_vectors(RosterSlotRequest(char_id=cid, skill_index=1))
        assert v["roster_269"].shape == (V11_ROSTER_DIM,)
        assert v["loadout_368"].shape == (V11_LOADOUT_DIM,)
        assert np.isfinite(v["loadout_368"]).all()

    # 2. 全量关卡零报错及关键难关先验非零
    if st_jsonl is not None:
        assert len(builder.stages_by_id) >= 2305
        for sid in (
            "main_07-16",
            "main_16-15",
            "easy_14-16",
            "main_14-16",
            "tough_14-16",
            "act16side_08",
        ):
            geom = builder.get_stage_geometry(sid)
            assert geom is not None, f"缺少关键关卡 {sid}"
            assert float(geom.route_must_pass.max()) > 0.0
            assert float(geom.highland_coverage_prior.max()) > 0.0
            t11 = builder.build_frame_tensors(
                stage_id=sid,
                roster_requests=[RosterSlotRequest(char_id="char_002_amiya", skill_index=1)],
                output_format="v11",
            )
            assert float(np.abs(t11["cell_mech_extras"]).sum()) > 0.0
            assert float(np.abs(t11["range_route_cov"]).sum()) > 0.0


def test_regression_attack_atk_scale_priority_and_positive_bat_formula() -> None:
    """回归：黑板含 attack@atk_scale 与附伤 atk_scale 时不得误取附伤倍率；
    攻击间隔缩短(0.33)不得按 1+0.33 变慢。
    """
    char_table = {
        "char_mlynar_syn": {
            "name": "合成解放者",
            "profession": "WARRIOR",
            "subProfessionId": "librator",
            "position": "MELEE",
            "rarity": "TIER_6",
            "phases": [
                {
                    "rangeId": "1-1",
                    "attributesKeyFrames": [
                        {
                            "level": 90,
                            "data": {
                                "maxHp": 4000,
                                "atk": 400,
                                "def": 500,
                                "magicResistance": 15.0,
                                "cost": 12,
                                "blockCnt": 3,
                                "baseAttackTime": 1.2,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        }
                    ],
                }
            ],
            "skills": [{"skillId": "sk_mlynar_syn"}],
        },
        "char_cerber_syn": {
            "name": "合成刻俄柏",
            "profession": "CASTER",
            "subProfessionId": "corecaster",
            "position": "RANGED",
            "rarity": "TIER_6",
            "phases": [
                {
                    "rangeId": "3-1",
                    "attributesKeyFrames": [
                        {
                            "level": 90,
                            "data": {
                                "maxHp": 1500,
                                "atk": 700,
                                "def": 120,
                                "magicResistance": 20.0,
                                "cost": 21,
                                "blockCnt": 1,
                                "baseAttackTime": 1.6,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        }
                    ],
                }
            ],
            "skills": [{"skillId": "sk_cerber_syn"}],
        },
    }
    skill_table = {
        "sk_mlynar_syn": {
            "levels": [
                {
                    "name": "未照耀的荣光",
                    "description": "攻击造成相当于180%攻击力的物理伤害，额外附带12%真实伤害",
                    "skillType": "MANUAL",
                    "duration": 28.0,
                    "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 42, "initSp": 20},
                    "blackboard": [
                        {"key": "attack@atk_scale", "value": 1.8},
                        {"key": "atk_scale", "value": 0.12},
                        {"key": "trait_up", "value": 2.0},
                    ],
                }
            ]
        },
        "sk_cerber_syn": {
            "levels": [
                {
                    "name": "很热的刀",
                    "description": "攻击间隔超大幅度缩短，优先攻击防御力最高的目标",
                    "skillType": "MANUAL",
                    "duration": 40.0,
                    "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 40, "initSp": 20},
                    "blackboard": [{"key": "base_attack_time", "value": 0.33}],
                }
            ]
        },
    }
    r_mlynar = compute_operator_loadout_stats(
        "char_mlynar_syn",
        elite=0,
        level=90,
        skill_index=1,
        skill_level=1,
        character_table=char_table,
        skill_table=skill_table,
    )
    assert r_mlynar.skill_dph >= 400.0 * 1.8 - 1e-3, (
        f"应优先采纳 attack@atk_scale=1.8，而非附伤 atk_scale=0.12"
        f"（当前 skill_dph={r_mlynar.skill_dph}）"
    )

    r_cerber = compute_operator_loadout_stats(
        "char_cerber_syn",
        elite=0,
        level=90,
        skill_index=1,
        skill_level=1,
        character_table=char_table,
        skill_table=skill_table,
    )
    assert r_cerber.skill_interval < r_cerber.base_interval, (
        f"攻击间隔缩短技能的 skill_interval({r_cerber.skill_interval:.3f}) "
        f"必须小于常态({r_cerber.base_interval:.3f})"
    )


def test_regression_special_tile_dpsea_fbd_and_cooperate_end() -> None:
    """回归：深海后缀 dpsea、禁格后缀 _fbd 与协同蓝门 tile_end_cooperate 不得退化为全零。"""
    vec_dpsea = encode_special_tile("tile_codpsea")
    assert vec_dpsea[4] == 1.0, f"tile_codpsea 应命中 pit_water 通道，实际为 {vec_dpsea}"
    vec_fbd = encode_special_tile("tile_cnvfuse_fbd")
    assert vec_fbd[7] == 1.0, f"tile_cnvfuse_fbd 应命中 forbid_override 通道，实际为 {vec_fbd}"

    geom = compute_stage_geometry_priors(
        {
            "stage_id": "act_coop_test",
            "rows": 3,
            "cols": 3,
            "grid": [
                [
                    {"key": "tile_start_cooperate", "h": "LOWLAND", "build": "NONE"},
                    {"key": "tile_road", "h": "LOWLAND", "build": "MELEE"},
                    {"key": "tile_end_cooperate", "h": "LOWLAND", "build": "NONE"},
                ]
                for _ in range(3)
            ],
        }
    )
    assert float(geom.static_cells_37[:, 6].sum()) > 0.0, "tile_end_cooperate 应被识别为蓝门终点"


def test_runes_difficulty_easy_vs_normal_and_positive_bat_add_and_trait_up() -> None:
    """补充校验：EASY 友方强化不污染 NORMAL、initial_cost 兼容 value、正值增大 BAT 与 trait_up。"""
    from ark_core.features.mechanics_registry import (
        get_compat_token_sets,
        parse_runes_and_blackboard,
    )

    assert "trap_043_dupilr" in get_compat_token_sets()["FREE_SLOT_TOKEN_IDS"]

    sample_runes = [
        {
            "difficultyMask": "EASY",
            "key": "char_attribute_mul",
            "blackboard": [{"key": "atk", "value": 2.0}, {"key": "max_hp", "value": 2.0}],
        },
        {
            "difficultyMask": "EASY",
            "key": "global_initial_cost_add",
            "blackboard": [{"key": "value", "value": 20.0}],
        },
        {
            "difficultyMask": "EASY",
            "key": "char_respawntime_mul",
            "blackboard": [{"key": "scale", "value": 0.5}],
        },
    ]
    r_norm = parse_runes_and_blackboard(sample_runes, is_challenge=False, difficulty="NORMAL")
    assert r_norm["init_cost_delta"] == 0.0
    assert r_norm["ally_penalty"] == 0.0
    assert r_norm["rune_keys"] == ()

    r_easy = parse_runes_and_blackboard(sample_runes, is_challenge=False, difficulty="EASY")
    assert r_easy["init_cost_delta"] == 20.0
    assert r_easy["ally_penalty"] == 0.0
    assert len(r_easy["rune_keys"]) == 3

    # 维什戴尔类加法增大 BAT（2.1 + 2.9 = 5.0）与 attack@atk_scale_3 识别、解放者 trait_up
    ct = {
        "char_wis_syn": {
            "name": "维什戴尔合成",
            "profession": "SNIPER",
            "subProfessionId": "bombarder",
            "position": "RANGED",
            "rarity": "TIER_6",
            "phases": [
                {
                    "rangeId": "3-1",
                    "attributesKeyFrames": [
                        {
                            "level": 90,
                            "data": {
                                "maxHp": 1800,
                                "atk": 900,
                                "def": 150,
                                "magicResistance": 0,
                                "cost": 25,
                                "blockCnt": 1,
                                "baseAttackTime": 2.1,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        }
                    ],
                }
            ],
            "skills": [{"skillId": "sk_wis_syn"}],
        },
        "char_lib_syn": {
            "name": "解放者合成",
            "profession": "WARRIOR",
            "subProfessionId": "librator",
            "position": "MELEE",
            "rarity": "TIER_6",
            "trait": {
                "candidates": [
                    {
                        "unlockCondition": {"phase": "PHASE_0", "level": 1},
                        "blackboard": [
                            {"key": "atk", "value": 2.0},
                            {"key": "max_stack_cnt", "value": 40.0},
                        ],
                    }
                ]
            },
            "phases": [
                {
                    "rangeId": "1-1",
                    "attributesKeyFrames": [
                        {
                            "level": 90,
                            "data": {
                                "maxHp": 3000,
                                "atk": 385,
                                "def": 450,
                                "magicResistance": 15,
                                "cost": 12,
                                "blockCnt": 0,
                                "baseAttackTime": 1.2,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        }
                    ],
                }
            ],
            "skills": [{"skillId": "sk_lib_syn"}],
        },
    }
    st = {
        "sk_wis_syn": {
            "levels": [
                {
                    "name": "爆裂黎明",
                    "description": "攻击间隔大幅增大，攻击时攻击力提升至220%",
                    "skillType": "MANUAL",
                    "duration": 20.0,
                    "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 45, "initSp": 25},
                    "blackboard": [
                        {"key": "atk", "value": 1.8},
                        {"key": "base_attack_time", "value": 2.9},
                        {"key": "attack@atk_scale_3", "value": 2.2},
                    ],
                }
            ]
        },
        "sk_lib_syn": {
            "levels": [
                {
                    "name": "未照耀的荣光",
                    "description": "特性提升至2倍，攻击造成180%物理伤害",
                    "skillType": "MANUAL",
                    "duration": 28.0,
                    "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 42, "initSp": 20},
                    "blackboard": [
                        {"key": "attack@atk_scale", "value": 1.8},
                        {"key": "atk_scale", "value": 0.12},
                        {"key": "trait_up", "value": 2.0},
                    ],
                }
            ]
        },
    }
    rw = compute_operator_loadout_stats(
        "char_wis_syn",
        elite=0,
        level=90,
        skill_index=1,
        skill_level=1,
        character_table=ct,
        skill_table=st,
    )
    assert abs(rw.skill_interval - 5.0) < 1e-4
    assert abs(rw.atk_scale - 2.2) < 1e-4
    rl = compute_operator_loadout_stats(
        "char_lib_syn",
        elite=0,
        level=90,
        skill_index=1,
        skill_level=1,
        character_table=ct,
        skill_table=st,
    )
    assert abs(rl.skill_dph - (385.0 * (1.0 + 4.0) * 1.8)) < 1e-2


def test_regression_medic_shorten_with_heal_wording_bat() -> None:
    """回归：医疗技能描述同时含『缩短』与『治疗』（如桑葚 S2）时，必须按乘区缩短而非加区变慢。"""
    ct = {
        "char_mberry_syn": {
            "name": "合成桑葚",
            "profession": "MEDIC",
            "subProfessionId": "wandermedic",
            "position": "RANGED",
            "rarity": "TIER_5",
            "phases": [
                {
                    "rangeId": "3-1",
                    "attributesKeyFrames": [
                        {
                            "level": 80,
                            "data": {
                                "maxHp": 1600,
                                "atk": 450,
                                "def": 140,
                                "magicResistance": 10.0,
                                "cost": 16,
                                "blockCnt": 1,
                                "baseAttackTime": 2.85,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            },
                        }
                    ],
                }
            ],
            "skills": [{"skillId": "sk_mberry_syn"}],
        }
    }
    st = {
        "sk_mberry_syn": {
            "levels": [
                {
                    "name": "安全区域",
                    "description": "攻击间隔大幅度缩短并优先治疗元素损伤最严重的目标",
                    "skillType": "MANUAL",
                    "duration": 25.0,
                    "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 35, "initSp": 20},
                    "blackboard": [{"key": "base_attack_time", "value": 0.26}],
                }
            ]
        }
    }
    res = compute_operator_loadout_stats(
        "char_mberry_syn",
        elite=0,
        level=80,
        skill_index=1,
        skill_level=1,
        character_table=ct,
        skill_table=st,
    )
    assert res.skill_interval < res.base_interval, (
        f"医疗攻速缩短技能被『治疗』关键词误判为加区延长："
        f"skill_interval={res.skill_interval:.3f} >= base_interval={res.base_interval:.3f}"
    )
    assert abs(res.skill_interval - 2.85 * 0.26) < 1e-4


def test_v11_slot_dyn_hand_cost_cooling_and_dyn_state_channels() -> None:
    """核验 V11 slot_dyn 8 维手牌费用/可部署/冷却通道与 dyn_state[9,11]。"""
    tables = _synth_tables()
    builder = UnifiedFeatureBuilder(**tables)
    squad = [
        RosterSlotRequest("char_test_sniper", elite=2, level=90, skill_index=2, skill_level=1),
        RosterSlotRequest("char_test_guard", elite=0, level=1, skill_index=1, skill_level=1),
    ]

    # 1. 显式传入 deployed + hand（含实时涨价 cost 与 cooling）
    out = builder.build_frame_tensors(
        stage_id="main_02-01",
        roster_requests=squad,
        dynamic_raw={
            "costs": 15.0,
            "life": 3.0,
            "remaining_slots": 7.0,
            "deployed": [
                {"slot_index": 0, "row": 1, "col": 2, "direction": "RIGHT", "skill_ready": True}
            ],
            "hand": [
                {"id": "char_test_guard", "cost": 18.0, "cooling": False, "available": True},
            ],
        },
        squad_size=4,
        output_format="v11",
    )
    sd = out["slot_dyn"][0]
    ds = out["dyn_state"][0]
    # 槽 0 在场且技能就绪：保持 [0,1,6]=1，其余手牌位=0
    assert sd[0, 0] == pytest.approx(1.0)
    assert sd[0, 1] == pytest.approx(1.0)
    assert sd[0, 6] == pytest.approx(1.0)
    assert sd[0, 7] == pytest.approx(0.0)
    # 槽 1 在手牌、费 18 > 当前 15 -> 买不起、gap=-3/30=-0.1、in_hand=1
    assert sd[1, 0] == pytest.approx(0.0)
    assert sd[1, 2] == pytest.approx(0.0)
    assert sd[1, 3] == pytest.approx(18.0 / 40.0, abs=1e-5)
    assert sd[1, 4] == pytest.approx(0.0)
    assert sd[1, 5] == pytest.approx(-3.0 / 30.0, abs=1e-5)
    assert sd[1, 7] == pytest.approx(1.0)
    assert ds[9] == pytest.approx(0.0)  # 0 人够费
    assert ds[11] == pytest.approx(1.0 / 8.0, abs=1e-5)  # 1 人技能就绪

    # 2. 费用涨到 24 且手牌可部署 -> affordable=1, gap=+6/30=0.2, dyn_state[9]=1/8
    out_hi = builder.build_frame_tensors(
        stage_id="main_02-01",
        roster_requests=squad,
        dynamic_raw={
            "costs": 24.0,
            "deployed": [{"slot_index": 0, "row": 1, "col": 2, "direction": "RIGHT"}],
            "hand": [
                {"id": "char_test_guard", "cost": 18.0, "cooling": False, "available": True},
            ],
        },
        squad_size=4,
        output_format="v11",
    )
    assert out_hi["slot_dyn"][0, 1, 4] == pytest.approx(1.0)
    assert out_hi["slot_dyn"][0, 1, 5] == pytest.approx(6.0 / 30.0, abs=1e-5)
    assert out_hi["dyn_state"][0, 9] == pytest.approx(1.0 / 8.0, abs=1e-5)

    # 3. 冷却中手牌 -> cooling=1, affordable=0, gap=0, in_hand=1
    out_cd = builder.build_frame_tensors(
        stage_id="main_02-01",
        roster_requests=squad,
        dynamic_raw={
            "costs": 40.0,
            "hand": [
                {"id": "char_test_guard", "cost": 18.0, "cooling": True, "available": False},
            ],
        },
        squad_size=4,
        output_format="v11",
    )
    assert out_cd["slot_dyn"][0, 1, 2] == pytest.approx(1.0)
    assert out_cd["slot_dyn"][0, 1, 4] == pytest.approx(0.0)
    assert out_cd["slot_dyn"][0, 1, 5] == pytest.approx(0.0)
    assert out_cd["slot_dyn"][0, 1, 7] == pytest.approx(1.0)
    assert out_cd["dyn_state"][0, 9] == pytest.approx(0.0)

    # 4. 不传 hand 但有 costs 时，自动按静态基础费用推导（sniper 14, guard 12）
    out_fb = builder.build_frame_tensors(
        stage_id="main_02-01",
        roster_requests=squad,
        dynamic_raw={"costs": 13.0, "deployed": []},
        squad_size=4,
        output_format="v11",
    )
    assert out_fb["slot_dyn"][0, 0, 4] == pytest.approx(0.0)  # cost 14 > 13
    assert out_fb["slot_dyn"][0, 1, 4] == pytest.approx(1.0)  # cost 12 <= 13
    assert out_fb["slot_dyn"][0, 0, 7] == pytest.approx(1.0)
    assert out_fb["slot_dyn"][0, 1, 7] == pytest.approx(1.0)
    assert out_fb["dyn_state"][0, 9] == pytest.approx(1.0 / 8.0, abs=1e-5)

    # 5. 纯静态构帧（无 hand 无 costs）保持全零兼容
    out_st = builder.build_frame_tensors(
        stage_id="main_02-01",
        roster_requests=squad,
        dynamic_raw={"deployed": []},
        squad_size=4,
        output_format="v11",
    )
    assert float(np.abs(out_st["slot_dyn"]).sum()) == 0.0


def test_v11_operator_pair_10_pure_enemy_route_and_block_prior() -> None:
    """核验 pair[0..9] 严格只计敌方路线（零高台污染）并精确写入地面阻挡与 target_slot。"""
    tables = _synth_tables()
    # 新增一个常规 2 阻挡近卫与 1-1 前向射程测试阻挡与防空墙
    tables["character_table"]["char_test_defender"] = {
        "name": "测试重装",
        "profession": "TANK",
        "subProfessionId": "protector",
        "position": "MELEE",
        "rarity": "TIER_5",
        "phases": [
            {
                "rangeId": "1-1",
                "attributesKeyFrames": [
                    {
                        "level": 1,
                        "data": {
                            "maxHp": 3000,
                            "atk": 450,
                            "def": 700,
                            "magicResistance": 0.0,
                            "cost": 18,
                            "blockCnt": 3,
                            "baseAttackTime": 1.2,
                            "attackSpeed": 100.0,
                            "respawnTime": 70,
                        },
                    }
                ],
            }
        ],
        "skills": [],
    }
    builder = UnifiedFeatureBuilder(**tables)
    geom = builder.get_stage_geometry("main_02-01")
    assert geom is not None
    assert geom.walking_grid is not None and geom.traffic_grid is not None

    # 1. 高台格 (1, 3) 射程仅朝前 1 格 [(0, 1)]：朝 DOWN(1) 命中路线 (2, 3)，
    #    朝 RIGHT(0)/LEFT(2) 仅覆盖相邻高台 (1,4)/(1,2)，必须严格为 0.0（零高台杂讯污染）
    p_1step = compute_operator_pair_features_10(
        [(0, 1)],
        rows=geom.rows,
        cols=geom.cols,
        build_grid=geom.build_grid,
        walking_grid=geom.walking_grid,
        traffic_grid=geom.traffic_grid,
        position="RANGED",
        op_blocks=False,
    )
    idx_hl = 1 * geom.cols + 3
    assert p_1step[idx_hl, 0] == 0.0
    assert p_1step[idx_hl, 1] == 0.0 and p_1step[idx_hl, 5] == 0.0  # RIGHT -> 高台(1,4) 无敌人
    assert p_1step[idx_hl, 2] > 0.0 and p_1step[idx_hl, 6] > 0.0  # DOWN  -> 路线(2,3) 命中
    assert p_1step[idx_hl, 3] == 0.0 and p_1step[idx_hl, 7] == 0.0  # LEFT  -> 高台(1,2) 无敌人
    assert p_1step[idx_hl, 4] == 0.0 and p_1step[idx_hl, 8] == 0.0  # UP    -> 禁区(0,3) 无敌人
    assert p_1step[idx_hl, 9] == 1.0

    # 2. 地面阻挡位：常规重装在路线格 (2,3) 为 1.0，高台/禁区为 0.0；解放者 (blockCnt=0) 全图 0.0
    squad = [
        RosterSlotRequest("char_test_sniper", elite=2, level=90, skill_index=2, skill_level=1),
        RosterSlotRequest("char_test_guard", elite=0, level=1, skill_index=1, skill_level=1),
        RosterSlotRequest("char_test_defender", elite=0, level=1, skill_index=1, skill_level=1),
    ]
    out_sniper = builder.build_frame_tensors(
        stage_id="main_02-01", roster_requests=squad, squad_size=4, target_slot=0
    )
    out_guard = builder.build_frame_tensors(
        stage_id="main_02-01", roster_requests=squad, squad_size=4, target_slot=1
    )
    out_def = builder.build_frame_tensors(
        stage_id="main_02-01", roster_requests=squad, squad_size=4, target_slot=2
    )
    idx_road = 2 * geom.cols + 3
    assert out_sniper["pair"][0, idx_road, 0] == 0.0
    assert out_guard["pair"][0, idx_road, 0] == 0.0
    assert out_def["pair"][0, idx_road, 0] == 1.0
    assert out_def["pair"][0, idx_hl, 0] == 0.0
    # 确认 target_slot 切换确实刷新了 pair（重装 1-1 与狙击 3-3 射程覆盖不同）
    assert not np.allclose(out_sniper["pair"], out_def["pair"])


def test_from_official_dir_auto_discovers_levels_enemy_database(tmp_path: Path) -> None:
    """核验 excel_dir 缺少 enemy_database.json 时自动回退 levels/enemydata/ 唤醒敌情。"""
    tables = _synth_tables()
    ex_dir = tmp_path / "data" / "excel"
    ed_dir = tmp_path / "data" / "levels" / "enemydata"
    ex_dir.mkdir(parents=True)
    ed_dir.mkdir(parents=True)

    (ex_dir / "character_table.json").write_text(
        json.dumps(tables["character_table"], ensure_ascii=False), encoding="utf-8"
    )
    (ex_dir / "skill_table.json").write_text(
        json.dumps(tables["skill_table"], ensure_ascii=False), encoding="utf-8"
    )
    (ex_dir / "uniequip_table.json").write_text(
        json.dumps(tables["uniequip_table"], ensure_ascii=False), encoding="utf-8"
    )
    (ex_dir / "battle_equip_table.json").write_text(
        json.dumps(tables["battle_equip_table"], ensure_ascii=False), encoding="utf-8"
    )
    (ex_dir / "range_table.json").write_text(
        json.dumps(tables["range_table"], ensure_ascii=False), encoding="utf-8"
    )
    (ex_dir / "enemy_handbook_table.json").write_text(
        json.dumps(tables["enemy_handbook_table"], ensure_ascii=False), encoding="utf-8"
    )
    (ed_dir / "enemy_database.json").write_text(
        json.dumps(tables["enemy_database"], ensure_ascii=False), encoding="utf-8"
    )
    stages_p = tmp_path / "stages_enriched.jsonl"
    stages_p.write_text(
        json.dumps(tables["stages_by_id"]["main_02-01"], ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    ub = UnifiedFeatureBuilder.from_official_dir(ex_dir, stages_jsonl=stages_p)
    assert "enemy_test_armor" in ub.enemy_base_by_id
    out = ub.build_frame_tensors(
        stage_id="main_02-01",
        roster_requests=[RosterSlotRequest("char_test_sniper", elite=2, level=90)],
        output_format="v11",
    )
    # 精英怪路线通道 cells[:, 32] 与 v8_stage_vec 必须精确非零
    assert float(out["cells"][0, :, 32].max()) > 0.0
    assert float(np.abs(out["v8_stage_vec"]).sum()) > 0.0
    assert float(np.abs(out["v9_stage_vec"]).sum()) > 0.0




