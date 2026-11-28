"""featvec 单测：敌人高阶继承、干员配置与模组/范围编码。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ark_core.datapipe.featvec import build_featvec
from ark_core.datapipe.sources import DataConfig, ResolvedSources


def _write_json(path: Path, obj: object) -> Path:
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


def _synth_featvec_inputs(tmp_path: Path) -> tuple[DataConfig, ResolvedSources]:
    char_table = {
        "char_syn_op": {
            "name": "合成干员",
            "profession": "SNIPER",
            "subProfessionId": "fastshot",
            "position": "RANGED",
            "rarity": "TIER_6",
            "phases": [
                {
                    "rangeId": "3-3",
                    "attributesKeyFrames": [
                        {
                            "data": {
                                "maxHp": 1500,
                                "atk": 600,
                                "def": 150,
                                "magicResistance": 0.0,
                                "cost": 14,
                                "blockCnt": 1,
                                "baseAttackTime": 1.0,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            }
                        }
                    ],
                }
            ],
            "skills": [
                {"skillId": "sk_syn_1"},
                {"skillId": "sk_syn_2"},
            ],
        },
        "char_syn_nomod": {
            "name": "无模组干员",
            "profession": "PIONEER",
            "subProfessionId": "pioneer",
            "position": "MELEE",
            "rarity": "TIER_4",
            "phases": [
                {
                    "rangeId": "1-1",
                    "attributesKeyFrames": [
                        {
                            "data": {
                                "maxHp": 1800,
                                "atk": 450,
                                "def": 300,
                                "magicResistance": 0.0,
                                "cost": 10,
                                "blockCnt": 2,
                                "baseAttackTime": 1.05,
                                "attackSpeed": 100.0,
                                "respawnTime": 70,
                            }
                        }
                    ],
                }
            ],
            "skills": [{"skillId": "sk_syn_1"}],
        },
    }
    skill_table = {
        "sk_syn_1": {"levels": [{"name": "强力击", "description": "下次攻击造成物理伤害"}]},
        "sk_syn_2": {
            "levels": [
                {"name": "阻滞射击", "description": "攻击力提升并使目标眩晕", "rangeId": "x-5"}
            ]
        },
    }
    uniequip_table = {
        "charEquip": {
            "char_syn_op": ["uniequip_001_syn", "uniequip_002_syn"],
            "char_syn_nomod": ["uniequip_001_nomod"],
        },
        "equipDict": {
            "uniequip_001_syn": {"typeName1": "ORIGINAL"},
            "uniequip_002_syn": {"typeName1": "MAR"},
            "uniequip_001_nomod": {"typeName1": "ORIGINAL"},
        },
    }
    battle_equip_table = {
        "uniequip_002_syn": {
            "phases": [
                {
                    "equipLevel": 1,
                    "attributeBlackboard": [{"key": "atk", "value": 40.0}],
                    "parts": [],
                },
                {
                    "equipLevel": 2,
                    "attributeBlackboard": [
                        {"key": "atk", "value": 80.0},
                        {"key": "max_hp", "value": 300.0},
                    ],
                    "parts": [
                        {
                            "overrideTraitDataBundle": {
                                "candidates": [{"rangeId": "x-5"}],
                            }
                        }
                    ],
                },
            ]
        }
    }
    range_table = {
        "1-1": {"id": "1-1", "grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}]},
        "3-3": {
            "id": "3-3",
            "grids": [
                {"row": 0, "col": 0},
                {"row": 0, "col": 1},
                {"row": 0, "col": 2},
                {"row": 0, "col": 3},
            ],
        },
        "x-5": {
            "id": "x-5",
            "grids": [
                {"row": 0, "col": 0},
                {"row": 0, "col": 1},
                {"row": 1, "col": 1},
                {"row": -1, "col": 1},
                {"row": 0, "col": 4},
            ],
        },
    }
    enemy_database = {
        "enemies": [
            {
                "Key": "enemy_syn_drone",
                "Value": [
                    {
                        "level": 0,
                        "enemyData": {
                            "name": {"m_defined": True, "m_value": "合成无人机"},
                            "levelType": {"m_defined": True, "m_value": "ELITE"},
                            "motion": {"m_defined": True, "m_value": "FLY"},
                            "applyWay": {"m_defined": True, "m_value": "RANGED"},
                            "lifePointReduce": {"m_defined": True, "m_value": 2},
                            "rangeRadius": {"m_defined": True, "m_value": 2.0},
                            "notCountInTotal": {"m_defined": True, "m_value": False},
                            "enemyTags": {"m_defined": True, "m_value": ["drone"]},
                            "attributes": {
                                "maxHp": {"m_defined": True, "m_value": 4000},
                                "atk": {"m_defined": True, "m_value": 300},
                                "def": {"m_defined": True, "m_value": 150},
                                "magicResistance": {"m_defined": True, "m_value": 20.0},
                                "moveSpeed": {"m_defined": True, "m_value": 1.2},
                                "attackSpeed": {"m_defined": True, "m_value": 100.0},
                                "baseAttackTime": {"m_defined": True, "m_value": 2.0},
                                "massLevel": {"m_defined": True, "m_value": 1},
                            },
                        },
                    },
                    {
                        "level": 1,
                        "enemyData": {
                            # 模拟官方数据高阶变体：未变更字段 m_defined=False 且为归零默认值
                            "name": {"m_defined": False, "m_value": None},
                            "levelType": {"m_defined": False, "m_value": "NORMAL"},
                            "motion": {"m_defined": False, "m_value": "WALK"},
                            "applyWay": {"m_defined": False, "m_value": "NONE"},
                            "lifePointReduce": {"m_defined": False, "m_value": 0},
                            "rangeRadius": {"m_defined": False, "m_value": 0.0},
                            "notCountInTotal": {"m_defined": False, "m_value": False},
                            "enemyTags": {"m_defined": False, "m_value": None},
                            "attributes": {
                                "maxHp": {"m_defined": True, "m_value": 8000},
                                "atk": {"m_defined": False, "m_value": 0},
                                "def": {"m_defined": False, "m_value": 0},
                                "magicResistance": {"m_defined": False, "m_value": 0.0},
                                "moveSpeed": {"m_defined": False, "m_value": 0.0},
                                "attackSpeed": {"m_defined": False, "m_value": 0.0},
                                "baseAttackTime": {"m_defined": False, "m_value": 0.0},
                                "massLevel": {"m_defined": False, "m_value": 0},
                            },
                        },
                    },
                ],
            }
        ]
    }

    paths = {
        "character_table": _write_json(tmp_path / "character_table.json", char_table),
        "skill_table": _write_json(tmp_path / "skill_table.json", skill_table),
        "uniequip_table": _write_json(tmp_path / "uniequip_table.json", uniequip_table),
        "battle_equip_table": _write_json(tmp_path / "battle_equip_table.json", battle_equip_table),
        "enemy_database": _write_json(tmp_path / "enemy_database.json", enemy_database),
        "range_table": _write_json(tmp_path / "range_table.json", range_table),
    }
    cfg = DataConfig(
        config_path=tmp_path / "data.yaml",
        data_version="syn-0.2",
        data_root=tmp_path,
        sources={"range_table": str(paths["range_table"])},
        optional_sources=frozenset(),
        outputs={
            "featvec_operators_parquet": "featvec_operators.parquet",
            "featvec_operator_loadouts_parquet": "featvec_operator_loadouts.parquet",
            "featvec_enemies_parquet": "featvec_enemies.parquet",
            "featvec_schema_json": "featvec_schema.json",
        },
        featvec={
            "op_stat_scales": {"maxHp": 1000.0, "atk": 500.0, "def": 100.0, "rarityTier": 6.0},
            "enemy_stat_scales": {"maxHp": 1000.0, "atk": 100.0, "def": 100.0, "moveSpeed": 1.0},
            "skill_keywords": ["攻击", "眩晕"],
        },
        episodes={},
        raw={},
    )
    resolved = ResolvedSources(config=cfg, paths=paths, missing={}, out_dir=tmp_path)
    return cfg, resolved


def test_enemy_level_gt0_inherits_m_defined_false_and_preserves_fly(tmp_path: Path) -> None:
    """高阶敌人 level>0 对 m_defined==False 必须继承前序 level，不可归零或丢失 FLY。"""
    cfg, resolved = _synth_featvec_inputs(tmp_path)
    res = build_featvec(cfg, resolved, tmp_path)

    rows = pq.read_table(res.enemy_out).to_pylist()
    assert len(rows) == 2
    lv0, lv1 = rows[0], rows[1]
    assert lv0["level_index"] == 0 and lv1["level_index"] == 1
    assert lv1["name"] == "合成无人机"
    assert lv1["level_type"] == "ELITE" and lv1["en_lvl_elite"] == 1
    assert lv1["motion"] == "FLY" and lv1["en_motion_fly"] == 1 and lv1["en_motion_walk"] == 0
    assert lv1["apply_way"] == "RANGED" and lv1["en_way_ranged"] == 1
    assert lv1["life_point_reduce"] == 2
    assert lv1["en_stat_maxHp"] == 8.0
    assert lv1["en_stat_atk"] == 3.0
    assert lv1["en_stat_def"] == 1.5
    assert lv1["en_stat_moveSpeed"] == 1.2
    assert lv1["en_stat_rangeRadius"] == 2.0
    assert lv1["en_stat_lifePointReduce"] == 2.0


def test_operator_loadouts_range_mask_module_bonus_and_op_has_module(tmp_path: Path) -> None:
    """干员特征按 (char_id, skill_index, module_id, module_stage) 编码并导出 op_has_module。"""
    cfg, resolved = _synth_featvec_inputs(tmp_path)
    res = build_featvec(cfg, resolved, tmp_path)

    schema = json.loads(res.schema_out.read_text(encoding="utf-8"))
    assert "op_has_module" in schema["operators"]["vector_columns"]
    assert "op_range_r0_c3" in schema["operators"]["vector_columns"]

    ops = {r["char_id"]: r for r in pq.read_table(res.op_out).to_pylist()}
    assert ops["char_syn_op"]["op_has_module"] == 1
    assert ops["char_syn_nomod"]["op_has_module"] == 0
    assert ops["char_syn_op"]["op_range_r0_c3"] == 1
    assert ops["char_syn_op"]["op_range_r0_c4"] == 0

    assert res.loadout_out is not None
    loadouts = {
        (r["char_id"], r["skill_index"], r["module_id"], r["module_stage"]): r
        for r in pq.read_table(res.loadout_out).to_pylist()
    }
    base_s1 = loadouts[("char_syn_op", 1, "", 0)]
    mod2_s2 = loadouts[("char_syn_op", 2, "uniequip_002_syn", 2)]
    assert base_s1["op_has_module"] == 0
    assert base_s1["op_tag_眩晕"] == 0
    assert base_s1["op_range_r0_c4"] == 0
    assert mod2_s2["op_has_module"] == 1
    assert mod2_s2["op_stat_atk"] == (600.0 + 80.0) / 500.0
    assert mod2_s2["op_stat_maxHp"] == (1500.0 + 300.0) / 1000.0
    # 模组 stage 2 覆盖范围为 x-5，包含 (0, 4) 与 (1, 1)
    assert mod2_s2["op_range_r0_c4"] == 1
    assert mod2_s2["op_range_r1_c1"] == 1
    assert mod2_s2["op_tag_眩晕"] == 1


def test_stage_policy_data_guards_and_skill_labels(tmp_path: Path) -> None:
    """验证 stage_policy_data 禁止突袭静默回退、sub_04 零泄漏、SkillDaemon/Usage 保留与去重。"""
    raw_priv = os.environ.get("ARK_PRIVATE_DIR", "").strip()
    if not raw_priv:
        pytest.skip("未配置 ARK_PRIVATE_DIR，跳过 stage_policy_data 联合单测")
    ark_priv = Path(raw_priv)
    if not ark_priv.is_dir():
        pytest.skip("ARK_PRIVATE_DIR 目录不存在，跳过 stage_policy_data 联合单测")
    if str(ark_priv) not in sys.path:
        sys.path.insert(0, str(ark_priv))
    from stage_policy_data import StudyBuilder

    dataset = tmp_path / "ds"
    processed = tmp_path / "proc"
    dataset.mkdir()
    processed.mkdir()
    (dataset / "operators.jsonl").write_text(
        json.dumps(
            {
                "id": "char_syn_alpha",
                "name": "测试干员甲",
                "profession": "WARRIOR",
                "position": "MELEE",
                "stats": {"blockCnt": 2},
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    battle_data = tmp_path / "battle_data.json"
    battle_data.write_text(
        json.dumps(
            {
                "chars": {
                    "char_syn_alpha": {
                        "name": "测试干员甲",
                        "profession": "WARRIOR",
                        "position": "MELEE",
                        "rangeId": ["1-1"],
                    }
                },
                "ranges": {"1-1": [[0, 0], [1, 0]]},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table(
            {
                "char_id": ["char_syn_alpha"],
                "name": ["测试干员甲"],
                "rarity_tier": [6],
                "sub_profession": ["lord"],
                "op_has_module": [1],
            }
        ),
        processed / "featvec_operators.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "stage_id": ["main_00-01", "sub_04-1-1"],
                "level_id": ["Obt/Main/level_main_00-01", "Obt/Main/level_sub_04-1-1"],
                "difficulty": ["NORMAL", "NORMAL"],
                "rows": [2, 2],
                "cols": [2, 2],
                "grid": [[0, 1, 1, 0, 0] * 4] * 2,
                "routes": [[{"mode": 0, "start": [0, 0], "end": [1, 1], "points": []}]] * 2,
                "spawns": [[], []],
                "opt_initial_cost": [10, 10],
            }
        ),
        processed / "stagefeat.parquet",
    )
    job_train = {
        "stage_id": "main_00-01",
        "available": True,
        "opers": [{"name": "测试干员甲", "id": "char_syn_alpha", "skill": 2, "skill_usage": 1}],
        "actions": [
            {"type": "Deploy", "name": "测试干员甲", "location": [0, 0], "direction": "Right"},
            {"type": "SkillUsage", "name": "测试干员甲", "skill_usage": 1},
            {"type": "SkillDaemon"},
        ],
    }
    job_test = {**job_train, "stage_id": "sub_04-1-1"}
    lines = [json.dumps(x, ensure_ascii=False) for x in (job_train, job_train, job_test)]
    (dataset / "copilot.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    builder = StudyBuilder(dataset, processed, battle_data, {"main_01", "main_04"})
    builder.add_community(dataset)
    arrays, meta = builder.finish()
    assert builder.counts["community_duplicate_actions_skipped"] == 1
    assert builder.counts["retained:skill_daemon"] == 2
    assert builder.counts["retained:skill_usage"] == 2
    assert arrays["job_has_skill_daemon"].tolist() == [1, 1]
    assert arrays["roster_skill_usages"].tolist() == [[1], [1]]
    assert arrays["test"].tolist() == [False, True]
    assert "Obt/Main/level_sub_04-1-1" in builder.test_levels
    assert len(meta["skill_control_events"]) == 2

    with pytest.raises(ValueError, match="禁止静默回退"):
        builder.map_index("main_00-01#f#")
    with pytest.raises(ValueError, match="禁止静默回退"):
        builder.map_index("tough_10-01")
