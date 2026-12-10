"""粗视觉格级敌情检测器与 FrameToV10_4ContextEncoder 单元测试（零 bridge/torch/cv2）。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from ark_core.perception.enemy_det import (
    CoarseEnemyGridDetector,
    compute_tile_rects,
    quantize_ally_hp_ratio,
    quantize_enemy_presence_level,
)
from ark_core.perception.hud import HudRecognizer
from ark_core.perception.tile_map import BattleCameraModel

from client.bootstrap.data_init import BootstrapConfig, initialize_public_game_data
from client.perception_encoder import FrameToV10_4ContextEncoder, PublicGameDataBundle


def _make_minimal_public_raw_dir(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    char_table = {
        "char_002_amiya": {
            "name": "阿米娅",
            "profession": "CASTER",
            "subProfessionId": "corecaster",
            "rarity": "TIER_5",
            "position": "RANGED",
            "phases": [
                {
                    "attributesKeyFrames": [
                        {
                            "level": 80,
                            "data": {
                                "maxHp": 1680,
                                "atk": 612,
                                "def": 121,
                                "magicResistance": 20.0,
                                "cost": 20,
                                "blockCnt": 1,
                                "baseAttackTime": 1.6,
                                "respawnTime": 70,
                            },
                        }
                    ]
                }
            ],
            "skills": [{"skillId": "skcom_magic_rage[3]"}],
        }
    }
    enemy_db = {
        "enemies": [
            {
                "Key": "enemy_1000_gopro",
                "Value": [
                    {
                        "level": 0,
                        "enemyData": {
                            "enemyLevel": {"m_value": "NORMAL"},
                            "motion": {"m_value": "WALK"},
                            "attributes": {
                                "maxHp": {"m_value": 1650},
                                "atk": {"m_value": 200},
                                "def": {"m_value": 100},
                                "magicResistance": {"m_value": 0.0},
                                "moveSpeed": {"m_value": 1.1},
                                "attackSpeed": {"m_value": 100.0},
                                "baseAttackTime": {"m_value": 2.0},
                                "massLevel": {"m_value": 0},
                                "rangeRadius": {"m_value": 0.0},
                                "lifePointReduce": {"m_value": 1},
                            },
                        },
                    }
                ],
            }
        ]
    }
    stage_row = {
        "stage_id": "main_00-01",
        "code": "0-1",
        "name": "坍塌",
        "type": "MAIN",
        "difficulty": "NORMAL",
        "rows": 4,
        "cols": 6,
        "options": {
            "characterLimit": 6,
            "maxLifePoint": 3,
            "initialCost": 12,
            "maxCost": 99,
        },
        "grid": [
            [
                {"key": "tile_start", "build": "NONE"},
                {"key": "tile_road", "build": "MELEE"},
                {"key": "tile_road", "build": "MELEE"},
                {"key": "tile_wall", "build": "RANGED"},
                {"key": "tile_road", "build": "MELEE"},
                {"key": "tile_end", "build": "NONE"},
            ]
            for _ in range(4)
        ],
    }
    (raw_dir / "character_table.json").write_text(json.dumps(char_table), encoding="utf-8")
    (raw_dir / "skill_table.json").write_text(json.dumps({}), encoding="utf-8")
    (raw_dir / "uniequip_table.json").write_text(json.dumps({}), encoding="utf-8")
    (raw_dir / "battle_equip_table.json").write_text(json.dumps({}), encoding="utf-8")
    (raw_dir / "range_table.json").write_text(json.dumps({}), encoding="utf-8")
    (raw_dir / "enemy_database.json").write_text(json.dumps(enemy_db), encoding="utf-8")
    (raw_dir / "enemy_handbook_table.json").write_text(json.dumps({}), encoding="utf-8")
    (raw_dir / "operators.jsonl").write_text("", encoding="utf-8")
    (raw_dir / "stages.jsonl").write_text(json.dumps(stage_row) + "\n", encoding="utf-8")
    (raw_dir / "copilot.jsonl").write_text("", encoding="utf-8")


def test_coarse_enemy_detector_hp_bar_motion_static_red_and_ally_hp() -> None:
    assert quantize_enemy_presence_level(0.05) == 0.0
    assert quantize_enemy_presence_level(0.35) == 0.33
    assert quantize_enemy_presence_level(0.70) == 0.67
    assert quantize_enemy_presence_level(0.95) == 1.0
    assert quantize_ally_hp_ratio(0.25) == 0.25
    assert quantize_ally_hp_ratio(0.55) == 0.50
    assert quantize_ally_hp_ratio(0.80) == 0.75
    assert quantize_ally_hp_ratio(0.98) == 1.0

    camera = BattleCameraModel.default_720p(rows=4, cols=6)
    rects = compute_tile_rects((1280, 720), (4, 6), camera=camera)
    det = CoarseEnemyGridDetector((4, 6), camera=camera, goal_cells=((1, 5),))

    # 开局空场含一大块静态红地板 (0, 0)，不应被误判为敌方细血条
    base = np.full((720, 1280, 3), (105, 112, 102), dtype=np.uint8)
    rx, ry, rw, rh = (int(v) for v in rects[0, 0])
    base[ry + 10 : ry + max(30, rh - 10), rx + 10 : rx + max(35, rw - 10)] = (225, 48, 30)
    obs0 = det.observe(base)
    assert obs0.active_cell_count == 0

    # 第 2 帧：在 (1, 3) 绘制细长敌方红橙血条+黑底框，在 (2, 1) 绘制强前景运动色块，
    # 在已部署友军格 (1, 4) 绘制半血蓝色血条+右侧黑空槽
    f1 = base.copy()
    ex, ey, ew, eh = (int(v) for v in rects[1, 3])
    bx = ex + ew // 4
    by = max(80, ey + eh // 4)
    f1[by - 2 : by + 6, bx - 2 : bx + 44] = (10, 10, 10)
    f1[by : by + 3, bx : bx + 26] = (238, 60, 32)

    mx, my, mw, mh = (int(v) for v in rects[2, 1])
    f1[my + 8 : my + mh - 8, mx + 12 : mx + mw - 12] = (32, 240, 210)

    ax, ay, aw, ah = (int(v) for v in rects[1, 4])
    abx = ax + aw // 5
    aby = ay + ah // 2
    f1[aby - 2 : aby + 5, abx - 1 : abx + 42] = (14, 14, 14)
    f1[aby : aby + 3, abx : abx + 20] = (40, 188, 242)

    ally_cell = 1 * 6 + 4
    obs1 = det.observe(f1, deployed_cells=(ally_cell,))
    assert obs1.hp_bar_grid[1, 3] == 1.0
    assert obs1.presence_grid[1, 3] >= 0.67
    assert obs1.near_goal_alert_grid[1, 3] > 0.0
    assert obs1.motion_grid[2, 1] > 0.5
    assert obs1.presence_grid[0, 0] == 0.0
    ally_hit = obs1.ally_hp_by_cell[ally_cell]
    assert ally_hit.bar_visible is True
    assert ally_hit.hp_ratio_coarse <= 0.75
    assert ally_hit.under_pressure == 1


def test_frame_encoder_consumes_public_data_bundle_and_tracks_frame_delta(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_src"
    data_dir = tmp_path / "client_data"
    _make_minimal_public_raw_dir(raw_dir)
    initialize_public_game_data(BootstrapConfig(data_dir=data_dir, local_source_dir=raw_dir))

    bundle = PublicGameDataBundle(data_dir)
    assert bundle.is_loaded is True
    assert bundle.operator_count == 1
    assert bundle.enemy_count == 1
    assert bundle.stage_count == 1

    enc = FrameToV10_4ContextEncoder(
        stage_code="0-1",
        data_bundle=bundle,
        squad=("阿米娅",),
    )
    assert enc.loaded_stage_id == "main_00-01"
    assert enc.grid_hw == (4, 6)
    assert 3 in enc.highland_cells

    f0 = np.full((720, 1280, 3), (95, 102, 98), dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(f0), in_battle=True, cost=18, life=3)
    out0 = enc(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0})
    assert len(out0.state_tensors) == 38
    assert int(out0.state_tensors["action_type"][0]) == -1
    assert int(out0.state_tensors["chosen_slot"][0]) == -1
    assert float(out0.state_tensors["roster"][0, 0, :23].sum()) > 0.0
    assert float(out0.state_tensors["squad_position"][0, 0, 1]) == 1.0
    assert float(out0.state_tensors["v8_stage_vec"][0, 3:18].sum()) > 0.0
    assert bool(out0.legal_cell_mask[0]) is False  # tile_start 不可部署
    assert bool(out0.legal_cell_mask[1]) is True   # tile_road 可部署

    rects = compute_tile_rects((1280, 720), (4, 6))
    tx, ty, tw, th = (int(v) for v in rects[2, 3])
    f1 = f0.copy()
    f1[ty + 8 : ty + 16, tx + 10 : tx + 52] = (10, 10, 10)
    f1[ty + 10 : ty + 13, tx + 12 : tx + 40] = (240, 56, 30)
    out1 = enc(f1, hud, {"in_battle": True, "costs": 18.0, "life": 3.0})
    assert float(out1.state_tensors["coarse_vis_grid"].sum()) > float(
        out0.state_tensors["coarse_vis_grid"].sum()
    )
    assert not np.array_equal(out0.state_tensors["state"], out1.state_tensors["state"])
