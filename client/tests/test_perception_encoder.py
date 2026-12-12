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
from client.perception_encoder import (
    FrameToV10_4ContextEncoder,
    FrameToV11ContextEncoder,
    PublicGameDataBundle,
)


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
    assert out0.legal_cell_mask is not None
    assert bool(out0.legal_cell_mask[0]) is False  # tile_start 不可部署
    assert bool(out0.legal_cell_mask[1]) is True  # tile_road 可部署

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


def test_onnx_spatial_alignment_non_8x12_padding_and_truncation() -> None:
    """验证静态 96 格 ONNX 对 6×10 (=60) 补零与哨兵重映射，以及超 96 格安全裁剪。"""
    import os

    from client.runtime.onnx_policy import OnnxUnifiedPolicyRunner

    enc60 = FrameToV10_4ContextEncoder(grid_hw=(6, 10), squad_size=12)
    f0 = np.full((720, 1280, 3), 80, dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(f0), in_battle=True, cost=18, life=3)
    out60 = enc60(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0})
    aligned = OnnxUnifiedPolicyRunner._align_spatial_feed(
        dict(out60.state_tensors),
        raw_c_len=60,
        target_c_len=96,
    )
    assert aligned["cells"].shape == (1, 96, 37)
    assert aligned["cell_mask"].shape == (1, 96)
    assert int(aligned["cell_mask"].sum()) == 60
    assert bool(aligned["legal"][0, 60:].any()) is False
    # (row=1, col=2) 在 6×10 中是 token 12，应映射到 8×12 网格的 1*12+2 = 14；填充位为哨兵 96
    assert int(aligned["grid_index"][0, 12]) == 14
    assert bool((aligned["grid_index"][0, 60:] == 96).all())
    # 原越界哨兵 60 必须同步重映射为 96，有效邻居保持 0..59
    assert int(aligned["ray_neighbors"][0, 0, 2, 0]) == 96
    assert int(aligned["ray_neighbors"][0, 0, 0, 0]) == 1
    assert bool((aligned["ray_neighbors"][0, 60:] == 96).all())

    # 超 96 格（9×13 = 117）安全裁剪，不留越界索引
    enc117 = FrameToV10_4ContextEncoder(grid_hw=(9, 13), squad_size=12)
    out117 = enc117(
        f0,
        hud,
        {"in_battle": True, "costs": 18.0, "life": 3.0, "deployed": [{"cell": 110, "dir": 0}]},
    )
    trimmed = OnnxUnifiedPolicyRunner._align_spatial_feed(
        dict(out117.state_tensors),
        raw_c_len=117,
        target_c_len=96,
    )
    assert trimmed["cells"].shape == (1, 96, 37)
    assert int(trimmed["slot_cell"][0, 0]) == -1
    assert int(trimmed["ray_neighbors"].max()) <= 96

    onnx_env = os.environ.get("ARK_TEST_ONNX_V10_4", "").strip()
    if onnx_env and Path(onnx_env).is_file():
        runner = OnnxUnifiedPolicyRunner(Path(onnx_env), intra_op_num_threads=4)
        dec = runner.infer(
            out60.state_tensors,
            legal_action_mask=out60.legal_action_mask,
            legal_slot_mask=out60.legal_slot_mask,
            legal_cell_mask=out60.legal_cell_mask,
        )
        assert dec.cell_logits.shape == (60,)
        assert 0 <= int(dec.cell_index) < 60


def test_capture_chain_native_size_and_controller_passthrough(tmp_path: Path) -> None:
    """验证下采样 720p 时仍上报 1920×1080 设备原生分辨率，且 squad / observed_failure 透传。"""
    from dataclasses import dataclass

    from client.capture.base import CaptureFrame
    from client.capture.chain import FallbackCaptureChain
    from client.risk_notice import RiskNoticeStore
    from client.ui.app import BattleSessionConfig, ClientAppController

    class _Fake1080pDownscaledBackend:
        name = "fake_nemu"

        def is_available(self) -> bool:
            return True

        def connect(self) -> None:
            return None

        def close(self) -> None:
            return None

        def get_size(self) -> tuple[int, int]:
            return (1280, 720)

        def get_native_size(self) -> tuple[int, int]:
            return (1920, 1080)

        def capture(self) -> CaptureFrame:
            return CaptureFrame(
                image=np.zeros((720, 1280, 3), dtype=np.uint8),
                width=1280,
                height=720,
                timestamp_ns=0,
                backend=self.name,
            )

    chain = FallbackCaptureChain([_Fake1080pDownscaledBackend()])  # type: ignore[list-item]
    assert chain.connect() == "fake_nemu"
    assert chain.get_size() == (1280, 720)
    assert chain.get_native_size() == (1920, 1080)

    cfg = BattleSessionConfig(stage_code="0-3", squad=["黑角", "巡林者"])
    assert cfg.squad == ["黑角", "巡林者"]

    @dataclass
    class _DummyRep:
        current_best_prob: float = 0.9
        can_clear_now: bool = False
        suggestions: tuple[str, ...] = ("upgrade",)

    seen_kwargs: dict[str, object] = {}

    class _DummyAdvisor:
        def advise(self, pack: object, roster: object, **kwargs: object) -> _DummyRep:
            del pack, roster
            seen_kwargs.update(kwargs)
            return _DummyRep()

    class _DummyReader:
        def get_stage(self, code: str) -> dict[str, str]:
            return {"code": code}

    ctrl = ClientAppController(
        risk_store=RiskNoticeStore(tmp_path / "risk.json"),
        data_dir=tmp_path / "data",
        stage45_pack_reader=_DummyReader(),
        stage45_advisor=_DummyAdvisor(),
    )
    ctrl.accept_risk_notice("test")
    ctrl.stage45.roster = {"own_opers": []}
    ctrl.advise_for_stage("2-5", observed_failure=True)
    assert seen_kwargs.get("observed_failure") is True


def test_scan_bottom_hand_bar_unpacks_tuples_and_breaks_at_empty_slot() -> None:
    """手牌扫描必须解包冷却/召唤物二元组首元素，并在右对齐空槽处中断避免误扫左下底图。"""
    from client.perception_encoder import _scan_bottom_hand_bar_slots

    rng = np.random.default_rng(7)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 槽位 0、1 按真实 720p 标准步长 118.67px 放入冷色调高纹理假立绘（非冷却、非召唤物）
    patch_r = rng.integers(50, 190, size=(114, 116, 3), dtype=np.uint8)
    patch_r[..., 0] = np.clip(patch_r[..., 0] // 2, 20, 95)
    frame[602:716, 1162:1278] = patch_r
    frame[602:716, 1043:1159] = patch_r
    # 槽位 2..7 保持全黑空槽，槽位 8 放入高纹理亮地板干扰
    frame[602:716, 212:328] = patch_r

    slots = _scan_bottom_hand_bar_slots(frame, max_slots=10)
    assert [s["slot_index"] for s in slots] == [0, 1]
    assert all(s["is_cooling"] is False for s in slots)
    assert all(s["is_token"] is False for s in slots)

    # 全平滑亮地板（空手牌露出亮地板）不得被误扫成手牌
    bright_floor = np.full((720, 1280, 3), (185, 190, 175), dtype=np.uint8)
    assert _scan_bottom_hand_bar_slots(bright_floor, max_slots=10) == []


def test_frame_to_v11_encoder_eliminates_zero_placeholders_and_matches_v10_4(
    tmp_path: Path,
) -> None:
    """验证 FrameToV11ContextEncoder 消灭 L651-664 全零张量，且 v10_4 兼容与 v11 对齐。"""
    raw_dir = tmp_path / "raw_src"
    data_dir = tmp_path / "client_data"
    _make_minimal_public_raw_dir(raw_dir)
    # 补充 range_table.json 与 text_sem_pack.npz
    (raw_dir / "range_table.json").write_text(
        json.dumps(
            {"3-1": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}, {"row": 0, "col": 2}]}}
        ),
        encoding="utf-8",
    )
    (raw_dir / "character_table.json").write_text(
        json.dumps(
            {
                "char_002_amiya": {
                    "name": "阿米娅",
                    "profession": "CASTER",
                    "subProfessionId": "corecaster",
                    "rarity": "TIER_5",
                    "position": "RANGED",
                    "phases": [
                        {
                            "rangeId": "3-1",
                            "attributesKeyFrames": [
                                {
                                    "data": {
                                        "maxHp": 1680,
                                        "atk": 612,
                                        "def": 121,
                                        "magicResistance": 20.0,
                                        "cost": 20,
                                        "blockCnt": 1,
                                        "baseAttackTime": 1.6,
                                        "attackSpeed": 100.0,
                                        "respawnTime": 70,
                                    }
                                }
                            ],
                        }
                    ],
                    "skills": [{"skillId": "skcom_magic_rage[3]"}],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (raw_dir / "skill_table.json").write_text(
        json.dumps(
            {
                "skcom_magic_rage[3]": {
                    "levels": [
                        {
                            "name": "战术咏唱",
                            "description": "攻击力提升并法术伤害",
                            "skillType": "MANUAL",
                            "duration": 20.0,
                            "spData": {"spType": "INCREASE_WITH_TIME", "spCost": 30, "initSp": 10},
                            "blackboard": [{"key": "atk", "value": 0.45}],
                        }
                    ]
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        raw_dir / "text_sem_pack.npz",
        op_keys=np.asarray(["char_002_amiya#s1#mnone"], dtype=np.str_),
        op_emb=np.full((1, 64), 0.125, dtype=np.float16),
        meta_json=np.asarray(json.dumps({"dim": 64})),
    )

    initialize_public_game_data(BootstrapConfig(data_dir=data_dir, local_source_dir=raw_dir))
    bundle = PublicGameDataBundle(data_dir)
    f0 = np.full((720, 1280, 3), (95, 102, 98), dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(f0), in_battle=True, cost=18, life=3)

    enc_v11 = FrameToV11ContextEncoder(
        stage_code="0-1",
        data_bundle=bundle,
        squad=("阿米娅",),
        compat_mode="v11",
    )
    out_v11 = enc_v11(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0})
    t11 = out_v11.state_tensors
    assert t11["cells"].shape == (1, 24, 45)
    assert t11["roster"].shape == (1, 12, 269)
    assert t11["roster_loadout"].shape == (1, 12, 368)
    assert t11["state"].shape == (1, 21)
    assert t11["cell_mech_extras"].shape == (1, 24, 32)
    assert t11["roster_mech_matchup"].shape == (1, 12, 64)
    assert t11["range_route_cov"].shape == (1, 12, 24, 4)

    # 消灭全零占位通道
    assert int(t11["roster_range_id"][0, 0]) > 0
    assert float(np.abs(t11["roster_loadout"][0, 0]).sum()) > 0.0
    assert float(np.abs(t11["roster_combat_flags"][0, 0]).sum()) > 0.0
    assert float(np.abs(t11["roster_mech_matchup"][0, 0]).sum()) > 0.0
    assert float(np.abs(t11["cell_mech_extras"]).sum()) > 0.0

    # compat_mode="v10_4" 必须保持 38 路且同步非零
    enc_v10 = FrameToV10_4ContextEncoder(
        stage_code="0-1",
        data_bundle=bundle,
        squad=("阿米娅",),
    )
    out_v10 = enc_v10(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0})
    t10 = out_v10.state_tensors
    assert len(t10) == 38
    assert t10["cells"].shape == (1, 24, 37)
    assert t10["roster"].shape == (1, 12, 205)
    assert t10["roster_loadout"].shape == (1, 12, 293)
    assert t10["state"].shape == (1, 36)
    assert float(np.abs(t10["roster_loadout"][0, 0]).sum()) > 0.0
    assert float(np.abs(t10["roster_v8_mech"][0, 0]).sum()) > 0.0
    assert float(np.abs(t10["roster_v8_matchup"][0, 0]).sum()) > 0.0
    assert float(np.abs(t10["v8_cell_extras"]).sum()) > 0.0


def test_regression_empty_hand_and_bright_floor_must_not_allow_deploy(tmp_path: Path) -> None:
    """回归：手牌栏 0 张时禁止判可部署且空编队不得置亮 roster_mask；亮地板不得误扫出假卡。"""
    from client.perception_encoder import _scan_bottom_hand_bar_slots

    raw_dir = tmp_path / "raw_src"
    data_dir = tmp_path / "client_data"
    _make_minimal_public_raw_dir(raw_dir)
    initialize_public_game_data(BootstrapConfig(data_dir=data_dir, local_source_dir=raw_dir))
    bundle = PublicGameDataBundle(data_dir)

    # 1. 构造空手牌暗色底栏（模拟全员已部署后的战斗帧）
    empty_frame = np.full((720, 1280, 3), (38, 40, 42), dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(empty_frame), in_battle=True, cost=50, life=15)

    enc_with_squad = FrameToV11ContextEncoder(
        stage_code="0-1",
        data_bundle=bundle,
        squad=("阿米娅",),
        compat_mode="v11",
    )
    out_deployed = enc_with_squad(
        empty_frame,
        hud,
        {"in_battle": True, "costs": 50.0, "life": 15.0, "remaining_slots": 5.0},
    )
    assert enc_with_squad.last_detected_hand_count == 0
    assert bool(out_deployed.legal_action_mask[0]) is False, (
        "手牌检测为 0 张时 legal_action_mask[0] (can_deploy) 必须为 False"
    )

    enc_no_squad = FrameToV11ContextEncoder(
        stage_code="0-1",
        data_bundle=bundle,
        squad=(),
        compat_mode="v11",
    )
    out_empty = enc_no_squad(
        empty_frame,
        hud,
        {"in_battle": True, "costs": 50.0, "life": 15.0, "remaining_slots": 5.0},
    )
    assert bool(out_empty.state_tensors["roster_mask"].any()) is False, (
        "空编队且空手牌时 roster_mask 应保持全 False（与 UnifiedFeatureBuilder 一致）"
    )

    # 2. 高对比度亮地板砖缝落在底栏 y=602..716（无卡片顶框，std>=14 且 diff_y>=25）不应被误识为手牌
    bright_tiles_frame = np.full((720, 1280, 3), (185, 190, 198), dtype=np.uint8)
    for y in range(620, 715, 24):
        bright_tiles_frame[y : y + 3, :] = (72, 76, 82)
    for x in range(100, 1280, 95):
        bright_tiles_frame[605:716, x : x + 3] = (72, 76, 82)
    assert _scan_bottom_hand_bar_slots(bright_tiles_frame, max_slots=10) == []


def test_fallback_mode_without_raw_uses_loaded_features_and_grid_hw_override_safe(
    tmp_path: Path,
) -> None:
    """无 raw/ 退化分支必须复用 features/*.npz 非零特征，且显式 grid_hw 不一致时不得越界。"""
    import shutil

    raw_dir = tmp_path / "raw_src"
    data_dir = tmp_path / "client_data"
    _make_minimal_public_raw_dir(raw_dir)
    (raw_dir / "range_table.json").write_text(
        json.dumps(
            {"3-1": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}]}}
        ),
        encoding="utf-8",
    )
    (raw_dir / "character_table.json").write_text(
        json.dumps(
            {
                "char_002_amiya": {
                    "name": "阿米娅",
                    "profession": "CASTER",
                    "subProfessionId": "corecaster",
                    "rarity": "TIER_5",
                    "position": "RANGED",
                    "phases": [
                        {
                            "rangeId": "3-1",
                            "attributesKeyFrames": [
                                {
                                    "data": {
                                        "maxHp": 1680,
                                        "atk": 612,
                                        "def": 121,
                                        "magicResistance": 20.0,
                                        "cost": 20,
                                        "blockCnt": 1,
                                        "baseAttackTime": 1.6,
                                        "attackSpeed": 100.0,
                                        "respawnTime": 70,
                                    }
                                }
                            ],
                        }
                    ],
                    "skills": [{"skillId": "skcom_magic_rage[3]"}],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    initialize_public_game_data(BootstrapConfig(data_dir=data_dir, local_source_dir=raw_dir))

    # 1. 有 raw/ 时，显式传入与 stage_features (4, 6) 不同的 grid_hw=(8, 12)，且有部署格，不得越界
    bundle_full = PublicGameDataBundle(data_dir)
    enc_override = FrameToV11ContextEncoder(
        grid_hw=(8, 12),
        stage_code="0-1",
        data_bundle=bundle_full,
        squad=("阿米娅",),
    )
    f0 = np.full((720, 1280, 3), 80, dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(f0), in_battle=True, cost=18, life=3)
    out_ov = enc_override(
        f0,
        hud,
        {"in_battle": True, "costs": 18.0, "life": 3.0, "deployed": [{"cell": 40, "dir": 0}]},
    )
    assert out_ov.state_tensors["cells"].shape == (1, 96, 45)
    assert float(out_ov.state_tensors["cells"][0, 40, 23]) == 1.0

    # 2. 删除 raw/ 目录仅留 features/*.npz，验证退化分支告别全零张量且与完整分支严格对齐
    enc_full = FrameToV11ContextEncoder(
        stage_code="0-1",
        data_bundle=bundle_full,
        squad=[{"char_id": "char_002_amiya", "skill_index": 1, "skill_level": 10}],
    )
    t_full = enc_full(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0}).state_tensors

    shutil.rmtree(data_dir / "raw")
    bundle_fallback = PublicGameDataBundle(data_dir)
    assert bundle_fallback.unified_builder is None
    assert bundle_fallback.lookup_loadout("阿米娅", skill_index=1) is not None

    enc_fb = FrameToV11ContextEncoder(
        stage_code="0-1",
        data_bundle=bundle_fallback,
        squad=[{"char_id": "char_002_amiya", "skill_index": 1, "skill_level": 10}],
    )
    t_fb = enc_fb(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0}).state_tensors
    for k in (
        "cells",
        "roster",
        "roster_loadout",
        "roster_range_id",
        "roster_combat_flags",
        "cell_mech_extras",
        "roster_mech_matchup",
        "range_route_cov",
    ):
        assert float(np.abs(t_fb[k]).sum()) > 0.0, f"退化分支 {k} 不应全零"
        diff = float(np.max(np.abs(t_fb[k].astype(np.float32) - t_full[k].astype(np.float32))))
        assert diff < 1e-4, f"退化分支 {k} 偏差过大: {diff}"


def test_regression_fallback_v9_stage_vec_matches_full_builder(tmp_path: Path) -> None:
    """回归：无 raw/ 退化分支的 v9_stage_vec 必须与完整分支（含关卡 spawns/敌情词条）一致。"""
    import shutil

    raw_dir = tmp_path / "raw_src"
    data_dir = tmp_path / "client_data"
    _make_minimal_public_raw_dir(raw_dir)
    enemy_db = {
        "enemies": [
            {
                "Key": "enemy_norm",
                "Value": [
                    {
                        "level": 0,
                        "enemyData": {
                            "levelType": {"m_value": "NORMAL"},
                            "motion": {"m_value": "WALK"},
                            "attributes": {"maxHp": {"m_value": 1000}, "atk": {"m_value": 150}},
                        },
                    }
                ],
            },
            {
                "Key": "enemy_boss",
                "Value": [
                    {
                        "level": 0,
                        "enemyData": {
                            "levelType": {"m_value": "BOSS"},
                            "motion": {"m_value": "FLY"},
                            "attributes": {"maxHp": {"m_value": 50000}, "atk": {"m_value": 1200}},
                        },
                    }
                ],
            },
        ]
    }
    enemy_hb = {
        "enemy_boss": {
            "name": "测试Boss",
            "ability": "周围每有一名敌人攻击力提升，低空悬浮并拥有特殊能力",
            "description": "聚集增益",
        }
    }
    stage_row = {
        "stage_id": "act88_01",
        "code": "EX-1",
        "name": "多敌对照",
        "rows": 4,
        "cols": 6,
        "options": {"characterLimit": 6, "maxLifePoint": 3, "initialCost": 12, "maxCost": 99},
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
        "spawns": [{"t": 2.0, "wave": 0, "route": 0, "enemy_id": "enemy_boss", "count": 2}],
    }
    (raw_dir / "enemy_database.json").write_text(json.dumps(enemy_db), encoding="utf-8")
    (raw_dir / "enemy_handbook_table.json").write_text(
        json.dumps(enemy_hb, ensure_ascii=False), encoding="utf-8"
    )
    (raw_dir / "stages.jsonl").write_text(
        json.dumps(stage_row, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    initialize_public_game_data(BootstrapConfig(data_dir=data_dir, local_source_dir=raw_dir))

    f0 = np.full((720, 1280, 3), 80, dtype=np.uint8)
    hud = replace(HudRecognizer().recognize(f0), in_battle=True, cost=18, life=3)
    bundle_full = PublicGameDataBundle(data_dir)
    t_full = FrameToV11ContextEncoder(
        stage_code="EX-1", data_bundle=bundle_full, squad=("阿米娅",)
    )(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0}).state_tensors

    shutil.rmtree(data_dir / "raw")
    bundle_fb = PublicGameDataBundle(data_dir)
    t_fb = FrameToV11ContextEncoder(
        stage_code="EX-1", data_bundle=bundle_fb, squad=("阿米娅",)
    )(f0, hud, {"in_battle": True, "costs": 18.0, "life": 3.0}).state_tensors

    diff_v9 = float(
        np.max(
            np.abs(
                t_fb["v9_stage_vec"].astype(np.float32)
                - t_full["v9_stage_vec"].astype(np.float32)
            )
        )
    )
    assert diff_v9 < 1e-4, f"退化分支 v9_stage_vec 偏差过大: {diff_v9}"



