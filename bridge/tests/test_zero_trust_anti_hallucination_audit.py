"""《零信任反幻觉独立外审报告（2026-12-08）》公开仓 7 项缺陷根治与状态闭环单测。

说明：
- 默认在无外部环境变量、无跨仓依赖的纯净公开仓环境下 100% 离线运行；
- 当设置通用环境变量 `ARK_OFFICIAL_EXCEL_DIR` 时，自动对官方 `character_table.json` /
  `range_table.json` 执行 100% 真实 ID 存在性与费用/再部署时间真值交叉核验；
- 当设置通用环境变量 `ARK_LADDER51_LIVE_DIR` 时，自动对 51 关实机截图做只读回归核验。
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ark_core.perception import (
    HudRecognizer,
    HudRoiConfig,
    PureVisualHudTracker,
    TilePosLevel,
    TilePosProjector,
    load_tile_pos_level,
)
from client.input import ArknightsTouchController, CoordinateMapper
from PIL import Image, ImageDraw, ImageFont

from bridge.adaptive_decision import (
    AdaptiveDecisionGate,
    _extract_affordable_hand_keys,
)
from bridge.battle_state import (
    DIRECTIONAL_TOKEN_IDS,
    DYNAMIC_GRANT_TOKEN_IDS,
    FREE_SLOT_TOKEN_IDS,
    INSTANT_CONSUME_TOKEN_IDS,
    NON_FACING_SUMMON_TOKEN_IDS,
    NON_RETREATABLE_TOKEN_IDS,
    WATER_PLATFORM_TOKEN_IDS,
    battle_state_to_record,
    derive_non_facing_token_ids,
)
from bridge.loop_runner import (
    LoopRunConfig,
    TickSample,
    _is_unspent_ghost_deploy,
    attach_deployed_location,
    battle_decision_loop,
    synthesize_battle_state,
)
from bridge.operator_data import (
    OFFICIAL_OPERATOR_BASE_COSTS,
    OFFICIAL_OPERATOR_RESPAWN_SECONDS,
    resolve_operator_base_cost,
    resolve_operator_respawn_seconds,
)
from bridge.pure_action_channel import (
    _NON_FACING_SUMMON_TOKEN_IDS,
    PurePythonActionChannel,
)
from bridge.pure_post_battle import (
    _resolve_squad_and_stage_meta,
    classify_post_battle_screen,
    run_standalone_pure_combat,
)
from bridge.v9_perception import (
    HandCardSlotLayout720p,
    detect_device_or_summon_skill_ready,
    update_virtual_hand_from_frame,
)
from bridge.visual_tactical_perception import (
    VisualTacticalPerceptionTracker,
)

KNOWN_HALLUCINATED_FAKE_TOKEN_IDS: frozenset[str] = frozenset(
    {
        "token_10042_ela_grzmot",
        "token_10012_shamare_doll",
        "token_10015_rfrost_trap",
        "token_10019_robrta_mach",
        "token_10001_silent_healrb",
        "token_10005_otter",
        "token_10057_svash2_eagle",
        "trap_044_durub",
    }
)


class _NoopTouchBackend:
    def __init__(self) -> None:
        self.events: list[tuple[str, tuple[int, ...]]] = []

    @property
    def name(self) -> str:
        return "noop_audit_touch"

    def is_available(self) -> bool:
        return True

    def touch_down(self, contact: int, x: int, y: int) -> None:
        self.events.append(("down", (contact, int(x), int(y))))

    def touch_move(self, contact: int, x: int, y: int) -> None:
        self.events.append(("move", (contact, int(x), int(y))))

    def touch_up(self, contact: int) -> None:
        self.events.append(("up", (contact,)))

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        del hold_ms
        self.events.append(("tap", (int(x), int(y))))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        steps: int = 12,
        hold_end_ms: int = 30,
    ) -> None:
        del duration_ms, steps, hold_end_ms
        self.events.append(("swipe", (int(x1), int(y1), int(x2), int(y2))))

    def key_press(self, android_keycode: int) -> None:
        self.events.append(("key", (int(android_keycode),)))


class _DummyChannel:
    def __init__(self) -> None:
        self.opens = 1
        self.sent: list[dict[str, Any]] = []

    def push_actions(self, actions: list[dict[str, Any]]) -> bool:
        for act in actions:
            self.sent.append(dict(act))
        return True


def _make_test_loop_cfg(
    *,
    gate_change_ticks: int = 1,
    freeze_ticks: int = 0,
    verify_deploy_dp: bool = False,
) -> LoopRunConfig:
    return LoopRunConfig(
        heartbeat_s=0.1,
        chain_timeout_s=60.0,
        shell_timeout_s=0.0,
        settle_timeout_s=10.0,
        pre_retry_attempts=1,
        pre_retry_idle_wait_s=0.0,
        no_state_timeout_ticks=10,
        max_model_actions=64,
        support_unit_usage=0,
        gate_change_ticks=gate_change_ticks,
        freeze_ticks=freeze_ticks,
        verify_deploy_dp=verify_deploy_dp,
    )


def _make_grid_projector(rows: int = 6, cols: int = 9) -> TilePosProjector:
    tiles = [
        [
            {"heightType": 0, "buildableType": 1, "tileKey": "tile_road"}
            for _ in range(cols)
        ]
        for _ in range(rows)
    ]
    lvl = TilePosLevel.from_dict(
        {
            "stageId": "audit_stage",
            "code": "AUDIT-1",
            "levelId": "obt/main/level_audit_01",
            "name": "AUDIT-1",
            "height": rows,
            "width": cols,
            "view": [
                [0.0, -5.2, -8.8],
                [0.78, -5.8, -9.6],
            ],
            "tiles": tiles,
        }
    )
    return TilePosProjector(lvl)


# ---------------------------------------------------------------------------
# 1. [High-3] 清除假召唤物/装置 ID + 官方表免朝向推导与 100% 存在性核验
# ---------------------------------------------------------------------------


def test_high3_no_hallucinated_token_ids_and_symmetric_derivation() -> None:
    all_public_sets = (
        _NON_FACING_SUMMON_TOKEN_IDS,
        NON_FACING_SUMMON_TOKEN_IDS,
        FREE_SLOT_TOKEN_IDS,
        DIRECTIONAL_TOKEN_IDS,
        INSTANT_CONSUME_TOKEN_IDS,
        NON_RETREATABLE_TOKEN_IDS,
        WATER_PLATFORM_TOKEN_IDS,
        DYNAMIC_GRANT_TOKEN_IDS,
    )
    for token_set in all_public_sets:
        assert not (token_set & KNOWN_HALLUCINATED_FAKE_TOKEN_IDS)

    assert _NON_FACING_SUMMON_TOKEN_IDS == NON_FACING_SUMMON_TOKEN_IDS
    for real_id in (
        "token_10033_ela_grzmot",
        "token_10006_vodfox_doll",
        "token_10016_rfrost_mine",
        "token_10013_robin_mine",
        "token_10025_doroth_recttp",
        "trap_001_crate",
        "trap_044_duruin",
        "trap_040_canoe",
        "trap_478_xbcanoe",
    ):
        assert real_id in _NON_FACING_SUMMON_TOKEN_IDS

    # 有方向性的爆破装置、推进风机、电池、单向炮台严禁混入免朝向集合
    for directional_id in (
        "trap_045_dublst",
        "trap_009_battery",
        "trap_013_blower",
        "trap_007_ballis",
        "trap_043_dupilr",
    ):
        assert directional_id not in _NON_FACING_SUMMON_TOKEN_IDS

    # 纯函数 derive_non_facing_token_ids 对四向旋转对称 vs 单向射程的精确区分
    sample_ranges = {
        "r_self": {"grids": [{"row": 0, "col": 0}]},
        "r_cross": {
            "grids": [
                {"row": 0, "col": 0},
                {"row": 1, "col": 0},
                {"row": -1, "col": 0},
                {"row": 0, "col": 1},
                {"row": 0, "col": -1},
            ]
        },
        "r_front": {"grids": [{"row": 0, "col": 0}, {"row": 0, "col": 1}]},
    }
    sample_chars = {
        "token_sym_mine": {
            "name": "夹子",
            "description": "触发后对周围造成伤害",
            "profession": "TOKEN",
            "phases": [{"rangeId": "r_self"}],
        },
        "token_sym_cross": {
            "name": "巫恋娃娃",
            "description": "对周围敌人施加脆弱",
            "profession": "TOKEN",
            "phases": [{"rangeId": "r_cross"}],
        },
        "token_dir_front": {
            "name": "定向炮",
            "description": "攻击正前方",
            "profession": "TOKEN",
            "phases": [{"rangeId": "r_front"}],
        },
        "trap_dir_text": {
            "name": "单向弩台",
            "description": "向面前发射弩箭",
            "profession": "TRAP",
            "phases": [{"rangeId": None}],
        },
    }
    derived = derive_non_facing_token_ids(sample_chars, sample_ranges)
    assert derived == frozenset({"token_sym_mine", "token_sym_cross"})


def test_high3_official_character_table_100pct_existence() -> None:
    excel_dir_raw = os.environ.get("ARK_OFFICIAL_EXCEL_DIR", "").strip()
    if not excel_dir_raw:
        pytest.skip("未设置 ARK_OFFICIAL_EXCEL_DIR，跳过官方表真值核验")

    excel_dir = Path(excel_dir_raw)
    char_table = json.loads(
        (excel_dir / "character_table.json").read_text(encoding="utf-8")
    )
    range_table = json.loads(
        (excel_dir / "range_table.json").read_text(encoding="utf-8")
    )

    # 硬断言 1：免朝向集合及全部内置道具集合 100% 存在于官方 character_table.json
    for tid in _NON_FACING_SUMMON_TOKEN_IDS:
        assert tid in char_table, f"发现不存在于官方 character_table 的 ID: {tid}"
    for token_set in (
        FREE_SLOT_TOKEN_IDS,
        DIRECTIONAL_TOKEN_IDS,
        INSTANT_CONSUME_TOKEN_IDS,
        NON_RETREATABLE_TOKEN_IDS,
        WATER_PLATFORM_TOKEN_IDS,
        DYNAMIC_GRANT_TOKEN_IDS,
    ):
        for tid in token_set:
            assert tid in char_table, f"内置道具集合包含非官方 ID: {tid}"

    # 硬断言 2：内置免朝向集合完全包含于官方表纯函数结构化推导结果
    official_derived = derive_non_facing_token_ids(char_table, range_table)
    assert official_derived >= _NON_FACING_SUMMON_TOKEN_IDS

    # 硬断言 3：内置干员基础费用与再部署时间表 100% 匹配官方解包真值
    official_by_name: dict[str, tuple[int, int]] = {}
    for info in char_table.values():
        if not isinstance(info, dict):
            continue
        if info.get("isNotObtainable") or info.get("profession") in ("TOKEN", "TRAP"):
            continue
        nm = str(info.get("name") or "").strip()
        phases = info.get("phases") or []
        if not nm or not phases:
            continue
        last_kf = (phases[-1].get("attributesKeyFrames") or [{}])[-1].get("data") or {}
        if "cost" in last_kf and "respawnTime" in last_kf:
            official_by_name[nm] = (int(last_kf["cost"]), int(last_kf["respawnTime"]))

    for op_name, cost_val in OFFICIAL_OPERATOR_BASE_COSTS.items():
        assert op_name in official_by_name
        assert cost_val == official_by_name[op_name][0]
    for op_name, respawn_val in OFFICIAL_OPERATOR_RESPAWN_SECONDS.items():
        assert op_name in official_by_name
        assert respawn_val == official_by_name[op_name][1]


# ---------------------------------------------------------------------------
# 2. [Critical-5] battle_state.py 虚拟卡目标与机制字段白名单保留测试
# ---------------------------------------------------------------------------


def test_critical5_battle_state_preserves_virtual_card_mechanic_fields() -> None:
    raw_details = {
        "in_battle": True,
        "costs": 20,
        "stage_tokens": [
            {
                "id": "trap_087_allady",
                "name": "阿勒黛的卫护",
                "cost": 5,
                "count": 2,
                "targets_ally": True,
                "valid_cells": [[2, 3], [2, 4]],
                "adjacent_to_host": False,
                "limit_by_host_range": False,
                "instant_consume": True,
                "retreatable": False,
                "is_water_platform": False,
                "dynamic_grant": True,
                "max_uses": 3,
                "used_cnt": 1,
                "remaining_uses": 2,
            }
        ],
        "summon_cards": [
            {
                "key": "summon:kalts_mon3tr",
                "token_id": "token_10002_kalts_mon3tr",
                "owner_id": "char_003_kalts",
                "name": "Mon3tr",
                "cost": 10,
                "stock": 1,
                "targets_ally": False,
                "valid_cells": [[1, 2], [3, 4]],
                "adjacent_to_host": True,
                "limit_by_host_range": True,
                "instant_consume": False,
                "retreatable": True,
                "is_water_platform": False,
                "dynamic_grant": False,
                "max_uses": 5,
            }
        ],
    }
    rec = battle_state_to_record(raw_details, t_ms=1000)
    tok = rec["stage_tokens"][0]
    assert tok["targets_ally"] is True
    assert tok["valid_cells"] == [[2, 3], [2, 4]]
    assert tok["adjacent_to_host"] is False
    assert tok["limit_by_host_range"] is False
    assert tok["instant_consume"] is True
    assert tok["retreatable"] is False
    assert tok["is_water_platform"] is False
    assert tok["dynamic_grant"] is True
    assert tok["max_uses"] == 3
    assert tok["used_cnt"] == 1
    assert tok["remaining_uses"] == 2

    sc = rec["summon_cards"][0]
    assert sc["targets_ally"] is False
    assert sc["valid_cells"] == [[1, 2], [3, 4]]
    assert sc["adjacent_to_host"] is True
    assert sc["limit_by_host_range"] is True
    assert sc["instant_consume"] is False
    assert sc["retreatable"] is True
    assert sc["is_water_platform"] is False
    assert sc["dynamic_grant"] is False
    assert sc["max_uses"] == 5


# ---------------------------------------------------------------------------
# 3. [Critical-6/7], [High-7] & [Low-1] 动态发牌、瞬发道具、竹筏、机关限次与特殊回费
# ---------------------------------------------------------------------------


def _render_720p_frame_with_hand_cards(n_visible_slots: int) -> np.ndarray:
    lay = HandCardSlotLayout720p()
    frame = np.full((720, 1280, 3), (46, 52, 58), dtype=np.uint8)
    for slot_idx in range(n_visible_slots):
        rx, ry, rw, rh = lay.slot_rect_720p(slot_idx, n_visible_slots)
        # 顶角深色 DP 底带 + 中部高饱和立绘色块，模拟可见手牌卡槽实体
        frame[ry : ry + int(rh * 0.22), rx + 4 : rx + rw - 4] = (18, 20, 26)
        frame[ry + int(rh * 0.24) : ry + rh - 6, rx + 6 : rx + rw - 6] = (
            210 - slot_idx * 25,
            155,
            75 + slot_idx * 30,
        )
    return frame


def test_critical6_dynamic_grant_zero_count_activates_and_shifts_hand() -> None:
    lay = HandCardSlotLayout720p()
    stage_tokens = [
        {
            "id": "trap_006_antidr",
            "name": "干扰装置",
            "cost": 5,
            "count": 0,
            "dynamic_grant": True,
        }
    ]
    hand = [
        {"name": "芬", "available": True, "cooling": False, "cost": 11},
        {"name": "克洛丝", "available": True, "cooling": False, "cost": 11},
    ]

    # 第 1 拍：手牌栏仅渲染 2 张常规干员卡 -> 干扰器保持 count=0, available=False
    frame_2cards = _render_720p_frame_with_hand_cards(2)
    tok_before, _, hand_before = update_virtual_hand_from_frame(
        frame_2cards,
        stage_tokens=stage_tokens,
        hand=hand,
        layout=lay,
    )
    assert tok_before[0]["count"] == 0
    assert tok_before[0]["available"] is False
    assert [h["slot_index"] for h in hand_before] == [0, 1]

    # 第 2 拍：击杀奖励动态发牌进手牌栏最右侧（可见卡槽增至 3 张）
    frame_3cards = _render_720p_frame_with_hand_cards(3)
    tok_after, _, hand_after = update_virtual_hand_from_frame(
        frame_3cards,
        stage_tokens=stage_tokens,
        hand=hand,
        layout=lay,
    )
    assert tok_after[0]["available"] is True
    assert tok_after[0]["count"] == 1
    assert tok_after[0]["slot_index"] == 0
    assert tok_after[0]["rect"] == list(lay.slot_rect_720p(0, 3))
    # 常规干员卡槽与点击坐标整体向左顺移 1 槽（slot 1, 2），消除手牌错位
    assert [h["slot_index"] for h in hand_after] == [1, 2]
    assert hand_after[0]["rect"] == list(lay.slot_rect_720p(1, 3))
    assert hand_after[1]["rect"] == list(lay.slot_rect_720p(2, 3))


def test_critical7_instant_consume_non_retreatable_and_water_canoes() -> None:
    stage_tokens = [
        {"id": "trap_045_dublst", "name": "爆破装置", "count": 2},
        {"id": "trap_087_allady", "name": "阿勒黛的卫护", "count": 1},
        {"id": "trap_012_mine", "name": "源石地雷", "count": 2},
        {"id": "trap_040_canoe", "name": "水上平台", "count": 1},
        {"id": "trap_478_xbcanoe", "name": "竹筏", "count": 1},
    ]
    history = [
        {
            "type": "DeployToken",
            "id": "trap_045_dublst",
            "location": [3, 2],
            "direction": "Right",
        },
        {"type": "DeployToken", "id": "trap_087_allady", "location": [4, 2]},
        {"type": "DeployToken", "id": "trap_012_mine", "location": [5, 2]},
        {"type": "DeployToken", "id": "trap_040_canoe", "location": [2, 1]},
        {"type": "DeployToken", "id": "trap_478_xbcanoe", "location": [3, 1]},
    ]
    synth = synthesize_battle_state(
        {"costs": 30},
        ["芬"],
        history,
        stage_tokens=stage_tokens,
        unit_limit=8,
    )
    tok_by_id = {t["id"]: t for t in synth["stage_tokens"]}
    # 瞬发自毁/附着道具只扣库存 + 累加 used_cnt，绝不写入持久化 deployed_tokens
    assert tok_by_id["trap_045_dublst"]["count"] == 1
    assert tok_by_id["trap_045_dublst"]["used_cnt"] == 1
    assert tok_by_id["trap_087_allady"]["count"] == 0
    assert tok_by_id["trap_087_allady"]["used_cnt"] == 1

    dep_tok_ids = {dt["id"]: dt for dt in synth["deployed_tokens"]}
    assert "trap_045_dublst" not in dep_tok_ids
    assert "trap_087_allady" not in dep_tok_ids

    # 不可撤退道具地雷 retreatable == False，尝试撤退必须被拒绝
    assert dep_tok_ids["trap_012_mine"]["retreatable"] is False
    assert (
        attach_deployed_location(
            {"type": "RetreatToken", "id": "trap_012_mine", "location": [5, 2]},
            synth,
        )
        is None
    )

    # 双竹筏均识别为水上可上船平台（obstacle=False, is_water_platform=True）
    for canoe_id in ("trap_040_canoe", "trap_478_xbcanoe"):
        assert dep_tok_ids[canoe_id]["is_water_platform"] is True
        assert dep_tok_ids[canoe_id]["obstacle"] is False
        assert dep_tok_ids[canoe_id]["retreatable"] is False
    assert synth["water_platform_cells"] == [[1, 2], [1, 3]]
    assert synth["remaining_slots"] == 8

    # PurePythonActionChannel 在竹筏同格撤退干员时，严禁误删底层水上竹筏
    proj = _make_grid_projector()
    touch = _NoopTouchBackend()
    ctrl = ArknightsTouchController(
        touch,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch = PurePythonActionChannel(
        "AUDIT-1",
        controller=ctrl,
        projector=proj,
        require_diamond_detection=False,
        use_pause_for_deploy=False,
    )
    ch.update_context(
        {
            **synth,
            "deployed": [{"name": "芬", "row": 1, "col": 2}],
        }
    )
    assert ch.push_actions(
        [{"type": "Retreat", "name": "芬", "location": [2, 1]}]
    )
    remaining_token_ids = {t["id"] for t in ch._context_deployed_tokens}
    assert "trap_040_canoe" in remaining_token_ids


def test_high7_stage_device_max_uses_auto_filter_and_aura_suppression() -> None:
    devices = [
        {"id": "trap_008_farm", "name": "指挥终端", "row": 1, "col": 1},
        {
            "id": "trap_025_prison",
            "name": "禁锢装置",
            "row": 2,
            "col": 2,
            "max_uses": 2,
        },
        {
            "id": "trap_auto_heal",
            "name": "自动医疗桩",
            "row": 3,
            "col": 3,
            "is_auto_skill": True,
        },
        {
            "id": "trap_auto_type",
            "name": "自动充能桩",
            "row": 3,
            "col": 4,
            "skill_type": "AUTO",
        },
    ]
    vis_ready = {"@1,1": True, "@2,2": True, "@3,3": True, "@3,4": True}

    # 触发 1 次指挥终端（max_uses=1 -> 归零锁死）与 1 次禁锢装置（剩 1 次）
    hist_1 = [
        {"type": "SkillDevice", "id": "trap_008_farm", "location": [1, 1]},
        {"type": "SkillDevice", "id": "trap_025_prison", "location": [2, 2]},
    ]
    st1 = synthesize_battle_state(
        {"costs": 20},
        ["芬"],
        hist_1,
        stage_devices=devices,
        entity_skill_ready_by_key=vis_ready,
    )
    devs_1 = {d["id"]: d for d in st1["stage_devices"]}
    assert devs_1["trap_008_farm"]["remaining_uses"] == 0
    assert devs_1["trap_008_farm"]["skill_ready"] is False
    assert (
        attach_deployed_location(
            {"type": "SkillDevice", "id": "trap_008_farm", "location": [1, 1]},
            st1,
        )
        is None
    )
    assert devs_1["trap_025_prison"]["remaining_uses"] == 1
    assert devs_1["trap_025_prison"]["skill_ready"] is True
    assert devs_1["trap_auto_heal"]["skill_ready"] is False
    assert devs_1["trap_auto_type"]["skill_ready"] is False

    # 视觉检测：漫过检测框四周边框的匀质医疗绿光滤镜必须被抑制，居中紧凑图标正常触发
    aura_frame = np.full((720, 1280, 3), (38, 42, 46), dtype=np.uint8)
    aura_frame[258:342:2, 608:676] = (70, 210, 95)
    res_aura = detect_device_or_summon_skill_ready(
        aura_frame, (640.0, 400.0), coord_space="720p"
    )
    assert res_aura.ready is False

    badge_frame = np.full((720, 1280, 3), (38, 42, 46), dtype=np.uint8)
    badge_frame[290:308, 632:650] = (45, 235, 85)
    res_badge = detect_device_or_summon_skill_ready(
        badge_frame, (640.0, 400.0), coord_space="720p"
    )
    assert res_badge.ready is True
    assert res_badge.dominant_color == "green"


def test_low1_special_dp_regen_stages_no_false_ghost_rollback() -> None:
    pending_ls6 = {
        "action": {"type": "Deploy", "name": "Lancet-2"},
        "prev_costs": 15,
        "prev_t_ms": 1000,
        "in_2x": True,
        "expected_cost": 3,
        "potential_cost_tolerance": 0.0,
    }
    # LS-6 零自然回费：真实落位扣 3 费后 3 秒仍为 12 费 -> 非幽灵部署
    assert (
        _is_unspent_ghost_deploy(
            pending_ls6,
            {"synthesized": True, "costs": 12, "t_ms": 4000},
            1.5,
            disable_natural_cost_regen=True,
        )
        is False
    )
    # LS-6 零自然回费：未落位幽灵部署 3 秒后仍停在 15 费 -> 精确识别为幽灵部署
    assert (
        _is_unspent_ghost_deploy(
            pending_ls6,
            {"synthesized": True, "costs": 15, "t_ms": 4000},
            1.5,
            disable_natural_cost_regen=True,
        )
        is True
    )
    # CE-6 慢回费（cost_regen_scale=0.5）：2x 下每秒涨 1 DP，3s 未落位涨到 18 费 -> 幽灵
    assert (
        _is_unspent_ghost_deploy(
            pending_ls6,
            {"synthesized": True, "costs": 18, "t_ms": 4000},
            1.5,
            cost_regen_scale=0.5,
        )
        is True
    )


# ---------------------------------------------------------------------------
# 4. [Critical-2 真机端] 开局静态红门/红地板基线差分 + 细长血条几何 + 51 关回归
# ---------------------------------------------------------------------------


def test_critical2_static_red_gate_suppression_and_thin_bar_geometry() -> None:
    proj = _make_grid_projector(rows=6, cols=9)
    vtp = VisualTacticalPerceptionTracker(projector=proj)

    base_1080 = np.full((1080, 1920, 3), (52, 54, 58), dtype=np.uint8)
    # 格 (2, 1) 红门粗方框、格 (3, 4) 大块暖红地板、格 (2, 6) 灰路面无黑框红流光
    p1080 = proj.scale_to_resolution(1920, 1080)
    gx, gy = (int(round(v)) for v in p1080.tile_to_pixel(2, 1))
    base_1080[gy - 45 : gy + 45, gx - 42 : gx - 28] = (225, 32, 30)
    base_1080[gy - 45 : gy + 45, gx + 28 : gx + 42] = (225, 32, 30)
    base_1080[gy - 45 : gy - 32, gx - 42 : gx + 42] = (225, 32, 30)

    fx, fy = (int(round(v)) for v in p1080.tile_to_pixel(3, 4))
    base_1080[fy - 35 : fy + 35, fx - 45 : fx + 45] = (198, 55, 38)

    tx, ty = (int(round(v)) for v in p1080.tile_to_pixel(2, 6))
    base_1080[ty - 10 : ty + 10, tx - 40 : tx + 40] = (62, 64, 68)
    base_1080[ty - 1 : ty + 2, tx - 22 : tx + 22] = (225, 42, 38)

    for _ in range(2):
        obs_empty = vtp.observe(base_1080)
        cells = obs_empty["coarse_visual_grid"]["cells"]
        assert sum(1 for row in cells for c in row if c[1] >= 1) == 0

    # 交战帧：格 (2, 3) 出现 3px 细长水平红血条 + 右侧纯黑空血槽 + 上下 1px 黑底框
    combat_1080 = base_1080.copy()
    ex, ey = (int(round(v)) for v in p1080.tile_to_pixel(2, 3))
    bar_y = ey - 28
    combat_1080[bar_y - 1 : bar_y + 4, ex - 24 : ex + 24] = (14, 15, 18)
    combat_1080[bar_y : bar_y + 3, ex - 23 : ex + 8] = (232, 46, 36)

    obs_combat = vtp.observe(combat_1080)
    combat_cells = obs_combat["coarse_visual_grid"]["cells"]
    assert combat_cells[2][3][1] >= 1


def test_critical2_live51_screenshots_regression() -> None:
    live_dir_raw = os.environ.get("ARK_LADDER51_LIVE_DIR", "").strip()
    if not live_dir_raw:
        pytest.skip("未设置 ARK_LADDER51_LIVE_DIR，跳过 51 关实机截图伪血条回归")

    live_dir = Path(live_dir_raw)
    eps_root = live_dir / "runs" / "episodes"
    tile_pos_dir = live_dir / "tile_pos_51"
    ep_dirs = sorted(p for p in eps_root.glob("*/*") if (p / "episode.json").is_file())
    assert len(ep_dirs) >= 51

    rec = HudRecognizer()
    first_frame_hits = 0
    first_frame_total = 0
    opening_hits = 0
    opening_total = 0
    red_gate_stages = {"1-6", "1-7", "2-6", "3-4", "4-4"}
    red_gate_hits = 0
    combat_hp_hits = 0
    combat_motion_hits = 0
    latencies_ms: list[float] = []

    for ep_dir in ep_dirs:
        ep = json.loads((ep_dir / "episode.json").read_text(encoding="utf-8"))
        sid = str(ep.get("stage_id") or "")
        scode = str(ep.get("stage_code") or "")
        shots = sorted((ep_dir / "shots").glob("pv_tick_*.png"))
        if not shots:
            continue
        lvl = load_tile_pos_level(sid, [str(tile_pos_dir)]) or load_tile_pos_level(
            scode, [str(tile_pos_dir)]
        )
        proj = TilePosProjector(lvl) if lvl is not None else None
        vtp = VisualTacticalPerceptionTracker(projector=proj)

        for idx_s, sp in enumerate(shots[:2]):
            with Image.open(sp) as im:
                rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            ho = rec.recognize(rgb_arr)
            if not ho.in_battle or (ho.kills not in (0, None)):
                continue
            t0 = time.perf_counter()
            res = vtp.observe(rgb_arr)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            cells = res["coarse_visual_grid"]["cells"]
            has_hp = any(c[1] >= 1 for row in cells for c in row)
            opening_total += 1
            if idx_s == 0:
                first_frame_total += 1
                if has_hp:
                    first_frame_hits += 1
            if has_hp:
                opening_hits += 1
                if scode in red_gate_stages:
                    red_gate_hits += 1

        mid = len(shots) // 2
        for sp in shots[mid : mid + 2]:
            with Image.open(sp) as im:
                rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            t0 = time.perf_counter()
            res = vtp.observe(rgb_arr)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            cells = res["coarse_visual_grid"]["cells"]
            if any(c[1] >= 1 for row in cells for c in row):
                combat_hp_hits += 1
            if any(c[2] > 0.0 for row in cells for c in row):
                combat_motion_hits += 1

    assert first_frame_total >= 50
    assert first_frame_hits == 0
    assert red_gate_hits == 0
    assert (opening_hits / float(max(1, opening_total))) < 0.05
    assert combat_hp_hits >= 30
    assert combat_motion_hits >= 80
    assert statistics.median(latencies_ms) < 35.0


# ---------------------------------------------------------------------------
# 5. [Critical-9] 再部署冷却恢复 + 纯视觉在场干员阵亡退场与空地板零血修正
# ---------------------------------------------------------------------------


def test_critical9_respawn_cooldown_recovery_and_visual_defeat_eviction() -> None:
    assert resolve_operator_respawn_seconds("砾") == pytest.approx(19.5)
    assert resolve_operator_respawn_seconds("芬") == pytest.approx(71.5)
    assert resolve_operator_respawn_seconds(
        "未知快活", subprofession="executor"
    ) == pytest.approx(19.5)

    proj = _make_grid_projector(rows=5, cols=8)
    vtp = VisualTacticalPerceptionTracker(projector=proj)
    empty_frame = np.full((720, 1280, 3), (48, 52, 56), dtype=np.uint8)
    vtp.observe(empty_frame, deployed=[])

    # 部署干员“砾”在 (2, 3)：绘制高对比暖色/紫褐色前景干员立绘（不含亮蓝血条色）
    occupied_frame = empty_frame.copy()
    ax, ay = (int(round(v)) for v in proj.tile_to_pixel(2, 3))
    occupied_frame[ay - 28 : ay + 24, ax - 24 : ax + 24] = (215, 175, 95)
    occupied_frame[ay - 14 : ay + 10, ax - 12 : ax + 12] = (145, 78, 128)
    dep_list = [{"name": "砾", "row": 2, "col": 3}]
    for _ in range(3):
        res_alive = vtp.observe(occupied_frame, deployed=dep_list)
        assert res_alive["ally_status_by_name"]["砾"]["hp_ratio_coarse"] == 1.0
        assert res_alive["ally_status_by_name"]["砾"]["empty_floor_detected"] is False

    # 干员阵亡离场，格子退回开局空地板 -> hp_ratio_coarse 置 0.0（绝不报 1.0）
    for _ in range(2):
        res_dead = vtp.observe(empty_frame, deployed=dep_list)
    assert res_dead["ally_status_by_name"]["砾"]["empty_floor_detected"] is True
    assert res_dead["ally_status_by_name"]["砾"]["hp_ratio_coarse"] == 0.0

    class _VtpDetectorAdapter:
        def __init__(self, tracker: VisualTacticalPerceptionTracker) -> None:
            self._tracker = tracker

        def detect_tactical_perception(
            self,
            frame: Any,
            deployed: list[dict[str, Any]],
            *,
            camera_shift: float | None = None,
        ) -> dict[str, Any]:
            return self._tracker.observe(
                frame, deployed=deployed, camera_shift=camera_shift
            )

    observed_states: list[dict[str, Any]] = []

    class _ScriptedPolicy:
        def decide(
            self,
            state: dict[str, Any],
            history: list[dict[str, Any]],
            *,
            t: int,
        ) -> dict[str, Any] | None:
            del history, t
            observed_states.append(json.loads(json.dumps(state)))
            t_sec = float(state.get("battle_seconds") or 0.0)
            dep_names = {d["name"] for d in state.get("deployed") or ()}
            hand_by_name = {h["name"]: h for h in state.get("hand") or ()}
            if (
                "砾" not in dep_names
                and "砾" in hand_by_name
                and hand_by_name["砾"].get("available") is True
                and not hand_by_name["砾"].get("cooling")
                and t_sec in (1.0, 35.0)
            ):
                return {
                    "type": "Deploy",
                    "name": "砾",
                    "location": [3, 2],
                    "direction": "Right",
                }
            return None

    loop_vtp = VisualTacticalPerceptionTracker(projector=proj)
    samples: list[TickSample] = []
    timeline = [
        (0, 20, empty_frame),
        (1000, 21, empty_frame),
        (2000, 14, occupied_frame),
        (3500, 15, occupied_frame),
        (5500, 17, occupied_frame),
        (6500, 18, empty_frame),
        (7500, 19, empty_frame),
        (8500, 20, empty_frame),
        (9500, 21, empty_frame),
        (10500, 22, empty_frame),
        (11500, 23, empty_frame),
        (12500, 24, empty_frame),
        (15000, 26, empty_frame),
        (35000, 46, empty_frame),
        (36000, 39, occupied_frame),
    ]
    for idx_t, (t_ms, dp_val, frm) in enumerate(timeline):
        samples.append(
            TickSample(
                heartbeat_ok=True,
                state={
                    "in_battle": True,
                    "t_ms": t_ms,
                    "costs": dp_val,
                    "kills": idx_t,
                },
                frame=frm,
                battle_active=True,
            )
        )

    ch = _DummyChannel()
    cfg = _make_test_loop_cfg(
        gate_change_ticks=1,
        freeze_ticks=0,
        verify_deploy_dp=False,
    )
    stats = battle_decision_loop(
        channel=ch,
        policy=_ScriptedPolicy(),
        tick_samples=samples,
        cfg=cfg,
        squad_names=["砾", "芬"],
        stage_meta={"unit_limit": 8},
        v9_visual_detector=_VtpDetectorAdapter(loop_vtp),
    )

    assert len(ch.sent) == 2
    assert stats.actions_sent == 2

    st_at_15s = next(s for s in observed_states if s.get("battle_seconds") == 15.0)
    assert st_at_15s["deployed"] == []
    assert st_at_15s["remaining_slots"] == 8
    gravel_15s = next(h for h in st_at_15s["hand"] if h["name"] == "砾")
    assert gravel_15s["cooling"] is True
    assert gravel_15s["available"] is False

    st_at_35s = next(s for s in observed_states if s.get("battle_seconds") == 35.0)
    gravel_35s = next(h for h in st_at_35s["hand"] if h["name"] == "砾")
    assert gravel_35s["cooling"] is False
    assert gravel_35s["available"] is True

    st_at_36s = next(s for s in observed_states if s.get("battle_seconds") == 36.0)
    assert [d["name"] for d in st_at_36s["deployed"]] == ["砾"]
    assert st_at_36s["remaining_slots"] == 7


# ---------------------------------------------------------------------------
# 6. [Critical-10] & [Medium-2] 独立纯视觉闭环 3★ 稳态结算防污判与 12 局回归
# ---------------------------------------------------------------------------


def _load_test_font(size: int = 26) -> Any:
    for name in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _make_red_terrain_battle_and_3star_frames() -> tuple[
    np.ndarray, np.ndarray, np.ndarray
]:
    cfg = HudRoiConfig()
    battle = np.full((720, 1280, 3), (44, 48, 56), dtype=np.uint8)
    # 顶栏常驻大块红地形（hp_bar_red_pixels >> 90）
    hx, hy, hw, hh = cfg.hp_bar_roi
    battle[hy : hy + hh, hx + hw // 2 : hx + hw] = (212, 24, 24)
    px, py, pw, ph = cfg.pause_roi
    battle[py + 6 : py + ph - 6, px + 10 : px + 18] = (248, 248, 248)
    battle[py + 6 : py + ph - 6, px + 28 : px + 36] = (248, 248, 248)
    font = _load_test_font(26)
    for roi, txt in ((cfg.life_roi, "3"), (cfg.cost_digit_roi, "18")):
        rx, ry, rw, rh = roi
        battle[ry : ry + rh, rx : rx + rw] = (24, 28, 36)
        p_im = Image.fromarray(battle[ry : ry + rh, rx : rx + rw], mode="RGB")
        ImageDraw.Draw(p_im).text((12, 6), txt, fill=(246, 248, 252), font=font)
        battle[ry : ry + rh, rx : rx + rw] = np.asarray(p_im, dtype=np.uint8)

    # 3 星 MISSION RESULTS 结算页几何特征
    settle = np.full((720, 1280, 3), 26, dtype=np.uint8)
    for bx in range(72, 328, 32):
        settle[182:248, bx : bx + 18] = (244, 246, 248)
    settle[268:280, 74:224] = (234, 236, 238)
    settle[458:488, 65:112] = (45, 175, 235)
    settle[465:489, 132:398] = (145, 148, 150)
    settle[555:705, 0:1280] = (232, 234, 238)
    for sx in (75, 145, 215):
        settle[305:345, sx + 8 : sx + 52] = (42, 198, 235)
    settle[410:438, 64:96] = (238, 152, 32)

    lobby = np.full((720, 1280, 3), (95, 110, 130), dtype=np.uint8)
    return battle, settle, lobby


def test_critical10_standalone_3star_settle_not_polluted_by_red_terrain() -> None:
    battle_f, settle_f, lobby_f = _make_red_terrain_battle_and_3star_frames()
    script_frames = [
        battle_f,
        battle_f,
        settle_f,
        settle_f,
        settle_f,
        lobby_f,
        lobby_f,
    ]
    idx_box = {"i": 0}
    fake_now = {"t": 0.0}

    def _cap() -> np.ndarray:
        i = min(idx_box["i"], len(script_frames) - 1)
        idx_box["i"] += 1
        fake_now["t"] += 0.25
        return script_frames[i]

    res = run_standalone_pure_combat(
        screencap_fn=_cap,
        touch_backend=_NoopTouchBackend(),
        stage_meta={"stage_code": "2-7", "initial_life": 3},
        policy_fn=lambda *_args, **_kwargs: None,
        squad_names=["芬", "克洛丝"],
        package_name="org.arkautoplay.arklocal",
        heartbeat_s=0.0,
        clock=lambda: fake_now["t"],
        sleep_fn=lambda _s: None,
    )
    assert res.ok is True
    assert res.battle_result == "win"
    assert res.stars == 3
    assert res.leak_detected is False
    assert res.three_star_confirmed is True
    assert res.strict_zero_leak_win is True


def test_critical10_live51_12_red_terrain_3star_wins_zero_false_leak() -> None:
    live_dir_raw = os.environ.get("ARK_LADDER51_LIVE_DIR", "").strip()
    if not live_dir_raw:
        pytest.skip("未设置 ARK_LADDER51_LIVE_DIR，跳过 12 局 3★ 胜局回归核验")

    live_dir = Path(live_dir_raw)
    summary = json.loads(
        (live_dir / "live_eval_summary.json").read_text(encoding="utf-8")
    )
    target_12 = {
        "0-6",
        "0-7",
        "1-1",
        "1-9",
        "2-6",
        "2-7",
        "2-8",
        "2-10",
        "3-3",
        "3-7",
        "4-6",
        "4-9",
    }
    eps_by_code = {e["stage_code"]: e for e in summary["episodes"]}
    rec = HudRecognizer()

    checked = 0
    for sc in sorted(target_12):
        assert sc in eps_by_code
        ep_dir = live_dir / "runs" / "episodes"
        matching_dirs = [
            p
            for p in sorted(ep_dir.glob("*/*"))
            if (p / "episode.json").is_file()
            and json.loads((p / "episode.json").read_text(encoding="utf-8")).get(
                "stage_code"
            )
            == sc
        ]
        assert matching_dirs
        cur_dir = matching_dirs[-1]
        shots = sorted((cur_dir / "shots").glob("pv_tick_*.png"))
        assert shots

        step = max(1, len(shots) // 16)
        sampled = shots[::step]
        rec.reset()
        trk = PureVisualHudTracker()
        for idx_s, sp in enumerate(sampled):
            with Image.open(sp) as im:
                obs = rec.recognize(im)
                trk.update(obs, now_s=idx_s * 1.2)

        assert rec.leak_detected is False, f"{sc} 仍误报 rec.leak_detected"
        assert trk.leak_detected is False, f"{sc} 仍误报 trk.leak_detected"
        assert trk.life_drop_confirmed is False, f"{sc} 误报 life_drop_confirmed"

        steady_shots = sorted((cur_dir / "shots").glob("*steady*_settle.png"))
        if steady_shots:
            with Image.open(steady_shots[-1]) as sim:
                cls = classify_post_battle_screen(
                    sim,
                    hud_recognizer=rec,
                    leak_detected=trk.life_drop_confirmed,
                )
                assert cls.stars == 3, f"{sc} 稳态结算星级识别异常: {cls.stars}"
                assert cls.three_star_confirmed is True
        checked += 1

    assert checked == 12


# ---------------------------------------------------------------------------
# 7. [High-8] & [Low-2] AdaptiveDecisionGate 缺费防 0.0、官方基础费与 importorskip
# ---------------------------------------------------------------------------


def test_high8_adaptive_gate_skips_none_cost_and_auto_fills_official_costs() -> None:
    state_no_cost = {
        "in_speedup": True,
        "costs": 8,
        "kills": 0,
        "remaining_slots": 8,
        "hand": [
            {"name": "芬", "available": True, "cooling": False},
            {"name": "克洛丝", "available": True, "cooling": False, "cost": None},
        ],
    }
    assert _extract_affordable_hand_keys(state_no_cost) == frozenset()

    gate = AdaptiveDecisionGate(max_skip_ticks=6)
    inv0, rsn0 = gate.should_invoke_policy(state_no_cost)
    assert inv0 is True and rsn0 == "first_tick"

    # 下一拍自动补齐真实费用（芬=11, 克洛丝=11），DP=10 尚未买得起 -> 安全跳过
    state_dp10 = {
        "in_speedup": True,
        "costs": 10,
        "kills": 0,
        "remaining_slots": 8,
        "hand": [
            {"name": "芬", "available": True, "cooling": False, "cost": 11},
            {"name": "克洛丝", "available": True, "cooling": False, "cost": 11},
        ],
    }
    inv1, _ = gate.should_invoke_policy(state_dp10)
    assert inv1 is False

    # DP 涨到 11 跨过门槛 -> 立刻精准触发 new_affordable_card 唤醒策略推理！
    state_dp11 = {
        **state_dp10,
        "costs": 11,
    }
    inv2, rsn2 = gate.should_invoke_policy(state_dp11)
    assert inv2 is True
    assert rsn2 == "new_affordable_card"

    # 未传 cost_by_name 时自动从官方干员基础费用表填充手牌 cost
    _, resolved_sq, norm_meta = _resolve_squad_and_stage_meta(
        {"stage_code": "1-7"},
        ["芬", "克洛丝", "砾"],
    )
    assert resolved_sq == ["芬", "克洛丝", "砾"]
    assert norm_meta["cost_by_name"]["芬"] == resolve_operator_base_cost("芬") == 11
    assert norm_meta["cost_by_name"]["克洛丝"] == 11
    assert norm_meta["cost_by_name"]["砾"] == 8

    captured_hand: list[dict[str, Any]] = []

    class _CaptureHandPolicy:
        def decide(
            self,
            state: dict[str, Any],
            history: list[dict[str, Any]],
            *,
            t: int,
        ) -> dict[str, Any] | None:
            del history, t
            captured_hand.extend(state.get("hand") or [])
            return None

    battle_decision_loop(
        channel=_DummyChannel(),
        policy=_CaptureHandPolicy(),
        tick_samples=[
            TickSample(
                heartbeat_ok=True,
                state={"in_battle": True, "t_ms": 0, "costs": 10, "kills": 0},
                battle_active=True,
            )
        ],
        cfg=_make_test_loop_cfg(gate_change_ticks=1, freeze_ticks=0),
        squad_names=["芬", "砾"],
        stage_meta=None,
    )
    hand_costs = {c["name"]: c.get("cost") for c in captured_hand}
    assert hand_costs == {"芬": 11, "砾": 8}


def test_low2_client_onnx_test_uses_importorskip_for_unified_policy() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    onnx_test_file = repo_root / "client" / "tests" / "test_export_onnx_and_quantize.py"
    src = onnx_test_file.read_text(encoding="utf-8")
    assert "pytest.importorskip(" in src
    assert '"unified_policy"' in src
    assert "from unified_policy" not in src
