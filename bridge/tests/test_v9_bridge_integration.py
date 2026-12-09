"""v9 真机视觉与触控闭环 5 处接口全链路单元测试（100% 零 MAA 运行时依赖）。

覆盖外审报告第 5.4 节全部 5 处接口：
1. 可插拔策略执行器协议（支持 unified_v8/v9 注入、关卡绑定与单局自动重置）；
2. battle_state 白名单扩展、虚拟实体台账、满人口免占槽箱子部署、混排手牌定位；
3. attach_deployed_location 场地预置机关 Skill 直通与坐标级箱子/召唤物 Retreat；
4. 无朝向瞬发道具免菱形二段滑直投 + 多同名箱子按坐标精确撤回；
5. 纯 Python 手牌冷却/灰阶检测 + 机关绿/金就绪检测接入 loop_runner，及零 MAA 断言。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ark_core.perception import BattleCameraModel, TilePosLevel, TilePosProjector
from client.input import ArknightsTouchController, CoordinateMapper

from bridge.battle_state import STATE_PROTOCOL_VERSION, battle_state_to_record
from bridge.loop_runner import (
    LoopRunConfig,
    MilestoneStage,
    PluggablePolicyAdapter,
    TickSample,
    _build_stage_visual_detectors,
    attach_deployed_location,
    battle_decision_loop,
    load_loop_config,
    load_loop_policy,
    synthesize_battle_state,
)
from bridge.pure_action_channel import PurePythonActionChannel
from bridge.v9_perception import (
    EntitySkillReadyTracker,
    HandCardSlotLayout720p,
    detect_device_or_summon_skill_ready,
    detect_hand_card_status,
    segment_hand_card_slots,
    update_virtual_hand_from_frame,
)


def _make_run_cfg(**overrides: Any) -> LoopRunConfig:
    base: dict[str, Any] = {
        "heartbeat_s": 1.0,
        "chain_timeout_s": 300.0,
        "shell_timeout_s": 60.0,
        "settle_timeout_s": 60.0,
        "pre_retry_attempts": 1,
        "pre_retry_idle_wait_s": 5.0,
        "no_state_timeout_ticks": 5,
        "max_model_actions": 64,
        "support_unit_usage": 0,
        "channel_mode": "pure_touch",
        "gate_change_ticks": 0,
        "freeze_ticks": 0,
    }
    base.update(overrides)
    return LoopRunConfig(**base)


class _SpyTouchBackend:
    def __init__(self) -> None:
        self.events: list[tuple[str, tuple[int, ...]]] = []

    @property
    def name(self) -> str:
        return "spy_touch_v9"

    def is_available(self) -> bool:
        return True

    def touch_down(self, contact: int, x: int, y: int) -> None:
        self.events.append(("down", (contact, x, y)))

    def touch_move(self, contact: int, x: int, y: int) -> None:
        self.events.append(("move", (contact, x, y)))

    def touch_up(self, contact: int) -> None:
        self.events.append(("up", (contact,)))

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        del hold_ms
        self.events.append(("tap", (x, y)))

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
        self.events.append(("swipe", (x1, y1, x2, y2)))

    def key_press(self, android_keycode: int) -> None:
        self.events.append(("key", (android_keycode,)))


def _make_highland_projector() -> TilePosProjector:
    tiles = [
        [
            {"heightType": 0, "buildableType": 1, "tileKey": "tile_road"}
            for _ in range(11)
        ]
        for _ in range(8)
    ]
    tiles[5][7] = {"heightType": 1, "buildableType": 2, "tileKey": "tile_wall"}
    lvl = TilePosLevel.from_dict(
        {
            "stageId": "main_04-04",
            "code": "4-4",
            "levelId": "obt/main/level_main_04-04",
            "name": "4-4",
            "height": 8,
            "width": 11,
            "view": [
                [0.0, -5.6, -8.92],
                [0.7989417447890186, -6.1, -9.784485156868895],
            ],
            "tiles": tiles,
        }
    )
    return TilePosProjector(lvl)


def _draw_wheel_at_1080p(cx: int, cy: int) -> np.ndarray:
    frame = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    yy, xx = np.mgrid[cy - 55 : cy + 55, cx - 55 : cx + 55]
    ring = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 45**2
    frame[cy - 55 : cy + 55, cx - 55 : cx + 55][ring] = (20, 20, 25)
    for ax, ay in ((cx, cy - 108), (cx, cy + 108), (cx - 108, cy), (cx + 108, cy)):
        frame[ay - 16 : ay + 16, ax - 16 : ax + 16] = (245, 245, 245)
    return frame


# ---------------------------------------------------------------------------
# 缺口 1：可插拔策略执行器加载协议（支持 unified_v8 / unified_v9）
# ---------------------------------------------------------------------------


def test_pluggable_policy_protocol_supports_v8_v9_stage_binding_and_episode_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """支持注入或按模块路径装载外部策略，自动绑定 stage/roster 并在每局重置台账。"""

    class _MockStagePolicyExecutor:
        def __init__(
            self,
            model_spec: str = "unified_v9",
            *,
            stage: str | None = None,
            roster: list[dict[str, Any]] | None = None,
            checkpoint_path: Path | None = None,
            retreat_min_prob: float = 0.45,
        ) -> None:
            self.model_spec = model_spec
            self.checkpoint_path = checkpoint_path
            self.retreat_min_prob = retreat_min_prob
            self.bound_stages: list[tuple[str, list[str]]] = []
            self.reset_calls = 0
            self.seen_times: list[float] = []
            self._stale_pending: str | None = "dirty_plan_from_prev_run"
            if stage is not None and roster is not None:
                self.set_stage(stage, roster)

        def set_stage(self, stage: str, roster: list[dict[str, Any]]) -> None:
            self.bound_stages.append((stage, [str(o["name"]) for o in roster]))
            self.reset_episode()

        def reset_episode(self) -> None:
            self.reset_calls += 1
            self._stale_pending = None

        def decide(
            self,
            battle_state: dict[str, Any],
            history: list[dict[str, Any]],
            *,
            t: float = 0.0,
        ) -> dict[str, Any] | None:
            assert self._stale_pending is None, "开局必须已清空残留挂起计划"
            self.seen_times.append(float(t))
            if not history and battle_state.get("remaining_slots") == 0:
                return {
                    "type": "Deploy",
                    "v9_kind": "stage_token",
                    "id": "trap_001_crate",
                    "token_id": "trap_001_crate",
                    "name": "Roadblock",
                    "location": [4, 2],
                    "direction": "Right",
                }
            return None

    fake_mod = types.ModuleType("_synthetic_ext_policy_mod")
    fake_mod.StagePolicyExecutor = _MockStagePolicyExecutor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_synthetic_ext_policy_mod", fake_mod)

    stage = MilestoneStage(
        stage_id="main_04-04",
        stage_code="4-4",
        ref_job_id=404,
        ref_episode_dir="",
        total_proxy=8,
        opers=[{"name": "芬", "skill": 1}, {"name": "星熊", "skill": 2}],
    )
    ckpt_file = tmp_path / "model_v9.bin"
    ckpt_file.write_bytes(b"stub")

    # 1. 通过配置 + 模块工厂加载 unified_v9 / unified_v8（零硬编码绝对路径）
    cfg_json = tmp_path / "loop_v9.json"
    cfg_json.write_text(
        """
        {
          "policy_spec": "unified_v9",
          "policy_factory": "_synthetic_ext_policy_mod:StagePolicyExecutor",
          "policy_kwargs": {"retreat_min_prob": 0.52, "_comment": "ignored"},
          "paths": {"ckpt": "model_v9.bin"},
          "run": {
            "heartbeat_s": 1.0,
            "chain_timeout_s": 120,
            "shell_timeout_s": 60,
            "settle_timeout_s": 60,
            "pre_retry_attempts": 1,
            "pre_retry_idle_wait_s": 5,
            "no_state_timeout_ticks": 5,
            "max_model_actions": 32,
            "support_unit_usage": 0,
            "channel_mode": "pure_touch"
          },
          "stages": [
            {
              "stage_id": "main_04-04",
              "stage_code": "4-4",
              "ref_job_id": 404,
              "total_proxy": 8,
              "opers": [{"name": "芬"}, {"name": "星熊"}]
            }
          ]
        }
        """,
        encoding="utf-8",
    )
    loaded_cfg = load_loop_config(cfg_json)
    assert loaded_cfg.policy_spec == "unified_v9"
    assert loaded_cfg.policy_factory == "_synthetic_ext_policy_mod:StagePolicyExecutor"
    assert loaded_cfg.policy_kwargs == {"retreat_min_prob": 0.52}

    pol_v9 = load_loop_policy(
        stage=stage,
        policy_spec=loaded_cfg.policy_spec,
        policy_factory=loaded_cfg.policy_factory,
        ckpt_path=loaded_cfg.ckpt_path,
        policy_kwargs=loaded_cfg.policy_kwargs,
    )
    assert isinstance(pol_v9, PluggablePolicyAdapter)
    exec_obj = pol_v9.executor
    assert exec_obj.model_spec == "unified_v9"
    assert exec_obj.checkpoint_path == ckpt_file.resolve()
    assert exec_obj.retreat_min_prob == pytest.approx(0.52)
    assert exec_obj.bound_stages == [("main_04-04", ["芬", "星熊"])]

    # 2. 上局残留脏状态时，新一局自动触发 reset_episode 并传入 battle_seconds
    exec_obj._stale_pending = "dirty_leftover"
    resets_before = exec_obj.reset_calls

    spy_touch = _SpyTouchBackend()
    ctrl = ArknightsTouchController(
        spy_touch,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch = PurePythonActionChannel(
        "4-4",
        controller=ctrl,
        projector=BattleCameraModel.default_720p(rows=8, cols=11),
        device_width=1280,
        device_height=720,
    )
    samples = [
        TickSample(
            {
                "in_battle": True,
                "costs": 20,
                "kills": 0,
                "total_kills": 30,
                "t_ms": 1000,
                "stage_tokens": [
                    {
                        "id": "trap_001_crate",
                        "name": "Roadblock",
                        "cost": 5,
                        "count": 2,
                        "available": True,
                    }
                ],
            }
        ),
        TickSample(
            {
                "in_battle": True,
                "costs": 17,
                "kills": 1,
                "total_kills": 30,
                "t_ms": 3000,
            }
        ),
    ]
    stats = battle_decision_loop(
        channel=ch,
        policy=pol_v9,
        tick_samples=samples,
        cfg=_make_run_cfg(),
        squad_names=[],
        stage_meta={"max_dp": 99},
    )
    assert exec_obj.reset_calls == resets_before + 1
    assert exec_obj.seen_times == [0.0, 2.0]
    assert stats.terminal_cause == "stream_end"

    # 3. 直接注入已构造的 unified_v8 实例同样自动绑定关卡并重置
    raw_v8_inst = _MockStagePolicyExecutor("unified_v8")
    pol_v8 = load_loop_policy(stage=stage, policy_executor=raw_v8_inst)
    assert isinstance(pol_v8, PluggablePolicyAdapter)
    assert raw_v8_inst.bound_stages == [("main_04-04", ["芬", "星熊"])]


# ---------------------------------------------------------------------------
# 缺口 2：battle_state 白名单、满人口免占槽位箱子台账与混排手牌槽位对齐
# ---------------------------------------------------------------------------


def test_battle_state_v9_fields_whitelist_and_slot_cost_normalization() -> None:
    """保留并规范化 6 类 v9 列表及手牌 slot_cost / choose_facing / rect。"""
    details = {
        "in_battle": True,
        "costs": 35,
        "life": 3,
        "unit_limit": 8,
        "remaining_slots": 0,
        "map_hw": [8, 11],
        "hand": [
            {
                "name": "星熊",
                "id": "char_136_hsguma",
                "cost": 21,
                "available": True,
                "cooling": False,
                "rect": [980, 602, 94, 108],
                "slot_index": 1,
                "secret_internal_ptr": 0xDEADBEEF,
            },
            {
                "name": "Roadblock",
                "id": "trap_001_crate",
                "v9_kind": "stage_token",
                "cost": 5,
                "available": True,
                "cooling": False,
                "rect": [1170, 602, 94, 108],
                "slot_index": 0,
            },
        ],
        "stage_tokens": [
            {
                "id": "trap_001_crate",
                "name": "Roadblock",
                "cost": 5,
                "count": 4,
                "available": True,
                "cooling": False,
                "obstacle": True,
                "rect": [1170, 602, 94, 108],
                "slot_index": 0,
                "drop_unknown_key": "x",
            },
            {
                "id": "trap_009_battery",
                "name": "便携式补给站",
                "cost": 5,
                "count": 1,
                "available": True,
            },
        ],
        "deployed_tokens": [
            {
                "id": "trap_001_crate",
                "supply_id": "stage-supply:1",
                "row": 3,
                "col": 5,
                "obstacle": True,
                "retreatable": True,
            }
        ],
        "summon_cards": [
            {
                "key": "summon:mayer",
                "id": "summon:mayer",
                "token_id": "token_10005_mgllan_drone1",
                "name": "机械水獭",
                "cost": 5,
                "stock": 3,
                "available": True,
                "cooling": False,
                "choose_facing": True,
                "deployment_slot_cost": 1,
            },
            {
                "key": "summon:robin",
                "id": "summon:robin",
                "token_id": "token_10013_robin_mine",
                "name": "束缚夹子",
                "cost": 5,
                "stock": 2,
                "available": True,
                "cooling": False,
                "choose_facing": False,
                "deployment_slot_cost": 0,
            },
        ],
        "deployed_summons": [
            {
                "id": "token:9",
                "runtime_id": 9,
                "token_id": "token_10005_mgllan_drone1",
                "row": 2,
                "col": 6,
                "skill_ready": True,
                "slot_cost": 1,
            }
        ],
        "stage_devices": [
            {
                "id": "trap_006_antidr",
                "runtime_id": "device:3",
                "manual_id": "dev_3",
                "name": "干扰装置",
                "row": 1,
                "col": 4,
                "cost": 5,
                "charging": False,
                "skill_ready": True,
            }
        ],
        "map_obstacles": [
            {
                "id": "trap_043_dupilr",
                "name": "摇摇欲坠的石柱",
                "row": 4,
                "col": 7,
                "hp": 2000,
                "maxHp": 2000,
                "obstacle": True,
                "destructible": True,
            }
        ],
    }
    rec = battle_state_to_record(details, t_ms=2500, stage_code="4-4")
    assert rec["protocol_version"] == STATE_PROTOCOL_VERSION
    assert "secret_internal_ptr" not in rec["hand"][0]
    assert "drop_unknown_key" not in rec["stage_tokens"][0]

    # 常规干员 slot_cost=1, choose_facing=True；箱子 slot_cost=0, choose_facing=False
    assert rec["hand"][0]["slot_cost"] == 1
    assert rec["hand"][0]["choose_facing"] is True
    assert rec["hand"][0]["slot_index"] == 1
    assert rec["hand"][1]["slot_cost"] == 0
    assert rec["hand"][1]["choose_facing"] is False
    assert rec["hand"][1]["slot_index"] == 0

    assert rec["stage_tokens"][0]["slot_cost"] == 0
    assert rec["stage_tokens"][0]["choose_facing"] is False
    assert rec["stage_tokens"][1]["choose_facing"] is True  # 电池需选朝向

    assert rec["deployed_tokens"][0]["slot_cost"] == 0
    assert (
        rec["deployed_tokens"][0]["row"] == 3 and rec["deployed_tokens"][0]["col"] == 5
    )

    assert rec["summon_cards"][0]["slot_cost"] == 1
    assert rec["summon_cards"][0]["choose_facing"] is True
    assert rec["summon_cards"][1]["slot_cost"] == 0
    assert rec["summon_cards"][1]["choose_facing"] is False

    assert rec["deployed_summons"][0]["skill_ready"] is True
    assert rec["stage_devices"][0]["skill_ready"] is True
    assert rec["map_obstacles"][0]["id"] == "trap_043_dupilr"


def test_synthesize_battle_state_full_pop_free_tokens_and_stock_deduction() -> None:
    """满人口下部署免占槽箱子/夹子不扣 remaining_slots，精确扣减库存与按坐标撤回。"""
    emit = {
        "costs": 30,
        "kills": 4,
        "stage_tokens": [
            {
                "id": "trap_001_crate",
                "name": "Roadblock",
                "cost": 5,
                "count": 2,
                "available": True,
                "cooling": False,
                "obstacle": True,
            },
            {
                "id": "trap_040_canoe",
                "name": "水上平台",
                "cost": 3,
                "count": 1,
                "available": True,
                "cooling": False,
                "behavior": "platform",
            },
        ],
        "summon_cards": [
            {
                "key": "summon:otter",
                "id": "summon:otter",
                "token_id": "token_10004_otter_motter",
                "name": "机械水獭",
                "cost": 5,
                "stock": 2,
                "available": True,
                "cooling": False,
                "deployment_slot_cost": 1,
            },
            {
                "key": "summon:clip",
                "id": "summon:clip",
                "token_id": "token_10013_robin_mine",
                "name": "夹子",
                "cost": 5,
                "stock": 1,
                "available": True,
                "cooling": False,
                "deployment_slot_cost": 0,
            },
        ],
    }
    squad = ["芬", "梅尔"]

    # 步骤 1：部署 1 名干员 + 2 个障碍箱 + 1 个水上平台 + 1 个免占槽夹子（unit_limit=2）
    history_step1: list[dict[str, Any]] = [
        {"type": "Deploy", "name": "芬", "location": [2, 3], "direction": "Right"},
        {
            "type": "Deploy",
            "v9_kind": "stage_token",
            "id": "trap_001_crate",
            "name": "Roadblock",
            "location": [4, 1],
            "direction": "Right",
        },
        {
            "type": "DeployToken",
            "id": "trap_001_crate",
            "name": "Roadblock",
            "location": [6, 5],
        },
        {
            "type": "Deploy",
            "v9_kind": "token",
            "id": "trap_040_canoe",
            "name": "水上平台",
            "location": [3, 4],
        },
        {
            "type": "DeploySummon",
            "card_key": "summon:clip",
            "token_id": "token_10013_robin_mine",
            "name": "夹子",
            "location": [5, 2],
        },
    ]
    st1 = synthesize_battle_state(emit, squad, history_step1, unit_limit=2)
    # 3 个道具 + 1 个免占槽夹子均 slot_cost==0，仅芬占 1 槽 -> remaining_slots==1！
    assert st1["unit_limit"] == 2
    assert st1["remaining_slots"] == 1
    assert len(st1["deployed_tokens"]) == 3
    assert len(st1["deployed_summons"]) == 1
    # 2 个箱子库存扣完，available 自动置 False；平台扣完置 False；夹子扣完置 False
    tok_by_id = {t["id"]: t for t in st1["stage_tokens"]}
    assert tok_by_id["trap_001_crate"]["count"] == 0
    assert tok_by_id["trap_001_crate"]["active_count"] == 2
    assert tok_by_id["trap_001_crate"]["available"] is False
    assert tok_by_id["trap_040_canoe"]["count"] == 0
    assert tok_by_id["trap_040_canoe"]["available"] is False
    sum_by_key = {s["key"]: s for s in st1["summon_cards"]}
    assert sum_by_key["summon:clip"]["stock"] == 0
    assert sum_by_key["summon:clip"]["available"] is False

    # 步骤 2：部署占 1 槽的水獭 -> 满人口 remaining_slots==0；再撤回 [4, 1] 的单个箱子
    history_step2 = [
        *history_step1,
        {
            "type": "Deploy",
            "v9_kind": "summon",
            "card_key": "summon:otter",
            "token_id": "token_10004_otter_motter",
            "name": "机械水獭",
            "location": [7, 2],
            "direction": "Left",
        },
        {
            "type": "Retreat",
            "v9_kind": "stage_token",
            "id": "trap_001_crate",
            "name": "Roadblock",
            "location": [4, 1],
        },
    ]
    st2 = synthesize_battle_state(emit, squad, history_step2, unit_limit=2)
    assert st2["remaining_slots"] == 0
    # 仅移除了 (row=1, col=4) 的箱子，其余箱子与平台完好保留
    rem_tok_coords = [(dt["row"], dt["col"], dt["id"]) for dt in st2["deployed_tokens"]]
    assert rem_tok_coords == [
        (5, 6, "trap_001_crate"),
        (4, 3, "trap_040_canoe"),
    ]
    # 满人口 remaining_slots == 0 时，有库存的免占槽箱子卡仍保持 available=True
    emit_full_pop = {
        "costs": 25,
        "stage_tokens": [
            {
                "id": "trap_001_crate",
                "name": "Roadblock",
                "cost": 5,
                "count": 3,
                "available": True,
            }
        ],
    }
    st_full = synthesize_battle_state(
        emit_full_pop,
        ["芬", "梅尔"],
        [
            {"type": "Deploy", "name": "芬", "location": [1, 1], "direction": "Right"},
            {
                "type": "Deploy",
                "name": "梅尔",
                "location": [2, 2],
                "direction": "Right",
            },
        ],
        unit_limit=2,
    )
    assert st_full["remaining_slots"] == 0
    assert st_full["stage_tokens"][0]["available"] is True
    assert st_full["stage_tokens"][0]["slot_cost"] == 0


def test_pure_channel_mixed_hand_slot_alignment_prevents_misclick() -> None:
    """手牌栏混有道具卡/召唤卡时，优先用真实 rect 或按合并序列定位，防点错干员卡。"""
    spy = _SpyTouchBackend()
    ctrl = ArknightsTouchController(
        spy,
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch = PurePythonActionChannel(
        "4-4",
        controller=ctrl,
        projector=BattleCameraModel.default_720p(rows=8, cols=11),
        device_width=1280,
        device_height=720,
        use_pause_for_deploy=False,
        require_diamond_detection=False,
    )

    # 1. 无 rect 混排：1 箱子 + 1 召唤卡在右，[芬, 克洛丝] 顺延至槽位 2 和 3（共 4 张）
    ch.update_context(
        {
            "stage_tokens": [
                {
                    "id": "trap_001_crate",
                    "name": "Roadblock",
                    "count": 2,
                    "available": True,
                }
            ],
            "summon_cards": [
                {
                    "key": "summon:otter",
                    "name": "机械水獭",
                    "stock": 1,
                    "available": True,
                }
            ],
            "hand": [
                {"name": "芬", "available": True},
                {"name": "克洛丝", "available": True},
            ],
            "deployed": [],
        }
    )
    slot_crate, xy_crate, tot_crate = ch._find_hand_slot_and_rect("Roadblock")
    slot_otter, xy_otter, tot_otter = ch._find_hand_slot_and_rect("机械水獭")
    slot_fang, xy_fang, tot_fang = ch._find_hand_slot_and_rect("芬")
    slot_kroos, xy_kroos, tot_kroos = ch._find_hand_slot_and_rect("克洛丝")
    assert (slot_crate, tot_crate, xy_crate) == (0, 4, None)
    assert (slot_otter, tot_otter, xy_otter) == (1, 4, None)
    assert (slot_fang, tot_fang, xy_fang) == (2, 4, None)
    assert (slot_kroos, tot_kroos, xy_kroos) == (3, 4, None)

    # 点击部署「芬」时，起点必须落在槽位 2（1014），绝不是无道具时的槽位 0（1218）！
    assert ch.push_actions(
        [{"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"}]
    )
    first_swipe = spy.events[0][1]
    exp_fang_x, exp_fang_y = ctrl.layout.card_center(2, total_hand_cards=4)
    assert (first_swipe[0], first_swipe[1]) == (exp_fang_x, exp_fang_y)
    assert first_swipe[0] != ctrl.layout.card_center(0, total_hand_cards=2)[0]

    # 2. 携带观测真实 rect 时，优先直接使用真实 rect 像素框中心并按右->左物理序排列
    spy.events.clear()
    ch.update_context(
        {
            "stage_tokens": [
                {
                    "id": "trap_001_crate",
                    "name": "Roadblock",
                    "count": 1,
                    "available": True,
                    "rect": [1160, 600, 90, 100],
                }
            ],
            "hand": [
                {
                    "name": "克洛丝",
                    "available": True,
                    "rect": [940, 604, 92, 104],
                }
            ],
            "deployed": [],
        }
    )
    s_k, xy_k, tot_k = ch._find_hand_slot_and_rect("克洛丝")
    assert s_k == 1 and tot_k == 2
    assert xy_k == pytest.approx((986.0, 656.0))
    assert ch.push_actions(
        [{"type": "Deploy", "name": "克洛丝", "location": [4, 3], "direction": "Left"}]
    )
    assert (spy.events[0][1][0], spy.events[0][1][1]) == (986, 656)


# ---------------------------------------------------------------------------
# 缺口 3：attach_deployed_location 放行场地预置机关 Skill 与坐标级箱子/召唤物 Retreat
# ---------------------------------------------------------------------------


def test_attach_deployed_location_passes_stage_device_skill_and_coord_retreat() -> None:
    """场地预置机关 Skill/SkillDevice 与箱子/召唤物 Retreat 不再被误拦丢弃。"""
    synth = {
        "in_battle": True,
        "map_hw": [8, 11],
        "deployed": [{"name": "芬", "row": 3, "col": 2}],
        "deployed_tokens": [
            {
                "id": "trap_001_crate",
                "name": "Roadblock",
                "supply_id": "sup_1",
                "row": 2,
                "col": 5,
            },
            {
                "id": "trap_001_crate",
                "name": "Roadblock",
                "supply_id": "sup_2",
                "row": 6,
                "col": 8,
            },
        ],
        "deployed_summons": [
            {
                "id": "token:77",
                "runtime_id": 77,
                "name": "弦惊",
                "row": 4,
                "col": 6,
                "skill_ready": True,
            }
        ],
        "stage_devices": [
            {
                "id": "trap_006_antidr",
                "manual_id": "radar_north",
                "name": "侦测器",
                "row": 1,
                "col": 7,
                "skill_ready": True,
            }
        ],
    }

    # 1. 已带合法网格坐标 location=[col, row]：直接校验保留放行
    dev_direct = attach_deployed_location(
        {
            "type": "Skill",
            "v9_kind": "stage_device",
            "id": "device:1",
            "name": "侦测器",
            "location": [7, 1],
        },
        synth,
    )
    assert dev_direct is not None and dev_direct["location"] == [7, 1]

    dev_typed = attach_deployed_location(
        {"type": "SkillDevice", "name": "L-44留声机", "location": [3, 5]},
        synth,
    )
    assert dev_typed is not None and dev_typed["location"] == [3, 5]

    crate_ret_coord = attach_deployed_location(
        {
            "type": "Retreat",
            "v9_kind": "stage_token",
            "name": "Roadblock",
            "location": [8, 6],
        },
        synth,
    )
    assert crate_ret_coord is not None and crate_ret_coord["location"] == [8, 6]

    # 越界坐标必须被拦截
    assert (
        attach_deployed_location({"type": "SkillDevice", "location": [11, 2]}, synth)
        is None
    )
    assert (
        attach_deployed_location({"type": "RetreatToken", "location": [-1, 2]}, synth)
        is None
    )

    # 2. 未带坐标时从 stage_devices / deployed_tokens / deployed_summons 查找补齐
    dev_lookup = attach_deployed_location(
        {"type": "SkillDevice", "manual_id": "radar_north"},
        synth,
    )
    assert dev_lookup is not None and dev_lookup["location"] == [7, 1]

    sum_skill_lookup = attach_deployed_location(
        {"type": "SkillSummon", "id": "token:77"},
        synth,
    )
    assert sum_skill_lookup is not None and sum_skill_lookup["location"] == [6, 4]

    sum_ret_lookup = attach_deployed_location(
        {"type": "RetreatSummon", "name": "弦惊"},
        synth,
    )
    assert sum_ret_lookup is not None and sum_ret_lookup["location"] == [6, 4]

    tok_ret_lookup = attach_deployed_location(
        {"type": "RetreatToken", "supply_id": "sup_1"},
        synth,
    )
    assert tok_ret_lookup is not None and tok_ret_lookup["location"] == [5, 2]

    # 根本不存在的未知目标无坐标盲发仍严格返回 None
    assert (
        attach_deployed_location({"type": "Skill", "name": "不存在的机关"}, synth)
        is None
    )


# ---------------------------------------------------------------------------
# 缺口 4：无朝向道具免菱形二段滑直投 + 多同名箱子按坐标精确撤回
# ---------------------------------------------------------------------------


def test_non_directional_tokens_skip_diamond_while_directional_units_keep_it() -> None:
    """无朝向道具松手即完成部署（零菱形抓帧、零二段滑、不取消）；有朝向召唤物照常二段滑。"""
    proj = _make_highland_projector()
    spy = _SpyTouchBackend()
    mapper = CoordinateMapper(1280, 720, 1920, 1080)
    ctrl = ArknightsTouchController(spy, mapper=mapper, sleep_fn=lambda _s: None)

    # 纯黑图：若误入朝向菱形检测，require_diamond_detection=True 必触发 cancel_deploy！
    pitch_dark_1080 = np.full((1080, 1920, 3), 18, dtype=np.uint8)
    cap_calls = {"count": 0}
    next_frame: dict[str, np.ndarray] = {"img": pitch_dark_1080}

    def _capture() -> np.ndarray:
        cap_calls["count"] += 1
        return next_frame["img"]

    ch = PurePythonActionChannel(
        "4-4",
        controller=ctrl,
        projector=proj,
        screencap_fn=_capture,
        device_width=1920,
        device_height=1080,
        require_diamond_detection=True,
        use_pause_for_deploy=True,
    )
    ch.update_context(
        {
            "stage_tokens": [
                {
                    "id": "trap_001_crate",
                    "name": "Roadblock",
                    "count": 3,
                    "available": True,
                    "choose_facing": False,
                }
            ],
            "summon_cards": [
                {
                    "key": "summon:ling_dragon",
                    "id": "summon:ling_dragon",
                    "token_id": "token_10020_ling_soul1",
                    "name": "弦惊",
                    "stock": 1,
                    "available": True,
                    "choose_facing": True,
                }
            ],
            "hand": [{"name": "克洛丝", "available": True}],
            "deployed": [],
        }
    )

    cancel_dev = mapper.to_device(*ctrl.layout.cancel_point)

    # 1. 免朝向方式 A：v9_kind="stage_token"（即使带默认 direction="Right"）
    assert ch.push_actions(
        [
            {
                "type": "Deploy",
                "v9_kind": "stage_token",
                "id": "trap_001_crate",
                "name": "Roadblock",
                "location": [3, 2],
                "direction": "Right",
            }
        ]
    )
    # 严格只有：暂停 tap -> 单段拖放 swipe -> 恢复暂停 tap（无二段滑动、无抓帧）
    assert [e[0] for e in spy.events] == ["tap", "swipe", "tap"]
    assert cap_calls["count"] == 0
    assert all(e[1] != cancel_dev for e in spy.events if e[0] == "tap")

    # 2. 免朝向方式 B：显式 choose_facing=False 或 direction=None / "None"
    spy.events.clear()
    assert ch.push_actions(
        [
            {
                "type": "Deploy",
                "name": "Roadblock",
                "location": [4, 2],
                "choose_facing": False,
                "direction": None,
            }
        ]
    )
    assert [e[0] for e in spy.events] == ["tap", "swipe", "tap"]
    assert cap_calls["count"] == 0

    spy.events.clear()
    assert ch.push_actions(
        [
            {
                "type": "DeployToken",
                "id": "trap_001_crate",
                "name": "Roadblock",
                "location": [5, 2],
                "direction": "None",
            }
        ]
    )
    assert [e[0] for e in spy.events] == ["tap", "swipe", "tap"]
    assert cap_calls["count"] == 0
    assert len(ch._context_deployed_tokens) == 3
    # 3 个箱子库存扣完，箱子卡 available 已变更为 False
    assert ch._context_stage_tokens[0]["count"] == 0
    assert ch._context_stage_tokens[0]["available"] is False

    # 3. 对照验证：有朝向召唤物「弦惊」高台格照常执行透视校准 + 菱形检测 + 二段滑动
    spy.events.clear()
    exp_x, exp_y = proj.scale_to_resolution(1920, 1080).tile_to_pixel(
        5, 7, side=True, calibrate_highland_drop=True
    )
    wheel_cx = int(round(exp_x + 180))
    wheel_cy = int(round(exp_y))
    next_frame["img"] = _draw_wheel_at_1080p(wheel_cx, wheel_cy)

    assert ch.push_actions(
        [
            {
                "type": "DeploySummon",
                "card_key": "summon:ling_dragon",
                "name": "弦惊",
                "location": [7, 5],
                "direction": "Left",
            }
        ]
    )
    assert cap_calls["count"] == 1
    assert [e[0] for e in spy.events] == ["tap", "swipe", "swipe", "tap"]
    s2_x1, s2_y1, s2_x2, _ = spy.events[2][1]
    assert abs(s2_x1 - wheel_cx) < 12 and abs(s2_y1 - wheel_cy) < 12
    assert s2_x2 < s2_x1  # Left 朝向二段向左滑


def test_retreat_by_coordinate_removes_only_target_crate_among_duplicates() -> None:
    """同名多箱在场时，按坐标撤回严格只移除目标格箱子，绝不清空全图同名箱子。"""
    spy = _SpyTouchBackend()
    ctrl = ArknightsTouchController(
        spy,
        mapper=CoordinateMapper(1280, 720, 1920, 1080),
        sleep_fn=lambda _s: None,
    )
    proj = _make_highland_projector()
    ch = PurePythonActionChannel(
        "4-4",
        controller=ctrl,
        projector=proj,
        device_width=1920,
        device_height=1080,
    )
    # 同时覆盖放在 deployed_tokens 与放在 deployed 中的同名 Roadblock
    ch.update_context(
        {
            "deployed": [
                {"name": "Roadblock", "row": 2, "col": 3},
                {"name": "Roadblock", "row": 6, "col": 8},
                {"name": "芬", "row": 4, "col": 4},
            ],
            "deployed_tokens": [
                {"id": "trap_001_crate", "name": "Roadblock", "row": 2, "col": 3},
                {"id": "trap_001_crate", "name": "Roadblock", "row": 6, "col": 8},
            ],
        }
    )

    assert ch.push_actions(
        [{"type": "Retreat", "name": "Roadblock", "location": [3, 2]}]
    )
    assert [(d["name"], d["row"], d["col"]) for d in ch._context_deployed] == [
        ("Roadblock", 6, 8),
        ("芬", 4, 4),
    ]
    assert [
        (dt["name"], dt["row"], dt["col"]) for dt in ch._context_deployed_tokens
    ] == [
        ("Roadblock", 6, 8),
    ]


# ---------------------------------------------------------------------------
# 缺口 5：纯 Python 手牌道具冷却/灰阶检测 + 场地机关绿/金就绪检测 + 零 MAA 导入断言
# ---------------------------------------------------------------------------


def test_pure_python_hand_slot_segmentation_cooling_and_grayscale_detection() -> None:
    """纯 NumPy/Pillow 动态切分混排手牌，精准区分可用亮卡、冷却遮罩与灰阶不可用卡。"""
    # 1. >12 张混排卡槽自适应压缩不越界、不重叠
    slots_14 = segment_hand_card_slots(14, frame_wh=(1280, 720))
    assert len(slots_14) == 14
    centers_x = [r[0] + 0.5 * r[2] for r in slots_14]
    assert all(centers_x[i] > centers_x[i + 1] for i in range(13))
    assert slots_14[-1][0] >= 0

    # 2. 1280x720 合成帧：槽位 0=冷却中箱子，槽位 1=灰阶不可用召唤物，槽位 2=可用干员
    frame = np.full((720, 1280, 3), 42, dtype=np.uint8)
    lay = HandCardSlotLayout720p()
    r0 = lay.slot_rect_720p(0, 3)
    r1 = lay.slot_rect_720p(1, 3)
    r2 = lay.slot_rect_720p(2, 3)

    # 槽位 0：深暗半透明冷却遮罩 + 中央少量白色读秒像素
    x0, y0, w0, h0 = r0
    frame[y0 : y0 + h0, x0 : x0 + w0] = (24, 26, 30)
    frame[y0 + 44 : y0 + 62, x0 + 40 : x0 + 54] = (235, 235, 235)

    # 槽位 1：费用不足 / 上限锁死的低饱和度灰阶压暗卡
    x1, y1, w1, h1 = r1
    frame[y1 : y1 + h1, x1 : x1 + w1] = (86, 88, 87)

    # 槽位 2：正常明亮高饱和度可用卡
    x2, y2, w2, h2 = r2
    frame[y2 : y2 + h2, x2 : x2 + w2] = (215, 145, 55)

    st0 = detect_hand_card_status(frame, r0, slot_index=0, coord_space="720p")
    st1 = detect_hand_card_status(frame, r1, slot_index=1, coord_space="720p")
    st2 = detect_hand_card_status(frame, r2, slot_index=2, coord_space="720p")
    assert st0.cooling is True and st0.available is False
    assert st1.cooling is False and st1.available is False
    assert st2.cooling is False and st2.available is True

    upd_toks, upd_sums, upd_hand = update_virtual_hand_from_frame(
        frame,
        stage_tokens=[
            {
                "id": "trap_001_crate",
                "name": "Roadblock",
                "count": 2,
                "available": True,
                "cooling": False,
            }
        ],
        summon_cards=[
            {
                "key": "summon:otter",
                "name": "机械水獭",
                "stock": 1,
                "available": True,
                "cooling": False,
            }
        ],
        hand=[{"name": "芬", "available": True, "cooling": False}],
    )
    assert upd_toks[0]["slot_index"] == 0
    assert upd_toks[0]["cooling"] is True and upd_toks[0]["available"] is False
    assert upd_sums[0]["slot_index"] == 1
    assert upd_sums[0]["cooling"] is False and upd_sums[0]["available"] is False
    assert upd_hand[0]["slot_index"] == 2
    assert len(upd_hand[0]["rect"]) == 4


def test_pure_python_device_green_and_gold_skill_ready_and_loop_pipeline() -> None:
    """检测机关亮绿色与召唤物亮金色就绪徽标，并验证 loop_runner 全闭环接入。"""
    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    frame_1080 = np.full((1080, 1920, 3), 45, dtype=np.uint8)
    cam_1080 = cam.scale_to_resolution(1920, 1080)

    # 机关格 (row=2, col=4)：头顶绘制亮绿色就绪图标
    dev_x, dev_y = cam_1080.tile_to_pixel(2, 4)
    gx, gy = int(round(dev_x)), int(round(dev_y - 150))
    frame_1080[gy - 22 : gy + 22, gx - 22 : gx + 22] = (45, 232, 92)

    # 召唤物格 (row=5, col=7)：头顶绘制亮金色就绪图标
    sum_x, sum_y = cam_1080.tile_to_pixel(5, 7)
    yx, yy = int(round(sum_x)), int(round(sum_y - 165))
    frame_1080[yy - 22 : yy + 22, yx - 22 : yx + 22] = (242, 208, 42)

    # 未就绪对照格 (row=3, col=8)
    idle_x, idle_y = cam_1080.tile_to_pixel(3, 8)

    res_green = detect_device_or_summon_skill_ready(frame_1080, (dev_x, dev_y))
    res_gold = detect_device_or_summon_skill_ready(frame_1080, (sum_x, sum_y))
    res_idle = detect_device_or_summon_skill_ready(frame_1080, (idle_x, idle_y))
    assert res_green.ready is True and res_green.dominant_color == "green"
    assert res_gold.ready is True and res_gold.dominant_color == "gold"
    assert res_idle.ready is False and res_idle.dominant_color == "none"

    trk = EntitySkillReadyTracker(confirm_frames=1, post_trigger_cooldown_s=2.0)
    assert trk.update("@2,4", res_green, now_s=10.0) is True
    trk.mark_triggered("@2,4", now_s=10.1)
    assert trk.update("@2,4", res_green, now_s=10.8) is False
    assert trk.update("@2,4", res_green, now_s=12.5) is True

    # 接入 _build_stage_visual_detectors + battle_decision_loop 全闭环
    # 同时在底部手牌第 0 槽画上明亮可用的 Roadblock 道具卡
    lay = HandCardSlotLayout720p()
    rx720, ry720, rw720, rh720 = lay.slot_rect_720p(0, 2)
    sx, sy = 1920.0 / 1280.0, 1080.0 / 720.0
    frame_1080[
        int(ry720 * sy) : int((ry720 + rh720) * sy),
        int(rx720 * sx) : int((rx720 + rw720) * sx),
    ] = (210, 155, 65)

    stage = MilestoneStage(
        stage_id="main_03-03",
        stage_code="S3-3",
        ref_job_id=303,
        ref_episode_dir="",
        total_proxy=4,
        opers=[{"name": "芬", "skill_type": "AUTO"}],
    )
    _, detector = _build_stage_visual_detectors(stage, None)
    assert detector is not None

    observed_states: list[dict[str, Any]] = []

    class _V9ClosedLoopPolicy:
        def decide(
            self,
            battle_state: dict[str, Any],
            history: list[dict[str, Any]],
            *,
            t: int,
        ) -> dict[str, Any] | None:
            del t
            observed_states.append(battle_state)
            # 确认两帧后场地机关被纯视觉点亮 -> 触发 SkillDevice！
            devs = battle_state.get("stage_devices") or []
            if (
                devs
                and devs[0].get("skill_ready") is True
                and not any(a.get("type") == "SkillDevice" for a in history)
            ):
                return {
                    "type": "SkillDevice",
                    "id": "trap_006_antidr",
                    "name": "侦测器",
                    "location": [4, 2],
                }
            # 首拍手牌视觉确认箱子可用 -> 免菱形直投箱子
            toks = battle_state.get("stage_tokens") or []
            if not history and toks and toks[0].get("available") is True:
                return {
                    "type": "Deploy",
                    "v9_kind": "stage_token",
                    "id": "trap_001_crate",
                    "name": "Roadblock",
                    "location": [2, 3],
                    "direction": "Right",
                }
            return None

    spy = _SpyTouchBackend()
    ctrl = ArknightsTouchController(
        spy,
        mapper=CoordinateMapper(1280, 720, 1920, 1080),
        sleep_fn=lambda _s: None,
    )
    ch = PurePythonActionChannel(
        "S3-3",
        controller=ctrl,
        projector=cam,
        screencap_fn=lambda: frame_1080,
        device_width=1920,
        device_height=1080,
        use_pause_for_deploy=False,
        require_diamond_detection=True,
    )

    stage_meta = {
        "unit_limit": 1,
        "max_dp": 99,
        "stage_tokens": [
            {
                "id": "trap_001_crate",
                "name": "Roadblock",
                "cost": 5,
                "count": 2,
                "available": False,
                "cooling": True,
            }
        ],
        "stage_devices": [
            {
                "id": "trap_006_antidr",
                "name": "侦测器",
                "row": 2,
                "col": 4,
                "cost": 5,
                "charging": True,
                "skill_ready": False,
            }
        ],
    }
    samples = [
        # 拍 1：视觉将箱子刷新为 available=True (cooling=False) -> 模型直投箱子
        TickSample(
            {
                "in_battle": True,
                "costs": 20,
                "kills": 0,
                "total_kills": 10,
                "t_ms": 1000,
            },
            frame=frame_1080,
        ),
        # 拍 2：confirm_frames=2 达成，场地雷达变为 skill_ready=True -> 下发 SkillDevice
        TickSample(
            {
                "in_battle": True,
                "costs": 16,
                "kills": 1,
                "total_kills": 10,
                "t_ms": 2000,
            },
            frame=frame_1080,
        ),
        # 拍 3：SkillDevice 释放后触发冷却抑振，下一拍 skill_ready 立即为 False
        TickSample(
            {
                "in_battle": True,
                "costs": 12,
                "kills": 2,
                "total_kills": 10,
                "t_ms": 2500,
            },
            frame=frame_1080,
        ),
        TickSample(None, terminal_result="win", stars=3, three_star_confirmed=True),
    ]
    stats = battle_decision_loop(
        channel=ch,
        policy=_V9ClosedLoopPolicy(),
        tick_samples=samples,
        cfg=_make_run_cfg(),
        squad_names=["芬"],
        stage_meta=stage_meta,
        skill_ready_detector=detector,
    )
    assert stats.actions_lost == 0
    assert stats.actions_sent == 2
    assert [a["type"] for a in stats.model_actions] == ["Deploy", "SkillDevice"]
    assert observed_states[0]["stage_tokens"][0]["available"] is True
    assert observed_states[0]["stage_tokens"][0]["cooling"] is False
    assert observed_states[1]["stage_devices"][0]["skill_ready"] is True
    assert observed_states[2]["stage_devices"][0]["skill_ready"] is False
    assert stats.three_star_confirmed is True


def test_zero_maa_runtime_dependency_and_no_hardcoded_private_paths() -> None:
    """断言 v9 闭环组件全程零 maacore/asst 模块导入，且源码零本机私有路径。"""
    forbidden_modules = {"asst", "maacore", "MaaCore"}
    loaded_forbidden = {
        mod_name
        for mod_name in sys.modules
        if mod_name in forbidden_modules or mod_name.startswith(("asst.", "maacore."))
    }
    assert loaded_forbidden == set()

    bridge_src = Path(__file__).resolve().parents[1] / "src" / "bridge"
    for rel_name in (
        "battle_state.py",
        "v9_perception.py",
        "pure_action_channel.py",
        "loop_runner.py",
    ):
        src_text = (bridge_src / rel_name).read_text(encoding="utf-8")
        assert "ark-private" not in src_text
        assert "Users\\" not in src_text and "Users/" not in src_text
