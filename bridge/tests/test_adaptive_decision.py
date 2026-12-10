"""自适应稀疏决策门控与双时间尺度里程碑追踪器单测。"""

from __future__ import annotations

from typing import Any

from bridge.adaptive_decision import (
    AdaptiveDecisionGate,
    EpisodicMilestoneTracker,
)
from bridge.loop_runner import (
    LoopRunConfig,
    TickSample,
    battle_decision_loop,
)


def _make_state(
    *,
    costs: float = 10.0,
    kills: int = 0,
    total_kills: int = 20,
    life: int = 3,
    battle_seconds: float = 1.0,
    in_speedup: bool = True,
    hand: list[dict[str, Any]] | None = None,
    deployed: list[dict[str, Any]] | None = None,
    stage_devices: list[dict[str, Any]] | None = None,
    coarse_visual_grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "in_battle": True,
        "costs": costs,
        "kills": kills,
        "total_kills": total_kills,
        "life": life,
        "battle_seconds": battle_seconds,
        "in_speedup": in_speedup,
        "remaining_slots": 8,
        "hand": hand if hand is not None else [{"name": "德克萨斯", "cost": 12}],
        "deployed": (
            deployed
            if deployed is not None
            else [{"name": "桃金娘", "hp_ratio_coarse": 1.0}]
        ),
        "stage_devices": stage_devices or [],
        "deployed_summons": [],
        "coarse_visual_grid": coarse_visual_grid,
    }


def test_adaptive_gate_skips_quiescent_and_wakes_on_tactical_events() -> None:
    gate = AdaptiveDecisionGate(max_skip_ticks=3)

    # 首拍必唤醒
    ok, reason = gate.should_invoke_policy(_make_state(costs=10.0))
    assert ok is True
    assert reason == "first_tick"

    # 平稳攒费（10 -> 11，依然买不起 12 费德克萨斯），跳过
    ok, reason = gate.should_invoke_policy(_make_state(costs=11.0))
    assert ok is False
    assert reason == "quiescent_wait"
    assert gate.total_skips == 1

    # 费用涨到 12，新可负担手牌解锁，立刻唤醒
    ok, reason = gate.should_invoke_policy(_make_state(costs=12.0))
    assert ok is True
    assert reason == "new_affordable_card"

    # 技能就绪立刻唤醒
    ok, reason = gate.should_invoke_policy(
        _make_state(
            costs=12.0,
            deployed=[{"name": "桃金娘", "hp_ratio_coarse": 1.0, "skill_ready": True}],
        )
    )
    assert ok is True
    assert reason == "skill_or_device_ready"

    # 临门视觉警报立刻唤醒
    ok, reason = gate.should_invoke_policy(
        _make_state(
            costs=12.0,
            coarse_visual_grid={
                "cells": [[[0.67, 1.0, 0.5]]],
                "near_goal_alert": [[1.0]],
            },
        )
    )
    assert ok is True
    assert reason == "near_goal_alert"

    # 先消费掉敌情视觉从 1 变 0 触发的唤醒拍
    ok, reason = gate.should_invoke_policy(_make_state(costs=12.0))
    assert ok is True
    assert reason == "enemy_visual_delta"

    # 随后连续跳过满 max_skip_ticks=3 后，第 4 拍强制保底唤醒
    skips = 0
    woke_reason = ""
    for _ in range(5):
        ok, reason = gate.should_invoke_policy(_make_state(costs=12.0))
        if not ok:
            skips += 1
        else:
            woke_reason = reason
            break
    assert skips == 3
    assert woke_reason == "max_skip_heartbeat"


def test_episodic_milestone_tracker_two_timescales() -> None:
    tracker = EpisodicMilestoneTracker(max_episodes=4, recent_window_size=4)

    snap1 = tracker.observe_tick(
        _make_state(costs=10.0, kills=0, total_kills=20, life=3, battle_seconds=1.0),
        tick=1,
    )
    assert snap1["schema"] == "dual_timescale_v1"
    assert snap1["episodic_milestones"] == []

    tracker.record_action(
        {
            "type": "Deploy",
            "name": "德克萨斯",
            "location": [4, 2],
            "direction": "Right",
        },
        _make_state(costs=12.0, kills=0, total_kills=20, life=3, battle_seconds=2.0),
        tick=2,
    )
    # 击杀推进到 4/20 (20%) + 漏怪 3 -> 2
    snap2 = tracker.observe_tick(
        _make_state(costs=18.0, kills=4, total_kills=20, life=2, battle_seconds=6.0),
        tick=3,
    )
    ev_types = [e["type"] for e in snap2["episodic_milestones"]]
    assert "Deploy" in ev_types
    assert "LifeDrop" in ev_types
    assert "WaveProgress" in ev_types
    assert snap2["recent_summary"]["dp_rate_recent"] > 0.0
    assert snap2["recent_summary"]["kill_rate_recent"] > 0.0


class _DummyChannel:
    def __init__(self) -> None:
        self.opens = 1
        self.pushed: list[list[dict[str, Any]]] = []

    def push_actions(self, actions: list[dict[str, Any]]) -> bool:
        self.pushed.append(actions)
        return True


class _CountingPolicy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def decide(
        self,
        synth_state: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        t: int,
    ) -> dict[str, Any] | None:
        self.calls.append(synth_state)
        return None


def test_battle_decision_loop_with_adaptive_gate_and_episodic_memory() -> None:
    cfg = LoopRunConfig(
        heartbeat_s=0.2,
        chain_timeout_s=0.0,
        shell_timeout_s=10.0,
        settle_timeout_s=10.0,
        pre_retry_attempts=1,
        pre_retry_idle_wait_s=1.0,
        no_state_timeout_ticks=0,
        max_model_actions=0,
        support_unit_usage=0,
        verify_deploy_dp=False,
        enable_adaptive_gate=True,
        adaptive_gate_max_skip=3,
        enable_episodic_memory=True,
    )
    # 连续 5 帧平稳攒费（10 -> 14，但唯一干员需要 20 费，且已开 2X）
    samples = [
        TickSample(
            state={
                "in_battle": True,
                "costs": 10 + i,
                "kills": 0,
                "total_kills": 20,
                "t_ms": 1000 + i * 250,
                "in_speedup": True,
            }
        )
        for i in range(5)
    ]
    policy = _CountingPolicy()
    channel = _DummyChannel()

    stats = battle_decision_loop(
        tick_samples=samples,
        policy=policy,
        channel=channel,
        squad_names=["银灰"],
        cfg=cfg,
        stage_meta={"cost_by_name": {"银灰": 20}},
    )

    # 第 1 帧首拍唤醒，第 2/3/4 帧跳过（3 帧），第 5 帧达 max_skip=3 保底唤醒
    assert stats.ticks == 5
    assert stats.adaptive_gate_skips == 3
    assert len(policy.calls) == 2
    assert "dual_timescale_memory" in policy.calls[0]
    assert policy.calls[0]["dual_timescale_memory"]["schema"] == "dual_timescale_v1"


def test_adaptive_gate_wakes_on_cooling_token_and_ally_pressure() -> None:
    """修复核验：道具/再部署干员冷却结束及干员新增承压立即唤醒。"""
    gate = AdaptiveDecisionGate(max_skip_ticks=6)

    base_st = _make_state(
        costs=20.0,
        hand=[{"name": "砾", "cost": 8, "cooling": True, "available": False}],
    )
    base_st["stage_tokens"] = [
        {
            "id": "trap_001_crate",
            "name": "障碍物",
            "cost": 5,
            "count": 2,
            "cooling": True,
            "available": False,
        }
    ]

    ok, reason = gate.should_invoke_policy(base_st)
    assert ok is True and reason == "first_tick"

    # 仍在冷却中：即使费用 20 远高于 5/8 费，也不误判为可负担，进入静默跳过
    ok, reason = gate.should_invoke_policy(base_st)
    assert ok is False and reason == "quiescent_wait"

    # 路障箱冷却结束 (cooling=False, available=True) -> 以 new_affordable_card 唤醒
    token_ready_st = dict(base_st)
    token_ready_st["stage_tokens"] = [
        {
            "id": "trap_001_crate",
            "name": "障碍物",
            "cost": 5,
            "count": 2,
            "cooling": False,
            "available": True,
        }
    ]
    ok, reason = gate.should_invoke_policy(token_ready_st)
    assert ok is True and reason == "new_affordable_card"

    # 平稳一拍后，再部署干员砾冷却结束 -> 再次以 new_affordable_card 唤醒！
    ok, reason = gate.should_invoke_policy(token_ready_st)
    assert ok is False and reason == "quiescent_wait"

    op_ready_st = dict(token_ready_st)
    op_ready_st["hand"] = [
        {"name": "砾", "cost": 8, "cooling": False, "available": True}
    ]
    ok, reason = gate.should_invoke_policy(op_ready_st)
    assert ok is True and reason == "new_affordable_card"

    # 干员粗粒度血条尚为 1.0，但邻格接敌使 under_pressure 变为 True -> 立即唤醒
    pressure_st = dict(op_ready_st)
    pressure_st["deployed"] = [
        {"name": "桃金娘", "hp_ratio_coarse": 1.0, "under_pressure": True}
    ]
    ok, reason = gate.should_invoke_policy(pressure_st)
    assert ok is True and reason == "ally_under_pressure"


def test_pure_visual_tick_stream_adaptive_gate_tracker_continuity() -> None:
    """验证 pure_visual_tick_stream (0.22s) 下门控跳过拍仍保持跟踪与里程碑连续。"""
    import numpy as np
    from ark_core.perception import BattleCameraModel, HudRoiConfig
    from PIL import Image, ImageDraw, ImageFont

    from bridge.loop_runner import (
        MilestoneStage,
        _build_stage_visual_detectors,
        pure_visual_tick_stream,
    )
    from bridge.pure_post_battle import PureBattleLifecycleObserver

    font = ImageFont.load_default(size=24)
    for fname in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            font = ImageFont.truetype(fname, 26)
            break
        except OSError:
            continue

    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    dev_x, dev_y = cam.tile_to_pixel(0, 4)

    def _build_pv_frame(*, cost: int, kills: int, device_green: bool) -> np.ndarray:
        cfg_hud = HudRoiConfig()
        canvas = np.full((720, 1280, 3), 42, dtype=np.uint8)
        px, py, pw, ph = cfg_hud.pause_roi
        canvas[py + 5 : py + ph - 5, px + 10 : px + 18] = 250
        canvas[py + 5 : py + ph - 5, px + 28 : px + 36] = 250
        sx, sy, sw, sh = cfg_hud.speed_roi
        canvas[sy + 6 : sy + sh - 6, sx + 10 : sx + sw - 10] = (220, 130, 20)

        pil_img = Image.fromarray(canvas, mode="RGB")
        draw = ImageDraw.Draw(pil_img)
        lx, ly, lw, lh = cfg_hud.life_roi
        draw.rectangle([lx, ly, lx + lw, ly + lh], fill=(24, 28, 36))
        draw.text((lx + 8, ly + 6), "3", fill=(248, 250, 255), font=font)
        cx, cy, cw, ch = cfg_hud.cost_digit_roi
        draw.rectangle([cx, cy, cx + cw, cy + ch], fill=(24, 28, 36))
        draw.text((cx + 8, cy + 6), str(cost), fill=(248, 250, 255), font=font)
        draw.rectangle([526, 14, 646, 43], fill=(24, 28, 36))
        draw.text((536, 16), f"{kills}/10", fill=(248, 250, 255), font=font)
        arr = np.asarray(pil_img, dtype=np.uint8).copy()
        if device_green:
            gx, gy = int(round(dev_x)), max(16, int(round(dev_y - 105)))
            arr[gy - 14 : gy + 14, gx - 14 : gx + 14] = (45, 232, 92)
        return arr

    # 结算帧用于自然收尾退出流
    settle = np.full((720, 1280, 3), 26, dtype=np.uint8)
    settle[182:248, 72:332:2] = 244
    settle[268:282, 72:232:2] = 234
    settle[465:489, 132:398] = 148
    for ox in (75, 145, 215):
        settle[305:345, ox + 8 : ox + 52] = (42, 198, 235)

    frames = [
        _build_pv_frame(cost=5, kills=0, device_green=False),  # 拍 1：首拍唤醒
        _build_pv_frame(
            cost=6, kills=0, device_green=False
        ),  # 拍 2：平稳攒费 -> 门控跳过
        _build_pv_frame(
            cost=7, kills=0, device_green=True
        ),  # 拍 3：跳过拍内机关第 1 帧亮绿（confirm=1/2）
        _build_pv_frame(
            cost=8, kills=0, device_green=True
        ),  # 拍 4：confirm=2/2 达成 skill_ready -> 立即唤醒！
        settle,
        settle,
    ]
    f_idx = {"i": 0}
    fake_clock = {"t": 100.0}

    def _cap() -> np.ndarray:
        i = min(f_idx["i"], len(frames) - 1)
        f_idx["i"] += 1
        return frames[i]

    def _sleep(dt: float) -> None:
        fake_clock["t"] += max(0.0, float(dt))

    stage = MilestoneStage(
        stage_id="main_03-06",
        stage_code="3-6",
        ref_job_id=306,
        ref_episode_dir="",
        total_proxy=3,
        opers=[{"name": "银灰", "cost": 25}],
    )
    hud_rec, sk_det = _build_stage_visual_detectors(stage, None)
    pure_obs = PureBattleLifecycleObserver(hud_recognizer=hud_rec)

    stream = pure_visual_tick_stream(
        screencap_fn=_cap,
        stage_code="3-6",
        heartbeat_s=0.22,
        hud_recognizer=hud_rec,
        expected_total_kills=10,
        initial_life=3,
        observer=pure_obs,
        clock=lambda: fake_clock["t"],
        wall_ms_fn=lambda: int(fake_clock["t"] * 1000),
        sleep_fn=_sleep,
    )

    policy = _CountingPolicy()
    channel = _DummyChannel()
    cfg = LoopRunConfig(
        heartbeat_s=0.22,
        chain_timeout_s=0.0,
        shell_timeout_s=10.0,
        settle_timeout_s=10.0,
        pre_retry_attempts=1,
        pre_retry_idle_wait_s=1.0,
        no_state_timeout_ticks=10,
        max_model_actions=0,
        support_unit_usage=0,
        channel_mode="pure_touch",
        use_maa_heartbeat=False,
        use_pure_post_battle=True,
        verify_deploy_dp=False,
        enable_adaptive_gate=True,
        adaptive_gate_max_skip=6,
        enable_episodic_memory=True,
    )
    stats = battle_decision_loop(
        channel=channel,
        policy=policy,
        tick_samples=stream,
        cfg=cfg,
        squad_names=["银灰"],
        clock=lambda: fake_clock["t"],
        stage_meta={
            "cost_by_name": {"银灰": 25},
            "initial_life": 3,
            "stage_devices": [
                {
                    "id": "trap_006_antidr",
                    "name": "侦测器",
                    "row": 0,
                    "col": 4,
                    "skill_ready": False,
                }
            ],
        },
        skill_ready_detector=sk_det,
    )

    # 拍 2 与拍 3 被跳过（2 次 skip），但拍 3 的机关第 1 帧确认不丢失，
    # 拍 4 达成 confirm_frames=2 立即唤醒模型，且 recent_window 保有全部 4 拍快照！
    assert stats.adaptive_gate_skips == 2
    assert len(policy.calls) == 2
    assert policy.calls[-1]["stage_devices"][0]["skill_ready"] is True
    assert len(policy.calls[-1]["dual_timescale_memory"]["recent_window"]) == 4
    assert stats.three_star_confirmed is True


def test_adaptive_gate_sustained_skill_ready_and_near_goal_still_skips() -> None:
    """干员/机关持续就绪或持续临门（无新增就绪且警报未升级）时，不应每拍持续唤醒。"""
    gate = AdaptiveDecisionGate(max_skip_ticks=4)

    st_steady = _make_state(
        costs=10.0,
        deployed=[{"name": "银灰", "hp_ratio_coarse": 1.0, "skill_ready": True}],
        coarse_visual_grid={
            "cells": [[[0.67, 1.0, 0.5]]],
            "near_goal_alert": [[1.0]],
        },
    )
    ok0, rsn0 = gate.should_invoke_policy(st_steady)
    assert ok0 is True and rsn0 == "first_tick"

    # 接下来 10 拍完全同态（skill_ready=True 且 near_goal_alert=1.0 持续未变），
    # 每 5 拍仅保底唤醒 1 次（4 次 skip + 1 次 max_skip_heartbeat），绝非 0% 跳过！
    reasons: list[str] = []
    for _ in range(10):
        ok, rsn = gate.should_invoke_policy(st_steady)
        reasons.append(rsn if ok else "SKIP")

    assert gate.total_skips == 8
    assert reasons == [
        "SKIP",
        "SKIP",
        "SKIP",
        "SKIP",
        "max_skip_heartbeat",
        "SKIP",
        "SKIP",
        "SKIP",
        "SKIP",
        "max_skip_heartbeat",
    ]

    # 新增第 2 个就绪单位时仍必须立即边缘唤醒
    st_new_ready = _make_state(
        costs=10.0,
        deployed=[
            {"name": "银灰", "hp_ratio_coarse": 1.0, "skill_ready": True},
            {"name": "风笛", "hp_ratio_coarse": 1.0, "skill_ready": True},
        ],
        coarse_visual_grid={
            "cells": [[[0.67, 1.0, 0.5]]],
            "near_goal_alert": [[1.0]],
        },
    )
    ok_new, rsn_new = gate.should_invoke_policy(st_new_ready)
    assert ok_new is True and rsn_new == "skill_or_device_ready"
