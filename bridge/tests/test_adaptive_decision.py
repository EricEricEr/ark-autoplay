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
