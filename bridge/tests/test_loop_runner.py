"""loop_runner 纯逻辑单测（不连 MAA、不依赖 torch）。

覆盖四类（对应交付约定）：

1. SingleStep params 序列化/包裹形态（pin 版 ``CopilotConfig::parse_actions``
   要求 details = ``{"actions":[…]}``；裸数组会被拒）；
2. 决策循环状态机（假 policy + 假状态流驱动全部判终分支）；
3. 判终分支（out_of_battle / no_state_timeout / timeout / channel_dead /
   action_cap / stream_end）逐项断言；
4. idle 恢复逻辑（假 driver + 脚本化事件流：链收尾后重开、set_task_params
   竞态被拒后重开重试）。
"""

from __future__ import annotations

import collections
import itertools
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from bridge.loop_runner import (
    HEARTBEAT_ACTION,
    LoopRunConfig,
    MaaAppendPerActionChannel,
    MaaSingleStepChannel,
    SingleStepParams,
    TickSample,
    attach_deployed_location,
    battle_decision_loop,
    load_loop_config,
    make_channel,
)
from bridge.loop_runner import (
    synthesize_battle_state as lr_synth,
)
from bridge.maa_driver import ChainResult, MaaEvent


def _cfg(**over: Any) -> LoopRunConfig:
    """测试用配置（默认阈值都压在个位数，节拍参数无关真假机）。"""
    base: dict[str, Any] = {
        "heartbeat_s": 1.5,
        "chain_timeout_s": 600.0,
        "shell_timeout_s": 180.0,
        "settle_timeout_s": 300.0,
        "pre_retry_attempts": 2,
        "pre_retry_idle_wait_s": 20.0,
        "no_state_timeout_ticks": 3,
        "max_model_actions": 64,
        "support_unit_usage": 0,
        "gate_change_ticks": 2,
        "freeze_ticks": 6,
    }
    base.update(over)
    return LoopRunConfig(**base)


def _state(
    in_battle: bool | None = None,
    costs: Any = 30,
    kills: Any = 0,
    total_kills: Any = 11,
    **kw: Any,
) -> dict[str, Any]:
    """假状态帧：默认 in_battle 缺省（模拟 Output 心跳链上的陈旧字段）。

    sig = (costs, kills, total_kills) 由参数控制，供开闸/冻结测试驱动。
    """
    st: dict[str, Any] = {"costs": costs, "kills": kills, "total_kills": total_kills}
    if in_battle is not None:
        st["in_battle"] = in_battle
    st.update(kw)
    return st


_DEPLOY = {"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"}

_SQUAD = ["芬", "阿米娅"]


def _loop(
    ch: Any,
    policy: Any,
    samples: Iterable[Any],
    cfg: LoopRunConfig | None = None,
    clock: Any = None,
) -> Any:
    kw: dict[str, Any] = {
        "channel": ch,
        "policy": policy,
        "tick_samples": samples,
        "cfg": cfg or _cfg(),
        "squad_names": list(_SQUAD),
    }
    if clock is not None:
        kw["clock"] = clock
    return battle_decision_loop(**kw)


class _FakePolicy:
    """脚本化 policy：每次 decide 弹一个脚本动作，记 (t, history 副本, state)。"""

    def __init__(self, script: list[dict[str, Any] | None]) -> None:
        self._script = collections.deque(script)
        self.calls: list[tuple[int, list[dict[str, Any]]]] = []
        self.states: list[dict[str, Any]] = []
        self.mutate_history = False

    def decide(
        self,
        battle_state: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        t: int,
    ) -> dict[str, Any] | None:
        self.calls.append((t, list(history)))
        self.states.append(dict(battle_state))
        if self.mutate_history:
            history.append({"type": "Skill", "name": "测试污染"})
        return self._script.popleft() if self._script else None


class _FakeChannel:
    """假下发通道：记全部 push；``fail_at`` 里的第 n 次 push 返回 False。"""

    def __init__(self, fail_at: tuple[int, ...] = (), opens: int = 1) -> None:
        self.opens = opens
        self.pushes: list[list[dict[str, Any]]] = []
        self._fail_at = set(fail_at)
        self._n = 0

    def open_stage(self) -> int:
        return 1

    def push_actions(self, actions: list[dict[str, Any]]) -> bool:
        self._n += 1
        if self._n in self._fail_at:
            return False
        self.pushes.append(list(actions))
        return True


class _FakeDriver:
    """MaaDriver 最小假实现：事件日志 + append/set_params/start/wait_chain 脚本化。"""

    def __init__(self) -> None:
        self._events: list[MaaEvent] = []
        self.append_calls: list[tuple[str, dict[str, Any]]] = []
        self.set_calls: list[tuple[int, dict[str, Any]]] = []
        self.start_calls = 0
        self.call_order: list[str] = []
        self.wait_chain_calls: list[int | None] = []
        self._running = False
        self._tid = 0
        self.set_results: collections.deque[bool] = collections.deque()
        self.chain_results: collections.deque = collections.deque()

    def mark(self) -> int:
        return len(self._events)

    def events_since(self, mark: int) -> tuple[list[MaaEvent], int]:
        return list(self._events[mark:]), len(self._events)

    def post(self, msg: str, details: dict[str, Any] | None = None) -> None:
        self._events.append(MaaEvent(0, 0, msg, details or {}))

    def append_task(self, task_type: str, params: dict[str, Any]) -> int:
        self.call_order.append("append_task")
        self.append_calls.append((task_type, params))
        self._tid += 1
        self._running = True
        return self._tid

    def set_task_params(self, task_id: int, params: dict[str, Any]) -> bool:
        self.call_order.append("set_task_params")
        self.set_calls.append((task_id, params))
        return self.set_results.popleft() if self.set_results else True

    def start(self) -> bool:
        self.call_order.append("start")
        self.start_calls += 1
        return True

    def wait_chain(self, timeout_s: float, mark: int | None = None) -> ChainResult:
        self.call_order.append("wait_chain")
        self.wait_chain_calls.append(mark)
        if self.chain_results:
            return self.chain_results.popleft()
        return ChainResult(True, "TaskChainCompleted")

    def running(self) -> bool:
        return self._running


# ---------------------------------------------------------------------------
# 1. SingleStep params 序列化 / 包裹形态
# ---------------------------------------------------------------------------


def test_stage_params_form() -> None:
    expected = {
        "type": "copilot",
        "subtype": "stage",
        "details": {"stage_name": "0-1"},
    }
    assert SingleStepParams.stage_params("0-1") == expected
    # 备用路径 A 的参数形态与共享实现一致
    assert MaaSingleStepChannel.stage_params("0-1") == expected


def test_action_params_wrapped_form() -> None:
    """details 必须 {"actions":[…]} 包裹（pin 版 parse_actions 读 .at("actions")）。"""
    params = SingleStepParams.action_params([_DEPLOY])
    assert params == {
        "type": "copilot",
        "subtype": "action",
        "details": {"actions": [_DEPLOY]},
    }
    # 传入列表不被外部后续改动污染（通道持有副本）
    src = [dict(_DEPLOY)]
    out = MaaSingleStepChannel.action_params(src)
    src.append({"type": "Skill", "name": "阿米娅"})
    assert out["details"]["actions"] == [_DEPLOY]


def test_heartbeat_action_is_output_noop() -> None:
    assert HEARTBEAT_ACTION == {"type": "Output"}


def test_make_channel_unknown_mode_fails_fast() -> None:
    drv = _FakeDriver()
    with pytest.raises(ValueError, match="channel_mode"):
        make_channel("bogus", drv, "0-1", 600.0, 600.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. 决策循环状态机（假 policy + 假状态流；判终 = 数值签名鲜活度/冻结）
# ---------------------------------------------------------------------------


def test_loop_happy_path_records_history_and_actions() -> None:
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY, None])
    samples = [
        TickSample(_state(in_battle=True, costs=10)),  # 上游明确报战斗中 → 直接开闸
        TickSample(_state(costs=11)),  # 鲜活（签名变化，冻结计数清零）
        TickSample(_state(costs=11)),
        TickSample(_state(costs=11)),  # freeze_ticks=2 → 自然结束
    ]
    stats = _loop(ch, policy, samples, _cfg(freeze_ticks=2))
    assert stats.terminal_cause == "out_of_battle"
    assert stats.ticks == 4
    assert stats.heartbeats == 4
    assert stats.actions_sent == 1
    assert stats.model_actions == [_DEPLOY]
    assert ch.pushes == [[_DEPLOY]]
    # 冻结计数期间仍继续决策（直到冻结阈值触发）；history 逐拍累积
    assert policy.calls == [(1, []), (2, [_DEPLOY]), (3, [_DEPLOY])]


def test_loop_policy_sees_synthesized_state() -> None:
    """policy 吃进的是台账合成状态：in_battle=True + 台账 hand/deployed。"""
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY, None])
    samples = [
        TickSample(_state(in_battle=True, hand=[], deployed=[])),
        TickSample(_state(costs=31)),
        TickSample(_state(costs=31)),
        TickSample(_state(costs=31)),
    ]
    _loop(ch, policy, samples, _cfg(freeze_ticks=2, gate_change_ticks=1))
    s1, s2 = policy.states[0], policy.states[1]
    assert s1["in_battle"] is True
    assert s1["synthesized"] is True
    assert [(h["name"], h["available"]) for h in s1["hand"]] == [
        ("芬", True),
        ("阿米娅", True),
    ]
    # 第二拍：芬 已在台账 deployed（含 row/col/direction），hand 只剩阿米娅
    assert s2["deployed"] == [
        {"name": "芬", "row": 2, "col": 3, "direction": "Right"}
    ]
    assert [h["name"] for h in s2["hand"]] == ["阿米娅"]


def test_loop_policy_cannot_corrupt_internal_history() -> None:
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY, None])
    policy.mutate_history = True
    samples = [TickSample(_state(in_battle=True)), TickSample(_state(costs=31))]
    stats = _loop(ch, policy, samples)
    assert stats.model_actions == [_DEPLOY]
    assert all(e["name"] != "测试污染" for e in stats.model_actions)


def test_loop_no_state_timeout() -> None:
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY])
    samples = [TickSample(None) for _ in range(5)]
    cfg = _cfg(no_state_timeout_ticks=3)
    stats = _loop(ch, policy, samples, cfg)
    assert stats.terminal_cause == "no_state_timeout"
    assert stats.heartbeats == 3
    assert stats.no_state_max_streak == 3
    assert stats.ticks == 0
    assert not policy.calls


def test_loop_no_state_streak_resets_on_state() -> None:
    ch = _FakeChannel()
    policy = _FakePolicy([])
    samples = [
        TickSample(None),
        TickSample(None),
        TickSample(_state(in_battle=True)),
        TickSample(None),
        TickSample(None),
        TickSample(_state(costs=9)),
    ]
    cfg = _cfg(no_state_timeout_ticks=3)
    stats = _loop(ch, policy, samples, cfg)
    assert stats.terminal_cause == "stream_end"
    assert stats.no_state_max_streak == 2


def test_loop_chain_timeout_via_clock() -> None:
    ch = _FakeChannel()
    policy = _FakePolicy([])
    clock = itertools.count(0, 5).__next__  # 每次调用 +5s（t0=0 由循环内部消费）
    stats = _loop(
        ch,
        policy,
        itertools.repeat(TickSample(_state(in_battle=True))),
        _cfg(chain_timeout_s=20.0),
        clock=clock,
    )
    assert stats.terminal_cause == "timeout"
    # t0=0 之后时钟 5/10/15/20 各处理一拍，25 越界收尾：共 4 拍
    assert stats.heartbeats == 4


def test_loop_heartbeat_reject_does_not_abort_the_episode() -> None:
    ch = _FakeChannel()
    stats = _loop(
        ch,
        _FakePolicy([]),
        [TickSample(_state(in_battle=True), heartbeat_ok=False)],
    )
    assert stats.terminal_cause == "stream_end"
    assert stats.heartbeats == 0
    assert stats.actions_sent == 0


def test_full_episode_keeps_long_stable_periods_and_more_than_64_actions() -> None:
    samples = [
        TickSample(_state(in_battle=False), battle_active=True) for _ in range(80)
    ]
    samples.append(TickSample(None, battle_active=False, terminal_result="win"))
    cfg = _cfg(
        chain_timeout_s=0,
        max_model_actions=0,
        no_state_timeout_ticks=0,
        gate_change_ticks=0,
        freeze_ticks=0,
    )
    policy = _FakePolicy([dict(_DEPLOY) for _ in range(80)])
    stats = _loop(
        _FakeChannel(), policy, samples, cfg, clock=itertools.count(0, 100).__next__
    )
    assert stats.actions_sent == 80
    assert stats.ticks == 80
    assert stats.terminal_result == "win"
    assert stats.terminal_cause == "out_of_battle"


def test_full_episode_does_not_cut_off_after_40_missing_states() -> None:
    samples = [TickSample(None) for _ in range(50)]
    samples.append(TickSample(None, terminal_result="lost"))
    stats = _loop(
        _FakeChannel(),
        _FakePolicy([]),
        samples,
        _cfg(
            no_state_timeout_ticks=0,
            chain_timeout_s=0,
            max_model_actions=0,
            freeze_ticks=0,
            gate_change_ticks=0,
        ),
    )
    assert stats.no_state_max_streak == 50
    assert stats.terminal_result == "lost"


def test_loop_action_reject_is_lost_not_dead() -> None:
    """动作下发被拒/回收超时：记 actions_lost 继续循环，不入台账不中止。"""
    ch = _FakeChannel(fail_at=(1,))
    policy = _FakePolicy([_DEPLOY, None])
    samples = [
        TickSample(_state(in_battle=True, costs=10)),
        TickSample(_state(costs=11)),
    ]
    stats = _loop(ch, policy, samples)
    assert stats.terminal_cause == "stream_end"
    assert stats.actions_sent == 0
    assert stats.actions_lost == 1
    assert stats.model_actions == []


def test_loop_action_cap() -> None:
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY, dict(_DEPLOY), dict(_DEPLOY)])
    samples = [TickSample(_state(in_battle=True)) for _ in range(4)]
    stats = _loop(ch, policy, samples, _cfg(max_model_actions=2))
    assert stats.terminal_cause == "action_cap"
    assert stats.actions_sent == 2
    assert len(ch.pushes) == 2


def test_loop_stream_end_when_samples_exhausted() -> None:
    ch = _FakeChannel()
    stats = _loop(ch, _FakePolicy([]), [TickSample(_state(in_battle=True))])
    assert stats.terminal_cause == "stream_end"


def test_loop_idle_restart_count_from_channel_opens() -> None:
    ch = _FakeChannel(opens=3)
    stats = _loop(ch, _FakePolicy([]), [TickSample(_state(in_battle=True))])
    assert stats.idle_restarts == 2


def test_loop_on_tick_hook_runs_each_sample() -> None:
    ch = _FakeChannel()
    seen: list[int] = []
    samples = [
        TickSample(_state(in_battle=True)),
        TickSample(None),
        TickSample(None),
        TickSample(None),
        TickSample(None),
    ]
    battle_decision_loop(
        channel=ch,
        policy=_FakePolicy([]),
        tick_samples=samples,
        cfg=_cfg(no_state_timeout_ticks=3),
        squad_names=list(_SQUAD),
        on_tick=lambda: seen.append(1),
    )
    # 第 4 拍触发 no_state_timeout（阈值 3 已在第 3 个 None 满足）→ 4 次钩
    assert len(seen) == 4


# ---------------------------------------------------------------------------
# 2b. 战斗开幕闸门：数值签名鲜活度（patch 的 in_battle/hand 在 Output 链上恒脏）
# ---------------------------------------------------------------------------


def test_gate_waits_for_vitals_change_before_deciding() -> None:
    """签名连续 2 拍变化才开闸；开闸前不决策、开闸后冻结 N 拍判结束。"""
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY, None])
    samples = [
        TickSample(_state(costs=10, kills=0)),  # 陈旧（编队/加载屏）
        TickSample(_state(costs=10, kills=0)),  # 不变 → streak 0
        TickSample(_state(costs=11, kills=0)),  # 变化 → streak 1
        TickSample(_state(costs=13, kills=0)),  # 变化 → streak 2 → 开闸
        TickSample(_state(costs=13, kills=0)),  # 冻结 1（仍决策）
        TickSample(_state(costs=13, kills=0)),  # 冻结 2 → 自然结束
    ]
    stats = _loop(ch, policy, samples, _cfg(gate_change_ticks=2, freeze_ticks=2))
    assert stats.terminal_cause == "out_of_battle"
    assert stats.battle_started is True
    assert stats.ticks == 6  # 等待拍也计数
    # policy 只在开闸后的第 4、5 拍被调用
    assert [c[0] for c in policy.calls] == [4, 5]


def test_gate_change_breaks_frozen_then_reends() -> None:
    """冻结计数被打断后重新累计（击杀步进/费用回升视为鲜活）。"""
    ch = _FakeChannel()
    policy = _FakePolicy([None, None, None, None])
    samples = [
        TickSample(_state(costs=90, kills=5)),  # streak 0
        TickSample(_state(costs=91, kills=5)),  # 变 → streak1
        TickSample(_state(costs=92, kills=5)),  # 变 → 开闸
        TickSample(_state(costs=92, kills=5)),  # 冻结 1
        TickSample(_state(costs=92, kills=6)),  # 击杀步进 → 冻结清零
        TickSample(_state(costs=92, kills=6)),  # 冻结 1
        TickSample(_state(costs=92, kills=6)),  # 冻结 2 → 结束
    ]
    stats = _loop(ch, policy, samples, _cfg(gate_change_ticks=2, freeze_ticks=2))
    assert stats.terminal_cause == "out_of_battle"
    assert stats.ticks == 7


def test_gate_battle_never_started_on_timeout() -> None:
    """签名恒冻结 + 整链超时：记 battle_never_started 且从不调用 policy。"""
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY])
    clock = itertools.count(0, 10).__next__
    stats = _loop(
        ch,
        policy,
        itertools.repeat(TickSample(_state(costs=14, kills=0, total_kills=23))),
        _cfg(no_state_timeout_ticks=99, chain_timeout_s=30.0, gate_change_ticks=2),
        clock=clock,
    )
    assert stats.terminal_cause == "battle_never_started"
    assert stats.battle_started is False
    assert stats.actions_sent == 0
    assert not policy.calls


def test_gate_opens_immediately_on_in_battle_true() -> None:
    """上游明确报 in_battle=true（正常 Copilot 路径才有）→ 立即开闸（防御性）。"""
    ch = _FakeChannel()
    policy = _FakePolicy([_DEPLOY])
    samples = [TickSample(_state(in_battle=True))]
    stats = _loop(ch, policy, samples)
    assert stats.battle_started is True
    assert policy.calls == [(1, [])]


def test_loop_timeout_after_battle_started_still_timeout() -> None:
    """开闸后再超时：维持 timeout 语义（区别于 battle_never_started）。"""
    ch = _FakeChannel()
    clock = itertools.count(0, 10).__next__
    stats = _loop(
        ch,
        _FakePolicy([]),
        itertools.repeat(TickSample(_state(in_battle=True, costs=99))),
        _cfg(chain_timeout_s=30.0),
        clock=clock,
    )
    assert stats.terminal_cause == "timeout"
    assert stats.battle_started is True


# ---------------------------------------------------------------------------
# 2c. 台账合成状态（synthesize_battle_state 纯函数）
# ---------------------------------------------------------------------------


def test_shadow_hand_excludes_deployed() -> None:
    st = lr_synth(
        {"costs": 25, "kills": 2},
        ["芬", "阿米娅"],
        [{"type": "Deploy", "name": "芬", "location": [3, 2]}],
    )
    assert st["costs"] == 25 and st["kills"] == 2
    assert st["in_battle"] is True
    assert [h["name"] for h in st["hand"]] == ["阿米娅"]
    assert st["hand"][0]["available"] is True
    assert st["hand"][0]["cooling"] is False
    assert [d["name"] for d in st["deployed"]] == ["芬"]


def test_shadow_retreat_marks_cooling() -> None:
    st = lr_synth(
        {},
        ["芬"],
        [{"type": "Deploy", "name": "芬"}, {"type": "Retreat", "name": "芬"}],
    )
    assert st["deployed"] == []
    assert st["hand"] == [{"name": "芬", "available": True, "cooling": True}]


def test_shadow_ignores_actions_outside_squad() -> None:
    """非编队干员的动作（如未来借兵）不影响台账推导。"""
    st = lr_synth(
        {}, ["芬"], [{"type": "Deploy", "name": "阿米娅", "location": [1, 1]}]
    )
    assert [h["name"] for h in st["hand"]] == ["芬"]
    assert st["deployed"] == []


def test_shadow_deployed_records_row_col_and_direction() -> None:
    """MAA location=[col, row] 转换为 row/col，且保留非空字符串 direction。"""
    st = lr_synth(
        {},
        ["芬", "阿米娅", "克洛丝"],
        [
            {"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"},
            {"type": "Deploy", "name": "阿米娅", "location": (5, 1), "direction": ""},
            {"type": "Deploy", "name": "克洛丝", "location": [0, 4]},
        ],
    )
    assert st["deployed"] == [
        {"name": "芬", "row": 2, "col": 3, "direction": "Right"},
        {"name": "阿米娅", "row": 1, "col": 5},
        {"name": "克洛丝", "row": 4, "col": 0},
    ]
    assert st["hand"] == []


def test_shadow_retreat_clears_and_redeploy_updates_location_and_direction() -> None:
    """Retreat 清除在场记录；再次 Deploy 或重复 Deploy 使用最新坐标与朝向。"""
    history: list[dict[str, Any]] = [
        {"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"},
        {"type": "Deploy", "name": "阿米娅", "location": [6, 1], "direction": "Left"},
        {"type": "Retreat", "name": "芬"},
    ]
    mid = lr_synth({}, ["芬", "阿米娅"], history)
    assert mid["deployed"] == [
        {"name": "阿米娅", "row": 1, "col": 6, "direction": "Left"}
    ]
    assert mid["hand"] == [{"name": "芬", "available": True, "cooling": True}]

    history.extend(
        [
            {"type": "Deploy", "name": "芬", "location": [4, 0], "direction": "Up"},
            {"type": "Deploy", "name": "阿米娅", "location": [2, 3]},
        ]
    )
    after = lr_synth({}, ["芬", "阿米娅"], history)
    assert after["deployed"] == [
        {"name": "阿米娅", "row": 3, "col": 2},
        {"name": "芬", "row": 0, "col": 4, "direction": "Up"},
    ]
    assert after["hand"] == []


@pytest.mark.parametrize(
    "bad_location",
    [
        None,
        [],
        [3],
        [3, 2, 1],
        [True, 2],
        [3, False],
        [3.5, 2],
        ["3", "2"],
        {"col": 3, "row": 2},
    ],
)
def test_shadow_deployed_backward_compatible_without_valid_location(
    bad_location: Any,
) -> None:
    """无 location 或非法 location（含 bool）不报错，保持 {"name": n} 兼容。"""
    act: dict[str, Any] = {"type": "Deploy", "name": "芬"}
    if bad_location is not None:
        act["location"] = bad_location
    st = lr_synth({}, ["芬"], [act])
    assert st["deployed"] == [{"name": "芬"}]


# ---------------------------------------------------------------------------
# 3/4. 判终与 idle 恢复（假 driver + 脚本化事件的通道层）
# ---------------------------------------------------------------------------


def test_channel_open_appends_wrapped_stage_params() -> None:
    drv = _FakeDriver()
    ch = MaaSingleStepChannel(drv, "0-1")  # type: ignore[arg-type]
    assert ch.open_stage() == 1
    assert ch.opens == 1
    task_type, params = drv.append_calls[0]
    assert task_type == "SingleStep"
    assert params == MaaSingleStepChannel.stage_params("0-1")
    assert drv.start_calls == 1


def test_channel_push_uses_set_task_params_wrapped() -> None:
    drv = _FakeDriver()
    ch = MaaSingleStepChannel(drv, "0-1")  # type: ignore[arg-type]
    assert ch.push_actions([_DEPLOY]) is True
    tid, params = drv.set_calls[-1]
    assert tid == 1
    assert params == MaaSingleStepChannel.action_params([_DEPLOY])


def test_channel_idle_recovery_reopens_after_chain_completed() -> None:
    """链收尾（TaskChainCompleted + AllTasksCompleted）后下一次 push 必须重开。"""
    drv = _FakeDriver()
    ch = MaaSingleStepChannel(drv, "0-1")  # type: ignore[arg-type]
    assert ch.push_actions([dict(HEARTBEAT_ACTION)]) is True
    assert ch.opens == 1
    drv.post("TaskChainCompleted", {"taskid": 1})
    drv.post("AllTasksCompleted", {})
    drv._running = False
    assert ch.push_actions([_DEPLOY]) is True
    assert ch.opens == 2
    assert len(drv.append_calls) == 2
    tid, params = drv.set_calls[-1]
    assert tid == 2
    assert params["details"]["actions"] == [_DEPLOY]


def test_channel_other_task_terminal_does_not_kill_chain() -> None:
    """别的 taskid 的终态事件不应误判本链死亡。"""
    drv = _FakeDriver()
    ch = MaaSingleStepChannel(drv, "0-1")  # type: ignore[arg-type]
    ch.open_stage()
    drv.post("TaskChainCompleted", {"taskid": 999})
    assert ch.open_stage() == 1
    assert ch.opens == 1


def test_channel_set_params_race_reopens_and_retries_once() -> None:
    """竞态（observe 后链才收尾 → set_task_params 被拒）：重开后再试一次。"""
    drv = _FakeDriver()
    ch = MaaSingleStepChannel(drv, "0-1")  # type: ignore[arg-type]
    assert ch.push_actions([dict(HEARTBEAT_ACTION)]) is True
    drv.set_results.append(False)  # 下一次 set_task_params 模拟竞态被拒
    assert ch.push_actions([_DEPLOY]) is True
    assert ch.opens == 2
    assert len(drv.append_calls) == 2
    assert drv.set_calls[-1][0] == 2


def test_channel_set_params_double_reject_gives_up() -> None:
    drv = _FakeDriver()
    ch = MaaSingleStepChannel(drv, "0-1")  # type: ignore[arg-type]
    ch.open_stage()
    drv.set_results.extend([False, False])
    assert ch.push_actions([_DEPLOY]) is False
    assert len(drv.set_calls) == 2


# ---------------------------------------------------------------------------
# 3b. 默认通道（append_per_action）：一推一链、先参后启、回执收取
# ---------------------------------------------------------------------------


def test_append_channel_order_is_params_before_start() -> None:
    """首跑 channel_dead 的修复点：动作子任务必须先于 start 就位（无速收竞态）。"""
    drv = _FakeDriver()
    ch = MaaAppendPerActionChannel(drv, "0-1", 15.0, 90.0)  # type: ignore[arg-type]
    assert ch.push_actions([dict(HEARTBEAT_ACTION)]) is True
    assert drv.call_order == ["append_task", "set_task_params", "start", "wait_chain"]
    task_type, stage_p = drv.append_calls[0]
    assert task_type == "SingleStep"
    assert stage_p == SingleStepParams.stage_params("0-1")
    tid, act_p = drv.set_calls[0]
    assert tid == 1
    assert act_p == SingleStepParams.action_params([dict(HEARTBEAT_ACTION)])
    # 回执游标从 append 前起算：快链在 wait_chain 前完成也不会漏读终态
    assert drv.wait_chain_calls == [0]
    assert ch.opens == 1


def test_append_channel_each_push_opens_new_chain() -> None:
    """一推一链：心跳拍与动作拍各开一条链（TaskChainCompleted 即天然回执）。"""
    drv = _FakeDriver()
    ch = MaaAppendPerActionChannel(drv, "0-1", 15.0, 90.0)  # type: ignore[arg-type]
    assert ch.push_actions([dict(HEARTBEAT_ACTION)]) is True
    assert ch.push_actions([_DEPLOY]) is True
    assert len(drv.append_calls) == 2
    assert ch.opens == 2
    assert drv.set_calls[1][0] == 2
    assert drv.set_calls[1][1]["details"]["actions"] == [_DEPLOY]


def test_append_channel_chain_error_receipt_is_reject() -> None:
    drv = _FakeDriver()
    drv.chain_results.append(ChainResult(False, "TaskChainError"))
    ch = MaaAppendPerActionChannel(drv, "0-1", 15.0, 90.0)  # type: ignore[arg-type]
    assert ch.push_actions([_DEPLOY]) is False


def test_append_channel_set_params_reject_skips_start() -> None:
    drv = _FakeDriver()
    drv.set_results.append(False)
    ch = MaaAppendPerActionChannel(drv, "0-1", 15.0, 90.0)  # type: ignore[arg-type]
    assert ch.push_actions([_DEPLOY]) is False
    assert drv.start_calls == 0


def test_make_channel_defaults_and_modes() -> None:
    drv = _FakeDriver()
    ch = make_channel("append_per_action", drv, "0-1", 600.0, 600.0)  # type: ignore[arg-type]
    assert isinstance(ch, MaaAppendPerActionChannel)
    ch2 = make_channel("single_step_inplace", drv, "0-1", 600.0, 600.0)  # type: ignore[arg-type]
    assert isinstance(ch2, MaaSingleStepChannel)


# ---------------------------------------------------------------------------
# 配置装载
# ---------------------------------------------------------------------------


def test_load_loop_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "loop.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema": "loop_milestone_v1",
                "paths": {"ckpt": "/c.pt", "infer_cfg": "/i.yaml", "npz": "/n.npz"},
                "run": {
                    "heartbeat_s": 1.5,
                    "chain_timeout_s": 600,
                    "shell_timeout_s": 180,
                    "settle_timeout_s": 300,
                    "pre_retry_attempts": 2,
                    "pre_retry_idle_wait_s": 20,
                    "no_state_timeout_ticks": 40,
                    "max_model_actions": 64,
                    "support_unit_usage": 0,
                    "channel_mode": "single_step_inplace",
                },
                "stages": [
                    {
                        "stage_id": "main_00-01",
                        "stage_code": "0-1",
                        "ref_job_id": 38233,
                        "ref_episode_dir": "ark-data/episodes/main_00-01/job-x",
                        "total_proxy": 1,
                        "opers": [{"name": "芬", "skill": 1, "skill_usage": 0}],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cfg = load_loop_config(cfg_path)
    assert cfg.ckpt_path == "/c.pt"
    assert cfg.run.heartbeat_s == 1.5
    assert cfg.run.channel_mode == "single_step_inplace"  # 显式覆盖优先
    assert cfg.stages[0].stage_id == "main_00-01"
    assert cfg.stages[0].total_proxy == 1
    assert cfg.stages[0].opers[0]["name"] == "芬"


def test_shipping_milestone_config_loads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """仓内 configs/loop_milestone_v1.json 必须可被装载器吃进去（不读路径内容）。"""
    monkeypatch.setenv("ARK_ML_ROOT", str(tmp_path))
    root = Path(__file__).resolve().parents[1]
    cfg = load_loop_config(root / "configs" / "loop_milestone_v1.json")
    assert len(cfg.stages) == 3
    assert {s.stage_id for s in cfg.stages} == {
        "main_00-01",
        "main_00-02",
        "main_00-03",
    }
    # 首跑 channel_dead 后拍板的默认通道：一推一链（先参后启）
    assert cfg.run.channel_mode == "append_per_action"
    assert Path(cfg.ckpt_path or "") == tmp_path / "runs/imitation_v1/track_a_v1.pt"
    assert Path(cfg.infer_cfg_path or "") == root.parent / "core/configs/infer_v1.yaml"


# ---------------------------------------------------------------------------
# 5. SingleStep Skill/Retreat 坐标补齐、幽灵部署回滚、开局 SpeedUp 防抢拍
# ---------------------------------------------------------------------------


def test_attach_deployed_location_injects_coords_and_blocks_undeployed() -> None:
    """Skill/Retreat 从在场台账注入 [col, row]；不在场拒绝盲发并计入 actions_lost。"""
    synth = lr_synth(
        {"costs": 20},
        ["芬", "阿米娅"],
        [{"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"}],
    )
    skill_aligned = attach_deployed_location({"type": "Skill", "name": "芬"}, synth)
    assert skill_aligned == {"type": "Skill", "name": "芬", "location": [3, 2]}
    retreat_aligned = attach_deployed_location({"type": "Retreat", "name": "芬"}, synth)
    assert retreat_aligned == {"type": "Retreat", "name": "芬", "location": [3, 2]}
    # 阿米娅尚未部署，盲发 Skill/Retreat 必须返回 None
    assert attach_deployed_location({"type": "Skill", "name": "阿米娅"}, synth) is None

    # 在主循环中：对不在场干员发 Skill 计入 actions_lost；在场干员自动带 location 下发
    ch = _FakeChannel()
    policy = _FakePolicy(
        [
            {"type": "Skill", "name": "阿米娅"},  # 不在场 -> 拒绝盲发
            _DEPLOY,  # 芬 部署在 [3, 2]
            {"type": "Skill", "name": "芬"},  # 在场 -> 自动补齐 location=[3, 2]
            {"type": "Retreat", "name": "芬"},  # 在场 -> 自动补齐 location=[3, 2]
        ]
    )
    samples = [
        TickSample(_state(in_battle=True, costs=20, t_ms=1000)),
        TickSample(_state(costs=22, t_ms=2000)),
        TickSample(_state(costs=14, t_ms=3500)),  # 芬部署真实扣费 (22+1.5-10=13.5≈14)
        TickSample(_state(costs=16, t_ms=5000)),
    ]
    stats = _loop(ch, policy, samples, _cfg(freeze_ticks=0))
    assert stats.actions_lost == 1
    assert stats.actions_sent == 3
    assert ch.pushes == [
        [_DEPLOY],
        [{"type": "Skill", "name": "芬", "location": [3, 2]}],
        [{"type": "Retreat", "name": "芬", "location": [3, 2]}],
    ]


def test_pending_deploy_reverts_unspent_ghost_deploy_and_allows_redeploy() -> None:
    """Deploy 返回 True 但下一帧 DP 未发生合理下降时，撤销幽灵台账并允许重部署。"""
    ch = _FakeChannel()
    deploy_fang_1 = {
        "type": "Deploy",
        "name": "芬",
        "location": [3, 2],
        "direction": "Right",
    }
    deploy_fang_2 = {
        "type": "Deploy",
        "name": "芬",
        "location": [3, 2],
        "direction": "Right",
    }
    policy = _FakePolicy([deploy_fang_1, deploy_fang_2, None])
    samples = [
        # 拍 1 (t=1.0s, costs=9)：尝试下发 10 费芬，拖拽未落位但 push 返回 True
        TickSample(_state(in_battle=True, costs=9, t_ms=1000)),
        # 拍 2 (t=2.5s, costs=11)：自然回费 +1.5，未扣费！必须回滚幽灵部署！
        TickSample(_state(costs=11, t_ms=2500)),
        # 拍 3 (t=4.0s, costs=3)：重部署真实扣 10 费 (11+1.5-10≈3)，确认落位！
        TickSample(_state(costs=3, t_ms=4000)),
    ]
    stats = _loop(ch, policy, samples, _cfg(freeze_ticks=0))
    assert stats.unverified_deploys_reverted == 1
    assert stats.actions_lost == 1
    assert stats.actions_sent == 1
    assert stats.model_actions == [deploy_fang_2]
    # 拍 2 决策时芬已从幽灵 deployed 回退回 hand，且拍 3 确认保留在 deployed
    assert [h["name"] for h in policy.states[1]["hand"]] == ["芬", "阿米娅"]
    assert policy.states[1]["deployed"] == []
    assert [d["name"] for d in policy.states[2]["deployed"]] == ["芬"]


def test_opening_speedup_chains_after_first_deploy_without_stealing_tick() -> None:
    """开局同拍既有 SpeedUp 又有首名 Deploy 时，按 [Deploy, SpeedUp] 合并下发。"""
    ch = _FakeChannel()
    speedup = {"type": "SpeedUp"}
    policy = _FakePolicy(
        [speedup, dict(_DEPLOY), {"type": "SpeedUp"}, {"type": "Skill", "name": "芬"}]
    )
    samples = [
        # 开局首拍：先给 SpeedUp，同拍二次决策给 _DEPLOY -> [Deploy, SpeedUp]
        TickSample(_state(in_battle=True, costs=15, t_ms=1000)),
        # 第二拍（已在 2X，扣 10 费剩 8 费）：降速 SpeedUp + Skill(自动补齐坐标)
        TickSample(_state(costs=8, t_ms=2500)),
    ]
    stats = _loop(ch, policy, samples, _cfg(freeze_ticks=0))
    assert stats.actions_sent == 4
    assert stats.actions_lost == 0
    assert len(ch.pushes) == 2
    assert ch.pushes[0] == [_DEPLOY, speedup]
    assert ch.pushes[1] == [
        {"type": "SpeedUp"},
        {"type": "Skill", "name": "芬", "location": [3, 2]},
    ]


def test_synthesize_battle_state_passes_dynamic_fields_and_keeps_compat() -> None:
    """扩展动态字段透传与 emit 继承，同时不传新参数时保持严格向后兼容。"""
    base = lr_synth(
        {"costs": 20},
        ["芬", "阿米娅"],
        [{"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"}],
    )
    assert base["deployed"] == [
        {"name": "芬", "row": 2, "col": 3, "direction": "Right"}
    ]
    assert base["hand"] == [{"name": "阿米娅", "available": True, "cooling": False}]
    for missing_key in (
        "unit_limit",
        "remaining_slots",
        "max_dp",
        "battle_seconds",
        "life",
    ):
        assert missing_key not in base

    # keyword-only 透传（含 skill_ready=None 不伪造键）
    rich = lr_synth(
        {"costs": 25},
        ["芬", "阿米娅"],
        [{"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"}],
        cost_by_name={"阿米娅": 18},
        skill_ready_by_name={"芬": None},
        skill_type_by_name={"芬": "AUTO"},
        unit_limit=8,
        max_dp=99,
        battle_seconds=12.5,
        life=3,
    )
    assert rich["deployed"] == [
        {
            "name": "芬",
            "row": 2,
            "col": 3,
            "direction": "Right",
            "skill_type": "AUTO",
        }
    ]
    assert "skill_ready" not in rich["deployed"][0]
    assert rich["hand"] == [
        {"name": "阿米娅", "available": True, "cooling": False, "cost": 18}
    ]
    assert rich["unit_limit"] == 8
    assert rich["remaining_slots"] == 7
    assert rich["max_dp"] == 99
    assert rich["battle_seconds"] == 12.5
    assert rich["life"] == 3

    # 无参重建（模拟 run_ladder_live 二次调 3 参签名）支持从 emit 自动继承
    rebuilt = lr_synth(
        rich,
        ["芬", "阿米娅"],
        [{"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"}],
    )
    assert rebuilt["unit_limit"] == 8
    assert rebuilt["remaining_slots"] == 7
    assert rebuilt["max_dp"] == 99
    assert rebuilt["battle_seconds"] == 12.5
    assert rebuilt["life"] == 3
    assert rebuilt["hand"][0]["cost"] == 18
    assert rebuilt["deployed"][0]["skill_type"] == "AUTO"


def test_loop_attaches_visual_skill_ready_only_for_manual_and_advances_battle_seconds() -> (  # noqa: E501
    None
):
    """battle_decision_loop 仅对 MANUAL 检测 skill_ready 并按倍速推进秒数。"""
    import numpy as np

    dummy_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    detector_calls: list[list[str]] = []

    def fake_detector(
        _frame: Any, deployed: list[dict[str, Any]]
    ) -> dict[str, bool | None]:
        detector_calls.append([str(d["name"]) for d in deployed])
        return {str(d["name"]): True for d in deployed}

    ch = _FakeChannel()
    policy = _FakePolicy(
        [
            {
                "type": "Deploy",
                "name": "桃金娘",
                "location": [1, 2],
                "direction": "Right",
            },
            {
                "type": "Deploy",
                "name": "风笛",
                "location": [2, 4],
                "direction": "Right",
            },
            {"type": "SpeedUp"},
            None,
        ]
    )
    samples = [
        TickSample(
            _state(in_battle=True, costs=15, t_ms=1000),
            frame=dummy_frame,
            hud_life=3,
        ),
        TickSample(_state(costs=9, t_ms=2000), frame=dummy_frame, hud_life=3),
        TickSample(_state(costs=5, t_ms=3000), frame=dummy_frame, hud_life=3),
        TickSample(_state(costs=9, t_ms=4000), frame=dummy_frame, hud_life=2),
    ]
    stage_meta = {
        "cost_by_name": {"桃金娘": 8, "风笛": 11},
        "skill_type_by_name": {"桃金娘": "MANUAL", "风笛": "AUTO"},
        "unit_limit": 8,
        "max_dp": 99,
        "initial_life": 3,
    }
    stats = battle_decision_loop(
        channel=ch,
        policy=policy,
        tick_samples=samples,
        cfg=_cfg(freeze_ticks=0),
        squad_names=["桃金娘", "风笛"],
        stage_meta=stage_meta,
        skill_ready_detector=fake_detector,
    )
    assert stats.actions_sent == 3
    # 拍 2（仅桃金娘在场）和拍 3/4（桃金娘+风笛在场），风笛为 AUTO 绝不入视觉检测
    assert detector_calls == [["桃金娘"], ["桃金娘"], ["桃金娘"]]
    last_state = policy.states[-1]
    by_name = {d["name"]: d for d in last_state["deployed"]}
    assert by_name["桃金娘"]["skill_ready"] is True
    assert "skill_ready" not in by_name["风笛"]
    assert last_state["unit_limit"] == 8
    assert last_state["remaining_slots"] == 6
    assert last_state["life"] == 2
    # 1000->2000 (1X=+1s), 2000->3000 (1X=+1s, 拍3开2X), 3000->4000 (2X=+2s) => 4.0s
    assert last_state["battle_seconds"] == pytest.approx(4.0, abs=1e-6)


def test_ghost_deploy_allows_on_field_vanguard_dp_gain_and_potential_discount() -> None:
    """部署前已在场先锋自动回费 + 潜能减费不误回滚；真未落位与首拍芬仍精确回滚。"""
    from bridge.loop_runner import _is_unspent_ghost_deploy

    # 1. 场上已有芬 (S1 +6 DP)，部署新干员含潜能减费容差时不误回滚
    ch = _FakeChannel()
    deploy_fang = {
        "type": "Deploy",
        "name": "芬",
        "location": [1, 1],
        "direction": "Right",
    }
    deploy_second = {
        "type": "Deploy",
        "name": "阿米娅",
        "location": [3, 2],
        "direction": "Right",
    }
    policy = _FakePolicy([deploy_fang, deploy_second, None])
    samples = [
        TickSample(_state(in_battle=True, costs=15, t_ms=1000)),
        # 芬真实落位：15 + 1.0 - 10 = 6
        TickSample(_state(costs=6, t_ms=2000)),
        # 部署阿米娅(10费, 潜能容差2 -> 最少8费)，期间芬回费+6 -> 实测 7
        TickSample(_state(costs=7, t_ms=3500)),
    ]
    stats = battle_decision_loop(
        channel=ch,
        policy=policy,
        tick_samples=samples,
        cfg=_cfg(freeze_ticks=0),
        squad_names=["芬", "阿米娅"],
        stage_meta={
            "cost_by_name": {"芬": 10, "阿米娅": 10},
            "vanguard_dp_gain_by_name": {"芬": 6.0},
        },
    )
    assert stats.unverified_deploys_reverted == 0
    assert stats.actions_sent == 2

    # 2. 即使有芬 +6 DP，若 costs 从 6 涨到 14，仍确认是真幽灵部署并回滚
    assert (
        _is_unspent_ghost_deploy(
            {
                "action": deploy_second,
                "prev_costs": 6,
                "prev_t_ms": 2000,
                "in_2x": False,
                "expected_cost": 10,
                "vanguard_dp_gain": 6.0,
            },
            {"synthesized": True, "costs": 14, "t_ms": 3500},
            1.5,
        )
        is True
    )

    # 3. 3 费干员（min_actual=1 <= margin=1.5）：未扣费回滚，实扣不误回滚
    assert (
        _is_unspent_ghost_deploy(
            {
                "action": {"type": "Deploy", "name": "Lancet-2", "location": [2, 2]},
                "prev_costs": 10.0,
                "prev_t_ms": 1000,
                "in_2x": False,
                "expected_cost": 3.0,
                "potential_cost_tolerance": 2.0,
            },
            {"synthesized": True, "costs": 11.0, "t_ms": 2000},
            1.5,
        )
        is True
    )
    assert (
        _is_unspent_ghost_deploy(
            {
                "action": {"type": "Deploy", "name": "Lancet-2", "location": [2, 2]},
                "prev_costs": 10.0,
                "prev_t_ms": 1000,
                "in_2x": False,
                "expected_cost": 3.0,
                "potential_cost_tolerance": 2.0,
            },
            {"synthesized": True, "costs": 10.0, "t_ms": 2000},
            1.5,
        )
        is False
    )
    # min_actual_cost == 0.0 时安全跳过 DP 幽灵核验
    assert (
        _is_unspent_ghost_deploy(
            {
                "action": {"type": "Deploy", "name": "THRM-EX", "location": [2, 2]},
                "prev_costs": 10.0,
                "prev_t_ms": 1000,
                "in_2x": False,
                "expected_cost": 2.0,
                "potential_cost_tolerance": 2.0,
            },
            {"synthesized": True, "costs": 11.0, "t_ms": 2000},
            1.5,
        )
        is False
    )

    # 4. max_dp=99 满费区先扣费再回满至 99 不误回滚；低 DP 同条件真幽灵仍精确回滚
    assert (
        _is_unspent_ghost_deploy(
            {
                "action": {"type": "Deploy", "name": "Melantha", "location": [2, 2]},
                "prev_costs": 95.0,
                "prev_t_ms": 1000,
                "in_2x": False,
                "expected_cost": 6.0,
                "vanguard_dp_gain": 6.0,
                "potential_cost_tolerance": 2.0,
                "max_dp": 99.0,
            },
            {"synthesized": True, "costs": 99.0, "t_ms": 5000, "max_dp": 99.0},
            1.5,
        )
        is False
    )
    assert (
        _is_unspent_ghost_deploy(
            {
                "action": {"type": "Deploy", "name": "Melantha", "location": [2, 2]},
                "prev_costs": 10.0,
                "prev_t_ms": 1000,
                "in_2x": False,
                "expected_cost": 6.0,
                "vanguard_dp_gain": 6.0,
                "potential_cost_tolerance": 2.0,
                "max_dp": 99.0,
            },
            {"synthesized": True, "costs": 17.0, "t_ms": 2000, "max_dp": 99.0},
            1.5,
        )
        is True
    )


def test_skill_ready_detector_mark_triggered_closes_cooldown_loop() -> None:
    """Skill 发送成功后必须触发 skill_ready_detector.mark_triggered 进入冷却抑振。"""
    import numpy as np

    from bridge.loop_runner import MilestoneStage, _build_stage_visual_detectors

    # 1. _build_stage_visual_detectors 暴露 mark_triggered 且显式传 in_battle=True
    stage = MilestoneStage(
        stage_id="main_04-03",
        stage_code="4-3",
        ref_job_id=1,
        ref_episode_dir="",
        total_proxy=1,
        opers=[{"name": "桃金娘", "skill_type": "MANUAL"}],
    )
    _, real_detector = _build_stage_visual_detectors(stage, None)
    assert real_detector is not None
    assert callable(getattr(real_detector, "mark_triggered", None))

    # 2. 发送 Skill 后立即调用 mark_triggered，下一拍屏蔽 skill_ready
    class _SpyCooldownDetector:
        def __init__(self) -> None:
            self.triggered_names: list[str] = []
            self.cooling = False

        def __call__(
            self, _frame: Any, deployed: list[dict[str, Any]]
        ) -> dict[str, bool | None]:
            return {str(d["name"]): (not self.cooling) for d in deployed}

        def mark_triggered(self, operator_name: str) -> None:
            self.triggered_names.append(operator_name)
            self.cooling = True

    det = _SpyCooldownDetector()
    dummy_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    ch = _FakeChannel()
    policy = _FakePolicy(
        [
            {"type": "Deploy", "name": "芬", "location": [3, 2], "direction": "Right"},
            {"type": "Skill", "name": "芬"},
            None,
        ]
    )
    samples = [
        TickSample(_state(in_battle=True, costs=15, t_ms=1000), frame=dummy_frame),
        TickSample(_state(costs=5, t_ms=2000), frame=dummy_frame),
        TickSample(_state(costs=7, t_ms=3000), frame=dummy_frame),
    ]
    stats = battle_decision_loop(
        channel=ch,
        policy=policy,
        tick_samples=samples,
        cfg=_cfg(freeze_ticks=0),
        squad_names=["芬"],
        stage_meta={"cost_by_name": {"芬": 10}, "skill_type_by_name": {"芬": "MANUAL"}},
        skill_ready_detector=det,
    )
    assert stats.actions_sent == 2
    assert det.triggered_names == ["芬"]
    # 第 2 拍（发 Skill 前）就绪为 True；第 3 拍（mark_triggered 之后）被抑振为 False
    assert policy.states[1]["deployed"][0]["skill_ready"] is True
    assert policy.states[2]["deployed"][0]["skill_ready"] is False


def test_make_channel_bogus_contract_and_pure_touch_cfg_forwarding(
    tmp_path: Path,
) -> None:
    """make_channel 未知模式抛 ValueError；pure_touch 自动加载 driver._cfg。"""
    drv = _FakeDriver()
    with pytest.raises(ValueError, match="channel_mode"):
        make_channel("bogus", drv, "0-1", 15.0, 10.0)  # type: ignore[arg-type]

    tile_dir = tmp_path / "resource" / "Arknights-Tile-Pos"
    tile_dir.mkdir(parents=True)
    (tile_dir / "main_00-01-obt-main-level_main_00-01.json").write_text(
        json.dumps(
            {
                "stageId": "main_00-01",
                "code": "0-1",
                "levelId": "obt/main/level_main_00-01",
                "name": "0-1",
                "height": 6,
                "width": 9,
                "view": [[0.0, -4.0, -7.5], [0.5, -4.5, -8.2]],
                "tiles": [
                    [{"heightType": 0, "buildableType": 1}] * 9 for _ in range(6)
                ],
            }
        ),
        encoding="utf-8",
    )
    drv._cfg = {  # type: ignore[attr-defined]
        "maa_dir": str(tmp_path),
        "package_name": "com.example.local",
        "device_width": 1600,
        "device_height": 900,
    }
    ch = make_channel("pure_touch", drv, "0-1", 15.0, 10.0)  # type: ignore[arg-type]
    assert ch._device_width == 1600 and ch._device_height == 900  # type: ignore[attr-defined]
    proj = ch._ensure_projector()  # type: ignore[attr-defined]
    assert proj.level.stage_id == "main_00-01"


def test_action_timeout_defaults_finite_and_stops_stalled_channel() -> None:
    """LoopRunConfig/LoopRunner 默认有限超时；传 0.0 钳位并超时后 stop()。"""
    from bridge.loop_runner import DEFAULT_ACTION_TIMEOUT_S, LoopRunner

    cfg = _cfg()
    assert cfg.action_timeout_s == DEFAULT_ACTION_TIMEOUT_S and cfg.action_timeout_s > 0
    assert (
        LoopRunner.act_timeout_s == DEFAULT_ACTION_TIMEOUT_S
        and LoopRunner.act_timeout_s > 0
    )

    class _StallDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__()
            self.wait_timeouts: list[float] = []
            self.stop_calls = 0

        def wait_chain(self, timeout_s: float, mark: int | None = None) -> ChainResult:
            self.wait_timeouts.append(timeout_s)
            self.wait_chain_calls.append(mark)
            return ChainResult(False, None)

        def stop(self) -> bool:
            self.stop_calls += 1
            return True

    drv = _StallDriver()
    ch = MaaAppendPerActionChannel(drv, "0-1", 0.0, 0.0)  # type: ignore[arg-type]
    assert ch.push_actions([_DEPLOY]) is False
    assert drv.wait_timeouts == [DEFAULT_ACTION_TIMEOUT_S]
    assert drv.stop_calls == 1


def test_loop_runner_run_stage_passes_pure_touch_cfg_to_make_channel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LoopRunner._run_stage 在 pure_touch 下同源透传配置参数。"""
    import bridge.loop_runner as lr
    from bridge.episode_writer import EpisodeWriter
    from bridge.loop_runner import LoopConfig, LoopRunner, LoopStats, MilestoneStage

    tile_dir = tmp_path / "maa" / "resource" / "Arknights-Tile-Pos"
    tile_dir.mkdir(parents=True)
    (tile_dir / "main_00-01-obt-main-level_main_00-01.json").write_text(
        json.dumps(
            {
                "stageId": "main_00-01",
                "code": "0-1",
                "levelId": "obt/main/level_main_00-01",
                "name": "0-1",
                "height": 6,
                "width": 9,
                "view": [[0.0, -4.0, -7.5], [0.5, -4.5, -8.2]],
                "tiles": [
                    [{"heightType": 0, "buildableType": 1}] * 9 for _ in range(6)
                ],
            }
        ),
        encoding="utf-8",
    )

    class _RunStageDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__()
            self._cfg = {
                "maa_dir": str(tmp_path / "maa"),
                "package_name": "com.example.local",
                "device_width": 1600,
                "device_height": 900,
            }

        def append_copilot(self, *_a: Any, **_kw: Any) -> int:
            return 1

        def start(self) -> bool:
            super().start()
            self.post("TaskChainCompleted", {"taskid": 1})
            self._running = False
            return True

        def stop(self) -> bool:
            return True

    class _StubSentry:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def count(self) -> int:
            return 0

        def set_battle_active(self, _active: bool) -> None:
            pass

        def poll(self) -> None:
            return None

        def hits_since(self, *_a: Any) -> list[Any]:
            return []

        def events(self) -> list[Any]:
            return []

    class _StubLogger:
        shots_dropped_black = 0

        def __init__(self, _drv: Any, run_dir: Path, **_kw: Any) -> None:
            self._shots = Path(run_dir) / "shots"
            self._shots.mkdir(parents=True, exist_ok=True)

        def start(self) -> None:
            pass

        def set_active(self, _active: bool) -> None:
            pass

        def snap(self, tag: str) -> str:
            (self._shots / f"000_{tag}.png").write_bytes(b"stub")
            return "dropped"

        def stop(self) -> None:
            pass

    class _StubObserver:
        leak_detected = False

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

    captured_make_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    orig_make_channel = lr.make_channel

    def _spy_make_channel(*args: Any, **kwargs: Any) -> Any:
        captured_make_calls.append((args, kwargs))
        return orig_make_channel(*args, **kwargs)

    monkeypatch.setattr(lr, "ensure_home", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "navigate_only", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "wait_idle", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "wait_settle", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "BlockerSentry", _StubSentry)
    monkeypatch.setattr(lr, "StateLogger", _StubLogger)
    monkeypatch.setattr(lr, "BattleLifecycleObserver", _StubObserver)
    monkeypatch.setattr(lr, "make_channel", _spy_make_channel)
    monkeypatch.setattr(lr, "maa_tick_stream", lambda **_kw: iter(()))
    monkeypatch.setattr(
        lr,
        "battle_decision_loop",
        lambda **_kw: LoopStats(terminal_cause="stream_end"),
    )

    work = tmp_path / "work"
    (work / "tmp" / "maa_jobs").mkdir(parents=True)
    runner = LoopRunner.__new__(LoopRunner)
    runner._work = work
    runner._driver = _RunStageDriver()  # type: ignore[assignment]
    runner._brief_check = None
    runner._writer = EpisodeWriter(work)
    stage = MilestoneStage(
        stage_id="main_00-01",
        stage_code="0-1",
        ref_job_id=1,
        ref_episode_dir="",
        total_proxy=1,
        opers=[{"name": "芬", "skill": 1, "cost": 10, "skill_type": "AUTO"}],
    )
    runner._cfg = LoopConfig(
        run=_cfg(channel_mode="pure_touch"),
        stages=[stage],
    )

    summary = runner._run_stage(stage, _FakePolicy([]))
    assert summary["ok"] is True
    assert len(captured_make_calls) == 1
    args, kwargs = captured_make_calls[0]
    assert args[0] == "pure_touch"
    assert Path(kwargs["tile_pos_dirs"][0]) == tile_dir
    assert kwargs["package_name"] == "com.example.local"
    assert kwargs["device_width"] == 1600
    assert kwargs["device_height"] == 900


def test_loop_runner_resolution_cfg_and_frame_sync_no_extra_screencap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LoopRunner 解析 resolution 配置且 decision_loop 零额外抓帧同步分辨率。"""
    import numpy as np

    import bridge.loop_runner as lr
    from bridge.episode_writer import EpisodeWriter
    from bridge.loop_runner import LoopConfig, LoopRunner, LoopStats, MilestoneStage
    from bridge.pure_action_channel import PurePythonActionChannel

    class _CfgDriver(_FakeDriver):
        def __init__(self, cfg_dict: dict[str, Any]) -> None:
            super().__init__()
            self._cfg = cfg_dict

        def append_copilot(self, *_a: Any, **_kw: Any) -> int:
            return 1

        def start(self) -> bool:
            super().start()
            self.post("TaskChainCompleted", {"taskid": 1})
            self._running = False
            return True

        def stop(self) -> bool:
            return True

    class _StubSentry:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def count(self) -> int:
            return 0

        def set_battle_active(self, _active: bool) -> None:
            pass

        def poll(self) -> None:
            return None

        def hits_since(self, *_a: Any) -> list[Any]:
            return []

        def events(self) -> list[Any]:
            return []

    class _StubLogger:
        shots_dropped_black = 0

        def __init__(self, _drv: Any, run_dir: Path, **_kw: Any) -> None:
            self._shots = Path(run_dir) / "shots"
            self._shots.mkdir(parents=True, exist_ok=True)

        def start(self) -> None:
            pass

        def set_active(self, _active: bool) -> None:
            pass

        def snap(self, tag: str) -> str:
            (self._shots / f"000_{tag}.png").write_bytes(b"stub")
            return "dropped"

        def stop(self) -> None:
            pass

    class _StubObserver:
        leak_detected = False

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

    monkeypatch.setattr(lr, "ensure_home", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "navigate_only", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "wait_idle", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "wait_settle", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "BlockerSentry", _StubSentry)
    monkeypatch.setattr(lr, "StateLogger", _StubLogger)
    monkeypatch.setattr(lr, "BattleLifecycleObserver", _StubObserver)
    monkeypatch.setattr(lr, "maa_tick_stream", lambda **_kw: iter(()))
    monkeypatch.setattr(
        lr,
        "battle_decision_loop",
        lambda **_kw: LoopStats(terminal_cause="stream_end"),
    )

    captured_make_calls: list[dict[str, Any]] = []
    orig_make_channel = lr.make_channel

    def _spy_make_channel(*args: Any, **kwargs: Any) -> Any:
        captured_make_calls.append(dict(kwargs))
        return orig_make_channel(*args, **kwargs)

    monkeypatch.setattr(lr, "make_channel", _spy_make_channel)

    for idx, res_cfg in enumerate(({"width": 1280, "height": 720}, "1280x720")):
        captured_make_calls.clear()
        work = tmp_path / f"work_{idx}"
        (work / "tmp" / "maa_jobs").mkdir(parents=True, exist_ok=True)
        runner = LoopRunner.__new__(LoopRunner)
        runner._work = work
        runner._driver = _CfgDriver(  # type: ignore[assignment]
            {"maa_dir": str(tmp_path / "maa"), "resolution": res_cfg}
        )
        runner._brief_check = None
        runner._writer = EpisodeWriter(work)
        stage = MilestoneStage(
            stage_id="main_00-01",
            stage_code="0-1",
            ref_job_id=1,
            ref_episode_dir="",
            total_proxy=1,
            opers=[{"name": "芬", "skill": 1}],
        )
        runner._cfg = LoopConfig(
            run=_cfg(channel_mode="pure_touch"),
            stages=[stage],
        )
        summary = runner._run_stage(stage, _FakePolicy([]))
        assert summary["ok"] is True
        assert captured_make_calls[0]["device_width"] == 1280
        assert captured_make_calls[0]["device_height"] == 720

    # 2. battle_decision_loop 喂入 sample.frame 同步通道，零额外 screencap
    ops: list[tuple[str, tuple[int, ...]]] = []
    cap_calls = {"n": 0}
    frame_720 = np.zeros((720, 1280, 3), dtype=np.uint8)

    class _TouchDrv:
        _cfg: dict[str, Any] = {}

        def tap(self, x: int, y: int) -> None:
            ops.append(("tap", (x, y)))

        def swipe(
            self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 240
        ) -> None:
            del duration_ms
            ops.append(("swipe", (x1, y1, x2, y2)))

        def screencap(self) -> np.ndarray:
            cap_calls["n"] += 1
            return frame_720

    ch = PurePythonActionChannel("0-1", driver=_TouchDrv())
    assert ch._resolution_explicit is False
    assert (ch._device_width, ch._device_height) == (1920, 1080)

    policy = _FakePolicy([{"type": "SpeedUp"}, None])
    samples = [TickSample(_state(in_battle=True, costs=10), frame=frame_720)]
    stats = battle_decision_loop(
        channel=ch,
        policy=policy,
        tick_samples=samples,
        cfg=_cfg(freeze_ticks=0),
        squad_names=["芬"],
    )
    assert stats.actions_sent == 1
    assert cap_calls["n"] == 0  # 零额外截屏开销
    assert (ch._device_width, ch._device_height) == (1280, 720)
    assert ch._resolution_adapted is True
    assert ops == [("tap", (1108, 52))]


def test_pure_visual_tick_stream_zero_maa_calls_and_lazy_fft_observer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """阶段 4 pure_visual_tick_stream：0 次 MAA 调用、超时零等待、活跃免 FFT 与结算。"""
    import numpy as np
    from ark_core.perception.hud import (
        HudRecognizer,
        HudRoiConfig,
        PureVisualHudTracker,
    )
    from PIL import Image, ImageDraw, ImageFont

    import bridge.loop_runner as lr
    from bridge.battle_lifecycle import LifecycleObservation
    from bridge.episode_writer import EpisodeWriter
    from bridge.loop_runner import (
        LoopConfig,
        LoopRunner,
        load_loop_config,
        pure_visual_tick_stream,
    )
    from bridge.pure_action_channel import PurePythonActionChannel

    def _synth_frame(
        *,
        in_battle: bool = True,
        cost: int = 15,
        kills: int = 0,
        total_kills: int = 20,
        life: int = 3,
        settle_stars: int | None = None,
    ) -> np.ndarray:
        cfg = HudRoiConfig()
        canvas = np.full((720, 1280, 3), 38, dtype=np.uint8)
        if settle_stars is not None:
            sx, sy, _, _ = cfg.settlement_stars_roi
            for idx_s, (rx, ry, bw, bh) in enumerate(cfg.star_boxes_rel):
                col = (35, 195, 225) if idx_s < settle_stars else (55, 55, 58)
                canvas[
                    sy + ry + 6 : sy + ry + bh - 6,
                    sx + rx + 6 : sx + rx + bw - 6,
                ] = col
            return canvas
        if not in_battle:
            return canvas

        px, py, _, ph = cfg.pause_roi
        canvas[py + 5 : py + ph - 5, px + 10 : px + 20] = (250, 250, 250)
        canvas[py + 5 : py + ph - 5, px + 30 : px + 40] = (250, 250, 250)

        font = None
        for fname in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
            try:
                font = ImageFont.truetype(fname, 24)
                break
            except OSError:
                continue
        if font is None:
            font = ImageFont.load_default(size=22)

        pil = Image.fromarray(canvas, mode="RGB")
        draw = ImageDraw.Draw(pil)
        draw.rectangle([528, 15, 644, 41], fill=(24, 28, 36))
        draw.text((536, 16), f"{kills}/{total_kills}", fill=(248, 250, 255), font=font)
        lx, ly, lw, lh = cfg.life_roi
        draw.rectangle([lx, ly, lx + lw, ly + lh], fill=(24, 28, 36))
        draw.text((lx + 8, ly + 6), str(life), fill=(248, 250, 255), font=font)
        cx, cy, cw, ch_h = cfg.cost_digit_roi
        draw.rectangle([cx, cy, cx + cw, cy + ch_h], fill=(24, 28, 36))
        draw.text((cx + 8, cy + 6), str(cost), fill=(248, 250, 255), font=font)
        return np.asarray(pil, dtype=np.uint8)

    # 1. 校验快拍补眠、慢拍 0ms 零等待、活跃战斗跳过 observer.observe、终局立即触发
    frames_seq = [
        # 拍 1：过场未入战 -> 触发 observer (active=False)
        _synth_frame(in_battle=False),
        # 拍 2：活跃战中 -> 跳过 observer
        _synth_frame(in_battle=True, cost=14, kills=0, total_kills=20, life=3),
        # 拍 3：慢动作后 0ms 采拍 -> 跳过 observer
        _synth_frame(in_battle=True, cost=6, kills=2, total_kills=20, life=3),
        # 拍 4：进入结算页 -> 立即触发 observer 判 3★ win
        _synth_frame(in_battle=False, settle_stars=3),
    ]
    cap_idx = {"i": 0}
    fake_now = {"t": 10.0}
    sleeps: list[float] = []
    on_frame_ticks: list[int] = []
    observer_calls: list[int] = []

    def _screencap() -> np.ndarray:
        i = min(cap_idx["i"], len(frames_seq) - 1)
        cap_idx["i"] += 1
        return frames_seq[i]

    def _sleep(dt: float) -> None:
        sleeps.append(round(dt, 4))
        fake_now["t"] += dt

    class _SpyLifecycleObserver:
        def __init__(self) -> None:
            self.leak_detected = False

        def observe(self, frame: Image.Image) -> LifecycleObservation:
            observer_calls.append(cap_idx["i"])
            is_end = cap_idx["i"] >= 4
            return LifecycleObservation(
                active=False,
                result="win" if is_end else None,
                home=False,
                scores={},
                frame=frame,
                stars=3 if is_end else None,
                leak_status="zero_leak" if is_end else "unknown",
                leak_detected=self.leak_detected,
                three_star_confirmed=is_end and not self.leak_detected,
            )

    class _ForbidMaaTaskDriver:
        """战斗期一旦被调用任何 MAA 任务链接口立即报错。"""

        _cfg: dict[str, Any] = {
            "package_name": "com.example.local",
            "resolution": "1280x720",
        }

        def append_task(self, *_a: Any, **_kw: Any) -> int:
            raise AssertionError("纯视觉节拍流严禁调用 MaaDriver.append_task")

        def set_task_params(self, *_a: Any, **_kw: Any) -> bool:
            raise AssertionError("纯视觉节拍流严禁调用 MaaDriver.set_task_params")

        def start(self) -> bool:
            raise AssertionError("纯视觉节拍流严禁调用 MaaDriver.start")

        def tap(self, x: int, y: int) -> None:
            del x, y

        def swipe(
            self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 240
        ) -> None:
            del x1, y1, x2, y2, duration_ms
            # 模拟部署拖拽耗时 0.45s (> heartbeat_s=0.15s)，验证下一拍 0ms 零等待！
            fake_now["t"] += 0.45

    forbid_drv = _ForbidMaaTaskDriver()
    pure_ch = PurePythonActionChannel(
        "0-1",
        driver=forbid_drv,
        screencap_fn=None,
        use_pause_for_deploy=False,
        require_diamond_detection=False,
    )
    spy_obs = _SpyLifecycleObserver()
    stream = pure_visual_tick_stream(
        screencap_fn=_screencap,
        t0_wall_ms=10_000,
        job_tag="pv-test",
        stage_code="0-1",
        heartbeat_s=0.15,
        hud_recognizer=HudRecognizer(),
        hud_tracker=PureVisualHudTracker(),
        observer=spy_obs,
        lifecycle_check_interval_ticks=32,
        on_frame=lambda tk, _frm, st: on_frame_ticks.append(
            (tk, st.get("costs"))  # type: ignore[arg-type]
        ),
        clock=lambda: fake_now["t"],
        wall_ms_fn=lambda: int(fake_now["t"] * 1000),
        sleep_fn=_sleep,
    )

    policy = _FakePolicy([dict(_DEPLOY), None])
    stats = battle_decision_loop(
        channel=pure_ch,
        policy=policy,
        tick_samples=stream,
        cfg=_cfg(
            channel_mode="pure_touch",
            use_maa_heartbeat=False,
            heartbeat_s=0.15,
            freeze_ticks=0,
            verify_deploy_dp=True,
        ),
        squad_names=["芬", "阿米娅"],
        stage_meta={"cost_by_name": {"芬": 10}},
    )

    assert stats.terminal_result == "win"
    assert stats.three_star_confirmed is True
    assert stats.actions_sent == 1
    assert stats.actions_lost == 0
    # 拍 2、拍 3 处于 in_battle=True 且费用可见，跳过 FFT observer（仅拍 1 与拍 4 调用）
    assert observer_calls == [1, 4]
    # 拍 1->2 补眠 0.15s；拍 2 部署耗时 0.45s > 0.15s，拍 2->3 严格 0ms 零等待！
    assert sleeps == [0.15, 0.15]
    assert len(on_frame_ticks) == 4
    assert policy.states[0]["costs"] == 14
    assert policy.states[0]["kills"] == 0
    assert policy.states[0]["total_kills"] == 20
    assert policy.states[1]["costs"] == 6
    assert policy.states[1]["kills"] == 2

    # 2. 验证 LoopRunConfig.use_maa_heartbeat 解析与 LoopRunner._run_stage 纯视觉路由
    cfg_file = tmp_path / "loop_pv.json"
    cfg_file.write_text(
        json.dumps(
            {
                "paths": {"ckpt": "/c.pt", "infer_cfg": "/i.yaml"},
                "run": {
                    "heartbeat_s": 0.15,
                    "chain_timeout_s": 120,
                    "shell_timeout_s": 60,
                    "settle_timeout_s": 60,
                    "pre_retry_attempts": 1,
                    "pre_retry_idle_wait_s": 5,
                    "no_state_timeout_ticks": 5,
                    "max_model_actions": 32,
                    "channel_mode": "pure_touch",
                    "use_maa_heartbeat": False,
                },
                "stages": [
                    {
                        "stage_id": "main_00-01",
                        "stage_code": "0-1",
                        "ref_job_id": 1,
                        "total_proxy": 1,
                        "opers": [{"name": "芬", "skill": 1}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_loop_config(cfg_file)
    assert loaded.run.channel_mode == "pure_touch"
    assert loaded.run.use_maa_heartbeat is False

    logger_active_history: list[bool] = []
    pv_stream_called = {"n": 0}

    class _ShellOnlyDriver(_FakeDriver):
        def __init__(self) -> None:
            super().__init__()
            self._cfg = {
                "maa_dir": str(tmp_path / "maa"),
                "package_name": "com.example.local",
                "resolution": "1280x720",
            }
            self.battle_phase = False

        def append_copilot(self, *_a: Any, **_kw: Any) -> int:
            return 1

        def append_task(self, task_type: str, params: dict[str, Any]) -> int:
            if self.battle_phase and task_type == "SingleStep":
                raise AssertionError("战斗段不得发起 SingleStep")
            return super().append_task(task_type, params)

        def start(self) -> bool:
            super().start()
            self.post("TaskChainCompleted", {"taskid": 1})
            self._running = False
            return True

        def stop(self) -> bool:
            return True

        def screencap(self) -> Image.Image:
            return Image.fromarray(
                _synth_frame(in_battle=False, settle_stars=3), mode="RGB"
            )

    class _TrackActiveLogger:
        shots_dropped_black = 0

        def __init__(self, _drv: Any, run_dir: Path, **_kw: Any) -> None:
            (Path(run_dir) / "shots").mkdir(parents=True, exist_ok=True)

        def start(self) -> None:
            pass

        def set_active(self, active: bool) -> None:
            logger_active_history.append(bool(active))

        def snap(self, _tag: str) -> str:
            return "BLACK_DROPPED:1"

        def stop(self) -> None:
            pass

    class _StubSentry:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def count(self) -> int:
            return 0

        def set_battle_active(self, _active: bool) -> None:
            pass

        def poll(self) -> None:
            pass

        def hits_since(self, *_a: Any) -> list[Any]:
            return []

        def events(self) -> list[Any]:
            return []

    class _StubObs:
        leak_detected = False

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def observe(self, frame: Image.Image, **_kw: Any) -> LifecycleObservation:
            return LifecycleObservation(
                active=False,
                result="win",
                home=False,
                scores={},
                frame=frame,
                stars=3,
                leak_status="zero_leak",
                leak_detected=False,
                three_star_confirmed=True,
            )

    orig_pv_stream = lr.pure_visual_tick_stream

    def _spy_pv_stream(**kwargs: Any) -> Any:
        pv_stream_called["n"] += 1
        return orig_pv_stream(**kwargs)

    def _forbid_maa_stream(**_kwargs: Any) -> Any:
        raise AssertionError("use_maa_heartbeat=False 时严禁走 maa_tick_stream")

    monkeypatch.setattr(lr, "ensure_home", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "navigate_only", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "wait_idle", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "wait_settle", lambda *_a, **_kw: True)
    monkeypatch.setattr(lr, "BlockerSentry", _StubSentry)
    monkeypatch.setattr(lr, "StateLogger", _TrackActiveLogger)
    monkeypatch.setattr(lr, "BattleLifecycleObserver", _StubObs)
    monkeypatch.setattr(lr, "pure_visual_tick_stream", _spy_pv_stream)
    monkeypatch.setattr(lr, "maa_tick_stream", _forbid_maa_stream)

    work = tmp_path / "work_pv"
    (work / "tmp" / "maa_jobs").mkdir(parents=True)
    runner = LoopRunner.__new__(LoopRunner)
    runner._work = work
    drv_inst = _ShellOnlyDriver()
    runner._driver = drv_inst  # type: ignore[assignment]
    runner._brief_check = None
    runner._writer = EpisodeWriter(work)
    runner._cfg = LoopConfig(run=loaded.run, stages=loaded.stages)

    summary = runner._run_stage(loaded.stages[0], _FakePolicy([]))
    assert summary["ok"] is True
    assert summary["battle_result"] == "win"
    assert pv_stream_called["n"] == 1
    # 编队壳启动时 True，进入纯视觉战斗闭环前立即置 False 暂停后台竞争截屏
    assert logger_active_history[:2] == [True, False]


def test_loop_cooldown_gate_deferred_confirm_virtual_slot_and_attribution() -> None:
    """集成校验：loop_runner 延迟扣费确认记账、冷却抑制、7 字段落盘与 4 路归因。"""
    from ark_core.evaluation.attribution import (
        STANDARD_EVIDENCE_FIELDS,
        attribute_episode_failure,
    )

    now = {"t": 10.0}

    def _clk() -> float:
        return now["t"]

    ch = _FakeChannel()
    crate_a = {
        "type": "DeployToken",
        "id": "trap_001_crate",
        "name": "障碍物",
        "location": [3, 2],
    }
    crate_b = {
        "type": "DeployToken",
        "id": "trap_001_crate",
        "name": "障碍物",
        "location": [4, 2],
    }
    policy = _FakePolicy(
        [
            dict(_DEPLOY),  # 拍 1 (costs=8): 费用不足幽灵部署 -> 下一拍回滚，不记冷却
            dict(_DEPLOY),  # 拍 2 (costs=20): 立即允许重部署并真实扣费至 10
            dict(crate_a),  # 拍 3 (costs=10): 部署箱子于 [3, 2]，下拍确认扣费至 5
            dict(crate_a),  # 拍 4 (0.2s 后): 同格箱子 [3, 2] 必须被冷却拦截！
            dict(crate_b),  # 拍 5 (0.4s 后): 跨格箱子 [4, 2] 必须放行，下拍扣费至 1
        ]
    )

    # 使用可控样本生成器推进时钟，验证真实扣费确认后才记冷却
    def _sample_gen() -> Iterable[TickSample]:
        yield TickSample(_state(in_battle=True, costs=8, t_ms=1000))
        now["t"] = 10.2
        yield TickSample(_state(costs=20, t_ms=1200))  # 拍1未扣费 -> 回滚
        now["t"] = 10.4
        yield TickSample(_state(costs=10, t_ms=1400))  # 拍2扣费至10 -> 记录冷却
        now["t"] = 10.6
        yield TickSample(_state(costs=5, t_ms=1600))   # 拍3箱子扣费至5 -> 记[3,2]冷却
        now["t"] = 10.8
        yield TickSample(_state(costs=6, t_ms=1800))   # 拍5跨格投放[4,2]
        now["t"] = 11.0
        yield TickSample(_state(costs=1, t_ms=2000))   # 拍5箱子扣费至1确认

    emitted_events: list[dict[str, Any]] = []
    cfg = _cfg(
        freeze_ticks=0,
        enable_action_cooldown=True,
        min_deploy_cooldown_s=1.0,
        min_retreat_cooldown_s=1.5,
    )
    stats = battle_decision_loop(
        channel=ch,
        policy=policy,
        tick_samples=_sample_gen(),
        cfg=cfg,
        squad_names=list(_SQUAD),
        clock=_clk,
        stage_meta={
            "cost_by_name": {"芬": 10},
            "stage_tokens": [
                {"id": "trap_001_crate", "name": "障碍物", "cost": 5, "count": 3}
            ],
        },
        on_action_execution=emitted_events.append,
    )
    assert stats.unverified_deploys_reverted == 1
    assert stats.cooldown_suppressed == 1
    assert stats.actions_sent == 3  # 拍2(芬) + 拍3(crate_a) + 拍5(crate_b)
    assert ch.pushes == [
        [_DEPLOY],
        [_DEPLOY],
        [crate_a],
        [crate_b],
    ]
    assert len(stats.action_execution_records) == 5
    for rec in stats.action_execution_records:
        for f in STANDARD_EVIDENCE_FIELDS:
            assert f in rec
    # 拍1幽灵回滚记录
    r0 = stats.action_execution_records[0]
    assert r0["reverted_ghost_deploy"] is True
    assert r0["blocked_by_cost_or_limit"] is True
    assert r0["diamond_detect_reason"] == "cost_or_block_changed"
    assert r0["post_action_costs"] == 20.0
    # 拍2成功记录
    r1 = stats.action_execution_records[1]
    assert r1["success"] is True and r1["post_action_costs"] == 10.0
    # 拍4同格冷却抑制记录
    r3 = stats.action_execution_records[3]
    assert r3["action_cooldown_suppressed"] is True
    assert r3["touch_dispatched"] is False
    assert r3["diamond_detect_reason"] == "action_cooldown_suppressed"
    # 拍5跨格投放成功确认记录
    r4 = stats.action_execution_records[4]
    assert r4["success"] is True and r4["post_action_costs"] == 1.0
    # 回调事件均已触发
    assert len(emitted_events) == 5

    # 归因器应把本局归因至 brain（费用阻塞+冷却抑制），而非 hand
    attr = attribute_episode_failure(
        {
            "battle_result": "lost",
            "fail_stage": "done",
            "model_loop": {
                "terminal_cause": "out_of_battle",
                "actions_sent": stats.actions_sent,
            },
        },
        action_records=stats.action_execution_records,
    )
    assert attr.category == "brain"
    assert attr.action_counts["hand"] == 0
    assert attr.action_counts["cooldown_suppressed"] == 1

