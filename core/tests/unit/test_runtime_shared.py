"""ark_core.runtime 共用组件单测：门控/里程碑追踪器与零 MaaCore 自检。

这两类组件过去在 bridge 与 client 各有一份实现并已出现漂移；此处同时覆盖两种输入表示，
保证合并后的唯一实现对 bridge（嵌套 list）与 client（ndarray）两种状态都正确。
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from ark_core.runtime.adaptive_decision import (
    AdaptiveDecisionGate,
    EpisodicMilestoneTracker,
    _extract_affordable_hand_keys,
    _extract_ready_skill_keys,
    _extract_visual_metrics,
)
from ark_core.runtime.zero_maa import check_zero_maacore


def _bridge_state(**over: object) -> dict[str, object]:
    st: dict[str, object] = {
        "costs": 10.0,
        "kills": 0,
        "total_kills": 20,
        "life": 3,
        "battle_seconds": 1.0,
        "in_speedup": True,
        "remaining_slots": 8,
        "hand": [{"id": "char_a", "name": "A", "cost": 8}],
        "deployed": [{"id": "char_b", "row": 2, "col": 3, "hp_ratio_coarse": 1.0}],
        "coarse_visual_grid": {"cells": [[[0.0, 0.0], [0.0, 0.0]]], "near_goal_alert": [[0.0]]},
    }
    st.update(over)
    return st


def test_visual_metrics_list_and_ndarray_agree() -> None:
    list_state = {
        "coarse_visual_grid": {
            "cells": [[[0.3, 0.0], [0.0, 0.6]], [[0.0, 0.0], [0.1, 0.1]]],
            "near_goal_alert": [[0.0, 0.7], [0.2, 0.0]],
        },
        "deployed": [{"hp_ratio_coarse": 0.5}, {"hp_ratio_coarse": 0.9}],
    }
    grid = np.array(
        [[0.3, 0.0, 0.0, 0.0], [0.0, 0.6, 0.0, 0.7], [0.0, 0.0, 0.0, 0.2], [0.1, 0.1, 0.0, 0.0]],
        dtype=np.float32,
    )
    ally = np.array([[0.5, 0.0], [0.9, 0.0]], dtype=np.float32)
    nd_state = {"coarse_vis_grid": grid, "coarse_ally_hp": ally}
    a = _extract_visual_metrics(list_state)
    b = _extract_visual_metrics(nd_state)
    assert a[0] == b[0] == 2
    assert a[1] == pytest.approx(b[1]) == pytest.approx(0.7)
    assert a[2] == b[2] == 1
    assert a[3] == pytest.approx(b[3]) == pytest.approx(0.5)


def test_affordable_keys_cover_identity_slot_fallback_tokens_and_cooling() -> None:
    st = {
        "costs": 10,
        "remaining_slots": 3,
        "hand": [
            {"char_id": "char_x", "cost": 9},
            {"cost": 5, "slot_index": 4},  # 纯视觉：无身份，退回槽位
            {"id": "char_cool", "cost": 1, "is_cooling": True},
            {"id": "char_nocost"},  # 缺费用：不得静默当作 0 费
            {"id": "char_expensive", "cost": 11},
        ],
        "stage_tokens": [{"token_id": "trap_001_crate", "cost": 3, "count": 2}],
        "summon_cards": [{"id": "summon_a", "cost": 2, "stock": 0}],
    }
    keys = _extract_affordable_hand_keys(st)
    assert keys == frozenset({"hand:char_x", "hand:slot_idx:4", "token:trap_001_crate"})


def test_ready_skill_keys_row_and_cell_index_fallback() -> None:
    st = {
        "deployed": [
            {"id": "a", "row": 1, "col": 2, "skill_ready": True},
            {"id": "b", "cell_index": 17, "skill_ready": True},
            {"id": "c", "row": 0, "col": 0, "skill_ready": False},
        ]
    }
    assert _extract_ready_skill_keys(st) == frozenset({"deployed:a@1,2", "deployed:b@17,0"})


def test_gate_skips_quiescent_ticks_and_wakes_on_changes() -> None:
    gate = AdaptiveDecisionGate(max_skip_ticks=3)
    assert gate.should_invoke_policy(_bridge_state()) == (True, "first_tick")
    assert gate.should_invoke_policy(_bridge_state()) == (False, "quiescent_wait")
    assert gate.should_invoke_policy(_bridge_state(kills=1)) == (True, "kills_progressed")
    assert gate.should_invoke_policy(_bridge_state(kills=1, life=2)) == (True, "life_changed")
    for _ in range(3):
        assert gate.should_invoke_policy(_bridge_state(kills=1, life=2))[0] is False
    assert gate.should_invoke_policy(_bridge_state(kills=1, life=2)) == (
        True,
        "max_skip_heartbeat",
    )
    gate.reset()
    assert gate.total_invocations == 0
    assert gate.should_invoke_policy(_bridge_state()) == (True, "first_tick")


def test_tracker_milestones_and_case_insensitive_action_filter() -> None:
    tr = EpisodicMilestoneTracker()
    tr.observe_tick(_bridge_state(kills=0, battle_seconds=1.0))
    snap = tr.observe_tick(_bridge_state(kills=4, life=2, battle_seconds=3.0))
    types = [e["type"] for e in snap["episodic_milestones"]]
    assert types == ["LifeDrop", "WaveProgress"]
    for noop in ("Wait", "wait", "SPEEDUP", "Output"):
        tr.record_action({"type": noop}, _bridge_state())
    tr.record_action({"type": "Deploy", "slot_key": 3, "location": [1, 2]}, _bridge_state())
    snap = tr.export_memory_snapshot()
    assert snap["schema"] == "dual_timescale_v1"
    assert snap["episodic_milestones"][-1]["type"] == "Deploy"
    assert snap["episodic_milestones"][-1]["actor"] == "3"
    assert snap["recent_summary"]["episode_count"] == 3
    tr.reset()
    assert tr.export_memory_snapshot()["recent_summary"]["episode_count"] == 0


def test_check_zero_maacore_passes_and_detects_forbidden_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rep = check_zero_maacore()
    assert rep["zero_maacore_verified"] is True
    monkeypatch.setitem(sys.modules, "asst", object())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="禁止模块"):
        check_zero_maacore()


def test_bridge_reexports_the_single_core_implementation() -> None:
    """防漂移：bridge 不得再持有门控/追踪器/零 MaaCore 自检的独立副本。"""
    bridge_ad = pytest.importorskip("bridge.adaptive_decision")
    bridge_ppb = pytest.importorskip("bridge.pure_post_battle")
    from ark_core.runtime import zero_maa as core_zero_maa

    assert bridge_ad.AdaptiveDecisionGate is AdaptiveDecisionGate
    assert bridge_ad.EpisodicMilestoneTracker is EpisodicMilestoneTracker
    assert (
        bridge_ppb._list_loaded_process_dll_names_windows
        is core_zero_maa.list_loaded_dll_names_windows
    )


def test_runtime_package_has_no_heavy_imports() -> None:
    code = (
        "import sys\n"
        "import ark_core.runtime.adaptive_decision, ark_core.runtime.zero_maa\n"
        "bad = [m for m in ('torch','cv2','pyarrow','bridge','client','asst')"
        " if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
