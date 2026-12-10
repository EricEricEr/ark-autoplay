"""永久留出与共享 level_id / episode_id 跨集泄漏回归测试（替代原 M1 占位用例）。"""

from __future__ import annotations

import pytest

from ark_core.evaluation.splits import (
    assert_leak_free,
    assert_no_permanent_holdout_leak,
    is_permanent_holdout,
)


def test_permanent_holdout_variants_blocked_from_training() -> None:
    """验证第 1 / 4 章主线、突袭、支线、绝境、教学 TR-8..10 与关卡代号均被拦截。"""
    blocked_ids = (
        "main_01-01",
        "main_01-12",
        "tough_01-07",
        "sub_04-1-1",
        "hard_04-01",
        "main_04-10#f#",
        "tr_08",
        "tr_09",
        "tr_10",
    )
    for sid in blocked_ids:
        assert is_permanent_holdout(sid) is True
        with pytest.raises(AssertionError, match="永久留出"):
            assert_no_permanent_holdout_leak(["main_02-01", sid])

    for code in ("1-7", "4-10", "S4-1", "H4-4", "TR-8", "TR-10"):
        assert is_permanent_holdout(stage_code=code) is True
        with pytest.raises(AssertionError, match="永久留出"):
            assert_no_permanent_holdout_leak([], stage_codes=[code])

    for clean_sid in ("main_00-01", "main_02-05", "main_03-08", "act15d0_ex08", "tr_07"):
        assert is_permanent_holdout(clean_sid) is False


def test_shared_level_id_and_duplicate_episode_caught() -> None:
    """即使 stage_id 与家族不同，共享同一 level_id 或重复 episode_id 也必须判泄漏。"""
    train_lvl = [
        {"episode_id": "e1", "stage_id": "act10side_01", "level_id": "activities/shared_map_a"}
    ]
    test_lvl = [
        {"episode_id": "e2", "stage_id": "act99mini_01", "level_id": "activities/shared_map_a"}
    ]
    with pytest.raises(AssertionError, match="level_id"):
        assert_leak_free(train_lvl, test_lvl)

    train_ep = [{"episode_id": "dup_42", "stage_id": "main_02-01"}]
    test_ep = [{"episode_id": "dup_42", "stage_id": "main_03-01"}]
    with pytest.raises(AssertionError, match="episode_id"):
        assert_leak_free(train_ep, test_ep)
