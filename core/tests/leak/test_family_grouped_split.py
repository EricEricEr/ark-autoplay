"""家族分组划分泄漏检查（直接调用 ``ark_core.evaluation.splits`` 真实实现）。

设计文档 §12 最高准则：按关卡家族（章节 / 活动）划分训练 / 测试，严禁按对局随机划分。
"""

from __future__ import annotations

import pytest

from ark_core.datapipe.stages_meta import family_of as datapipe_family_of
from ark_core.evaluation.splits import (
    StageSplitConfig,
    assert_leak_free,
    build_three_tier_split,
    family_of,
    split_by_family,
)


def _synth_episodes() -> list[dict[str, str]]:
    """合成 episode 表：3 个家族 × 每族 3 条（episode_id/stage_id/family）。"""
    stage_ids = [
        "main_00-01",
        "main_00-02",
        "tough_00-01",  # -> main_00
        "act99side_01",
        "act99side_02",
        "act99side_03",  # -> act99side
        "wk_melee_1",
        "wk_melee_2",
        "wk_melee_3",  # -> wk
    ]
    return [
        {
            "episode_id": f"copilot_syn_{i}",
            "stage_id": sid,
            "family": family_of(sid),
        }
        for i, sid in enumerate(stage_ids)
    ]


def test_family_of_matches_datapipe_stages_meta() -> None:
    """确认 evaluation.splits.family_of 与 datapipe.stages_meta.family_of 规则完全一致。"""
    samples = (
        "main_00-01",
        "tough_05-11",
        "hard_12-03",
        "sub_04-1-1",
        "act23side_06",
        "act1break_01",
        "a003_02",
        "wk_melee_1",
        "tr_10",
        "lt_tr_01",
    )
    for sid in samples:
        assert family_of(sid) == datapipe_family_of(sid)


def test_family_grouped_split_is_green() -> None:
    """正例：按家族划分时泄漏检查通过，且两侧 episode 数守恒。"""
    episodes = _synth_episodes()
    for holdout in ("main_00", "act99side", "wk"):
        train, test = split_by_family(episodes, holdout)
        rep = assert_leak_free(train, test)
        assert rep.passed is True
        assert len(train) + len(test) == len(episodes)
        assert {e["family"] for e in test} == {holdout}


def test_family_split_covers_tough_and_permanent_holdout_joining() -> None:
    """tough/sub 必须与主线同族；第 1 / 4 章变体无论指定何测试族均强制拦截出训练集。"""
    episodes = _synth_episodes()
    train, _ = split_by_family(episodes, "main_00")
    assert {e["stage_id"] for e in train if e["family"] == "main_00"} == set()

    main14_eps = [
        {"episode_id": f"syn_{i}", "stage_id": sid, "family": family_of(sid)}
        for i, sid in enumerate(
            (
                "main_01-01",
                "main_04-01",
                "sub_04-1-1",
                "sub_04-4-1",
                "tough_04-02#f#",
                "tr_08",
                "main_02-01",
            )
        )
    ]
    tr, te = split_by_family(main14_eps, "act99side")
    assert_leak_free(tr, te)
    assert {e["stage_id"] for e in tr} == {"main_02-01"}
    assert {"main_01-01", "sub_04-1-1", "sub_04-4-1", "tough_04-02#f#", "tr_08"}.issubset(
        {e["stage_id"] for e in te}
    )


def test_leak_checker_catches_dirty_split_and_spoofed_family() -> None:
    """反例：家族被打散、随机奇偶拆分或篡改 family 字段必须被检查器检出。"""
    episodes = _synth_episodes()
    dirty_train = [e for e in episodes if e["stage_id"] != "act99side_03"]
    dirty_test = [e for e in episodes if e["stage_id"] == "act99side_03"]
    parity_train = episodes[::2]
    parity_test = episodes[1::2]
    for train, test in ((dirty_train, dirty_test), (parity_train, parity_test)):
        with pytest.raises(AssertionError, match="泄漏"):
            assert_leak_free(train, test)

    spoofed_train = [
        {"episode_id": "sp_1", "stage_id": "act99side_01", "family": "fake_clean"},
    ]
    clean_test = [
        {"episode_id": "sp_2", "stage_id": "act99side_02", "family": "act99side"},
    ]
    with pytest.raises(AssertionError, match="泄漏"):
        assert_leak_free(spoofed_train, clean_test)


def test_three_tier_split_is_deterministic_and_leak_free() -> None:
    """三档划分确定性一致、样本总数守恒且通过零泄漏断言。"""
    episodes: list[dict[str, str]] = []
    idx = 0
    for fam in ("main_00", "main_01", "main_02", "main_03", "main_04", "act12side", "act15d0"):
        for st_no in range(1, 5):
            sid = f"{fam}-0{st_no}" if fam.startswith("main_") else f"{fam}_0{st_no}"
            for ep_no in range(2):
                episodes.append(
                    {
                        "episode_id": f"ep_{idx}_{ep_no}",
                        "stage_id": sid,
                        "level_id": f"obt/campaign/level_{sid}",
                    }
                )
                idx += 1

    cfg = StageSplitConfig(
        seed=42,
        unseen_family_ratio=0.25,
        unseen_stage_ratio=0.25,
        seen_stage_ratio=0.5,
    )
    sp1 = build_three_tier_split(episodes, cfg)
    sp2 = build_three_tier_split(episodes, cfg)
    assert sp1 == sp2
    assert sp1.total_count == len(episodes)
    assert len(sp1.train) > 0
    assert len(sp1.unseen_family) > 0
    assert len(sp1.unseen_stage_same_family) > 0
    assert len(sp1.seen_stage) > 0

    rep = assert_leak_free(
        sp1.train,
        sp1.unseen_family,
        unseen_stage_same_family=sp1.unseen_stage_same_family,
        seen_stage=sp1.seen_stage,
    )
    assert rep.passed is True
    train_fams = {family_of(r["stage_id"]) for r in sp1.train}
    assert "main_01" not in train_fams
    assert "main_04" not in train_fams
