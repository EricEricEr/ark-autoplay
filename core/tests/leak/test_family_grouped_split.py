"""家族分组划分泄漏检查（直接调用 ``ark_core.evaluation.splits`` 真实实现）。

设计文档 §12 最高准则：按关卡家族（章节 / 活动）划分训练 / 测试，严禁按对局随机划分。
"""

from __future__ import annotations

import pytest

from ark_core.datapipe.stages_meta import family_of as datapipe_family_of
from ark_core.evaluation.splits import (
    SEALED_HOLDOUT_V1,
    SEALED_HOLDOUT_V1_LAYOUT_HASHES,
    ZONE_MAIN_1_4_STAGE_IDS,
    StageSplitConfig,
    assert_leak_free,
    assert_no_permanent_holdout_leak,
    assert_not_sealed,
    build_three_tier_split,
    family_of,
    is_permanent_holdout,
    is_sealed_holdout,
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


def test_zone_main_1_4_event_stages_are_permanent_holdout() -> None:
    """挂接在 main_1/main_4 的 5 个活动关及其 #f# 变体/代号/level_id 必须被永久留出拦截。"""
    expected_sids = (
        "act4d0_01",
        "act4d0_01#f#",
        "act4d0_04",
        "act4d0_04#f#",
        "act6d5_03",
        "act6d5_03#f#",
        "act6d5_04",
        "act6d5_04#f#",
        "act7d5_03",
        "act7d5_03#f#",
    )
    assert set(expected_sids).issubset(ZONE_MAIN_1_4_STAGE_IDS)
    for sid in expected_sids:
        assert is_permanent_holdout(sid) is True
        with pytest.raises(AssertionError, match="永久留出"):
            assert_no_permanent_holdout_leak([sid])

    for code in ("SW-EV-1", "SW-EV-4", "AF-3", "AF-4", "SA-3"):
        assert is_permanent_holdout(stage_code=code) is True
        with pytest.raises(AssertionError, match="永久留出"):
            assert_no_permanent_holdout_leak([], stage_codes=[code])

    for lvl in (
        "Activities/ACT4D0/level_act4d0_01",
        "Activities/ACT4D0/level_act4d0_04",
        "Activities/ACT6D5/level_act6d5_03",
        "Activities/ACT6D5/level_act6d5_04",
        "Activities/ACT7d5/level_act7d5_03",
    ):
        assert is_permanent_holdout(level_id=lvl) is True
        with pytest.raises(AssertionError, match="永久留出"):
            assert_no_permanent_holdout_leak([], level_ids=[lvl])

    # 同系列非挂接关（如 act4d0_02、act6d5_01）不得误伤
    assert is_permanent_holdout("act4d0_02") is False
    assert is_permanent_holdout("act6d5_01") is False
    assert is_permanent_holdout("act7d5_01") is False

    # split_by_family 绝不能让这些挂接关进 train
    mixed = [
        {"episode_id": f"z_{i}", "stage_id": sid, "family": family_of(sid)}
        for i, sid in enumerate((*expected_sids, "main_02-01", "main_03-01"))
    ]
    tr, te = split_by_family(mixed, "main_03")
    assert_leak_free(tr, te)
    tr_sids = {r["stage_id"] for r in tr}
    assert tr_sids == {"main_02-01"}
    assert set(expected_sids).issubset({r["stage_id"] for r in te})

    # 若仅用于训练集剔除，非留出同系列活动关可留在训练集且不泄漏
    mixed_with_other = [
        *mixed,
        {"episode_id": "z_other", "stage_id": "act4d0_02", "family": "act4d0"},
    ]
    tr2, te2 = split_by_family(mixed_with_other, "main_03", include_permanent_holdout_in_test=False)
    assert_leak_free(tr2, te2)
    assert {r["stage_id"] for r in tr2} == {"main_02-01", "act4d0_02"}


def test_regression_tr_8_9_10_level_id_only_permanent_holdout() -> None:
    """回归：仅传入 Obt/Training/level_training_8..10（无 stage_id）时也必须命中永久留出拦截。"""
    for lvl in (
        "Obt/Training/level_training_8",
        "Obt/Training/level_training_9",
        "Obt/Training/level_training_10",
    ):
        assert is_permanent_holdout(level_id=lvl) is True
        with pytest.raises(AssertionError, match="永久留出"):
            assert_no_permanent_holdout_leak([], level_ids=[lvl])


def test_three_tier_split_binds_normal_and_challenge_sharing_level_id() -> None:
    """回归：共享 level_id 的普通关与 #f# 突袭变体必须绑定划分，不得跨集泄漏。"""
    episodes: list[dict[str, str]] = []
    for fam in ("main_00", "main_02", "act11d0"):
        for idx in range(1, 6):
            sid = f"{fam}-0{idx}" if fam.startswith("main_") else f"{fam}_0{idx}"
            lvl = f"obt/main/level_{sid}"
            episodes.append({"episode_id": f"{sid}_n", "stage_id": sid, "level_id": lvl})
            episodes.append({"episode_id": f"{sid}_c", "stage_id": f"{sid}#f#", "level_id": lvl})
    cfg = StageSplitConfig(seed=20261211, unseen_family_ratio=0.20, unseen_stage_ratio=0.25)
    sp = build_three_tier_split(episodes, cfg)
    rep = assert_leak_free(
        sp.train,
        sp.unseen_family,
        unseen_stage_same_family=sp.unseen_stage_same_family,
    )
    assert rep.passed is True
    assert sp.total_count == len(episodes)


def test_three_tier_split_allows_non_holdout_siblings_of_tr8_10_and_zone14() -> None:
    """回归：TR-8..10 与 main_1/4 挂接关入留出时，同族非留出关不得误判泄漏。"""
    episodes = [
        {"episode_id": "t1", "stage_id": "tr_01", "level_id": "obt/training/level_training_1"},
        {"episode_id": "t8", "stage_id": "tr_08", "level_id": "obt/training/level_training_8"},
        {
            "episode_id": "a2",
            "stage_id": "act4d0_02",
            "level_id": "activities/act4d0/level_act4d0_02",
        },
        {
            "episode_id": "a1",
            "stage_id": "act4d0_01",
            "level_id": "activities/act4d0/level_act4d0_01",
        },
        {"episode_id": "m2", "stage_id": "main_02-01", "level_id": "obt/main/level_main_02-01"},
        {"episode_id": "m3", "stage_id": "main_03-01", "level_id": "obt/main/level_main_03-01"},
        {"episode_id": "m1", "stage_id": "main_01-01", "level_id": "obt/main/level_main_01-01"},
    ]
    cfg = StageSplitConfig(seed=20261211, unseen_family_ratio=0.20, unseen_stage_ratio=0.0)
    sp = build_three_tier_split(episodes, cfg)
    rep = assert_leak_free(
        sp.train,
        sp.unseen_family,
        unseen_stage_same_family=sp.unseen_stage_same_family,
    )
    assert rep.passed is True
    train_sids = {r["stage_id"] for r in sp.train}
    uf_sids = {r["stage_id"] for r in sp.unseen_family}
    assert {"tr_08", "act4d0_01", "main_01-01"}.issubset(uf_sids)
    assert not (train_sids & {"tr_08", "act4d0_01", "main_01-01"})


def test_sealed_holdout_v1_blocks_ids_challenge_level_id_and_layout_hash() -> None:
    """2026-12-12 封存留出集 v1（候选组丙 30 关）及其突袭/共图/同布局哈希必须被硬拦截。"""
    assert len(SEALED_HOLDOUT_V1) == 30
    assert len(SEALED_HOLDOUT_V1_LAYOUT_HASHES) == 7

    # 原始 ID、#f# 突袭变体、关卡代号、level_id、layout_hash 全部拦截
    assert is_sealed_holdout("main_12-01") is True
    assert is_sealed_holdout("main_12-01#f#") is True
    assert is_sealed_holdout("act15d0_07#f#") is True
    assert is_sealed_holdout(stage_code="12-2") is True
    assert is_sealed_holdout(stage_code="MB-7") is True
    assert is_sealed_holdout(level_id="Obt/Main/level_main_13-18") is True
    assert is_sealed_holdout(level_id="Activities/ACT15D0/level_act15d0_07") is True
    assert is_sealed_holdout(layout_hash="1ca0789366fdae9a") is True

    # 邻近非封存关绝不误伤
    assert is_sealed_holdout("main_12-03") is False
    assert is_sealed_holdout("act15d0_08") is False
    assert is_sealed_holdout("main_02-01") is False

    # assert_not_sealed 合法样本通过、混入任一封存变体立刻抛 AssertionError
    ok = assert_not_sealed(["main_02-01", "main_05-01"], context="unit_test")
    assert ok["sealed_leak_count"] == 0

    for bad in (
        [{"stage_id": "main_02-01"}, {"stage_id": "main_12-01#f#"}],
        [{"stage_id": "custom_x", "level_id": "Obt/Main/level_main_15-03"}],
        [{"stage_id": "custom_y", "layout_hash": "fa2cb6f997b5ca0f"}],
    ):
        with pytest.raises(AssertionError, match="封存留出集"):
            assert_not_sealed(bad, context="unit_test")




