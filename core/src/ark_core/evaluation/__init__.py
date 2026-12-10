"""评测体系：三档关卡划分 + 跑关器 + 报告 + 争议重标流程。

最高准则：按关卡家族（章节 / 活动家族）划分训练 / 测试，严禁按对局随机划分；
对外只报"同章节未见"与"未见章节（真·零样本）"两档通关率。
方法论对齐 ReviewBench：评测集版本化、judge 配置公开、dispute 申诉流程。
"""

from ark_core.evaluation.splits import (
    PERMANENT_HOLDOUT_FAMILIES,
    StageSplitConfig,
    ThreeTierLeakReport,
    ThreeTierSplit,
    assert_leak_free,
    assert_no_permanent_holdout_leak,
    build_three_tier_split,
    check_split_leakage,
    family_of,
    is_permanent_holdout,
    split_by_family,
)

__all__ = [
    "PERMANENT_HOLDOUT_FAMILIES",
    "StageSplitConfig",
    "ThreeTierLeakReport",
    "ThreeTierSplit",
    "assert_leak_free",
    "assert_no_permanent_holdout_leak",
    "build_three_tier_split",
    "check_split_leakage",
    "family_of",
    "is_permanent_holdout",
    "split_by_family",
]
