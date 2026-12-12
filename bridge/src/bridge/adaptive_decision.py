"""自适应稀疏决策门控与双时间尺度战局里程碑追踪器（兼容入口）。

唯一实现已移至 ``ark_core.runtime.adaptive_decision``（与成品客户端共用，避免漂移）。
本模块仅做再导出，保持 ``from bridge.adaptive_decision import ...`` 的既有调用方不变。
"""

from __future__ import annotations

from ark_core.runtime.adaptive_decision import (
    DEFAULT_MAX_EPISODES,
    DEFAULT_MAX_SKIP_TICKS,
    DEFAULT_RECENT_WINDOW,
    AdaptiveDecisionGate,
    EpisodicMilestoneTracker,
    _extract_affordable_hand_keys,
    _extract_explicit_cost,
    _extract_ready_skill_keys,
    _extract_visual_metrics,
    _has_any_skill_or_device_ready,
    _is_card_blocked_or_cooling,
    _safe_float,
    _safe_int,
)

__all__ = [
    "DEFAULT_MAX_EPISODES",
    "DEFAULT_MAX_SKIP_TICKS",
    "DEFAULT_RECENT_WINDOW",
    "AdaptiveDecisionGate",
    "EpisodicMilestoneTracker",
    "_extract_affordable_hand_keys",
    "_extract_explicit_cost",
    "_extract_ready_skill_keys",
    "_extract_visual_metrics",
    "_has_any_skill_or_device_ready",
    "_is_card_blocked_or_cooling",
    "_safe_float",
    "_safe_int",
]
