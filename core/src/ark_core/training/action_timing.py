"""用完整审核的动作证据区间监督下一动作时间，不制造精确点击或空动作标签。"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def timing_targets(record: dict) -> dict:
    """仅在完整审核、无未知动作历史的时间范围预测下一语义动作的区间。"""
    n = len(record['policy_timeline'])
    result = dict(timing_lower=np.zeros(n, np.float32), timing_upper=np.zeros(n, np.float32),
                  timing_known=np.zeros(n, bool), timing_action_frame=np.full(len(record['type']), -1, np.int64))
    if record['source_kind'] != 'guide_video':
        return result
    coverage = record['episode_provenance']['coverage']
    inventory = coverage.get('exhaustive_action_review') or {}
    review = inventory.get('review') or {}
    if not (coverage.get('action_annotations_complete') is True
            and coverage.get('complete_observation_stream_for_declared_sampling') is True
            and coverage.get('unknown_history_requires_reset') is False
            and inventory.get('complete') is True and review.get('status') == 'reviewed'
            and review.get('reviewer') and review.get('method') in ['human_visual_review','assistant_visual_review']):
        return result
    times = np.asarray([s['t_ms'] for s in record['trajectory_raw']], np.float64)
    if len(times) != n or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('时间监督必须来自原始有序完整观测')
    intervals = np.asarray([p['event_time_interval_ms'] for p in record['decision_provenance']], np.float64).reshape(-1, 2)
    if len(intervals) != len(record['type']) or not len(intervals):
        return result
    if not np.isfinite(intervals).all() or np.any(intervals[:, 1] <= intervals[:, 0]) or np.any(np.diff(intervals[:, 0]) < 0):
        raise ValueError('动作证据区间必须有序且非空')
    eligible_ids={p.get('sample_id') for p in record['decision_provenance']}
    excluded=[]
    for action in record.get('all_actions_raw',[]):
        if action.get('policy_eligible') is not True and action.get('action_id') not in eligible_ids:
            interval=action.get('time_interval_ms')
            if not isinstance(interval,list) or len(interval)!=2:
                return result  # 有无法定位的语义动作时不能补造中间的等待。
            excluded.append(interval)
    for i, now in enumerate(times):
        candidates = np.flatnonzero(intervals[:, 1] > now)
        if not len(candidates):
            continue  # 末次动作后没有下一个已知事件，不编造“永远等待”。
        j = int(candidates[0])
        before, after = intervals[j]
        if any(start <= after and end >= now for start, end in [*coverage.get('action_inventory_unverified_ranges_ms', []),*excluded]):
            continue
        if sum(start <= now < end for start, end in intervals) > 1:
            continue
        result['timing_lower'][i] = max(0, (before - now) / 1000)
        result['timing_upper'][i] = (after - now) / 1000
        result['timing_known'][i] = True
    for j, (before, after) in enumerate(intervals):
        exact = np.flatnonzero(times == before)
        if len(exact) and result['timing_known'][exact[-1]]:
            i = int(exact[-1])
            if result['timing_lower'][i] == 0 and abs(result['timing_upper'][i] - (after-before)/1000) < 1e-5:
                result['timing_action_frame'][j] = i
    return result


def interval_loss(predicted_log_delay, lower, upper, known):
    """区间内零损失，区间外到最近端点的Huber；近动作与远动作分别取均值。"""
    if not bool(known.any()):
        return predicted_log_delay.sum() * 0
    lo, hi = torch.log1p(lower), torch.log1p(upper)
    error = F.relu(lo-predicted_log_delay) + F.relu(predicted_log_delay-hi)
    point = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none')
    groups = [known & (lower == 0), known & (lower > 0)]
    values = [point[mask].mean() for mask in groups if bool(mask.any())]
    return torch.stack(values).mean()


def delay_seconds(predicted_log_delay):
    """指数还原时间，不截断原始时间标签。"""
    return torch.expm1(predicted_log_delay)
