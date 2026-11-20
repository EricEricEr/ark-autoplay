"""将现有视觉记录变为逐字段的观测值，未声明全量的列表不证明缺席。"""
from __future__ import annotations

from typing import Any
import numpy as np


def number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def list_complete(raw: dict, group: str) -> bool:
    """完整性必须显式成立；局部/遮挡标记优先于一般的已审核标记。"""
    flags = [raw.get(group + '_complete'), raw.get('_list_complete', {}).get(group)]
    return False not in flags and True in flags


def contextual_state(raw: dict, observation: dict | None = None, frame: dict | None = None) -> dict:
    """只携带同帧范围元数据；不从事件、未来帧或局部ROI审核推导整图完整。"""
    state = dict(raw)
    details = (observation or {}).get('frame_annotation', {}).get('details', {})
    paths = {
        'hand': [('hand_field_review', 'complete_visible_hand_list'),
                 ('hand_portrait_review', 'complete_hand_identity_list'),
                 ('hand_card_review', 'complete_card_list'),
                 ('hand_visual_observation', 'full_hand_field_complete')],
        'deployed': [('deployed_visual_review', 'complete_deployed_list'),
                     ('deployed_observation_assembly_bcc10e12', 'complete_list_observed'),
                     ('additional_region_review', 'deployed_complete')],
    }
    flags = dict(state.get('_list_complete', {}))
    for group, locations in paths.items():
        values = [details.get(parent, {}).get(key) for parent, key in locations
                  if isinstance(details.get(parent), dict)]
        if group == 'deployed' and details.get('map_field_review', {}).get('complete_list_masked_reason'):
            values.append(False)
        values += [state.get(group + '_complete'), flags.get(group)]
        if (observation or {}).get('verified_state_mask', {}).get(group) is False:
            # 列表字段整体未获完整监督，不抹除其中单个可见单位的证据。
            values.append(False)
        if False in values:
            flags[group] = False
        elif True in values:
            flags[group] = True
    state['_list_complete'] = flags
    if frame is not None:
        state['_frame_id'] = frame.get('frame_id')
        if observation is not None:
            from .reviewed_units import extract_reviewed_units
            state['_reviewed_unit_evidence'] = extract_reviewed_units(observation, frame)
    return state


def field_allowed(entry: dict, key: str, concept: str) -> bool:
    """显式逐字段未知掩码不能被数值占位覆盖。"""
    for name in ['field_observed_mask', 'observed_fields', 'numeric_value_masks']:
        mask = entry.get(name)
        if isinstance(mask, dict) and (mask.get(key) is False or mask.get(concept) is False):
            return False
    return True


def scalar(entry: dict, aliases: tuple[str, ...], concept: str, *, boolean: bool = False):
    """同义数值冲突时保持未知；文字描述不当成精确数值或布尔状态。"""
    values = [entry[key] for key in aliases if key in entry and field_allowed(entry, key, concept)
              and (isinstance(entry[key], bool) if boolean else number(entry[key]))]
    if not values or any(value != values[0] for value in values[1:]):
        return None
    return values[0]


def vital(entry: dict, kind: str, raw: dict) -> tuple[float | None, float | None]:
    """仅转换实测数字；最大值来自未来取证时，不向过去回填比例。"""
    current = scalar(entry, (kind + '_current', kind, 'numeric_' + kind, kind + '_numeric',
                            kind + '_value', 'exact_' + kind), kind + '_current')
    maximum = scalar(entry, (kind + '_max', 'max_' + kind, 'numeric_' + kind + '_max'), kind + '_max')
    now = raw.get('_frame_id')
    if number(now):
        evidence = []
        for key in [kind + '_max_source_frame', 'max_' + kind + '_evidence_frames']:
            source = entry.get(key)
            evidence.extend(source if isinstance(source, list) else [source])
        if any(number(index) and index > now for index in evidence):
            maximum = None
        numeric = entry.get('observed_numeric_state') or {}
        observations = numeric.get('observations') or []
        if observations and all(number(obs.get('frame_id')) and obs['frame_id'] > now for obs in observations):
            current, maximum = None, None
    if current is not None and current < 0:
        current = None
    if maximum is not None and maximum <= 0:
        maximum = None
    return current, maximum


def summary_state(raw: dict, step: int, total: int, squad: int):
    """12维摘要沿用已有定义，局部清单的合计/均值掩码关闭。"""
    from .all_fields_data import observed_state
    safe = dict(raw)
    if isinstance(raw.get('hand'), list):
        safe['hand'] = [{**entry, 'cost': scalar(entry, ('cost', 'deploy_cost', 'deployment_cost',
                         'displayed_cost', 'visible_deploy_cost', 'cost_visible'), 'cost')}
                        for entry in raw['hand']]
    value, mask = observed_state(safe, step, total, squad)
    if not list_complete(raw, 'hand'):
        mask[[3, 4, 5, 6, 10]] = False
    if not list_complete(raw, 'deployed'):
        mask[[7, 8]] = False
    value[~mask] = 0
    return value, mask
