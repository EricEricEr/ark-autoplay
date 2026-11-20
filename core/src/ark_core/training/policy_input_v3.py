"""从保留的结构化原件构造因果策略输入，未知状态逐字段保留掩码。"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .observed_units import contextual_state, field_allowed, list_complete, scalar, summary_state, vital
from .imitate import shift_history
from .imitate_v1 import collate_v1

DYNAMIC_FIELDS = ('on_field', 'in_hand', 'available', 'cooling', 'cost', 'row', 'col',
                  'up', 'down', 'left', 'right', 'skill_ready', 'hp_ratio', 'sp_ratio',
                  'hp_current_scaled', 'sp_current_scaled', 'skill_active')


def number(value: Any) -> bool:
    """只接受原件中的有限数字；布尔值不当作数量。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def squad_names(record: dict, name_to_id: dict[str, str]) -> list[str]:
    """复用原编码器的编队枚举顺序；不使用当前动作的目标答案推导身份。"""
    names = [str(op['name']) for op in record['job_raw'].get('opers', []) if op.get('name')]
    seen = set(names)
    if record['source_kind'] == 'local_collection':
        for raw in record['battle_states_raw']:
            for entry in (raw.get('hand') or []) + (raw.get('deployed') or []):
                name = entry.get('name')
                if name and name not in seen and name_to_id.get(name):
                    names.append(name)
                    seen.add(name)
    if len(names) != len(record['squad_idx']):
        raise ValueError('动态编队无法与原有特征槽位逐项对应：' + record['coverage_id'])
    if len(set(names)) != len(names):
        raise ValueError('编队重名，需要明确身份后才能构造动态输入')
    return names


def grid_position(entry: dict, rows: int, cols: int) -> tuple[int, int] | None:
    """接受明确行列或MAA的[x,y]位置，不从屏幕像素猜测网格。"""
    if number(entry.get('row')) and number(entry.get('col')):
        row, col = entry['row'], entry['col']
    elif isinstance(entry.get('location'), list) and len(entry['location']) == 2:
        col, row = entry['location']
    else:
        return None
    if not (number(row) and number(col) and float(row).is_integer() and float(col).is_integer()):
        return None
    if not (0 <= row < rows and 0 <= col < cols):
        return None
    return int(row), int(col)


def dynamic_state(raw: dict, names: list[str], rows: int, cols: int, cost_scale: float,
                  hp_scale: float = 10000.0, sp_scale: float = 100.0
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """只把完整观察到的清单解释为在场/手牌；缺字段不等于否。"""
    values = np.zeros((len(names), len(DYNAMIC_FIELDS)), np.float32)
    known = np.zeros_like(values, bool)
    occupied = np.zeros(rows * cols, np.float32)
    occupied_known = np.zeros(rows * cols, bool)
    lookup = {name: i for i, name in enumerate(names)}
    for key, column in [('hand', 1), ('deployed', 0)]:
        entries = raw.get(key)
        if not isinstance(entries, list):
            continue
        if list_complete(raw, key):
            known[:, column] = True
        for entry in entries:
            slot = lookup.get(entry.get('name'))
            location = grid_position(entry, rows, cols) if key == 'deployed' else None
            if location is not None:
                occupied[location[0]*cols+location[1]] = 1
                occupied_known[location[0]*cols+location[1]] = True
            if slot is None:
                continue
            values[slot, column] = 1
            known[slot, column] = True
            if key == 'hand':
                for field, index in [('available', 2), ('cooling', 3)]:
                    if isinstance(entry.get(field), bool) and field_allowed(entry, field, field):
                        values[slot, index] = int(entry[field])
                        known[slot, index] = True
                cost = scalar(entry, ('cost', 'deploy_cost', 'deployment_cost', 'displayed_cost',
                                     'visible_deploy_cost', 'cost_visible'), 'cost')
                if cost is not None and cost >= 0:
                    values[slot, 4] = cost / cost_scale
                    known[slot, 4] = True
            else:
                if location is not None:
                    values[slot, 5:7] = [location[0]/max(1, rows-1), location[1]/max(1, cols-1)]
                    known[slot, 5:7] = True
                direction = entry.get('direction')
                if direction in ['Up', 'Down', 'Left', 'Right']:
                    values[slot, 7:11] = [direction == item for item in ['Up', 'Down', 'Left', 'Right']]
                    known[slot, 7:11] = True
            for concept, aliases, index in [
                    ('skill_ready', ('skill_ready', 'skill_ready_visible', 'skill_ready_icon_visible'), 11),
                    ('skill_active', ('skill_active', 'skill_active_visible'), 16)]:
                value = scalar(entry, aliases, concept, boolean=True)
                if value is not None:
                    values[slot, index], known[slot, index] = int(value), True
            for field, ratio_index, current_index, scale in [('hp', 12, 14, hp_scale), ('sp', 13, 15, sp_scale)]:
                current, maximum = vital(entry, field, raw)
                if current is not None:
                    values[slot, current_index], known[slot, current_index] = current / scale, True
                ratio = scalar(entry, (field + '_ratio',), field + '_ratio')
                if ratio is None and current is not None and maximum is not None and current <= maximum:
                    ratio = current / maximum
                if ratio is not None and 0 <= ratio <= 1:
                    values[slot, ratio_index], known[slot, ratio_index] = ratio, True
        # 有任何位置缺失时，未知格子不能当作“空”；已知有人的格仍然有效。
        if (key == 'deployed' and list_complete(raw, key)
                and all(grid_position(entry, rows, cols) is not None for entry in entries)):
            occupied_known[:] = True
    from .reviewed_units import apply_reviewed_units
    values, known, occupied, occupied_known = apply_reviewed_units(
        raw, names, rows, cols, values, known, occupied, occupied_known
    )
    # Occupancy may be established without enough evidence to identify the unit.
    for field, presence in (("observed_occupied_cells", True), ("observed_empty_cells", False)):
        for position in raw.get(field) or []:
            if (
                isinstance(position, list) and len(position) == 2
                and all(type(value) is int for value in position)
                and 0 <= position[0] < cols and 0 <= position[1] < rows
            ):
                index = position[1] * cols + position[0]
                if presence or occupied[index] == 0:
                    occupied[index] = int(presence)
                    occupied_known[index] = True
    return values, known, occupied, occupied_known


def add_policy_inputs(record: dict, name_to_id: dict[str, str], config: dict) -> dict:
    """动作前状态、全时序和动态实体对齐；不用动作后图或结局字段填当前状态。"""
    record = dict(record)
    names = squad_names(record, name_to_id)
    count = len(record['type'])
    raw_states = record['battle_states_raw']
    if record['source_kind'] == 'guide_video':
        steps = record['trajectory_raw']
        timeline = [contextual_state(step['observation']['verified_state'], step['observation'], step['frame'])
                    for step in steps]
        times = np.asarray([step['t_ms'] for step in steps], np.float64)
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError('完整视频观测时刻必须有限且有序')
        provenance = record['decision_provenance']
        if len(provenance) != count:
            raise ValueError('动作与证据数量不一致')
        action_indices, policy_raw, allowed_rows = [], [], []
        for sample in provenance:
            before = sample['evidence']['before']['t_ms']
            exact = np.flatnonzero(times == before)
            # 无精确同帧观测时，只采用已有动作前状态，不沿用可能过时的在场清单。
            state = dict(timeline[int(exact[-1])]) if len(exact) else {}
            direct = sample['state']
            if number(direct.get('t_ms')) and direct['t_ms'] > before:
                raise ValueError('动作后状态不能进入当前动作输入')
            state.update(direct)
            # 沿用同帧的列表范围证据，动作对中的局部列表不能升级成全图。
            state = contextual_state(state)
            policy_raw.append(state)
            allowed_rows.append(times <= before)
            action_indices.append(int(np.searchsorted(times, before, side='right') - 1))
        allowed = np.asarray(allowed_rows, bool).reshape(count, len(timeline))
        source_frames = len(steps)
    else:
        timeline = [contextual_state(raw) for raw in raw_states]
        if 'policy_state_indices' in record:
            positions = record['policy_state_indices'] if count else []
        else:
            positions = ([] if not count else record['policy_action_indices']) if len(raw_states) == len(record['job_raw'].get('actions', [])) else list(range(count))
        if len(positions) != count:
            raise ValueError('原采集动作位置未完整对应')
        action_indices = [int(index) for index in positions]
        if any(index >= len(timeline) for index in action_indices):
            raise ValueError('动作前状态索引越界')
        policy_raw = [timeline[index] for index in action_indices]
        allowed = np.arange(len(timeline))[None, :] <= np.asarray(action_indices)[:, None]
        source_frames = len(timeline)
        times = np.asarray([raw.get('t_ms') if number(raw.get('t_ms')) else np.nan
                            for raw in timeline], np.float64)
        for index, before_index in enumerate(action_indices):
            if np.isfinite(times[before_index]):
                allowed[index] &= ~np.isfinite(times) | (times <= times[before_index])
    temporal = [summary_state(raw, i, max(1, len(timeline)), len(names)) for i, raw in enumerate(timeline)]
    values = np.stack([row[0] for row in temporal]) if temporal else np.zeros((0, 12), np.float32)
    mask = np.stack([row[1] for row in temporal]) if temporal else np.zeros((0, 12), bool)
    # 共享编码器的辅助重构也不能把局部数量当成全量真值。
    record['observed_states'], record['observed_mask'] = values.copy(), mask.copy()
    values[:, 9] = np.arange(len(timeline)) / float(config['step_scale'])
    mask[:, 9] = True  # 已发生的序号属于上下文，辅助监督仍沿用原有观测掩码。
    if len(timeline) and np.isfinite(times).all():
        positions = (times - times[0]) / 1000.0
    else:
        positions = np.arange(len(timeline), dtype=np.float32)
    current = [summary_state(raw, i, max(1, count), len(names)) for i, raw in enumerate(policy_raw)]
    state = np.stack([row[0] for row in current]) if current else np.zeros((0, 12), np.float32)
    state_mask = np.stack([row[1] for row in current]) if current else np.zeros((0, 12), bool)
    state[:, 9] = np.arange(count) / float(config['step_scale'])
    state_mask[:, 9] = True
    def encode(raw):
        return dynamic_state(raw, names, record['rows'], record['cols'],
                             float(config['cost_scale']), float(config['hp_scale']), float(config['sp_scale']))
    dynamic = [encode(raw) for raw in policy_raw]
    timeline_dynamic = [encode(raw) for raw in timeline]
    from .policy_input_v2 import dynamic_state as previous_dynamic_state
    previous = [previous_dynamic_state(raw, names, record['rows'], record['cols'], float(config['cost_scale']))
                for raw in policy_raw]
    nq, nc = len(names), len(record['cells'])
    record.update(policy_state=state, policy_state_known=state_mask,
        policy_timeline=values, policy_timeline_known=mask,
        policy_timeline_positions=np.asarray(positions, np.float32), policy_timeline_allowed=allowed,
        squad_dynamic=np.stack([row[0] for row in dynamic]) if dynamic else np.zeros((0, nq, len(DYNAMIC_FIELDS)), np.float32),
        squad_dynamic_known=np.stack([row[1] for row in dynamic]) if dynamic else np.zeros((0, nq, len(DYNAMIC_FIELDS)), bool),
        timeline_squad_dynamic=np.stack([row[0] for row in timeline_dynamic]) if timeline_dynamic else np.zeros((0, nq, len(DYNAMIC_FIELDS)), np.float32),
        timeline_squad_dynamic_known=np.stack([row[1] for row in timeline_dynamic]) if timeline_dynamic else np.zeros((0, nq, len(DYNAMIC_FIELDS)), bool),
        cell_occupied=np.stack([row[2] for row in dynamic]) if dynamic else np.zeros((0, nc), np.float32),
        cell_occupied_known=np.stack([row[3] for row in dynamic]) if dynamic else np.zeros((0, nc), bool),
        policy_input_audit={'source_frames': source_frames, 'input_frames': len(values),
            'action_pre_indices': action_indices, 'known_dynamic_fields': int(sum(row[1].sum() for row in dynamic)),
            'known_timeline_unit_fields': int(sum(row[1].sum() for row in timeline_dynamic)),
            'unknown_target_neutral_conditions': int((~record['target_supervision']).sum()),
            'partial_deployed_snapshots': sum(isinstance(raw.get('deployed'), list) and not list_complete(raw, 'deployed') for raw in policy_raw),
            'explicit_partial_deployed_snapshots': sum(raw.get('_list_complete', {}).get('deployed') is False for raw in policy_raw),
            'removed_unproven_empty_cells': sum(int((old[3] & (old[2] == 0) & ~new[3]).sum())
                                               for old, new in zip(previous, dynamic)),
            'unknown_target_spatial_actions': int((~record['target_supervision'] & record['cell_supervision']).sum()),
            'timeline_known_by_field': dict(zip(DYNAMIC_FIELDS,
                np.stack([row[1] for row in timeline_dynamic]).sum(axis=(0, 1)).astype(int).tolist())) if timeline_dynamic else {},
            'missing_enemy_positions_not_filled': True, 'future_observations_excluded': True})
    if not (len(values) == source_frames and len(state) == count):
        raise ValueError('策略输入时序不完整')
    return record


def collate_v3(records: list[dict], featvec: np.ndarray, state_dim: int = 12) -> dict[str, Tensor]:
    """保留完整变长时序；填充位置没有观测，也不能成为注意力证据。"""
    batch = collate_v1(records, featvec, state_dim)
    b, t = batch['type'].shape
    nq, nc = batch['squad_mask'].shape[1], batch['cell_mask'].shape[1]
    frames = max(len(record['policy_timeline']) for record in records)
    dd = len(DYNAMIC_FIELDS)
    arrays = dict(state_known=np.zeros((b, t, state_dim), bool),
        timeline_values=np.zeros((b, frames, state_dim), np.float32),
        timeline_known=np.zeros((b, frames, state_dim), bool),
        timeline_positions=np.zeros((b, frames), np.float32),
        timeline_allowed=np.zeros((b, t, frames), bool),
        squad_dynamic=np.zeros((b, t, nq, dd), np.float32),
        squad_dynamic_known=np.zeros((b, t, nq, dd), bool),
        timeline_squad_dynamic=np.zeros((b, frames, nq, dd), np.float32),
        timeline_squad_dynamic_known=np.zeros((b, frames, nq, dd), bool),
        cell_occupied=np.zeros((b, t, nc), np.float32),
        cell_occupied_known=np.zeros((b, t, nc), bool))
    for i, record in enumerate(records):
        nt, nf, nqs, ncs = len(record['type']), len(record['policy_timeline']), len(record['squad_idx']), len(record['cells'])
        batch['state'][i, :nt] = torch.from_numpy(record['policy_state'])
        arrays['state_known'][i, :nt] = record['policy_state_known']
        arrays['timeline_values'][i, :nf] = record['policy_timeline']
        arrays['timeline_known'][i, :nf] = record['policy_timeline_known']
        arrays['timeline_positions'][i, :nf] = record['policy_timeline_positions']
        arrays['timeline_allowed'][i, :nt, :nf] = record['policy_timeline_allowed']
        for key in ['squad_dynamic', 'squad_dynamic_known']:
            arrays[key][i, :nt, :nqs] = record[key]
        for key in ['timeline_squad_dynamic', 'timeline_squad_dynamic_known']:
            arrays[key][i, :nf, :nqs] = record[key]
        for key in ['cell_occupied', 'cell_occupied_known']:
            arrays[key][i, :nt, :ncs] = record[key]
    batch.update({key: torch.from_numpy(value) for key, value in arrays.items()})
    return batch


def forward_batch_v3(model: nn.Module, batch: dict[str, Tensor], *, teacher_forcing: bool = False
                     ) -> dict[str, Tensor]:
    """训练可用当前类型/对象条件求后续字段损失；评测全部由模型自行选择。"""
    ht, htar, _hc, hd = shift_history(batch)
    # 前一步的真实格子坐标替代旧版按400缩放的一维索引。
    previous = torch.cat([torch.zeros_like(batch['cell'][:, :1]), batch['cell'][:, :-1]], dim=1)
    hc = batch['cell_pos'].gather(1, previous.unsqueeze(-1).expand(-1, -1, 2))
    valid_previous = torch.cat([torch.zeros_like(batch['cell_supervision'][:, :1]),
                                batch['cell_supervision'][:, :-1]], dim=1)
    if 'history_reset' in batch:
        valid_previous &= ~batch['history_reset']
    hc = hc.masked_fill(~valid_previous.unsqueeze(-1), 0)
    optional = {key: batch[key] for key in ['entity_features', 'entity_feature_mask',
        'entity_owner_features', 'entity_valid', 'history_reset'] if key in batch}
    if teacher_forcing:
        optional.update(condition_type=batch['type'], condition_target=batch['target'],
                        condition_target_known=batch['target_supervision'], condition_cell=batch['cell'])
    return model(batch['cells'], batch['cell_pos'], batch['cell_mask'], batch['spawns'], batch['spawn_mask'],
        batch['squad_feat'], batch['squad_mask'], ht, htar, hc, hd, batch['state'],
        **{key: batch[key] for key in ['state_known', 'timeline_values', 'timeline_known',
            'timeline_positions', 'timeline_allowed', 'squad_dynamic', 'squad_dynamic_known',
            'timeline_squad_dynamic', 'timeline_squad_dynamic_known',
            'cell_occupied', 'cell_occupied_known']}, **optional)
