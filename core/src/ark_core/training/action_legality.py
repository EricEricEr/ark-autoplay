"""只根据当前明确证据约束候选；未观测不解释为不可用、空位或技能未就绪。"""
from __future__ import annotations

import numpy as np
import torch

from ..protocol.action import ACTION_TYPES
from .policy_input_v2 import squad_names
from .observed_units import contextual_state


def known_false(values, known, field):
    """未知布尔值不阻止候选。"""
    return known[..., field] & (values[..., field] == 0)


def target_masks(dynamic, known, state, state_known, executable):
    """按当前费用、可用、冷却、在场和技能证据构造逐类型目标掩码。"""
    t, q, _ = dynamic.shape
    result = np.broadcast_to(executable[None, None, :], (t, len(ACTION_TYPES), q)).copy()
    deploy, skill, retreat = [ACTION_TYPES.index(k) for k in ['deploy','skill','retreat']]
    result[:, deploy] &= ~known_false(dynamic, known, 1)
    result[:, deploy] &= ~known_false(dynamic, known, 2)
    result[:, deploy] &= ~(known[..., 3] & (dynamic[..., 3] == 1))
    result[:, deploy] &= ~(known[..., 0] & (dynamic[..., 0] == 1))
    affordable = (known[..., 4] & state_known[:, None, 0]
                  & (dynamic[..., 4] > state[:, None, 0]))
    result[:, deploy] &= ~affordable
    result[:, skill] &= ~known_false(dynamic, known, 0)
    result[:, skill] &= ~known_false(dynamic, known, 11)
    result[:, skill] &= ~(known[..., 16] & (dynamic[..., 16] == 1))
    result[:, retreat] &= ~known_false(dynamic, known, 0)
    result[:, :, 0] = False
    for name in ['speed','bullet_time']:
        # 原始MAA控制可带对象名；控制动作不受部署/技能条件限制。
        result[:, ACTION_TYPES.index(name), 0] = True
    return result


def add_legality(record, vocab, name_to_id, config):
    """静态身份只来自既有编队及已核实实体，不读取当前/未来动作答案。"""
    row = dict(record)
    t, nq = len(row['type']), len(row['squad_idx'])
    ng, nc = len(vocab)+2, len(row['cells'])
    nt = ng+nq
    dynamic = np.zeros((t,nt,row['squad_dynamic'].shape[-1]), np.float32)
    known = np.zeros_like(dynamic, bool)
    dynamic[:,ng:], known[:,ng:] = row['squad_dynamic'], row['squad_dynamic_known']
    executable = np.ones(nt,bool)
    executable[0] = executable[ng-1] = False
    unit_target = np.zeros(nt,bool)
    unit_target[ng:] = True
    # 全局名称可能是装置或组名，未出现在干员编队不能证明不存在。
    # 只从当前明确列出的非编队对象提取费用/手牌证据，不推断完整设备清单。
    from .policy_input_v3 import dynamic_state
    if row['source_kind'] == 'guide_video':
        timeline = {step['t_ms']: contextual_state(step['observation']['verified_state'],step['observation'],step['frame'])
                    for step in row['trajectory_raw']}
        sources=[]
        for p in row['decision_provenance']:
            raw=dict(timeline.get(p['evidence']['before']['t_ms'],{}))
            raw.update(p['state'])
            sources.append(contextual_state(raw))
    else:
        sources=[contextual_state(row['battle_states_raw'][index]) for index in row['policy_input_audit']['action_pre_indices']]
    global_names=[name[5:] if name.startswith('name:') else name for name in vocab]
    for j,raw in enumerate(sources):
        partial={**raw,'hand_complete':False,'deployed_complete':False,
                 '_list_complete':{'hand':False,'deployed':False}}
        value,mask,_,_=dynamic_state(partial,global_names,row['rows'],row['cols'],
            config['cost_scale'],config['hp_scale'],config['sp_scale'])
        # 同名召唤物/装置可能有多实例，在场不证明不能再次部署。
        mask[:,0]=False
        dynamic[j,1:ng-1],known[j,1:ng-1]=value,mask
    for i, identity in enumerate(row.get('entity_identities', [])):
        if identity is not None and row['entity_valid'][i]:
            executable[i+1] = True
            unit_target[i+1] = True
            from .policy_input_v3 import dynamic_state
            sources = []
            if row['source_kind'] == 'guide_video':
                timeline = {step['t_ms']: contextual_state(step['observation']['verified_state'], step['observation'], step['frame'])
                            for step in row['trajectory_raw']}
                for p in row['decision_provenance']:
                    raw = dict(timeline.get(p['evidence']['before']['t_ms'], {}))
                    raw.update(p['state'])
                    sources.append(contextual_state(raw))
            else:
                sources = [contextual_state(row['battle_states_raw'][index]) for index in row['policy_input_audit']['action_pre_indices']]
            for j, raw in enumerate(sources):
                val, mask, _, _ = dynamic_state(raw, [identity['name']], row['rows'], row['cols'],
                    config['cost_scale'], config['hp_scale'], config['sp_scale'])
                mask[0,0]=False
                dynamic[j,i+1], known[j,i+1] = val[0], mask[0]
    target = target_masks(dynamic, known, row['policy_state'], row['policy_state_known'], executable)
    if config['cost_scale'] != 100:
        raise ValueError('费用摘要与单位费用尺度不一致')
    build = row['cells'][:,1]
    deployable = (row['cells'][:,2] > 0) | (build < 0)
    cell = np.broadcast_to(deployable[None,:], (t,nc)).copy()
    cell &= ~(row['cell_occupied_known'] & (row['cell_occupied'] == 1))
    target[:,ACTION_TYPES.index('deploy'),unit_target] &= cell.any(-1)[:,None]
    row.update(legal_target=target, legal_deploy_cell=cell,legal_unit_target=unit_target)
    return row


def masked_logits(logits, allowed):
    """全空候选保留有限占位以避免NaN；调用方必须检查并返回等待。"""
    valid = allowed.any(-1)
    safe = allowed | ~valid.unsqueeze(-1)
    return logits.masked_fill(~safe, float('-inf')), valid


def attach_batch(batch, records):
    """完整保留逐动作约束，批内额外编队槽仍为非法候选。"""
    b,t = batch['type'].shape
    nq = batch['squad_mask'].shape[1]
    ng = records[0]['legal_target'].shape[-1] - len(records[0]['squad_idx'])
    target = np.zeros((b,t,len(ACTION_TYPES),ng+nq),bool)
    cell = np.zeros((b,t,batch['cell_mask'].shape[1]),bool)
    for i,r in enumerate(records):
        n,q,c = len(r['type']),len(r['squad_idx']),len(r['cells'])
        target[i,:n,:,:ng+q] = r['legal_target']
        cell[i,:n,:c] = r['legal_deploy_cell']
    batch['legal_target'] = torch.from_numpy(target)
    batch['legal_deploy_cell'] = torch.from_numpy(cell)
    units=np.zeros((b,ng+nq),bool)
    for i,r in enumerate(records):
        units[i,:len(r['legal_unit_target'])]=r['legal_unit_target']
    batch['legal_unit_target']=torch.from_numpy(units)
    return batch
