"""保持v3动作输入，新增独立时间标签和不读取动作答案的合法候选。"""
from __future__ import annotations
import numpy as np
import torch
from .policy_input_v3 import collate_v3, forward_batch_v3
from .action_legality import attach_batch


def collate_v4(records, featvec, state_dim=12):
    """保留完整变长观测与所有既有策略标签。"""
    batch = attach_batch(collate_v3(records, featvec, state_dim), records)
    nf = batch['timeline_values'].shape[1]
    for key, dtype in [('timing_lower',np.float32),('timing_upper',np.float32),('timing_known',bool),('timing_frame_valid',bool)]:
        value = np.zeros((len(records),nf),dtype)
        for i,r in enumerate(records):
            n = len(r['policy_timeline'])
            value[i,:n] = True if key == 'timing_frame_valid' else r[key]
        batch[key] = torch.from_numpy(value)
    return batch


def forward_batch_v4(model, batch, *, teacher_forcing=False, legality=True):
    """复用已检验的因果动作历史，约束仅在不提供当前真值的解码时启用。"""
    if teacher_forcing and legality:
        raise ValueError('不能用动作答案修正推理约束')
    if not legality:
        return forward_batch_v3(model,batch,teacher_forcing=teacher_forcing)
    # 适配器只把约束作为明确参数传入，不改标签、监督掩码或状态。
    class WithLegality:
        def __call__(self,*args,**kwargs):
            return model(*args,legal_target=batch['legal_target'],legal_deploy_cell=batch['legal_deploy_cell'],
                         legal_unit_target=batch['legal_unit_target'],**kwargs)
    return forward_batch_v3(WithLegality(),batch,teacher_forcing=False)
