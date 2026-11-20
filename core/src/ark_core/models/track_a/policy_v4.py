"""让动作策略读取静态实体、因果观测时序和在场实体，并按对象条件预测空间字段。"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .policy import history_target_embedding
from .policy_v3 import TrackAPolicyV3
from ...protocol.action import ACTION_TYPES
from ...training.action_legality import masked_logits


def position_encoding(positions: Tensor, width: int) -> Tensor:
    """使用已发生的时刻或序号，不依赖整局未来长度。"""
    frequency = torch.exp(torch.arange(0, width, 2, device=positions.device).float()
                          * (-math.log(10000.0) / width))
    angle = positions.float().unsqueeze(-1) * frequency
    result = torch.zeros((*positions.shape, width), device=positions.device)
    result[..., 0::2] = torch.sin(angle)
    result[..., 1::2] = torch.cos(angle[..., :width // 2])
    return result


class TrackAPolicyV4(TrackAPolicyV3):
    """先预测类型、再预测对象与落点；训练条件真值仅供其后的字段使用。"""

    def __init__(self, *args, dynamic_dim: int, **kwargs) -> None:
        super().__init__(*args, dynamic_dim=dynamic_dim, **kwargs)
        d, heads = self.d_model, kwargs.get('n_heads', 8)
        dropout = kwargs.get('dropout', 0.1)
        self.timing_context = nn.Sequential(nn.Linear(3*d, d), nn.GELU(), nn.LayerNorm(d))
        self.head_delay = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1), nn.Softplus())
        self.can_execute = None

    def forward(
        self, cells: Tensor, cell_pos: Tensor, cell_mask: Tensor,
        spawns: Tensor, spawn_mask: Tensor, squad_feat: Tensor, squad_mask: Tensor,
        hist_type: Tensor, hist_target: Tensor, hist_cell: Tensor, hist_dir: Tensor,
        hist_state: Tensor, *, state_known: Tensor,
        timeline_values: Tensor, timeline_known: Tensor, timeline_positions: Tensor,
        timeline_allowed: Tensor, squad_dynamic: Tensor, squad_dynamic_known: Tensor,
        timeline_squad_dynamic: Tensor, timeline_squad_dynamic_known: Tensor,
        cell_occupied: Tensor, cell_occupied_known: Tensor,
        history_reset: Tensor | None = None,
        entity_features: Tensor | None = None, entity_feature_mask: Tensor | None = None,
        entity_owner_features: Tensor | None = None, entity_valid: Tensor | None = None,
        condition_type: Tensor | None = None, condition_target: Tensor | None = None,
        condition_target_known: Tensor | None = None,
        condition_cell: Tensor | None = None,
        legal_target: Tensor | None = None, legal_deploy_cell: Tensor | None = None,
        legal_unit_target: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """默认自行选择当前动作各字段；条件真值不进入当前类型或更早的预测。"""
        b, t = hist_type.shape
        d = self.d_model
        squad_tok = self.op_proj(squad_feat)
        encoded, nc, ns, nq = self.encoder(cells, cell_pos, cell_mask,
            spawns, spawn_mask, squad_tok, squad_mask)
        static_valid = torch.cat([cell_mask, spawn_mask, squad_mask], dim=1)
        entity_tokens = None
        if entity_features is not None:
            if entity_feature_mask is None or entity_owner_features is None or entity_valid is None:
                raise ValueError('召唤物输入字段不完整')
            if entity_valid.shape[1] != 1 + self.vocab_size:
                raise ValueError('召唤物全局指针布局不一致')
            entity_tokens = self.entity_proj(torch.cat([
                entity_features.masked_fill(~entity_feature_mask, 0), entity_feature_mask.float(),
                entity_owner_features], dim=-1)).masked_fill(~entity_valid.unsqueeze(-1), 0)
        h = (self.hist_type(hist_type)
            + history_target_embedding(hist_target, self.hist_target, squad_tok,
                self.vocab_size, dynamic=True)
            + self.hist_dir(hist_dir) + self.hist_cell(hist_cell)
            + self.state_proj(hist_state.masked_fill(~state_known, 0))
            + self.state_known(state_known.float()))
        if entity_tokens is not None:
            selected = entity_tokens.gather(1, hist_target.clamp(max=entity_tokens.shape[1]-1)
                .unsqueeze(-1).expand(-1, -1, d))
            h = h + selected.masked_fill((hist_target >= entity_tokens.shape[1]).unsqueeze(-1), 0)
        h = self.hist_norm(h + position_encoding(torch.arange(t, device=h.device), d))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=h.device), diagonal=1)
        if history_reset is not None:
            segments = history_reset.long().cumsum(-1)
            blocked = causal.unsqueeze(0) | (segments.unsqueeze(2) != segments.unsqueeze(1))
            causal = blocked.repeat_interleave(self.n_heads, dim=0)
        decoded = self.decoder(h, mask=causal)
        context, _ = self.static_attention(decoded, encoded, encoded,
            key_padding_mask=~static_valid, need_weights=False)
        decoded = self.static_norm(decoded + context)

        # 观测 token 之间不做双向混合；每个动作仅能看到此前的原始观测。
        clean = timeline_values.masked_fill(~timeline_known, 0)
        observations = (self.state_proj(clean) + self.state_known(timeline_known.float())
                        + position_encoding(timeline_positions, d))
        # 每个时刻仅汇合该帧的单位证据与身份；不跨帧混合，也不读取未来清单。
        nf = timeline_values.shape[1]
        if nf:
            unit_known = timeline_squad_dynamic_known.any(-1) & squad_mask.unsqueeze(1)
            units = encoded[:, nc+ns:, :].unsqueeze(1) + self.dynamic_proj(torch.cat([
                timeline_squad_dynamic.masked_fill(~timeline_squad_dynamic_known, 0),
                timeline_squad_dynamic_known.float()], dim=-1))
            units = torch.cat([self.empty_observation.unsqueeze(1).expand(b, nf, -1, -1), units], dim=2)
            valid = torch.cat([torch.ones(b, nf, 1, dtype=torch.bool, device=h.device), unit_known], dim=2)
            unit_context, _ = self.timeline_unit_attention(observations.reshape(b*nf, 1, d),
                units.reshape(b*nf, nq+1, d), units.reshape(b*nf, nq+1, d),
                key_padding_mask=(~valid).reshape(b*nf, nq+1), need_weights=False)
            observations = self.timeline_unit_norm(observations + unit_context.reshape(b, nf, d))
        observations = torch.cat([self.empty_observation.expand(b, -1, -1), observations], dim=1)
        allowed = torch.cat([torch.ones(b, t, 1, dtype=torch.bool, device=h.device),
                             timeline_allowed], dim=-1)
        context, _ = self.timeline_attention(decoded, observations, observations,
            attn_mask=(~allowed).repeat_interleave(self.n_heads, dim=0), need_weights=False)
        decoded = self.timeline_norm(decoded + context)

        squad_tokens = encoded[:, nc+ns:, :].unsqueeze(1) + self.dynamic_proj(torch.cat([
            squad_dynamic.masked_fill(~squad_dynamic_known, 0), squad_dynamic_known.float()], dim=-1))
        cell_tokens = encoded[:, :nc, :].unsqueeze(1) + self.occupancy_proj(torch.stack([
            cell_occupied.masked_fill(~cell_occupied_known, 0), cell_occupied_known.float()], dim=-1))
        dynamic_tokens = torch.cat([cell_tokens, squad_tokens], dim=2)
        dynamic_valid = torch.cat([cell_mask, squad_mask], dim=1)
        context, _ = self.dynamic_attention(decoded.reshape(b*t, 1, d),
            dynamic_tokens.reshape(b*t, nc+nq, d), dynamic_tokens.reshape(b*t, nc+nq, d),
            key_padding_mask=(~dynamic_valid).unsqueeze(1).expand(-1, t, -1).reshape(b*t, nc+nq),
            need_weights=False)
        decoded = self.dynamic_norm(decoded + context.reshape(b, t, d))

        type_logits = self.head_type(decoded)
        self.can_execute = torch.ones((b,t), dtype=torch.bool, device=decoded.device)
        if legal_target is not None:
            if condition_type is not None:
                raise ValueError('合法解码不得注入当前动作真值')
            type_logits, self.can_execute = masked_logits(type_logits, legal_target.any(-1))
        chosen_type = type_logits.argmax(-1) if condition_type is None else condition_type
        target_context = self.target_norm(decoded + self.action_kind(chosen_type))
        global_logits = self.head_target(target_context)
        pointer = torch.einsum('btd,btqd->btq', self.squad_query(target_context),
                              self.squad_key(squad_tokens)) / math.sqrt(d)
        pointer = pointer.masked_fill(~squad_mask.unsqueeze(1), float('-inf'))
        if entity_tokens is not None:
            global_logits = global_logits + torch.einsum('btd,bvd->btv',
                self.entity_query(target_context), entity_tokens) / math.sqrt(d)
        # 词表后的BOS保留槽从不代表一个可执行对象。
        global_logits = global_logits.clone()
        global_logits[..., self.vocab_size] = float('-inf')
        target_logits = torch.cat([global_logits, pointer], dim=-1)
        if legal_target is not None:
            allowed_target = legal_target.gather(2, chosen_type.unsqueeze(-1).unsqueeze(-1)
                .expand(-1,-1,1,target_logits.shape[-1])).squeeze(2)
            target_logits, target_valid = masked_logits(target_logits, allowed_target)
            self.can_execute = self.can_execute & target_valid
        chosen_target = target_logits.argmax(-1) if condition_target is None else condition_target
        global_tokens = self.hist_target.weight[:1+self.vocab_size].unsqueeze(0).expand(b, -1, -1)
        if entity_tokens is not None:
            global_tokens = global_tokens + entity_tokens
        target_tokens = torch.cat([global_tokens.unsqueeze(1).expand(-1, t, -1, -1),
                                   squad_tokens], dim=2)
        target_token = target_tokens.gather(2, chosen_target.unsqueeze(-1).unsqueeze(-1)
            .expand(-1, -1, 1, d)).squeeze(2)
        if condition_target_known is not None:
            if condition_target is None or condition_target_known.shape != chosen_target.shape:
                raise ValueError('对象条件掩码必须与当前训练对象逐项对应')
            target_token = torch.where(condition_target_known.unsqueeze(-1), target_token,
                                       self.unknown_target_condition.view(1, 1, -1))
        spatial = self.spatial_norm(target_context + target_token)
        cell_logits = torch.einsum('btd,btnd->btn', self.cell_query(spatial),
                                  self.cell_key(cell_tokens)) / math.sqrt(d)
        cell_logits = cell_logits.masked_fill(~cell_mask.unsqueeze(1), float('-inf'))
        if legal_deploy_cell is not None:
            unit = legal_unit_target.gather(1,chosen_target) if legal_unit_target is not None else torch.ones_like(chosen_type,dtype=torch.bool)
            allowed_cells = torch.where(((chosen_type == ACTION_TYPES.index('deploy')) & unit).unsqueeze(-1),
                legal_deploy_cell, cell_mask.unsqueeze(1))
            cell_logits, cell_valid = masked_logits(cell_logits, allowed_cells)
            self.can_execute = self.can_execute & cell_valid
        chosen_cell = cell_logits.argmax(-1) if condition_cell is None else condition_cell
        cell_token = cell_tokens.gather(2, chosen_cell.unsqueeze(-1).unsqueeze(-1)
            .expand(-1, -1, 1, d)).squeeze(2)
        direction = self.head_dir(self.direction_norm(spatial + cell_token))
        return {'type': type_logits, 'target': target_logits, 'cell': cell_logits, 'dir': direction}

    def forward_timing(self, batch: dict[str, Tensor]) -> Tensor:
        """每帧只使用本帧和此前证据，不接收动作标签或下一事件时间。"""
        squad = self.op_proj(batch['squad_feat'])
        encoded, nc, ns, nq = self.encoder(batch['cells'], batch['cell_pos'], batch['cell_mask'],
            batch['spawns'], batch['spawn_mask'], squad, batch['squad_mask'])
        values, known = batch['timeline_values'], batch['timeline_known']
        b,nf,_ = values.shape
        obs = self.state_proj(values.masked_fill(~known,0)) + self.state_known(known.float())
        obs = obs + position_encoding(batch['timeline_positions'],self.d_model)
        mask = batch['timeline_squad_dynamic_known']
        dynamic = batch['timeline_squad_dynamic'].masked_fill(~mask,0)
        units = encoded[:,nc+ns:,:].unsqueeze(1) + self.dynamic_proj(torch.cat([dynamic,mask.float()],-1))
        valid = mask.any(-1) & batch['squad_mask'].unsqueeze(1)
        units = torch.cat([self.empty_observation.unsqueeze(1).expand(b,nf,-1,-1),units],2)
        valid = torch.cat([torch.ones((b,nf,1),device=values.device,dtype=torch.bool),valid],2)
        ctx,_ = self.timeline_unit_attention(obs.reshape(b*nf,1,self.d_model),
            units.reshape(b*nf,nq+1,self.d_model),units.reshape(b*nf,nq+1,self.d_model),
            key_padding_mask=(~valid).reshape(b*nf,nq+1),need_weights=False)
        obs = self.timeline_unit_norm(obs+ctx.reshape(b,nf,self.d_model))
        static_valid = torch.cat([batch['cell_mask'],batch['spawn_mask'],batch['squad_mask']],1)
        ctx,_ = self.static_attention(obs,encoded,encoded,key_padding_mask=~static_valid,need_weights=False)
        frame_mask = batch['timing_frame_valid']
        prefix = obs.masked_fill(~frame_mask.unsqueeze(-1),0).cumsum(1)
        prefix = prefix / frame_mask.cumsum(1).clamp(min=1).unsqueeze(-1)
        return self.head_delay(self.timing_context(torch.cat([obs,ctx,prefix],-1))).squeeze(-1)

    def decision(self, logits: dict[str, Tensor], delay: Tensor | None, horizon_s: float) -> dict:
        """无合法候选或预测尚需等待时，返回显式等待，不下发占位argmax。"""
        execute = self.can_execute.clone()
        if delay is not None:
            if delay.shape != execute.shape:
                raise ValueError('时机预测须与当前决策位置对齐，不能将整段帧数组当作动作数组')
            execute &= torch.expm1(delay) <= horizon_s
        return {'execute': execute, 'wait': ~execute,
                'fields': {k:v.argmax(-1) for k,v in logits.items()}}
