"""让动作策略读取静态实体、因果观测时序和在场实体，并按对象条件预测空间字段。"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .policy import history_target_embedding
from .policy_v1 import TrackAPolicyV1


def position_encoding(positions: Tensor, width: int) -> Tensor:
    """使用已发生的时刻或序号，不依赖整局未来长度。"""
    frequency = torch.exp(torch.arange(0, width, 2, device=positions.device).float()
                          * (-math.log(10000.0) / width))
    angle = positions.float().unsqueeze(-1) * frequency
    result = torch.zeros((*positions.shape, width), device=positions.device)
    result[..., 0::2] = torch.sin(angle)
    result[..., 1::2] = torch.cos(angle[..., :width // 2])
    return result


class TrackAPolicyV2(TrackAPolicyV1):
    """先预测类型、再预测对象与落点；训练条件真值仅供其后的字段使用。"""

    def __init__(self, *args, dynamic_dim: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.max_squad:
            raise ValueError('此版使用完整变长编队指针，不接受固定编队上限')
        d, heads = self.d_model, kwargs.get('n_heads', 8)
        dropout = kwargs.get('dropout', 0.1)
        self.n_heads = heads
        self.dynamic_dim = dynamic_dim
        self.state_known = nn.Linear(self.state_dim, d, bias=False)
        self.dynamic_proj = nn.Sequential(nn.Linear(2 * dynamic_dim, d), nn.GELU(), nn.LayerNorm(d))
        self.occupancy_proj = nn.Linear(2, d)
        self.static_attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.timeline_attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.dynamic_attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.static_norm = nn.LayerNorm(d)
        self.timeline_norm = nn.LayerNorm(d)
        self.dynamic_norm = nn.LayerNorm(d)
        self.empty_observation = nn.Parameter(torch.zeros(1, 1, d))
        self.action_kind = nn.Embedding(self.n_types, d)
        self.target_norm = nn.LayerNorm(d)
        self.spatial_norm = nn.LayerNorm(d)
        self.direction_norm = nn.LayerNorm(d)

    def forward(
        self, cells: Tensor, cell_pos: Tensor, cell_mask: Tensor,
        spawns: Tensor, spawn_mask: Tensor, squad_feat: Tensor, squad_mask: Tensor,
        hist_type: Tensor, hist_target: Tensor, hist_cell: Tensor, hist_dir: Tensor,
        hist_state: Tensor, *, state_known: Tensor,
        timeline_values: Tensor, timeline_known: Tensor, timeline_positions: Tensor,
        timeline_allowed: Tensor, squad_dynamic: Tensor, squad_dynamic_known: Tensor,
        cell_occupied: Tensor, cell_occupied_known: Tensor,
        history_reset: Tensor | None = None,
        entity_features: Tensor | None = None, entity_feature_mask: Tensor | None = None,
        entity_owner_features: Tensor | None = None, entity_valid: Tensor | None = None,
        condition_type: Tensor | None = None, condition_target: Tensor | None = None,
        condition_cell: Tensor | None = None,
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
        chosen_target = target_logits.argmax(-1) if condition_target is None else condition_target
        global_tokens = self.hist_target.weight[:1+self.vocab_size].unsqueeze(0).expand(b, -1, -1)
        if entity_tokens is not None:
            global_tokens = global_tokens + entity_tokens
        target_tokens = torch.cat([global_tokens.unsqueeze(1).expand(-1, t, -1, -1),
                                   squad_tokens], dim=2)
        target_token = target_tokens.gather(2, chosen_target.unsqueeze(-1).unsqueeze(-1)
            .expand(-1, -1, 1, d)).squeeze(2)
        spatial = self.spatial_norm(target_context + target_token)
        cell_logits = torch.einsum('btd,btnd->btn', self.cell_query(spatial),
                                  self.cell_key(cell_tokens)) / math.sqrt(d)
        cell_logits = cell_logits.masked_fill(~cell_mask.unsqueeze(1), float('-inf'))
        chosen_cell = cell_logits.argmax(-1) if condition_cell is None else condition_cell
        cell_token = cell_tokens.gather(2, chosen_cell.unsqueeze(-1).unsqueeze(-1)
            .expand(-1, -1, 1, d)).squeeze(2)
        direction = self.head_dir(self.direction_norm(spatial + cell_token))
        return {'type': type_logits, 'target': target_logits, 'cell': cell_logits, 'dir': direction}
