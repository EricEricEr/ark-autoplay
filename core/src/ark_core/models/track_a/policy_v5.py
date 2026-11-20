"""Controlled route-input and causal timing-history experiments on the existing v4 policy."""
from __future__ import annotations
import torch
from torch import nn, Tensor
from .policy_v4 import TrackAPolicyV4, position_encoding


class TrackAPolicyV5(TrackAPolicyV4):
    def __init__(self, *args, timing_history='prefix_mean', **kwargs):
        super().__init__(*args, **kwargs)
        if timing_history not in ['prefix_mean', 'causal_gru']:
            raise ValueError('Unknown timing history mode')
        self.timing_history = timing_history
        # Construct the same parameters in every arm, including the control.
        self.timing_gru = nn.GRU(self.d_model, self.d_model, batch_first=True)

    def forward_timing(self, batch: dict[str, Tensor]) -> Tensor:
        squad = self.op_proj(batch['squad_feat'])
        encoded, nc, ns, nq = self.encoder(batch['cells'], batch['cell_pos'], batch['cell_mask'],
            batch['spawns'], batch['spawn_mask'], squad, batch['squad_mask'])
        values, known = batch['timeline_values'], batch['timeline_known']
        b, nf, _ = values.shape
        if not nf:
            return values.new_empty(b, 0)
        obs = self.state_proj(values.masked_fill(~known, 0)) + self.state_known(known.float())
        obs = obs + position_encoding(batch['timeline_positions'], self.d_model)
        mask = batch['timeline_squad_dynamic_known']
        dynamic = batch['timeline_squad_dynamic'].masked_fill(~mask, 0)
        units = encoded[:, nc+ns:, :].unsqueeze(1) + self.dynamic_proj(torch.cat([dynamic, mask.float()], -1))
        valid = mask.any(-1) & batch['squad_mask'].unsqueeze(1)
        units = torch.cat([self.empty_observation.unsqueeze(1).expand(b, nf, -1, -1), units], 2)
        valid = torch.cat([torch.ones((b, nf, 1), device=values.device, dtype=torch.bool), valid], 2)
        ctx, _ = self.timeline_unit_attention(obs.reshape(b*nf, 1, self.d_model),
            units.reshape(b*nf, nq+1, self.d_model), units.reshape(b*nf, nq+1, self.d_model),
            key_padding_mask=(~valid).reshape(b*nf, nq+1), need_weights=False)
        obs = self.timeline_unit_norm(obs + ctx.reshape(b, nf, self.d_model))
        static_valid = torch.cat([batch['cell_mask'], batch['spawn_mask'], batch['squad_mask']], 1)
        ctx, _ = self.static_attention(obs, encoded, encoded, key_padding_mask=~static_valid, need_weights=False)
        frame_mask = batch['timing_frame_valid']
        if bool((~frame_mask[:, :-1] & frame_mask[:, 1:]).any()):
            raise ValueError('Timing frames must precede right padding')
        clean = obs.masked_fill(~frame_mask.unsqueeze(-1), 0)
        if self.timing_history == 'causal_gru':
            history, _ = self.timing_gru(clean)
            history = history.masked_fill(~frame_mask.unsqueeze(-1), 0)
        else:
            history = clean.cumsum(1) / frame_mask.cumsum(1).clamp(min=1).unsqueeze(-1)
        return self.head_delay(self.timing_context(torch.cat([obs, ctx, history], -1))).squeeze(-1)
