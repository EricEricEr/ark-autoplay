"""小型关卡策略，先选动作与干员，再按干员打分格子和朝向。"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...datapipe.placement_geometry import PLACEMENT_CHANNELS

ACTION_NAMES = ("deploy", "skill", "retreat", "wait")
TRIGGER_NAMES = ("none", "kills", "costs")
FACING_COUNT = 4


class StagePolicyState(NamedTuple):
    """共享的地图、编队及可见战斗上下文。"""

    cells: Tensor
    roster: Tensor
    context: Tensor


class StagePolicy(nn.Module):
    """对可部署地图格做注意力打分，编队和地图长度由调用方提供掩码。"""

    def __init__(
        self, cell_dim: int, operator_dim: int, state_dim: int, width: int, dropout: float
    ) -> None:
        super().__init__()
        self.map_encoder = nn.Sequential(
            nn.Linear(cell_dim, width),
            nn.GELU(),
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.operator_encoder = nn.Sequential(
            nn.Linear(operator_dim, width),
            nn.GELU(),
            nn.LayerNorm(width),
        )
        self.squad_position = nn.Linear(3, width)
        self.context = nn.Sequential(
            nn.Linear(width * 3 + state_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        self.action_type = nn.Linear(width, len(ACTION_NAMES))
        self.operator_query = nn.Linear(width, width)
        self.placement_query = nn.Sequential(nn.Linear(width * 2, width), nn.GELU())
        self.cell_key = nn.Linear(width, width)
        self.pair_key = nn.Linear(PLACEMENT_CHANNELS, width, bias=False)
        self.cell_bias = nn.Linear(width, 1)
        self.direction = nn.Sequential(
            nn.Linear(width * 2 + PLACEMENT_CHANNELS, width),
            nn.GELU(),
            nn.Linear(width, FACING_COUNT),
        )
        timing_input = width * 2 + len(ACTION_NAMES)
        self.timing = nn.Sequential(nn.Linear(timing_input, width), nn.GELU())
        self.trigger = nn.Linear(width, len(TRIGGER_NAMES))
        self.threshold = nn.Linear(width, len(TRIGGER_NAMES))

    def encode(
        self,
        cells: Tensor,
        cell_mask: Tensor,
        roster: Tensor,
        roster_mask: Tensor,
        squad_position: Tensor,
        state: Tensor,
    ) -> StagePolicyState:
        """编队位置为已部署标记和归一化行列，未知位置用零。"""
        tiles = self.map_encoder(cells)
        operators = self.operator_encoder(roster) + self.squad_position(squad_position)
        tile_sum = tiles.masked_fill(~cell_mask[..., None], 0).sum(dim=1)
        tile_mean = tile_sum / cell_mask.sum(dim=1, keepdim=True).clamp_min(1)
        tile_max = tiles.masked_fill(~cell_mask[..., None], -1e4).amax(dim=1)
        squad_sum = operators.masked_fill(~roster_mask[..., None], 0).sum(dim=1)
        squad_mean = squad_sum / roster_mask.sum(dim=1, keepdim=True).clamp_min(1)
        context = self.context(torch.cat((tile_mean, tile_max, squad_mean, state), dim=-1))
        return StagePolicyState(tiles, operators, context)

    def actions(self, encoded: StagePolicyState, roster_mask: Tensor) -> tuple[Tensor, Tensor]:
        """返回下一动作类别与编队指针的分数。"""
        query = self.operator_query(encoded.context)
        pointers = torch.einsum("bd,bsd->bs", query, encoded.roster) / (query.shape[-1] ** 0.5)
        return self.action_type(encoded.context), pointers.masked_fill(~roster_mask, -1e4)

    def placements(
        self,
        encoded: StagePolicyState,
        operator: Tensor,
        pair: Tensor,
        legal: Tensor,
        direction_cell: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """选格以给定干员为条件，朝向使用给定格或模型首选格。"""
        query = self.placement_query(torch.cat((encoded.context, operator), dim=-1))
        keys = self.cell_key(encoded.cells) + self.pair_key(pair)
        logits = torch.einsum("bd,bcd->bc", query, keys) / (query.shape[-1] ** 0.5)
        logits = (logits + self.cell_bias(encoded.cells).squeeze(-1)).masked_fill(~legal, -1e4)
        if direction_cell is None:
            direction_cell = logits.argmax(dim=1)
        batch = torch.arange(logits.shape[0], device=logits.device)
        direction = self.direction(
            torch.cat(
                (query, encoded.cells[batch, direction_cell], pair[batch, direction_cell]), dim=-1
            )
        )
        return logits, direction

    def triggers(
        self, encoded: StagePolicyState, operator: Tensor, action: Tensor
    ) -> tuple[Tensor, Tensor]:
        """对选定动作预测触发种类和非负阈值的 log1p。"""
        one_hot = F.one_hot(action, num_classes=len(ACTION_NAMES)).to(encoded.context.dtype)
        hidden = self.timing(torch.cat((encoded.context, operator, one_hot), dim=-1))
        return self.trigger(hidden), F.softplus(self.threshold(hidden))
