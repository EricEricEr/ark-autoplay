"""state_builder：将 HUD 感知观测与棋盘相机映射转换为协议级 `State` 与动态推理状态字典。"""

from __future__ import annotations

from typing import Any

from ark_core.perception.hud import HudObservation
from ark_core.perception.tile_map import BattleCameraModel
from ark_core.protocol.state import State
from ark_core.protocol.version import PROTOCOL_VERSION


class PerceptionStateBuilder:
    """把 720p HUD 观测、关卡地形网格及在场干员状态拼装为标准 `State` 与推理动态字典。"""

    def __init__(
        self,
        stage_code: str = "",
        stage_family: str = "",
        camera: BattleCameraModel | None = None,
    ) -> None:
        self.stage_code = stage_code
        self.stage_family = stage_family
        self.camera = camera

    def build_protocol_state(
        self,
        hud: HudObservation,
        *,
        t_ms: int = 0,
        kill_count: int = 0,
        tiles: list[dict[str, Any]] | None = None,
        hand: list[dict[str, Any]] | None = None,
        deployed: list[dict[str, Any]] | None = None,
        enemies: list[dict[str, Any]] | None = None,
    ) -> State:
        """构建带协议版本戳与感知置信度信息的 `protocol.State`。"""
        stage_meta: dict[str, Any] = {
            "code": self.stage_code,
            "family": self.stage_family,
            "hud_confidence": {
                "cost": hud.cost_confidence,
                "life": hud.life_confidence,
            },
            "leak_detected": hud.leak_detected,
            "three_star_confirmed": hud.three_star_confirmed,
            "stars": hud.stars,
        }
        return State(
            protocol_version=PROTOCOL_VERSION,
            t_ms=int(t_ms),
            stage=stage_meta,
            cost=int(hud.cost) if hud.cost is not None else 0,
            life=int(hud.life) if hud.life is not None else 0,
            kill_count=int(kill_count),
            tiles=list(tiles or ()),
            hand=list(hand or ()),
            deployed=list(deployed or ()),
            enemies=list(enemies or ()),
        )

    def build_dynamic_raw(
        self,
        hud: HudObservation,
        *,
        battle_seconds: float = 0.0,
        max_dp: float = 99.0,
        unit_limit: int = 8,
        hand: list[dict[str, Any]] | None = None,
        deployed: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """构建与 `UnifiedTacticalPolicy` 动态状态编码器对齐的原始观测字典。"""
        cost_val = float(hud.cost or 0) + float(hud.cost_progress)
        dep_list = list(deployed or ())
        return {
            "costs": cost_val,
            "max_dp": float(max_dp),
            "life": float(hud.life if hud.life is not None else 0),
            "battle_seconds": float(battle_seconds),
            "unit_limit": int(unit_limit),
            "remaining_slots": max(0, int(unit_limit) - len(dep_list)),
            "hand": list(hand or ()),
            "deployed": dep_list,
            "leak_detected": bool(hud.leak_detected),
            "in_battle": bool(hud.in_battle),
        }
