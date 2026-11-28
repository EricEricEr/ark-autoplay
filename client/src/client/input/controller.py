"""input.controller：720p 逻辑坐标与设备像素坐标换算 + 明日方舟战术手势封装。

覆盖全部局内战术原语：
- 点选干员手牌槽位（`tap_card`）
- 拖放部署干员 + 拖出四向朝向（`deploy_operator_at_pixel` / `deploy_operator_on_tile`）
- 释放干员手动技能（`activate_skill`）
- 撤退干员（`retreat_operator`）
- 切换 1x/2x 倍速（`toggle_speed`）与暂停（`toggle_pause`）
- 取消部署（`cancel_deploy`）
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ark_core.perception.tile_map import BattleCameraModel

from client.input.base import (
    DIRECTION_VECTORS,
    SleepFn,
    TouchBackend,
    normalize_direction,
)

LOGICAL_720P_SIZE: tuple[int, int] = (1280, 720)


@dataclass(frozen=True)
class CoordinateMapper:
    """720p（1280×720）逻辑感知坐标 ↔ 物理设备分辨率坐标双向换算与安全钳位。"""

    logical_width: int = 1280
    logical_height: int = 720
    device_width: int = 1280
    device_height: int = 720

    def to_device(self, x: float, y: float) -> tuple[int, int]:
        """逻辑像素 `(x, y)` → 设备触控整数像素 `(dx, dy)`（钳位至屏幕范围内）。"""
        sx = self.device_width / max(self.logical_width, 1)
        sy = self.device_height / max(self.logical_height, 1)
        dx = int(round(x * sx))
        dy = int(round(y * sy))
        dx = max(0, min(self.device_width - 1, dx))
        dy = max(0, min(self.device_height - 1, dy))
        return dx, dy

    def to_logical(self, dx: float, dy: float) -> tuple[float, float]:
        """设备像素 `(dx, dy)` → 逻辑 720p 像素 `(x, y)`。"""
        sx = self.logical_width / max(self.device_width, 1)
        sy = self.logical_height / max(self.device_height, 1)
        return float(dx * sx), float(dy * sy)


@dataclass(frozen=True)
class TacticalHudLayout720p:
    """720p（1280×720）战斗操作控件标准锚点与相对偏移配置。"""

    pause_button: tuple[int, int] = (1205, 52)
    speed_button: tuple[int, int] = (1108, 52)
    cancel_point: tuple[int, int] = (80, 120)
    # 底部手牌栏：最右侧为 slot 0，依次向左排布（典型 12 槽）
    card_right_x: int = 1218
    card_step_x: int = 102
    card_y: int = 656
    # 选中已部署干员后技能与撤退按钮相对格子中心的 720p 偏移
    skill_offset_xy: tuple[int, int] = (118, 0)
    retreat_offset_xy: tuple[int, int] = (-98, -78)
    direction_drag_distance_px: int = 170

    def card_center(self, slot_index: int, total_hand_cards: int | None = None) -> tuple[int, int]:
        """计算手牌槽位中心（默认从右侧第 0 槽向左递增，适配明日方舟手牌栏排布）。"""
        idx = max(0, int(slot_index))
        if total_hand_cards is not None and total_hand_cards > 0:
            idx = min(idx, total_hand_cards - 1)
        x = max(56, self.card_right_x - idx * self.card_step_x)
        return x, self.card_y


class ArknightsTouchController:
    """基于 `TouchBackend` + `CoordinateMapper` 的明日方舟战术操作控制器。"""

    def __init__(
        self,
        backend: TouchBackend,
        *,
        mapper: CoordinateMapper | None = None,
        layout: TacticalHudLayout720p | None = None,
        sleep_fn: SleepFn = time.sleep,
    ) -> None:
        self.backend = backend
        self.mapper = mapper or CoordinateMapper()
        self.layout = layout or TacticalHudLayout720p()
        self._sleep = sleep_fn

    def tap_logical(self, x: float, y: float, *, hold_ms: int = 40) -> tuple[int, int]:
        """点击 720p 逻辑坐标，返回实际下发的设备坐标。"""
        dx, dy = self.mapper.to_device(x, y)
        self.backend.tap(dx, dy, hold_ms=hold_ms)
        return dx, dy

    def swipe_logical(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        duration_ms: int = 240,
        steps: int = 12,
        hold_end_ms: int = 30,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """在 720p 逻辑坐标系内平滑拖拽，返回 `(起点设备坐标, 终点设备坐标)`。"""
        p1 = self.mapper.to_device(x1, y1)
        p2 = self.mapper.to_device(x2, y2)
        self.backend.swipe(
            p1[0],
            p1[1],
            p2[0],
            p2[1],
            duration_ms=duration_ms,
            steps=steps,
            hold_end_ms=hold_end_ms,
        )
        return p1, p2

    def tap_card(
        self,
        slot_index: int,
        *,
        total_hand_cards: int | None = None,
        hold_ms: int = 40,
    ) -> tuple[int, int]:
        """点选底部干员卡（触发 0.2x 子弹时间减速窗口）。"""
        cx, cy = self.layout.card_center(slot_index, total_hand_cards=total_hand_cards)
        return self.tap_logical(cx, cy, hold_ms=hold_ms)

    def deploy_operator_at_pixel(
        self,
        card_xy: tuple[float, float],
        tile_xy: tuple[float, float],
        direction: str | int,
        *,
        drag_duration_ms: int = 260,
        dir_duration_ms: int = 180,
        settle_delay_ms: int = 80,
    ) -> dict[str, tuple[int, int] | str]:
        """两段式拖拽部署干员：手牌拖动落格 → 确认朝向拖动。"""
        norm_dir = normalize_direction(direction)
        vx, vy = DIRECTION_VECTORS[norm_dir]
        tx, ty = float(tile_xy[0]), float(tile_xy[1])
        dist = float(self.layout.direction_drag_distance_px)
        dir_end_x = tx + vx * dist
        dir_end_y = ty + vy * dist

        p_card, p_tile = self.swipe_logical(
            card_xy[0],
            card_xy[1],
            tx,
            ty,
            duration_ms=drag_duration_ms,
            steps=14,
            hold_end_ms=40,
        )
        if settle_delay_ms > 0:
            self._sleep(settle_delay_ms / 1000.0)
        p_dir_start, p_dir_end = self.swipe_logical(
            tx,
            ty,
            dir_end_x,
            dir_end_y,
            duration_ms=dir_duration_ms,
            steps=10,
            hold_end_ms=30,
        )
        return {
            "direction": norm_dir,
            "card_device": p_card,
            "tile_device": p_tile,
            "dir_start_device": p_dir_start,
            "dir_end_device": p_dir_end,
        }

    def deploy_operator_on_tile(
        self,
        slot_index: int,
        row: int,
        col: int,
        direction: str | int,
        camera: BattleCameraModel,
        *,
        is_highland: bool = False,
        total_hand_cards: int | None = None,
    ) -> dict[str, tuple[int, int] | str]:
        """结合 `BattleCameraModel` 透视投影，将手牌槽位部署到 `(row, col)` 并拖出朝向。"""
        card_xy = self.layout.card_center(slot_index, total_hand_cards=total_hand_cards)
        tile_xy = camera.tile_to_pixel(row, col, is_highland=is_highland)
        return self.deploy_operator_at_pixel(card_xy, tile_xy, direction)

    def select_deployed_tile(
        self,
        row: int,
        col: int,
        camera: BattleCameraModel,
        *,
        is_highland: bool = False,
    ) -> tuple[float, float]:
        """点选已部署在 `(row, col)` 的干员并展开其操作环。"""
        tx, ty = camera.tile_to_pixel(row, col, is_highland=is_highland)
        self.tap_logical(tx, ty)
        return tx, ty

    def activate_skill(
        self,
        tile_xy: tuple[float, float],
        *,
        inter_tap_delay_ms: int = 80,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """点击已部署干员并点击其手动技能触发按钮。"""
        tx, ty = tile_xy
        p_tile = self.tap_logical(tx, ty)
        if inter_tap_delay_ms > 0:
            self._sleep(inter_tap_delay_ms / 1000.0)
        sx = tx + self.layout.skill_offset_xy[0]
        sy = ty + self.layout.skill_offset_xy[1]
        p_skill = self.tap_logical(sx, sy)
        return p_tile, p_skill

    def retreat_operator(
        self,
        tile_xy: tuple[float, float],
        *,
        inter_tap_delay_ms: int = 80,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """点击已部署干员并点击其左上方撤退按钮。"""
        tx, ty = tile_xy
        p_tile = self.tap_logical(tx, ty)
        if inter_tap_delay_ms > 0:
            self._sleep(inter_tap_delay_ms / 1000.0)
        rx = tx + self.layout.retreat_offset_xy[0]
        ry = ty + self.layout.retreat_offset_xy[1]
        p_retreat = self.tap_logical(rx, ry)
        return p_tile, p_retreat

    def toggle_speed(self) -> tuple[int, int]:
        """切换局内 1X / 2X 倍速按钮。"""
        return self.tap_logical(*self.layout.speed_button)

    def toggle_pause(self) -> tuple[int, int]:
        """点击局内右上角暂停按钮。"""
        return self.tap_logical(*self.layout.pause_button)

    def cancel_deploy(self) -> tuple[int, int]:
        """点击空白安全区取消当前选中/部署状态。"""
        return self.tap_logical(*self.layout.cancel_point)
