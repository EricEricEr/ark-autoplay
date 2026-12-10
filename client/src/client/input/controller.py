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

import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ark_core.perception.tile_map import (
    BattleCameraModel,
    TilePosProjector,
    detect_deploy_diamond_center,
)

from client.input.base import (
    DIRECTION_VECTORS,
    SleepFn,
    TouchBackend,
    normalize_direction,
)

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

_LOG = logging.getLogger(__name__)

FrameCaptureFn = Callable[[], "Image.Image | np.ndarray | None"]

LOGICAL_720P_SIZE: tuple[int, int] = (1280, 720)


def clamp_direction_swipe_720p(
    start_xy: tuple[float, float],
    direction: str | int,
    *,
    distance_px: float = 260.0,
    max_compensate_px: float = 100.0,
    logical_width: int = 1280,
    logical_height: int = 720,
    margin_px: float = 12.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """计算 720p 边界安全的二段朝向起止点（越界时向内安全平移起点再钳位终点）。"""
    norm_dir = normalize_direction(direction)
    vx, vy = DIRECTION_VECTORS[norm_dir]
    w_lim = float(logical_width)
    h_lim = float(logical_height)
    m = max(0.0, float(margin_px))
    max_comp = max(0.0, float(max_compensate_px))

    sx = max(m, min(w_lim - m, float(start_xy[0])))
    sy = max(m, min(h_lim - m, float(start_xy[1])))
    ex = sx + float(vx) * float(distance_px)
    ey = sy + float(vy) * float(distance_px)

    if ex < m:
        comp = min(m - ex, max_comp, max(0.0, (w_lim - m) - sx))
        sx += comp
        ex = max(m, ex + comp)
    elif ex > w_lim - m:
        comp = min(ex - (w_lim - m), max_comp, max(0.0, sx - m))
        sx -= comp
        ex = min(w_lim - m, ex - comp)

    if ey < m:
        comp = min(m - ey, max_comp, max(0.0, (h_lim - m) - sy))
        sy += comp
        ey = max(m, ey + comp)
    elif ey > h_lim - m:
        comp = min(ey - (h_lim - m), max_comp, max(0.0, sy - m))
        sy -= comp
        ey = min(h_lim - m, ey - comp)

    return (float(sx), float(sy)), (float(ex), float(ey))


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
        """计算手牌槽位中心（从右侧第 0 槽向左递增，默认对齐 2.7.91 实测 1~12 卡几何中心）。"""
        idx = max(0, int(slot_index))
        if total_hand_cards is not None and total_hand_cards > 0:
            idx = min(idx, total_hand_cards - 1)
        is_default_layout = (
            self.card_right_x == 1218 and self.card_step_x == 102 and self.card_y == 656
        )
        if is_default_layout:
            if total_hand_cards is not None and total_hand_cards > 0:
                n_tot = int(total_hand_cards)
                if n_tot <= 10:
                    step = 178.0 / 1.5
                    cx = 1280.0 - (idx + 0.5) * step
                elif n_tot <= 12:
                    step = 1280.0 / float(n_tot)
                    cx = 1280.0 - (idx + 0.5) * step
                else:
                    eff_step = (1226.67 - 56.0) / float(n_tot - 1)
                    cx = max(56.0, 1226.67 - idx * eff_step)
            else:
                step = (178.0 / 1.5) if idx < 10 else (1280.0 / 12.0)
                cx = 1280.0 - (idx + 0.5) * step
            return max(24, min(1256, int(round(cx)))), 657

        max_span = max(1, self.card_right_x - 56)
        if (
            total_hand_cards is not None
            and total_hand_cards > 1
            and (total_hand_cards - 1) * self.card_step_x > max_span
        ):
            eff_step = float(max_span) / float(total_hand_cards - 1)
            x = max(56, int(round(float(self.card_right_x) - idx * eff_step)))
        else:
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

    def deploy_operator_pure(
        self,
        slot_index: int,
        row: int,
        col: int,
        direction: str | int | None = "RIGHT",
        projector: TilePosProjector | BattleCameraModel | None = None,
        *,
        choose_facing: bool = True,
        capture_fn: FrameCaptureFn | None = None,
        is_highland: bool | None = None,
        total_hand_cards: int | None = None,
        card_xy_720p: tuple[float, float] | None = None,
        use_pause: bool = True,
        already_paused: bool = False,
        resume_after_deploy: bool = True,
        pause_settle_ms: int = 90,
        drag_duration_ms: int = 320,
        settle_delay_ms: int = 180,
        dir_duration_ms: int = 180,
        post_deploy_delay_ms: int = 100,
        direction_distance_px: float = 260.0,
        panel_avoid_min_x_720p: float = 475.0,
        abort_if_diamond_missing: bool = False,
        diamond_retry_attempts: int = 1,
        diamond_retry_delay_ms: int = 120,
        is_paused_fn: Callable[[], bool | None] | None = None,
        verify_panel_fn: Callable[[Any], tuple[bool, str | None]] | None = None,
    ) -> dict[str, Any]:
        """纯 Python 路径 A 部署原语（无 MAA 依赖）。

        顺序：
        - 有朝向干员 / 有朝向召唤物：暂停稳态 → 高台校准落格拖拽 → 松手等待并视觉定位朝向菱形真中心
          → 边界安全二段朝向滑动 → `finally` 恢复暂停；
        - 无朝向瞬发道具（`choose_facing=False` 或 `direction` 为空/`"None"`）：
          手牌拖放至目标格松手即完成部署，跳过朝向菱形等待与二段滑动，不触发 `cancel_deploy`。
        """
        if projector is None:
            projector = BattleCameraModel.default_720p()
        no_facing = (
            not choose_facing or direction is None or str(direction).strip().upper() in ("", "NONE")
        )
        norm_dir: str = "NONE" if no_facing else normalize_direction(direction)  # type: ignore[arg-type]
        card_xy = (
            (float(card_xy_720p[0]), float(card_xy_720p[1]))
            if card_xy_720p is not None
            else self.layout.card_center(slot_index, total_hand_cards=total_hand_cards)
        )

        if isinstance(projector, TilePosProjector):
            tile_x_720, tile_y_720 = projector.scale_to_resolution(1280, 720).tile_to_pixel(
                row,
                col,
                side=True,
                is_highland=is_highland,
                calibrate_highland_drop=True,
            )
        else:
            cam_720 = projector.scale_to_resolution(1280, 720)
            highland_flag = bool(is_highland)
            tile_x_720, tile_y_720 = cam_720.tile_to_pixel(row, col, is_highland=highland_flag)
            if highland_flag:
                tile_y_720 += 12.0

        paused_toggled = False
        try:
            eff_already_paused = bool(already_paused)
            if use_pause and is_paused_fn is not None:
                live_paused = is_paused_fn()
                if isinstance(live_paused, bool):
                    eff_already_paused = live_paused
            if use_pause and not eff_already_paused:
                self.toggle_pause()
                paused_toggled = True
                if pause_settle_ms > 0:
                    self._sleep(pause_settle_ms / 1000.0)

            p_card, p_tile = self.swipe_logical(
                card_xy[0],
                card_xy[1],
                tile_x_720,
                tile_y_720,
                duration_ms=drag_duration_ms,
                steps=16,
                hold_end_ms=50,
            )
            if no_facing:
                if settle_delay_ms > 0:
                    self._sleep(min(settle_delay_ms, 80) / 1000.0)
                return {
                    "direction": norm_dir,
                    "choose_facing": False,
                    "card_device": p_card,
                    "tile_logical_720p": (float(tile_x_720), float(tile_y_720)),
                    "tile_device": p_tile,
                    "diamond_detected": False,
                    "diamond_source": "skipped_no_facing",
                    "dir_start_device": p_tile,
                    "dir_end_device": p_tile,
                    "paused_toggled": paused_toggled,
                }

            if settle_delay_ms > 0:
                self._sleep(settle_delay_ms / 1000.0)

            diamond_detected = False
            diamond_source = "fallback_prior"
            diamond_attempts = 0
            dir_start_720 = (
                max(float(tile_x_720), float(panel_avoid_min_x_720p)),
                float(tile_y_720),
            )
            if capture_fn is not None:

                def _capture_and_detect() -> tuple[Any, Any]:
                    assert capture_fn is not None
                    frm = capture_fn()
                    detected = None
                    if frm is not None:
                        try:
                            detected = detect_deploy_diamond_center(
                                frm,
                                expected_xy=(tile_x_720, tile_y_720),
                                coord_space="720p",
                            )
                        except (ValueError, TypeError) as exc:
                            _LOG.warning(
                                "deploy_operator_pure: 朝向菱形视觉检测输入无效，降级处理 (%s)",
                                exc,
                            )
                            detected = None
                    return frm, detected

                diamond_attempts = 1
                frame, det = _capture_and_detect()
                retries_left = max(0, int(diamond_retry_attempts))
                while det is None and retries_left > 0:
                    retries_left -= 1
                    if diamond_retry_delay_ms > 0:
                        self._sleep(diamond_retry_delay_ms / 1000.0)
                    diamond_attempts += 1
                    frame, det = _capture_and_detect()

                if det is not None and frame is not None:
                    if verify_panel_fn is not None:
                        ok_panel, actual_op = verify_panel_fn(frame)
                        if not ok_panel:
                            self.cancel_deploy(frame=frame)
                            self._sleep(0.22)
                            return {
                                "direction": norm_dir,
                                "card_device": p_card,
                                "tile_logical_720p": (float(tile_x_720), float(tile_y_720)),
                                "tile_device": p_tile,
                                "diamond_detected": True,
                                "diamond_source": "wrong_operator_aborted",
                                "diamond_attempts": diamond_attempts,
                                "dir_start_device": p_tile,
                                "dir_end_device": p_tile,
                                "paused_toggled": paused_toggled,
                                "aborted": True,
                                "wrong_operator_detected": actual_op,
                            }
                    if hasattr(frame, "shape"):
                        fh, fw = int(frame.shape[0]), int(frame.shape[1])  # type: ignore[union-attr]
                    else:
                        fw, fh = int(frame.size[0]), int(frame.size[1])  # type: ignore[misc]
                    dir_start_720 = (
                        float(det.center_xy[0]) * 1280.0 / max(1, int(fw)),
                        float(det.center_xy[1]) * 720.0 / max(1, int(fh)),
                    )
                    diamond_detected = True
                    diamond_source = det.mode
                elif abort_if_diamond_missing:
                    self.cancel_deploy(frame=frame)
                    return {
                        "direction": norm_dir,
                        "card_device": p_card,
                        "tile_logical_720p": (float(tile_x_720), float(tile_y_720)),
                        "tile_device": p_tile,
                        "diamond_detected": False,
                        "diamond_source": "missing_aborted",
                        "diamond_attempts": diamond_attempts,
                        "dir_start_device": p_tile,
                        "dir_end_device": p_tile,
                        "paused_toggled": paused_toggled,
                        "aborted": True,
                    }

            safe_start_720, safe_end_720 = clamp_direction_swipe_720p(
                dir_start_720,
                norm_dir,
                distance_px=direction_distance_px,
            )
            p_dir_start, p_dir_end = self.swipe_logical(
                safe_start_720[0],
                safe_start_720[1],
                safe_end_720[0],
                safe_end_720[1],
                duration_ms=dir_duration_ms,
                steps=10,
                hold_end_ms=40,
            )
            if post_deploy_delay_ms > 0:
                self._sleep(post_deploy_delay_ms / 1000.0)
            return {
                "direction": norm_dir,
                "card_device": p_card,
                "tile_logical_720p": (float(tile_x_720), float(tile_y_720)),
                "tile_device": p_tile,
                "diamond_detected": diamond_detected,
                "diamond_source": diamond_source,
                "diamond_attempts": diamond_attempts,
                "dir_start_device": p_dir_start,
                "dir_end_device": p_dir_end,
                "paused_toggled": paused_toggled,
            }
        finally:
            if paused_toggled and resume_after_deploy:
                self.toggle_pause()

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

    def cancel_deploy(self, frame: Any | None = None) -> tuple[int, int]:
        """取消当前部署：若画面存在红色「× 点击取消」按钮则直击中心，否则点空白区。"""
        if frame is not None:
            with contextlib.suppress(Exception):
                from ark_core.perception.tile_map import (  # noqa: PLC0415
                    detect_deploy_cancel_button_720p,
                )

                red_btn = detect_deploy_cancel_button_720p(frame)
                if red_btn is not None:
                    return self.tap_logical(red_btn[0], red_btn[1])
        return self.tap_logical(*self.layout.cancel_point)
