"""纯 Python 动作执行通道（零 MAA 运行时依赖，路径 A）。

对接 `client.input.controller.ArknightsTouchController` 与 `core` 感知层
（`TilePosProjector` / `detect_deploy_diamond_center`），实现 `SingleStepChannel` 协议：
1. 禁止导入 `asst`、调用 `MaaCore.dll` 或 `SingleStepTask`；
2. 严禁触碰官方客户端包名 `com.hypergryph.arknights`；
3. 支持可选 `heartbeat_channel` 在开发过渡期兼容心跳帧采集。
"""

from __future__ import annotations

import logging
import numbers
from collections.abc import Callable
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

FORBIDDEN_OFFICIAL_PACKAGE = "com.hypergryph.arknights"


def assert_non_official_package(package_name: str | None) -> None:
    """安全防线：严禁指向官方客户端包名（含组件后缀、进程后缀与子包）。"""
    if package_name is None:
        return
    normalized = str(package_name).strip().lower()
    if not normalized:
        return
    base_pkg = normalized.split("/", 1)[0].split(":", 1)[0].strip()
    if base_pkg == FORBIDDEN_OFFICIAL_PACKAGE or base_pkg.startswith(
        f"{FORBIDDEN_OFFICIAL_PACKAGE}."
    ):
        raise ValueError(
            f"安全拦截：严禁触碰官方客户端 {FORBIDDEN_OFFICIAL_PACKAGE}"
        )


def _valid_pos_int(val: Any) -> int | None:
    """校验非 bool 正整数并返回 int。"""
    if (
        isinstance(val, numbers.Integral)
        and not isinstance(val, bool)
        and int(val) > 0
    ):
        return int(val)
    return None


def parse_resolution_value(val: Any) -> tuple[int, int] | None:
    """解析实例配置中的标准 `resolution` 字段（dict / `WxH` 字符串 / 二元序列）。"""
    if isinstance(val, dict):
        w = _valid_pos_int(val.get("width"))
        h = _valid_pos_int(val.get("height"))
        if w is not None and h is not None:
            return w, h
        return None
    if isinstance(val, str):
        norm = val.strip().lower().replace("×", "x").replace("*", "x")
        parts = [p.strip() for p in norm.split("x")]
        if (
            len(parts) == 2
            and parts[0].isascii()
            and parts[0].isdigit()
            and parts[1].isascii()
            and parts[1].isdigit()
        ):
            w, h = int(parts[0]), int(parts[1])
            if w > 0 and h > 0:
                return w, h
        return None
    if isinstance(val, (list, tuple)) and len(val) == 2:
        w = _valid_pos_int(val[0])
        h = _valid_pos_int(val[1])
        if w is not None and h is not None:
            return w, h
        return None
    return None


def extract_cfg_resolution(
    cfg_dict: dict[str, Any] | None,
) -> tuple[int, int] | None:
    """从 `driver._cfg` 提取设备宽高（优先成对宽/高字段，其次标准 `resolution`）。"""
    if not isinstance(cfg_dict, dict):
        return None
    w_cfg = _valid_pos_int(cfg_dict.get("device_width")) or _valid_pos_int(
        cfg_dict.get("screen_width")
    )
    h_cfg = _valid_pos_int(cfg_dict.get("device_height")) or _valid_pos_int(
        cfg_dict.get("screen_height")
    )
    if w_cfg is not None and h_cfg is not None:
        return w_cfg, h_cfg
    return parse_resolution_value(cfg_dict.get("resolution"))


def _extract_frame_wh(frame: Any) -> tuple[int, int] | None:
    """安全提取帧图像的 `(width, height)`（兼容 numpy.ndarray 与 PIL.Image）。"""
    if frame is None:
        return None
    if hasattr(frame, "shape"):
        shape = frame.shape
        if len(shape) >= 2 and int(shape[1]) > 0 and int(shape[0]) > 0:
            return int(shape[1]), int(shape[0])
        return None
    size = getattr(frame, "size", None)
    if isinstance(size, (tuple, list)) and len(size) >= 2:
        fw, fh = int(size[0]), int(size[1])
        if fw > 0 and fh > 0:
            return fw, fh
    return None


class _MaaDriverTouchAdapter:
    """将仅提供 `tap`/`swipe` 的驱动对象适配为轻量 `TouchBackend` 回退实现。"""

    def __init__(self, driver: Any) -> None:
        self._driver = driver

    @property
    def name(self) -> str:
        return "driver_adb_adapter"

    def is_available(self) -> bool:
        return hasattr(self._driver, "tap") and hasattr(self._driver, "swipe")

    def touch_down(self, contact: int, x: int, y: int) -> None:
        del contact, x, y

    def touch_move(self, contact: int, x: int, y: int) -> None:
        del contact, x, y

    def touch_up(self, contact: int) -> None:
        del contact

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        del hold_ms
        self._driver.tap(int(x), int(y))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        steps: int = 12,
        hold_end_ms: int = 30,
    ) -> None:
        del steps, hold_end_ms
        self._driver.swipe(
            int(x1), int(y1), int(x2), int(y2), duration_ms=int(duration_ms)
        )

    def key_press(self, android_keycode: int) -> None:
        if android_keycode == 4 and hasattr(self._driver, "key_back"):
            self._driver.key_back()


def _parse_location(location: Any) -> tuple[int, int] | None:
    """解析 `[col, row]` -> `(row, col)`。"""
    if not isinstance(location, (list, tuple)) or len(location) != 2:
        return None
    col, row = location[0], location[1]
    if isinstance(col, bool) or isinstance(row, bool):
        return None
    if not isinstance(col, numbers.Integral) or not isinstance(row, numbers.Integral):
        return None
    return int(row), int(col)


class PurePythonActionChannel:
    """零 MAA 依赖的纯 Python 动作下发通道（实现 `SingleStepChannel` 协议）。"""

    def __init__(
        self,
        stage_code: str,
        *,
        controller: Any | None = None,
        projector: Any | None = None,
        screencap_fn: Callable[[], Any] | None = None,
        driver: Any | None = None,
        touch_backend: Any | None = None,
        heartbeat_channel: Any | None = None,
        package_name: str | None = None,
        device_width: int | None = None,
        device_height: int | None = None,
        map_rows: int = 8,
        map_cols: int = 12,
        tile_pos_dirs: list[str] | tuple[str, ...] | None = None,
        require_diamond_detection: bool = True,
        use_pause_for_deploy: bool = True,
        has_multi_stages: bool = False,
    ) -> None:
        drv_cfg = getattr(driver, "_cfg", None) if driver is not None else None
        cfg_dict = drv_cfg if isinstance(drv_cfg, dict) else {}

        assert_non_official_package(package_name)
        assert_non_official_package(cfg_dict.get("package_name"))
        assert_non_official_package(cfg_dict.get("package"))

        resolved_dirs: list[str] = []
        if tile_pos_dirs:
            resolved_dirs.extend(str(d) for d in tile_pos_dirs if d)
        else:
            raw_dirs = cfg_dict.get("tile_pos_dirs")
            if isinstance(raw_dirs, (list, tuple)):
                resolved_dirs.extend(str(d) for d in raw_dirs if d)
            elif isinstance(raw_dirs, (str, Path)) and str(raw_dirs):
                resolved_dirs.append(str(raw_dirs))
            maa_dir = cfg_dict.get("maa_dir")
            if maa_dir:
                cand = Path(str(maa_dir)) / "resource" / "Arknights-Tile-Pos"
                if cand.is_dir():
                    resolved_dirs.append(str(cand))

        w_explicit = _valid_pos_int(device_width)
        h_explicit = _valid_pos_int(device_height)
        cfg_wh = extract_cfg_resolution(cfg_dict)
        if w_explicit is not None and h_explicit is not None:
            resolved_w, resolved_h = w_explicit, h_explicit
            self._resolution_explicit = True
        elif cfg_wh is not None:
            resolved_w, resolved_h = cfg_wh
            self._resolution_explicit = True
        else:
            ctrl_mapper = (
                getattr(controller, "mapper", None)
                if controller is not None
                else None
            )
            mw = _valid_pos_int(getattr(ctrl_mapper, "device_width", None))
            mh = _valid_pos_int(getattr(ctrl_mapper, "device_height", None))
            if mw is not None and mh is not None:
                resolved_w, resolved_h = mw, mh
                self._resolution_explicit = True
            else:
                resolved_w = w_explicit or 1920
                resolved_h = h_explicit or 1080
                self._resolution_explicit = False
        self._resolution_adapted: bool = False

        self._stage_code = str(stage_code)
        self._driver = driver
        self._heartbeat_channel = heartbeat_channel
        self._require_diamond_detection = bool(require_diamond_detection)
        self._use_pause_for_deploy = bool(use_pause_for_deploy)
        self._has_multi_stages = bool(has_multi_stages)
        self._device_width = int(resolved_w)
        self._device_height = int(resolved_h)
        self._map_rows = int(map_rows)
        self._map_cols = int(map_cols)
        self._tile_pos_dirs = resolved_dirs
        self._screencap_fn = screencap_fn or (
            getattr(driver, "screencap", None) if driver is not None else None
        )
        self._controller = controller
        self._external_controller = controller is not None
        self._touch_backend = touch_backend
        self._projector = projector
        self._paused_hint: bool = False

        self._context_hand: list[dict[str, Any]] = []
        self._context_deployed: list[dict[str, Any]] = []
        self._context_in_speedup: bool = False
        self.opens: int = 0

    def adapt_resolution_from_frame(self, frame: Any) -> bool:
        """若未显式指定或自适应，根据真实帧尺寸自适应设备宽高并同步 mapper（幂等）。"""
        if self._resolution_explicit or self._resolution_adapted:
            return False
        wh = _extract_frame_wh(frame)
        if wh is None:
            return False
        fw, fh = wh
        self._device_width = fw
        self._device_height = fh
        self._resolution_adapted = True
        if not self._external_controller and self._controller is not None:
            from client.input.controller import CoordinateMapper  # noqa: PLC0415

            self._controller.mapper = CoordinateMapper(
                logical_width=1280,
                logical_height=720,
                device_width=fw,
                device_height=fh,
            )
        return True

    def _adapt_resolution_from_frame(self, frame: Any) -> bool:
        return self.adapt_resolution_from_frame(frame)

    def _ensure_controller(self) -> Any:
        if self._controller is not None:
            return self._controller
        from client.input.controller import (  # noqa: PLC0415
            ArknightsTouchController,
            CoordinateMapper,
        )

        backend = self._touch_backend
        if backend is None:
            if self._driver is not None:
                backend = _MaaDriverTouchAdapter(self._driver)
            else:
                raise RuntimeError(
                    "PurePythonActionChannel 缺少 controller 或 touch_backend/driver"
                )
        mapper = CoordinateMapper(
            logical_width=1280,
            logical_height=720,
            device_width=self._device_width,
            device_height=self._device_height,
        )
        self._controller = ArknightsTouchController(backend, mapper=mapper)
        return self._controller

    def _ensure_projector(self) -> Any:
        if self._projector is not None:
            return self._projector
        from ark_core.perception.tile_map import (  # noqa: PLC0415
            BattleCameraModel,
            TilePosProjector,
            load_tile_pos_level,
        )

        if self._tile_pos_dirs:
            lvl = load_tile_pos_level(self._stage_code, self._tile_pos_dirs)
            if lvl is not None:
                self._projector = TilePosProjector(lvl, width=1280, height=720)
                return self._projector
        self._projector = BattleCameraModel.default_720p(
            rows=self._map_rows,
            cols=self._map_cols,
        )
        return self._projector

    def update_context(
        self,
        synth_state: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        """同步最新合成战场状态（手牌顺序/矩形、在场干员坐标、倍速态）。"""
        del history
        hand = synth_state.get("hand")
        self._context_hand = (
            [dict(h) for h in hand if isinstance(h, dict)]
            if isinstance(hand, list)
            else []
        )
        deployed = synth_state.get("deployed")
        self._context_deployed = (
            [dict(d) for d in deployed if isinstance(d, dict)]
            if isinstance(deployed, list)
            else []
        )
        if "in_speedup" in synth_state:
            self._context_in_speedup = bool(synth_state["in_speedup"])
        if "paused" in synth_state:
            self._paused_hint = bool(synth_state["paused"])

    def open_stage(self) -> int:
        """满足 `SingleStepChannel` 协议，无 MAA 任务链开链开销。"""
        if self.opens == 0:
            self.opens = 1
        return 1

    def _find_hand_slot_and_rect(
        self, op_name: str
    ) -> tuple[int | None, tuple[float, float] | None, int | None]:
        total = len(self._context_hand)
        for idx, item in enumerate(self._context_hand):
            if str(item.get("name") or "") != op_name:
                continue
            rect = item.get("rect")
            card_xy: tuple[float, float] | None = None
            if (
                isinstance(rect, (list, tuple))
                and len(rect) == 4
                and all(
                    isinstance(v, numbers.Real) and not isinstance(v, bool)
                    for v in rect
                )
            ):
                rx, ry, rw, rh = (
                    float(rect[0]),
                    float(rect[1]),
                    float(rect[2]),
                    float(rect[3]),
                )
                card_xy = (rx + rw * 0.5, ry + rh * 0.5)
            slot_idx = item.get("index")
            if isinstance(slot_idx, numbers.Integral) and not isinstance(
                slot_idx, bool
            ):
                return int(slot_idx), card_xy, total or None
            return idx, card_xy, total or None
        return None, None, total or None

    def _find_deployed_rc(self, op_name: str) -> tuple[int, int] | None:
        for item in self._context_deployed:
            if str(item.get("name") or "") != op_name:
                continue
            r, c = item.get("row"), item.get("col")
            if (
                not isinstance(r, bool)
                and not isinstance(c, bool)
                and isinstance(r, numbers.Integral)
                and isinstance(c, numbers.Integral)
            ):
                return int(r), int(c)
        return None

    def _project_tile_720p(
        self,
        projector: Any,
        row: int,
        col: int,
        *,
        side: bool = False,
    ) -> tuple[float, float]:
        if hasattr(projector, "scale_to_resolution"):
            proj720 = projector.scale_to_resolution(1280, 720)
        else:
            proj720 = projector
        if hasattr(proj720, "world_to_pixel"):
            return proj720.tile_to_pixel(
                row, col, side=side, calibrate_highland_drop=side
            )
        return proj720.tile_to_pixel(row, col)

    def _execute_deploy(self, act: dict[str, Any]) -> bool:
        op_name = str(act.get("name") or "")
        parsed = _parse_location(act.get("location"))
        if not op_name or parsed is None:
            return False
        row, col = parsed
        direction = act.get("direction")
        if direction is None or direction == "":
            return False

        slot_idx, card_xy, total_cards = self._find_hand_slot_and_rect(op_name)
        if slot_idx is None:
            # 允许测试或直接动作通过显式 slot_index 指定槽位
            raw_slot = act.get("slot_index")
            if isinstance(raw_slot, numbers.Integral) and not isinstance(
                raw_slot, bool
            ):
                slot_idx = int(raw_slot)
            else:
                _LOG.warning("PurePythonActionChannel: 手牌中未找到干员 %r", op_name)
                return False

        ctrl = self._ensure_controller()
        proj = self._ensure_projector()
        cap_fn: Callable[[], Any] | None = None
        if self._screencap_fn is not None:

            def _wrapped_capture() -> Any:
                assert self._screencap_fn is not None
                frame = self._screencap_fn()
                self._adapt_resolution_from_frame(frame)
                return frame

            cap_fn = _wrapped_capture

        res = ctrl.deploy_operator_pure(
            slot_idx,
            row,
            col,
            direction,
            proj,
            capture_fn=cap_fn,
            total_hand_cards=total_cards,
            card_xy_720p=card_xy,
            use_pause=self._use_pause_for_deploy,
            already_paused=self._paused_hint,
            resume_after_deploy=True,
            abort_if_diamond_missing=bool(
                cap_fn is not None and self._require_diamond_detection
            ),
        )
        if res.get("aborted"):
            return False
        self._context_deployed.append(
            {"name": op_name, "row": row, "col": col, "direction": str(direction)}
        )
        self._context_hand = [
            h for h in self._context_hand if str(h.get("name") or "") != op_name
        ]
        return True

    def _execute_skill_or_retreat(
        self, act: dict[str, Any], *, is_retreat: bool
    ) -> bool:
        op_name = str(act.get("name") or "")
        parsed = _parse_location(act.get("location"))
        if parsed is None and op_name:
            parsed = self._find_deployed_rc(op_name)
        if parsed is None:
            return False
        row, col = parsed
        ctrl = self._ensure_controller()
        proj = self._ensure_projector()
        tile_xy = self._project_tile_720p(proj, row, col, side=False)
        if hasattr(proj, "skill_button_pixel") and hasattr(
            proj, "retreat_button_pixel"
        ):
            proj720 = (
                proj.scale_to_resolution(1280, 720)
                if hasattr(proj, "scale_to_resolution")
                else proj
            )
            has_multi = bool(act.get("has_multi_stages", self._has_multi_stages))
            btn_xy = (
                proj720.retreat_button_pixel(has_multi_stages=has_multi)
                if is_retreat
                else proj720.skill_button_pixel(has_multi_stages=has_multi)
            )
            ctrl.tap_logical(tile_xy[0], tile_xy[1])
            sleep_fn = getattr(ctrl, "_sleep", None)
            if callable(sleep_fn):
                sleep_fn(0.08)
            ctrl.tap_logical(btn_xy[0], btn_xy[1])
            if is_retreat and op_name:
                self._context_deployed = [
                    d
                    for d in self._context_deployed
                    if str(d.get("name") or "") != op_name
                ]
            return True

        if is_retreat:
            ctrl.retreat_operator(tile_xy)
            if op_name:
                self._context_deployed = [
                    d
                    for d in self._context_deployed
                    if str(d.get("name") or "") != op_name
                ]
        else:
            ctrl.activate_skill(tile_xy)
        return True

    def push_actions(self, actions: list[dict[str, Any]]) -> bool:
        """执行纯 Python 动作列表，返回是否全部成功。"""
        if not actions:
            return True
        if self.opens == 0:
            self.opens = 1

        if len(actions) == 1 and str(actions[0].get("type") or "") == "Output":
            if self._heartbeat_channel is not None:
                return bool(self._heartbeat_channel.push_actions(actions))
            return True

        for act in actions:
            atype = str(act.get("type") or "")
            if (
                atype in ("Deploy", "Skill", "Retreat", "SpeedUp")
                and not self._resolution_explicit
                and not self._resolution_adapted
                and self._screencap_fn is not None
            ):
                try:
                    probe_frame = self._screencap_fn()
                except Exception as exc:
                    _LOG.warning(
                        "PurePythonActionChannel: 首拍探针截屏失败，跳过自适应 (%s)",
                        exc,
                    )
                    probe_frame = None
                if probe_frame is not None:
                    self._adapt_resolution_from_frame(probe_frame)
            if atype == "Output":
                if (
                    self._heartbeat_channel is not None
                    and not self._heartbeat_channel.push_actions([act])
                ):
                    return False
            elif atype == "Deploy":
                if not self._execute_deploy(act):
                    return False
            elif atype == "Skill":
                if not self._execute_skill_or_retreat(act, is_retreat=False):
                    return False
            elif atype == "Retreat":
                if not self._execute_skill_or_retreat(act, is_retreat=True):
                    return False
            elif atype == "SpeedUp":
                ctrl = self._ensure_controller()
                ctrl.toggle_speed()
                self._context_in_speedup = not self._context_in_speedup
            else:
                _LOG.warning("PurePythonActionChannel: 不支持的动作类型 %r", atype)
                return False
        return True
