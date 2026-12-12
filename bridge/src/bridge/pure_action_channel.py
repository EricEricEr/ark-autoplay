"""纯 Python 动作执行通道（零 MAA 运行时依赖，路径 A）。

对接 `client.input.controller.ArknightsTouchController` 与 `core` 感知层
（`TilePosProjector` / `detect_deploy_diamond_center`），实现 `SingleStepChannel` 协议：
1. 禁止导入 `asst`、调用 `MaaCore.dll` 或 `SingleStepTask`；
2. 严禁触碰官方客户端包名 `com.hypergryph.arknights`；
3. 支持常规干员及 `v9` 关卡道具卡 / 召唤物卡 / 场地预置机关全套动作（含混排手牌对齐、
   免朝向瞬发道具免菱形直投、多同名箱子按坐标精确撤回）。
"""

from __future__ import annotations

import contextlib
import logging
import numbers
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ark_core.protocol.action_cooldown import (
    ActionCooldownGate,
    extract_action_cooldown_key,
)

from bridge.battle_state import (
    DIRECTIONAL_TOKEN_IDS,
    FREE_SLOT_BEHAVIORS,
    FREE_SLOT_TOKEN_IDS,
    INSTANT_CONSUME_TOKEN_IDS,
    NON_FACING_SUMMON_TOKEN_IDS,
    NON_RETREATABLE_TOKEN_IDS,
    WATER_PLATFORM_TOKEN_IDS,
)
from bridge.battle_state import (
    derive_non_facing_token_ids as derive_non_facing_token_ids,
)

_LOG = logging.getLogger(__name__)

FORBIDDEN_OFFICIAL_PACKAGE = "com.hypergryph.arknights"

_DEPLOY_ACTION_TYPES = ("Deploy", "DeployToken", "DeploySummon")
_SKILL_ACTION_TYPES = ("Skill", "SkillDevice", "SkillSummon")
_RETREAT_ACTION_TYPES = ("Retreat", "RetreatToken", "RetreatSummon")
_TOUCH_ACTION_TYPES = (
    *_DEPLOY_ACTION_TYPES,
    *_SKILL_ACTION_TYPES,
    *_RETREAT_ACTION_TYPES,
    "SpeedUp",
)

_NON_FACING_SUMMON_TOKEN_IDS: frozenset[str] = NON_FACING_SUMMON_TOKEN_IDS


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
        raise ValueError(f"安全拦截：严禁触碰官方客户端 {FORBIDDEN_OFFICIAL_PACKAGE}")


def _valid_real(val: Any) -> float | None:
    if isinstance(val, numbers.Real) and not isinstance(val, bool):
        return float(val)
    return None


def _valid_pos_int(val: Any) -> int | None:
    """校验非 bool 正整数并返回 int。"""
    if isinstance(val, numbers.Integral) and not isinstance(val, bool) and int(val) > 0:
        return int(val)
    return None


def _valid_int(val: Any) -> int | None:
    if isinstance(val, numbers.Integral) and not isinstance(val, bool):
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


def _parse_action_coords(act: dict[str, Any]) -> tuple[int, int] | None:
    """从动作的 `location=[col, row]` 或显式整数 `row`/`col` 解析 `(row, col)`。"""
    parsed = _parse_location(act.get("location"))
    if parsed is not None:
        return parsed
    r = _valid_int(act.get("row"))
    c = _valid_int(act.get("col"))
    if r is not None and c is not None:
        return r, c
    return None


def _card_has_positive_stock(card: dict[str, Any], keys: tuple[str, ...]) -> bool:
    for k in keys:
        val = _valid_int(card.get(k))
        if val is not None:
            return val > 0
    return True


def _card_match_keys(card: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for k in (
        "id",
        "token_id",
        "card_key",
        "key",
        "name",
        "supply_id",
        "manual_id",
        "runtime_id",
    ):
        v = card.get(k)
        if v is not None and str(v).strip():
            out.add(str(v).strip())
    return out


HAND_BAR_RIGHT_X_720P: float = 1280.0
HAND_BAR_TOP_Y_720P: int = 598
HAND_BAR_HEIGHT_720P: int = 118
HAND_CARD_FIXED_STEP_720P: float = 178.0 / 1.5
"""2.7.91 实测 <=10 卡固定单卡水平步长（1080p 精确 178.0 px -> 720p 118.6667 px）。"""
HAND_DEFAULT_MAX_VISIBLE_SLOTS: int = 12


def compute_hand_slot_step_720p(
    total_cards: int,
    *,
    max_visible_slots: int = HAND_DEFAULT_MAX_VISIBLE_SLOTS,
) -> float:
    """计算 720p 底部手牌栏单卡水平步长（像素）。

    - ``1 <= eff_vis <= 10``：使用固定步长 ``178.0 / 1.5 = 118.6667 px``
      （若 ``max_visible_slots`` 显式小于 10 且超出屏幕宽则按视口上限收敛）；
    - ``11 <= eff_vis <= max_visible_slots``（如 ``1-11`` 11/12 卡满屏）：
      按 ``1280.0 / eff_vis`` 等分视口（11 卡 ``116.36 px``，12 卡 ``106.67 px``）；
    - ``total_cards > max_visible_slots``：锁死在最小单卡步长，
      绝不假无限压缩，超出左屏界的槽位通过 ScrollRect 右拖左滚取卡。
    """
    n_tot = max(1, int(total_cards))
    max_vis = max(1, int(max_visible_slots))
    eff_vis = min(n_tot, max_vis)
    if eff_vis <= 10:
        if eff_vis * HAND_CARD_FIXED_STEP_720P > HAND_BAR_RIGHT_X_720P + 1e-6:
            return HAND_BAR_RIGHT_X_720P / float(eff_vis)
        return HAND_CARD_FIXED_STEP_720P
    return HAND_BAR_RIGHT_X_720P / float(eff_vis)


def compute_hand_slot_center_720p(
    slot_idx: int,
    total_cards: int,
    *,
    scroll_offset_720p: float = 0.0,
    max_visible_slots: int = HAND_DEFAULT_MAX_VISIBLE_SLOTS,
) -> tuple[float, float]:
    """计算右起第 ``slot_idx`` 槽在滚动偏移下的未钳位 720p 中心 ``(cx, cy)``。"""
    idx = max(0, int(slot_idx))
    step = compute_hand_slot_step_720p(total_cards, max_visible_slots=max_visible_slots)
    cx = HAND_BAR_RIGHT_X_720P - (idx + 0.5) * step + float(scroll_offset_720p)
    cy = float(HAND_BAR_TOP_Y_720P) + 0.5 * float(HAND_BAR_HEIGHT_720P)
    return (float(cx), float(cy))


def compute_hand_slot_rect_720p(
    slot_idx: int,
    total_cards: int,
    *,
    scroll_offset_720p: float = 0.0,
    max_visible_slots: int = HAND_DEFAULT_MAX_VISIBLE_SLOTS,
    clamp_to_screen: bool = True,
) -> tuple[int, int, int, int]:
    """计算明日方舟 720p 底部手牌栏从右向左第 ``slot_idx`` 槽的像素框 ``(x, y, w, h)``。

    - 当 ``clamp_to_screen=True`` 时返回屏幕可见裁剪框；若该槽完全位于左/右滚动视口外，
      返回 ``w == 0`` 以明确指示需先滚动手牌栏；
    - 当 ``clamp_to_screen=False`` 时返回含负坐标的原始物理框。
    """
    idx = max(0, int(slot_idx))
    step = compute_hand_slot_step_720p(total_cards, max_visible_slots=max_visible_slots)
    raw_x1 = HAND_BAR_RIGHT_X_720P - (idx + 1) * step + float(scroll_offset_720p)
    raw_x2 = raw_x1 + step
    if not clamp_to_screen:
        return (
            int(round(raw_x1)),
            HAND_BAR_TOP_Y_720P,
            max(1, int(round(step))),
            HAND_BAR_HEIGHT_720P,
        )
    if raw_x2 <= 0.5:
        return (0, HAND_BAR_TOP_Y_720P, 0, HAND_BAR_HEIGHT_720P)
    if raw_x1 >= HAND_BAR_RIGHT_X_720P - 0.5:
        return (
            int(HAND_BAR_RIGHT_X_720P),
            HAND_BAR_TOP_Y_720P,
            0,
            HAND_BAR_HEIGHT_720P,
        )
    x1 = max(0, int(round(raw_x1)))
    x2 = min(int(HAND_BAR_RIGHT_X_720P), int(round(raw_x2)))
    return (x1, HAND_BAR_TOP_Y_720P, max(1, x2 - x1), HAND_BAR_HEIGHT_720P)


def _extract_rect_center(rect: Any) -> tuple[float, float] | None:
    if (
        isinstance(rect, (list, tuple))
        and len(rect) == 4
        and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in rect)
    ):
        rx, ry, rw, rh = (
            float(rect[0]),
            float(rect[1]),
            float(rect[2]),
            float(rect[3]),
        )
        return (rx + rw * 0.5, ry + rh * 0.5)
    return None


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
        hand_max_visible_slots: int = HAND_DEFAULT_MAX_VISIBLE_SLOTS,
        enable_hand_scroll: bool = True,
        reset_hand_scroll_after_deploy: bool = True,
        hand_scroll_min_visible_width_720p: float = 52.0,
        cooldown_gate: ActionCooldownGate | None = None,
        enable_action_cooldown: bool = True,
        defer_cooldown_record: bool = False,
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
                getattr(controller, "mapper", None) if controller is not None else None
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
        self._context_stage_tokens: list[dict[str, Any]] = []
        self._context_deployed_tokens: list[dict[str, Any]] = []
        self._context_summon_cards: list[dict[str, Any]] = []
        self._context_deployed_summons: list[dict[str, Any]] = []
        self._context_stage_devices: list[dict[str, Any]] = []
        self._context_in_speedup: bool = False
        self._hand_max_visible_slots: int = max(1, int(hand_max_visible_slots))
        self._enable_hand_scroll: bool = bool(enable_hand_scroll)
        self._reset_hand_scroll_after_deploy: bool = bool(
            reset_hand_scroll_after_deploy
        )
        self._hand_scroll_min_visible_w: float = max(
            16.0, float(hand_scroll_min_visible_width_720p)
        )
        self._hand_scroll_offset_720p: float = 0.0
        self.hand_scroll_events: int = 0
        self.opens: int = 0
        self._hand_bar_recognizer: Any | None = None
        self.panel_identity_swaps: list[dict[str, Any]] = []
        self.last_deploy_reject_reason: str | None = None
        self.last_deploy_reject_tile: tuple[int, int] | None = None
        self._cooldown_gate: ActionCooldownGate | None = (
            cooldown_gate
            if cooldown_gate is not None
            else (ActionCooldownGate() if enable_action_cooldown else None)
        )
        self._defer_cooldown_record: bool = bool(defer_cooldown_record)
        self._context_costs: float | None = None
        self._context_remaining_slots: int | None = None
        self._context_blocked_tiles: set[tuple[int, int]] = set()
        self._context_occupied_tiles: set[tuple[int, int]] = set()
        self.last_action_execution: dict[str, Any] | None = None
        self.action_execution_records: list[dict[str, Any]] = []

    @property
    def cooldown_gate(self) -> ActionCooldownGate | None:
        """当前通道绑定的执行层冷却节流门控。"""
        return self._cooldown_gate

    def set_cooldown_gate(
        self,
        cooldown_gate: ActionCooldownGate | None,
        *,
        defer_cooldown_record: bool | None = None,
    ) -> None:
        """绑定或替换冷却节流门控（可选切换是否由外层循环延迟确认记账）。"""
        self._cooldown_gate = cooldown_gate
        if defer_cooldown_record is not None:
            self._defer_cooldown_record = bool(defer_cooldown_record)

    def _record_execution_evidence(self, record: dict[str, Any]) -> dict[str, Any]:
        snap = dict(record)
        self.last_action_execution = snap
        self.action_execution_records.append(snap)
        if len(self.action_execution_records) > 2000:
            self.action_execution_records = self.action_execution_records[-2000:]
        return snap

    def attach_hand_bar_recognizer(self, recognizer: Any | None) -> None:
        """挂载运行期视觉手牌识别器，启用同费干员部署面板实名核验与无损自纠。"""
        self._hand_bar_recognizer = recognizer

    @property
    def hand_scroll_offset_720p(self) -> float:
        """当前底部手牌 ScrollRect 向右滚动的 720p 偏移（``0.0`` 为默认右端）。"""
        return self._hand_scroll_offset_720p

    def scroll_hand_bar_720p(
        self,
        target_offset_720p: float,
        *,
        total_cards: int,
    ) -> float:
        """在底部手牌栏执行水平拖拽滚动，使 ScrollRect 到达 ``target_offset_720p``。"""
        step = compute_hand_slot_step_720p(
            total_cards, max_visible_slots=self._hand_max_visible_slots
        )
        max_scroll = max(
            0.0, float(max(1, int(total_cards))) * step - HAND_BAR_RIGHT_X_720P
        )
        clamped_target = max(0.0, min(max_scroll, float(target_offset_720p)))
        delta = clamped_target - self._hand_scroll_offset_720p
        if abs(delta) < 4.0:
            return self._hand_scroll_offset_720p

        ctrl = self._ensure_controller()
        cy = float(HAND_BAR_TOP_Y_720P) + 0.5 * float(HAND_BAR_HEIGHT_720P)
        remaining = delta
        while abs(remaining) >= 4.0:
            chunk = max(-860.0, min(860.0, remaining))
            if chunk > 0.0:
                # 向右拖动：将左侧隐藏的低费卡向右拉入可见区
                x_start = 180.0
                x_end = min(1100.0, x_start + chunk)
                actual = x_end - x_start
            else:
                # 向左拖动：复位回右侧高费默认端
                x_start = 1080.0
                x_end = max(160.0, x_start + chunk)
                actual = x_end - x_start
            ctrl.swipe_logical(
                x_start,
                cy,
                x_end,
                cy,
                duration_ms=220,
                steps=14,
                hold_end_ms=60,
            )
            sleep_fn = getattr(ctrl, "_sleep", None)
            if callable(sleep_fn):
                sleep_fn(0.08)
            self._hand_scroll_offset_720p = max(
                0.0, min(max_scroll, self._hand_scroll_offset_720p + actual)
            )
            self.hand_scroll_events += 1
            if abs(actual) < 1e-3:
                break
            remaining = clamped_target - self._hand_scroll_offset_720p
        return self._hand_scroll_offset_720p

    def reset_hand_scroll(self, *, total_cards: int | None = None) -> float:
        """将底部手牌栏向左滑回默认右端原点（``offset == 0.0``）。"""
        if self._hand_scroll_offset_720p <= 1e-3:
            self._hand_scroll_offset_720p = 0.0
            return 0.0
        est_cards = max(
            int(total_cards or 0),
            len(self._build_merged_visible_hand()),
            self._hand_max_visible_slots + 2,
        )
        self.scroll_hand_bar_720p(0.0, total_cards=est_cards)
        self._hand_scroll_offset_720p = 0.0
        return 0.0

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

    def compute_offscreen_tiles(self) -> set[tuple[int, int]]:
        """预先计算 720p 主视口之外的 ``(col, row)`` 地形格集合。"""
        offscreen: set[tuple[int, int]] = set()
        try:
            proj = self._ensure_projector()
        except Exception:  # noqa: BLE001
            return offscreen
        lvl = getattr(proj, "level", None)
        raw_rows = getattr(lvl, "rows", getattr(proj, "rows", self._map_rows))
        raw_cols = getattr(lvl, "cols", getattr(proj, "cols", self._map_cols))
        n_rows = int(raw_rows or self._map_rows)
        n_cols = int(raw_cols or self._map_cols)
        for r in range(max(0, n_rows)):
            for c in range(max(0, n_cols)):
                try:
                    tx_chk, ty_chk = proj.tile_to_pixel(r, c, side=False)
                except Exception:  # noqa: BLE001
                    continue
                if (
                    float(tx_chk) < 16.0
                    or float(tx_chk) > 1264.0
                    or float(ty_chk) < 16.0
                    or float(ty_chk) > 612.0
                ):
                    offscreen.add((int(c), int(r)))
        return offscreen

    def update_context(
        self,
        synth_state: dict[str, Any],
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        """同步最新合成战场状态（含混排虚拟道具/召唤卡、在场实体坐标与倍速态）。"""
        del history

        def _copy_dicts(key: str) -> list[dict[str, Any]]:
            val = synth_state.get(key)
            if isinstance(val, list):
                return [dict(item) for item in val if isinstance(item, dict)]
            return []

        self._context_hand = _copy_dicts("hand")
        self._context_deployed = _copy_dicts("deployed")
        self._context_stage_tokens = _copy_dicts("stage_tokens")
        self._context_deployed_tokens = _copy_dicts("deployed_tokens")
        self._context_summon_cards = _copy_dicts("summon_cards")
        self._context_deployed_summons = _copy_dicts("deployed_summons")
        self._context_stage_devices = _copy_dicts("stage_devices")
        if "in_speedup" in synth_state:
            self._context_in_speedup = bool(synth_state["in_speedup"])
        if "paused" in synth_state:
            self._paused_hint = bool(synth_state["paused"])
        self._context_costs = _valid_real(synth_state.get("costs"))
        self._context_remaining_slots = _valid_int(synth_state.get("remaining_slots"))
        blocked_set: set[tuple[int, int]] = set()
        raw_blocked = synth_state.get("blocked_tiles")
        if isinstance(raw_blocked, (list, tuple)):
            for item in raw_blocked:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    bc = _valid_int(item[0])
                    br = _valid_int(item[1])
                    if bc is not None and br is not None:
                        blocked_set.add((bc, br))
        self._context_blocked_tiles = blocked_set
        occupied_set: set[tuple[int, int]] = set()
        for pool in (
            self._context_deployed,
            self._context_deployed_tokens,
            self._context_deployed_summons,
        ):
            for ent in pool:
                er = _valid_int(ent.get("row"))
                ec = _valid_int(ent.get("col"))
                if er is not None and ec is not None:
                    occupied_set.add((er, ec))
        self._context_occupied_tiles = occupied_set

    def open_stage(self) -> int:
        """满足 `SingleStepChannel` 协议，无 MAA 任务链开链开销。"""
        if self.opens == 0:
            self.opens = 1
        return 1

    def _build_merged_visible_hand(self) -> list[tuple[str, dict[str, Any]]]:
        """构造合并排序后的完整可见手牌序列 `[(source_kind, card_dict), ...]`。

        - 当手牌栏同时存在常规干员卡与库存 > 0 的关卡道具卡 / 召唤物卡时，合并去重；
        - 若全带 `rect`，按像素框中心 X 从右向左（第 0 槽最右）排定真实物理序；
        - 若带显式 `slot_index` / `index`，锚定指定槽位并顺延其余卡片防挤位。
        """
        hand_keys: set[str] = set()
        for h in self._context_hand:
            hand_keys.update(_card_match_keys(h))

        virtual_cards: list[tuple[str, dict[str, Any]]] = []
        seen_virtual: set[str] = set()
        for tok in self._context_stage_tokens:
            if not _card_has_positive_stock(tok, ("count", "stock")):
                continue
            keys = _card_match_keys(tok)
            if keys & hand_keys or keys & seen_virtual:
                continue
            seen_virtual.update(keys)
            virtual_cards.append(("stage_token", tok))

        for sc in self._context_summon_cards:
            if not _card_has_positive_stock(sc, ("stock", "count")):
                continue
            keys = _card_match_keys(sc)
            if keys & hand_keys or keys & seen_virtual:
                continue
            seen_virtual.update(keys)
            virtual_cards.append(("summon_card", sc))

        raw_merged: list[tuple[str, dict[str, Any]]] = [
            *virtual_cards,
            *[("hand", h) for h in self._context_hand],
        ]
        if len(raw_merged) <= 1:
            return raw_merged

        # 1. 若所有可见卡均携带观测像素框 rect，按中心 X 降序（右->左）严格排序
        centers = [_extract_rect_center(c.get("rect")) for _, c in raw_merged]
        if all(ct is not None for ct in centers):
            paired = list(zip(centers, range(len(raw_merged)), raw_merged, strict=True))
            paired.sort(key=lambda item: (-float(item[0][0]), item[1]))  # type: ignore[index]
            return [item[2] for item in paired]

        # 2. 若没有任何额外虚拟卡合并进来，保持原有 _context_hand 行为
        has_any_slot = any(
            _valid_int(c.get("slot_index")) is not None
            or _valid_int(c.get("index")) is not None
            for _, c in raw_merged
        )
        if not virtual_cards and not has_any_slot:
            return raw_merged

        # 3. 存在显式 slot_index（最高优先级）或 index 时，锚定指定槽位并顺延其余卡片
        total = len(raw_merged)
        anchored: dict[int, tuple[str, dict[str, Any]]] = {}
        deferred_index: list[tuple[int, tuple[str, dict[str, Any]]]] = []
        floating: list[tuple[str, dict[str, Any]]] = []

        for src_kind, card in raw_merged:
            si = _valid_int(card.get("slot_index"))
            idx_legacy = _valid_int(card.get("index"))
            if si is not None and 0 <= si < total and si not in anchored:
                anchored[si] = (src_kind, card)
            elif (
                not virtual_cards
                and idx_legacy is not None
                and 0 <= idx_legacy < total
                and idx_legacy not in anchored
            ):
                anchored[idx_legacy] = (src_kind, card)
            elif idx_legacy is not None and idx_legacy >= 0:
                deferred_index.append((idx_legacy, (src_kind, card)))
            else:
                floating.append((src_kind, card))

        # 若无虚拟卡占用槽位，或 deferred_index 目标槽位尚空且无前序虚拟卡冲突，按序填入
        if not anchored and not floating and deferred_index:
            deferred_index.sort(key=lambda item: item[0])
            return [item[1] for item in deferred_index]

        rem_pool = [*floating, *[item[1] for item in deferred_index]]
        rem_iter = iter(rem_pool)
        ordered: list[tuple[str, dict[str, Any]]] = []
        for pos in range(total):
            if pos in anchored:
                ordered.append(anchored[pos])
            else:
                ordered.append(next(rem_iter))
        return ordered

    def _find_hand_slot_and_rect_with_meta(
        self,
        op_name: str,
        *,
        action: dict[str, Any] | None = None,
    ) -> tuple[
        int | None,
        tuple[float, float] | None,
        int | None,
        str | None,
        dict[str, Any] | None,
    ]:
        merged = self._build_merged_visible_hand()
        total = len(merged)
        query_keys: list[str] = []
        if action is not None:
            for k in ("id", "token_id", "card_key", "name"):
                v = action.get(k)
                if (
                    v is not None
                    and str(v).strip()
                    and str(v).strip() not in query_keys
                ):
                    query_keys.append(str(v).strip())
        if op_name and op_name not in query_keys:
            query_keys.append(op_name)

        has_virtual_mix = any(src_k != "hand" for src_k, _ in merged)
        for merged_idx, (src_kind, item) in enumerate(merged):
            item_keys = _card_match_keys(item)
            if not any(qk in item_keys for qk in query_keys):
                continue
            card_xy = _extract_rect_center(item.get("rect"))
            explicit_si = _valid_int(item.get("slot_index"))
            legacy_idx = _valid_int(item.get("index"))
            if explicit_si is not None:
                if total >= 2 and card_xy is None and not (0 <= explicit_si < total):
                    _LOG.warning(
                        "PurePythonActionChannel: 无框槽位越界 %s slot=%d/%d，"
                        "回退压缩序 merged_idx=%d",
                        op_name,
                        explicit_si,
                        total,
                        merged_idx,
                    )
                    resolved_slot = merged_idx
                else:
                    resolved_slot = explicit_si
            elif not has_virtual_mix and legacy_idx is not None:
                if total >= 2 and card_xy is None and not (0 <= legacy_idx < total):
                    resolved_slot = merged_idx
                else:
                    resolved_slot = legacy_idx
            else:
                resolved_slot = merged_idx
            return resolved_slot, card_xy, total or None, src_kind, item

        return None, None, total or None, None, None

    def _find_hand_slot_and_rect(
        self,
        op_name: str,
        *,
        action: dict[str, Any] | None = None,
    ) -> tuple[int | None, tuple[float, float] | None, int | None]:
        """在合并排序后的完整可见手牌序列中定位目标卡槽位号、真实像素框中心与总卡数。"""
        slot_idx, card_xy, total, _, _ = self._find_hand_slot_and_rect_with_meta(
            op_name, action=action
        )
        return slot_idx, card_xy, total

    def _find_deployed_rc(
        self,
        op_name: str,
        *,
        action: dict[str, Any] | None = None,
    ) -> tuple[int, int] | None:
        query_keys: list[str] = []
        if action is not None:
            for k in (
                "runtime_id",
                "supply_id",
                "manual_id",
                "id",
                "token_id",
                "card_key",
                "name",
            ):
                v = action.get(k)
                if (
                    v is not None
                    and str(v).strip()
                    and str(v).strip() not in query_keys
                ):
                    query_keys.append(str(v).strip())
        if op_name and op_name not in query_keys:
            query_keys.append(op_name)

        pools = (
            self._context_deployed,
            self._context_deployed_tokens,
            self._context_deployed_summons,
            self._context_stage_devices,
        )
        for pool in pools:
            for item in pool:
                if not any(qk in _card_match_keys(item) for qk in query_keys):
                    continue
                r, c = _valid_int(item.get("row")), _valid_int(item.get("col"))
                if r is not None and c is not None:
                    return r, c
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

    @staticmethod
    def _resolve_deploy_choose_facing(
        act: dict[str, Any],
        src_kind: str | None,
        matched_card: dict[str, Any] | None,
    ) -> tuple[bool, bool]:
        """返回 `(is_valid, choose_facing)`。

        - 免朝向瞬发道具（`choose_facing=False`、免朝向 `v9_kind` 或空方向）
          返回 `(True, False)`；
        - 常规干员若未设 `choose_facing=False` 且缺 `direction`，返回 `(False, True)`。
        """
        atype = str(act.get("type") or "")
        v9_kind = str(act.get("v9_kind") or "").strip().lower()
        eid = str(
            act.get("token_id")
            or act.get("id")
            or (matched_card or {}).get("token_id")
            or (matched_card or {}).get("id")
            or ""
        ).strip()
        beh = (
            str(act.get("behavior") or (matched_card or {}).get("behavior") or "")
            .strip()
            .lower()
        )
        name_low = str(act.get("name") or "").strip().lower()
        direction = act.get("direction")
        dir_empty = direction is None or str(direction).strip().upper() in ("", "NONE")

        if "choose_facing" in act and act["choose_facing"] is not None:
            cf_act = bool(act["choose_facing"])
            if not cf_act:
                return True, False
            if dir_empty:
                return False, True
            return True, True

        is_token_like = (
            atype == "DeployToken"
            or v9_kind in ("token", "stage_token")
            or src_kind == "stage_token"
            or eid in FREE_SLOT_TOKEN_IDS
            or eid.startswith("trap_")
            or beh in FREE_SLOT_BEHAVIORS
            or name_low in ("roadblock", "障碍物")
        )
        is_summon_like = (
            atype == "DeploySummon" or v9_kind == "summon" or src_kind == "summon_card"
        )

        if (
            matched_card is not None
            and "choose_facing" in matched_card
            and matched_card["choose_facing"] is not None
        ):
            cf_card = bool(matched_card["choose_facing"])
            if not cf_card:
                return True, False
            if dir_empty:
                return (True, False) if is_token_like else (False, True)
            return True, True

        if is_token_like:
            if dir_empty:
                return True, False
            return True, (eid in DIRECTIONAL_TOKEN_IDS)

        if is_summon_like:
            if dir_empty:
                return True, False
            if eid in _NON_FACING_SUMMON_TOKEN_IDS:
                return True, False
            return True, True

        if dir_empty:
            return False, True
        return True, True

    def _execute_deploy(self, act: dict[str, Any]) -> bool:
        atype = str(act.get("type") or "Deploy")
        op_name = str(
            act.get("name")
            or act.get("token_id")
            or act.get("card_key")
            or act.get("id")
            or ""
        )
        parsed = _parse_action_coords(act)
        pre_costs = self._context_costs
        rem_slots = self._context_remaining_slots
        _, cd_slot_key, cd_cell_idx, cd_is_virtual = extract_action_cooldown_key(act)
        if not cd_slot_key and op_name:
            cd_slot_key = op_name
        if not op_name or parsed is None:
            self._record_execution_evidence(
                {
                    "action_type": atype,
                    "operator_name": op_name,
                    "slot_key": cd_slot_key,
                    "location": None,
                    "success": False,
                    "is_virtual_slot": cd_is_virtual,
                    "pre_action_costs": pre_costs,
                    "post_action_costs": pre_costs,
                    "blocked_by_cost_or_limit": False,
                    "diamond_detect_reason": "invalid_deploy_args",
                    "touch_dispatched": False,
                    "touch_error": None,
                    "action_cooldown_suppressed": False,
                    "remaining_slots": rem_slots,
                }
            )
            return False
        row, col = parsed
        loc_list = [int(col), int(row)]

        slot_idx, card_xy, total_cards, src_kind, matched_card = (
            self._find_hand_slot_and_rect_with_meta(op_name, action=act)
        )
        is_virtual = cd_is_virtual or src_kind in ("stage_token", "summon_card")
        if cd_cell_idx is None:
            cd_cell_idx = (int(row), int(col))

        exp_cost = _valid_real(act.get("cost"))
        if exp_cost is None and matched_card is not None:
            exp_cost = _valid_real(matched_card.get("cost"))
        eff_slot_cost = _valid_int(act.get("slot_cost"))
        if eff_slot_cost is None and matched_card is not None:
            eff_slot_cost = _valid_int(matched_card.get("slot_cost"))
        if eff_slot_cost is None:
            eff_slot_cost = 0 if is_virtual else 1
        cost_blocked = (
            pre_costs is not None
            and exp_cost is not None
            and pre_costs + 1e-6 < exp_cost
        )
        limit_blocked = (
            eff_slot_cost >= 1 and rem_slots is not None and rem_slots <= 0
        )
        pre_blocked = bool(cost_blocked or limit_blocked)

        if self._cooldown_gate is not None and self._cooldown_gate.is_suppressed(
            atype,
            cd_slot_key,
            cell_idx=cd_cell_idx,
            is_virtual_slot=is_virtual,
            in_speedup=self._context_in_speedup,
        ):
            self.last_deploy_reject_reason = "action_cooldown_suppressed"
            self.last_deploy_reject_tile = (int(col), int(row))
            self._record_execution_evidence(
                {
                    "action_type": atype,
                    "operator_name": op_name,
                    "slot_key": cd_slot_key,
                    "location": loc_list,
                    "success": False,
                    "is_virtual_slot": is_virtual,
                    "pre_action_costs": pre_costs,
                    "post_action_costs": pre_costs,
                    "blocked_by_cost_or_limit": pre_blocked,
                    "diamond_detect_reason": "action_cooldown_suppressed",
                    "touch_dispatched": False,
                    "touch_error": None,
                    "action_cooldown_suppressed": True,
                    "expected_cost": exp_cost,
                    "remaining_slots": rem_slots,
                }
            )
            return False

        valid_dir, choose_facing = self._resolve_deploy_choose_facing(
            act, src_kind, matched_card
        )
        if not valid_dir:
            self._record_execution_evidence(
                {
                    "action_type": atype,
                    "operator_name": op_name,
                    "slot_key": cd_slot_key,
                    "location": loc_list,
                    "success": False,
                    "is_virtual_slot": is_virtual,
                    "pre_action_costs": pre_costs,
                    "post_action_costs": pre_costs,
                    "blocked_by_cost_or_limit": pre_blocked,
                    "diamond_detect_reason": "missing_direction",
                    "touch_dispatched": False,
                    "touch_error": None,
                    "action_cooldown_suppressed": False,
                    "expected_cost": exp_cost,
                    "remaining_slots": rem_slots,
                }
            )
            return False

        if slot_idx is None:
            raw_slot = _valid_int(act.get("slot_index"))
            if raw_slot is not None and raw_slot >= 0:
                slot_idx = raw_slot
                card_xy = _extract_rect_center(act.get("rect"))
            else:
                _LOG.warning("PurePythonActionChannel: 手牌中未找到目标卡 %r", op_name)
                self._record_execution_evidence(
                    {
                        "action_type": atype,
                        "operator_name": op_name,
                        "slot_key": cd_slot_key,
                        "location": loc_list,
                        "success": False,
                        "is_virtual_slot": is_virtual,
                        "pre_action_costs": pre_costs,
                        "post_action_costs": pre_costs,
                        "blocked_by_cost_or_limit": pre_blocked,
                        "diamond_detect_reason": "card_not_in_hand",
                        "touch_dispatched": False,
                        "touch_error": None,
                        "action_cooldown_suppressed": False,
                        "expected_cost": exp_cost,
                        "remaining_slots": rem_slots,
                    }
                )
                return False

        self.last_deploy_reject_reason = None
        self.last_deploy_reject_tile = None
        ctrl = self._ensure_controller()
        proj = self._ensure_projector()
        # 双卷轴/超宽地图视口裁剪：若目标格在 720p 屏幕外（如 16-16 右半未切屏战区），
        # 直接拒绝拖拽并标记屏外原因，避免白白拖向屏边触发无效重试。
        try:
            tile_xy_chk = proj.tile_to_pixel(row, col, side=False)
            tx_chk, ty_chk = float(tile_xy_chk[0]), float(tile_xy_chk[1])
            if tx_chk < 16.0 or tx_chk > 1264.0 or ty_chk < 16.0 or ty_chk > 612.0:
                _LOG.info(
                    "PurePythonActionChannel: 拦截屏外格 %s@(col=%d,row=%d) "
                    "-> 720p=(%.1f,%.1f)",
                    op_name,
                    col,
                    row,
                    tx_chk,
                    ty_chk,
                )
                self.last_deploy_reject_reason = "offscreen_tile_rejected"
                self.last_deploy_reject_tile = (int(col), int(row))
                self._record_execution_evidence(
                    {
                        "action_type": atype,
                        "operator_name": op_name,
                        "slot_key": cd_slot_key,
                        "location": loc_list,
                        "success": False,
                        "is_virtual_slot": is_virtual,
                        "pre_action_costs": pre_costs,
                        "post_action_costs": pre_costs,
                        "blocked_by_cost_or_limit": pre_blocked,
                        "diamond_detect_reason": "offscreen_tile_rejected",
                        "touch_dispatched": False,
                        "touch_error": None,
                        "action_cooldown_suppressed": False,
                        "expected_cost": exp_cost,
                        "remaining_slots": rem_slots,
                    }
                )
                return False
        except Exception:  # noqa: BLE001
            pass
        cap_fn: Callable[[], Any] | None = None
        if self._screencap_fn is not None:

            def _wrapped_capture() -> Any:
                assert self._screencap_fn is not None
                frame = self._screencap_fn()
                self._adapt_resolution_from_frame(frame)
                return frame

            cap_fn = _wrapped_capture

        n_cards = max(int(total_cards or 0), int(slot_idx) + 1, 1)
        scrolled_this_deploy = False
        touch_dispatched = False
        touch_error: str | None = None
        if card_xy is None:
            vis_rect = compute_hand_slot_rect_720p(
                slot_idx,
                n_cards,
                scroll_offset_720p=self._hand_scroll_offset_720p,
                max_visible_slots=self._hand_max_visible_slots,
                clamp_to_screen=True,
            )
            raw_rect = compute_hand_slot_rect_720p(
                slot_idx,
                n_cards,
                scroll_offset_720p=self._hand_scroll_offset_720p,
                max_visible_slots=self._hand_max_visible_slots,
                clamp_to_screen=False,
            )
            need_scroll = self._enable_hand_scroll and (
                vis_rect[2] < self._hand_scroll_min_visible_w
                or raw_rect[0] < 4.0
                or (raw_rect[0] + raw_rect[2]) > HAND_BAR_RIGHT_X_720P + 4.0
            )
            if need_scroll and n_cards > self._hand_max_visible_slots:
                step = compute_hand_slot_step_720p(
                    n_cards, max_visible_slots=self._hand_max_visible_slots
                )
                unscrolled_x1 = HAND_BAR_RIGHT_X_720P - (int(slot_idx) + 1) * step
                desired_offset = 36.0 - unscrolled_x1 if unscrolled_x1 < 36.0 else 0.0
                prev_off = self._hand_scroll_offset_720p
                try:
                    touch_dispatched = True
                    self.scroll_hand_bar_720p(desired_offset, total_cards=n_cards)
                except Exception as exc:  # noqa: BLE001
                    touch_error = f"{type(exc).__name__}: {exc}"
                    self._record_execution_evidence(
                        {
                            "action_type": atype,
                            "operator_name": op_name,
                            "slot_key": cd_slot_key,
                            "location": loc_list,
                            "success": False,
                            "is_virtual_slot": is_virtual,
                            "pre_action_costs": pre_costs,
                            "post_action_costs": pre_costs,
                            "blocked_by_cost_or_limit": pre_blocked,
                            "diamond_detect_reason": "touch_error",
                            "touch_dispatched": True,
                            "touch_error": touch_error,
                            "action_cooldown_suppressed": False,
                            "expected_cost": exp_cost,
                            "remaining_slots": rem_slots,
                        }
                    )
                    return False
                scrolled_this_deploy = (
                    abs(self._hand_scroll_offset_720p - prev_off) >= 1.0
                )
                # 若配置了抓帧函数，滚动后采一帧以同步设备分辨率（并供真机留痕）
                if cap_fn is not None and not choose_facing:
                    with contextlib.suppress(Exception):
                        _ = cap_fn()
                vis_rect = compute_hand_slot_rect_720p(
                    slot_idx,
                    n_cards,
                    scroll_offset_720p=self._hand_scroll_offset_720p,
                    max_visible_slots=self._hand_max_visible_slots,
                    clamp_to_screen=True,
                )
                raw_rect = compute_hand_slot_rect_720p(
                    slot_idx,
                    n_cards,
                    scroll_offset_720p=self._hand_scroll_offset_720p,
                    max_visible_slots=self._hand_max_visible_slots,
                    clamp_to_screen=False,
                )
            full_inside = raw_rect[0] >= 0 and (raw_rect[0] + raw_rect[2]) <= int(
                HAND_BAR_RIGHT_X_720P
            )
            if full_inside:
                card_xy = compute_hand_slot_center_720p(
                    slot_idx,
                    n_cards,
                    scroll_offset_720p=self._hand_scroll_offset_720p,
                    max_visible_slots=self._hand_max_visible_slots,
                )
            elif vis_rect[2] > 0:
                card_xy = (
                    float(vis_rect[0]) + 0.5 * float(vis_rect[2]),
                    float(vis_rect[1]) + 0.5 * float(vis_rect[3]),
                )
            else:
                card_xy = compute_hand_slot_center_720p(
                    slot_idx,
                    n_cards,
                    scroll_offset_720p=self._hand_scroll_offset_720p,
                    max_visible_slots=self._hand_max_visible_slots,
                )
            # 10~12 卡宽手牌公式兜底时避开极左系统边缘手势热区（x < 44@720p）与右屏边
            card_xy = (
                float(min(HAND_BAR_RIGHT_X_720P - 24.0, max(44.0, float(card_xy[0])))),
                float(card_xy[1]),
            )

        direction = act.get("direction")
        hb_rec = self._hand_bar_recognizer
        cur_slot_idx = int(slot_idx)
        cur_card_xy = card_xy
        res: dict[str, Any] = {}
        swap_events: list[dict[str, Any]] = []
        tried_same_cost_slots: set[int] = set()
        fallback_peer_swap: tuple[int, str] | None = None

        def _build_verify_panel_fn() -> Any | None:
            if (
                hb_rec is None
                or src_kind != "hand"
                or not choose_facing
                or not op_name
                or not hasattr(hb_rec, "needs_panel_identity_verify")
                or not hb_rec.needs_panel_identity_verify(op_name)
            ):
                return None
            from ark_core.perception.hand_bar import (  # noqa: PLC0415
                recognize_deploy_panel_operator_name,
            )

            cand_pool: list[str] = list(hb_rec.same_cost_candidates(op_name))
            for h_it in self._context_hand:
                if isinstance(h_it, dict):
                    h_n = str(h_it.get("name") or "").strip()
                    if h_n and h_n not in cand_pool:
                        cand_pool.append(h_n)

            def _verify_panel(frm: Any) -> tuple[bool, str | None]:
                matched = recognize_deploy_panel_operator_name(frm, cand_pool)
                if matched is None:
                    return True, None
                det_name, det_sc, det_margin = matched
                if det_name == op_name:
                    hb_rec.mark_operator_verified(op_name)
                    return True, det_name
                _LOG.info(
                    "deploy_panel 实名拦截同费错抓: expected=%s actual=%s "
                    "(score=%.3f, margin=%.3f, slot=%d)",
                    op_name,
                    det_name,
                    det_sc,
                    det_margin,
                    cur_slot_idx,
                )
                return False, det_name

            return _verify_panel

        try:
            for _attempt in range(3):
                v_fn = _build_verify_panel_fn()
                deploy_kwargs: dict[str, Any] = {
                    "choose_facing": choose_facing,
                    "capture_fn": cap_fn if choose_facing else None,
                    "total_hand_cards": total_cards,
                    "card_xy_720p": cur_card_xy,
                    "use_pause": self._use_pause_for_deploy,
                    "already_paused": self._paused_hint,
                    "resume_after_deploy": True,
                    "abort_if_diamond_missing": bool(
                        choose_facing
                        and cap_fn is not None
                        and self._require_diamond_detection
                    ),
                }
                if v_fn is not None:
                    deploy_kwargs["verify_panel_fn"] = v_fn
                touch_dispatched = True
                res = ctrl.deploy_operator_pure(
                    cur_slot_idx,
                    row,
                    col,
                    direction if choose_facing else "NONE",
                    proj,
                    **deploy_kwargs,
                )
                wrong_op = res.get("wrong_operator_detected")
                tried_same_cost_slots.add(cur_slot_idx)
                if (
                    res.get("aborted")
                    and wrong_op
                    and hb_rec is not None
                    and hasattr(hb_rec, "correct_operator_anchor_from_panel")
                ):
                    wrong_nm = str(wrong_op)
                    corrected = hb_rec.correct_operator_anchor_from_panel(
                        dragged_slot_index=cur_slot_idx,
                        actual_name=wrong_nm,
                        expected_name=op_name,
                    )
                    swap_rec = {
                        "expected": op_name,
                        "actual": wrong_nm,
                        "old_slot": cur_slot_idx,
                        "new_slot": int(corrected.slot_index)
                        if corrected is not None
                        else None,
                    }
                    swap_events.append(swap_rec)
                    self.panel_identity_swaps.append(swap_rec)
                    if corrected is None or int(corrected.slot_index) == cur_slot_idx:
                        break
                    snap_now = getattr(hb_rec, "last_snapshot", None)
                    if snap_now is not None:
                        for h_it in self._context_hand:
                            if not isinstance(h_it, dict):
                                continue
                            h_n = str(h_it.get("name") or "")
                            vis_s = snap_now.by_name.get(h_n) if h_n else None
                            if vis_s is not None and not vis_s.is_token:
                                h_it["rect"] = vis_s.to_rect_720p()
                                h_it["slot_index"] = int(vis_s.slot_index)
                    cur_slot_idx = int(corrected.slot_index)
                    cur_card_xy = corrected.center_xy_720p
                    fallback_peer_swap = None
                    continue

                # 同费跨站位错抓（如 0-11 夜刀近战 vs 巡林者远程）因格型不合法
                # 弹不出朝向菱形，verify_panel_fn 无法触发；此时换试同费备选槽。
                if (
                    res.get("aborted")
                    and not wrong_op
                    and src_kind == "hand"
                    and choose_facing
                    and op_name
                    and hb_rec is not None
                    and hasattr(hb_rec, "needs_panel_identity_verify")
                    and hb_rec.needs_panel_identity_verify(op_name)
                ):
                    snap_now = getattr(hb_rec, "last_snapshot", None)
                    next_peer_slot: Any | None = None
                    next_peer_name = ""
                    if snap_now is not None and hasattr(hb_rec, "same_cost_candidates"):
                        for peer_nm in hb_rec.same_cost_candidates(op_name):
                            if peer_nm == op_name:
                                continue
                            cand_sl = snap_now.by_name.get(peer_nm)
                            if (
                                cand_sl is not None
                                and not cand_sl.is_token
                                and not cand_sl.is_cooling
                                and int(cand_sl.slot_index) not in tried_same_cost_slots
                            ):
                                next_peer_slot = cand_sl
                                next_peer_name = str(peer_nm)
                                break
                    if next_peer_slot is not None:
                        fallback_peer_swap = (cur_slot_idx, next_peer_name)
                        cur_slot_idx = int(next_peer_slot.slot_index)
                        cur_card_xy = next_peer_slot.center_xy_720p
                        _LOG.info(
                            "同费未弹菱形自动回退尝试同费备选槽: expected=%s "
                            "retry_peer=%s old_slot=%d -> new_slot=%d",
                            op_name,
                            next_peer_name,
                            fallback_peer_swap[0],
                            cur_slot_idx,
                        )
                        continue
                if (
                    not res.get("aborted")
                    and fallback_peer_swap is not None
                    and hb_rec is not None
                    and hasattr(hb_rec, "correct_operator_anchor_from_panel")
                ):
                    orig_bad_slot, swapped_peer_nm = fallback_peer_swap
                    hb_rec.correct_operator_anchor_from_panel(
                        dragged_slot_index=orig_bad_slot,
                        actual_name=swapped_peer_nm,
                        expected_name=op_name,
                    )
                    swap_rec = {
                        "expected": op_name,
                        "actual": swapped_peer_nm,
                        "old_slot": orig_bad_slot,
                        "new_slot": cur_slot_idx,
                        "reason": "same_cost_diamond_missing_fallback",
                    }
                    swap_events.append(swap_rec)
                    self.panel_identity_swaps.append(swap_rec)
                    snap_now = getattr(hb_rec, "last_snapshot", None)
                    if snap_now is not None:
                        for h_it in self._context_hand:
                            if not isinstance(h_it, dict):
                                continue
                            h_n = str(h_it.get("name") or "")
                            vis_s = snap_now.by_name.get(h_n) if h_n else None
                            if vis_s is not None and not vis_s.is_token:
                                h_it["rect"] = vis_s.to_rect_720p()
                                h_it["slot_index"] = int(vis_s.slot_index)
                break
            if swap_events and isinstance(res, dict):
                res["panel_identity_swaps"] = swap_events
        except Exception as exc:  # noqa: BLE001
            touch_error = f"{type(exc).__name__}: {exc}"
            self.last_deploy_reject_reason = "touch_error"
            self.last_deploy_reject_tile = (int(col), int(row))
            self._record_execution_evidence(
                {
                    "action_type": atype,
                    "operator_name": op_name,
                    "slot_key": cd_slot_key,
                    "location": loc_list,
                    "success": False,
                    "is_virtual_slot": is_virtual,
                    "pre_action_costs": pre_costs,
                    "post_action_costs": pre_costs,
                    "blocked_by_cost_or_limit": pre_blocked,
                    "diamond_detect_reason": "touch_error",
                    "touch_dispatched": touch_dispatched,
                    "touch_error": touch_error,
                    "action_cooldown_suppressed": False,
                    "expected_cost": exp_cost,
                    "remaining_slots": rem_slots,
                }
            )
            return False
        finally:
            if (
                self._hand_scroll_offset_720p > 1e-3
                and self._reset_hand_scroll_after_deploy
                and (scrolled_this_deploy or self._enable_hand_scroll)
            ):
                with contextlib.suppress(Exception):
                    self.reset_hand_scroll(total_cards=n_cards)
        if res.get("aborted"):
            raw_reject_reason = str(res.get("diamond_source") or "missing_aborted")
            self.last_deploy_reject_reason = raw_reject_reason
            self.last_deploy_reject_tile = (int(col), int(row))
            tile_blocked_hint = (
                (int(row), int(col)) in self._context_occupied_tiles
                or (int(col), int(row)) in self._context_blocked_tiles
            )
            eff_diamond_reason = raw_reject_reason
            if raw_reject_reason == "missing_aborted" and (
                pre_blocked or tile_blocked_hint
            ):
                eff_diamond_reason = "cost_or_block_changed"
            self._record_execution_evidence(
                {
                    "action_type": atype,
                    "operator_name": op_name,
                    "slot_key": cd_slot_key,
                    "location": loc_list,
                    "success": False,
                    "is_virtual_slot": is_virtual,
                    "pre_action_costs": pre_costs,
                    "post_action_costs": pre_costs,
                    "blocked_by_cost_or_limit": pre_blocked,
                    "diamond_detect_reason": eff_diamond_reason,
                    "touch_dispatched": touch_dispatched,
                    "touch_error": None,
                    "action_cooldown_suppressed": False,
                    "expected_cost": exp_cost,
                    "remaining_slots": rem_slots,
                }
            )
            return False

        atype = str(act.get("type") or "")
        v9_kind = str(act.get("v9_kind") or "").strip().lower()
        ent_id = str(act.get("token_id") or act.get("id") or op_name)
        dep_record: dict[str, Any] = {
            "id": ent_id,
            "name": op_name,
            "row": row,
            "col": col,
        }
        if choose_facing and direction is not None and str(direction).strip():
            dep_record["direction"] = str(direction)

        if (
            atype == "DeployToken"
            or v9_kind in ("token", "stage_token")
            or src_kind == "stage_token"
        ):
            is_instant = bool(
                act.get("instant_consume")
                or (matched_card or {}).get("instant_consume")
                or ent_id in INSTANT_CONSUME_TOKEN_IDS
            )
            if not is_instant:
                self._context_deployed_tokens.append(dep_record)
            if matched_card is not None:
                matched_card["used_cnt"] = (
                    _valid_int(matched_card.get("used_cnt")) or 0
                ) + 1
                cur_cnt = _valid_int(matched_card.get("count"))
                if cur_cnt is not None:
                    matched_card["count"] = max(0, cur_cnt - 1)
                    if matched_card["count"] <= 0:
                        matched_card["available"] = False
                else:
                    self._context_stage_tokens = [
                        t for t in self._context_stage_tokens if t is not matched_card
                    ]
            # 若该道具卡原本是直接放在 _context_hand 里传入的，也同步处理库存或移除
            for h in list(self._context_hand):
                if matched_card is h:
                    h_cnt = _valid_int(h.get("count"))
                    if h_cnt is not None:
                        h["count"] = max(0, h_cnt - 1)
                    else:
                        self._context_hand.remove(h)
        elif (
            atype == "DeploySummon" or v9_kind == "summon" or src_kind == "summon_card"
        ):
            if act.get("card_key"):
                dep_record["card_key"] = str(act["card_key"])
            self._context_deployed_summons.append(dep_record)
            if matched_card is not None:
                cur_stk = _valid_int(matched_card.get("stock"))
                if cur_stk is not None:
                    matched_card["stock"] = max(0, cur_stk - 1)
                    if matched_card["stock"] <= 0:
                        matched_card["available"] = False
        else:
            self._context_deployed.append(dep_record)
            self._context_hand = [
                h for h in self._context_hand if str(h.get("name") or "") != op_name
            ]
        est_post_costs = (
            max(0.0, pre_costs - exp_cost)
            if (pre_costs is not None and exp_cost is not None and not pre_blocked)
            else None
        )
        if (
            self._cooldown_gate is not None
            and not self._defer_cooldown_record
            and not pre_blocked
        ):
            self._cooldown_gate.record_executed(
                atype,
                cd_slot_key,
                cell_idx=cd_cell_idx,
                is_virtual_slot=is_virtual,
            )
        self._record_execution_evidence(
            {
                "action_type": atype,
                "operator_name": op_name,
                "slot_key": cd_slot_key,
                "location": loc_list,
                "success": True,
                "is_virtual_slot": is_virtual,
                "pre_action_costs": pre_costs,
                "post_action_costs": est_post_costs,
                "blocked_by_cost_or_limit": pre_blocked,
                "diamond_detect_reason": str(
                    res.get("diamond_source") or "confirmed"
                ),
                "touch_dispatched": touch_dispatched,
                "touch_error": None,
                "action_cooldown_suppressed": False,
                "expected_cost": exp_cost,
                "remaining_slots": rem_slots,
            }
        )
        return True

    def _remove_retreated_entity(
        self,
        act: dict[str, Any],
        op_name: str,
        row: int,
        col: int,
        *,
        has_explicit_coords: bool,
    ) -> None:
        """精确移除已撤退的单个在场实体，绝不误清空其他格子上的同名障碍箱/召唤物。"""
        if has_explicit_coords:
            atype_r = str(act.get("type") or "")
            v9_r = str(act.get("v9_kind") or "").strip().lower()
            is_token_retreat = atype_r == "RetreatToken" or v9_r in (
                "token",
                "stage_token",
            )
            removed_any = False
            for pool in (
                self._context_deployed,
                self._context_deployed_tokens,
                self._context_deployed_summons,
            ):
                keep: list[dict[str, Any]] = []
                for item in pool:
                    ir = _valid_int(item.get("row"))
                    ic = _valid_int(item.get("col"))
                    if ir is not None and ic is not None and ir == row and ic == col:
                        item_id = str(
                            item.get("token_id") or item.get("id") or ""
                        ).strip()
                        is_protected_plat = (
                            pool is self._context_deployed_tokens
                            and not is_token_retreat
                            and (
                                bool(item.get("is_water_platform"))
                                or item.get("retreatable") is False
                                or item_id in WATER_PLATFORM_TOKEN_IDS
                                or item_id in NON_RETREATABLE_TOKEN_IDS
                            )
                        )
                        if not is_protected_plat:
                            removed_any = True
                            continue
                    keep.append(item)
                pool[:] = keep
            # 向后兼容：若台账中是无 row/col 的旧式干员条目，仅移除首个同名项
            if not removed_any and op_name:
                for idx, item in enumerate(self._context_deployed):
                    if (
                        _valid_int(item.get("row")) is None
                        and _valid_int(item.get("col")) is None
                        and str(item.get("name") or "") == op_name
                    ):
                        self._context_deployed.pop(idx)
                        break
            return

        # 未提供显式坐标时，优先按唯一 runtime_id / supply_id 匹配，否则仅移除首个匹配项
        uniq_id = act.get("runtime_id") or act.get("supply_id")
        for pool in (
            self._context_deployed,
            self._context_deployed_tokens,
            self._context_deployed_summons,
        ):
            for idx, item in enumerate(pool):
                if uniq_id is not None and (
                    item.get("runtime_id") == uniq_id
                    or item.get("supply_id") == uniq_id
                ):
                    pool.pop(idx)
                    return
        for pool in (
            self._context_deployed,
            self._context_deployed_tokens,
            self._context_deployed_summons,
        ):
            for idx, item in enumerate(pool):
                ir = _valid_int(item.get("row"))
                ic = _valid_int(item.get("col"))
                coord_ok = (ir is None or ic is None) or (ir == row and ic == col)
                if coord_ok and (
                    (op_name and op_name in _card_match_keys(item))
                    or (act.get("id") and str(act["id"]) in _card_match_keys(item))
                ):
                    pool.pop(idx)
                    return

    def _execute_skill_or_retreat(
        self, act: dict[str, Any], *, is_retreat: bool
    ) -> bool:
        atype = str(act.get("type") or ("Retreat" if is_retreat else "Skill"))
        op_name = str(act.get("name") or act.get("id") or "")
        explicit_rc = _parse_action_coords(act)
        parsed = explicit_rc
        if parsed is None:
            parsed = self._find_deployed_rc(op_name, action=act)
        pre_costs = self._context_costs
        rem_slots = self._context_remaining_slots
        _, cd_slot_key, cd_cell_idx, cd_is_virtual = extract_action_cooldown_key(act)
        if not cd_slot_key and op_name:
            cd_slot_key = op_name
        if cd_cell_idx is None and parsed is not None:
            cd_cell_idx = (int(parsed[0]), int(parsed[1]))

        if (
            is_retreat
            and self._cooldown_gate is not None
            and self._cooldown_gate.is_suppressed(
                atype,
                cd_slot_key,
                cell_idx=cd_cell_idx,
                is_virtual_slot=cd_is_virtual,
                in_speedup=self._context_in_speedup,
            )
        ):
                self._record_execution_evidence(
                    {
                        "action_type": atype,
                        "operator_name": op_name,
                        "slot_key": cd_slot_key,
                        "location": [int(parsed[1]), int(parsed[0])]
                        if parsed is not None
                        else None,
                        "success": False,
                        "is_virtual_slot": cd_is_virtual,
                        "pre_action_costs": pre_costs,
                        "post_action_costs": pre_costs,
                        "blocked_by_cost_or_limit": False,
                        "diamond_detect_reason": "action_cooldown_suppressed",
                        "touch_dispatched": False,
                        "touch_error": None,
                        "action_cooldown_suppressed": True,
                        "remaining_slots": rem_slots,
                    }
                )
                return False

        if parsed is None:
            if is_retreat:
                self._record_execution_evidence(
                    {
                        "action_type": atype,
                        "operator_name": op_name,
                        "slot_key": cd_slot_key,
                        "location": None,
                        "success": False,
                        "is_virtual_slot": cd_is_virtual,
                        "pre_action_costs": pre_costs,
                        "post_action_costs": pre_costs,
                        "blocked_by_cost_or_limit": False,
                        "diamond_detect_reason": "target_not_deployed",
                        "touch_dispatched": False,
                        "touch_error": None,
                        "action_cooldown_suppressed": False,
                        "remaining_slots": rem_slots,
                    }
                )
            return False
        row, col = parsed
        loc_list = [int(col), int(row)]
        ctrl = self._ensure_controller()
        proj = self._ensure_projector()
        tile_xy = self._project_tile_720p(proj, row, col, side=False)
        touch_dispatched = False
        try:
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
                touch_dispatched = True
                ctrl.tap_logical(tile_xy[0], tile_xy[1])
                sleep_fn = getattr(ctrl, "_sleep", None)
                if callable(sleep_fn):
                    sleep_fn(0.08)
                ctrl.tap_logical(btn_xy[0], btn_xy[1])
                if is_retreat:
                    self._remove_retreated_entity(
                        act,
                        op_name,
                        row,
                        col,
                        has_explicit_coords=explicit_rc is not None,
                    )
            else:
                touch_dispatched = True
                if is_retreat:
                    ctrl.retreat_operator(tile_xy)
                    self._remove_retreated_entity(
                        act,
                        op_name,
                        row,
                        col,
                        has_explicit_coords=explicit_rc is not None,
                    )
                else:
                    ctrl.activate_skill(tile_xy)
        except Exception as exc:  # noqa: BLE001
            touch_err = f"{type(exc).__name__}: {exc}"
            if is_retreat:
                self._record_execution_evidence(
                    {
                        "action_type": atype,
                        "operator_name": op_name,
                        "slot_key": cd_slot_key,
                        "location": loc_list,
                        "success": False,
                        "is_virtual_slot": cd_is_virtual,
                        "pre_action_costs": pre_costs,
                        "post_action_costs": pre_costs,
                        "blocked_by_cost_or_limit": False,
                        "diamond_detect_reason": "touch_error",
                        "touch_dispatched": touch_dispatched,
                        "touch_error": touch_err,
                        "action_cooldown_suppressed": False,
                        "remaining_slots": rem_slots,
                    }
                )
            return False

        if is_retreat:
            if self._cooldown_gate is not None and not self._defer_cooldown_record:
                self._cooldown_gate.record_executed(
                    atype,
                    cd_slot_key,
                    cell_idx=cd_cell_idx,
                    is_virtual_slot=cd_is_virtual,
                )
            self._record_execution_evidence(
                {
                    "action_type": atype,
                    "operator_name": op_name,
                    "slot_key": cd_slot_key,
                    "location": loc_list,
                    "success": True,
                    "is_virtual_slot": cd_is_virtual,
                    "pre_action_costs": pre_costs,
                    "post_action_costs": pre_costs,
                    "blocked_by_cost_or_limit": False,
                    "diamond_detect_reason": "retreat_confirmed",
                    "touch_dispatched": touch_dispatched,
                    "touch_error": None,
                    "action_cooldown_suppressed": False,
                    "remaining_slots": rem_slots,
                }
            )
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
                atype in _TOUCH_ACTION_TYPES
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
            elif atype in _DEPLOY_ACTION_TYPES:
                if not self._execute_deploy(act):
                    return False
            elif atype in _SKILL_ACTION_TYPES:
                if not self._execute_skill_or_retreat(act, is_retreat=False):
                    return False
            elif atype in _RETREAT_ACTION_TYPES:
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
