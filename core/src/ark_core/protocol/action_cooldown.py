"""执行层最小冷却节流门控（纯 Python 标准库，零重型依赖）。

对齐 ``SPEC.md`` §3.3 与 Gap-6 契约：
- 仅在实际触发触控并确认成功生效（如实际扣费/落格/撤退确认，费用不足、未弹窗、
  触控失败不记录冷却）后调用 :meth:`ActionCooldownGate.record_executed` 更新时间戳；
- 常规干员按 ``(action_type, slot_key)`` 记账；
- ``virtual_slot`` 关卡道具（如多枚同卡 ``trap_001_crate``）按
  ``(action_type, slot_key, cell_idx)`` 记账，允许连续跨格投放同时抑制同格连点；
- 支持 ``speedup_scale``（例如 2x 倍速下可按 ``0.5x`` 缩放到 ``0.5s / 0.75s``）；
- 保持纯标准库实现，供 ``bridge`` 与未来 ``client/scheduler.py`` 零依赖直接复用。
"""

from __future__ import annotations

import math
import numbers
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

DEFAULT_DEPLOY_COOLDOWN_S: float = 1.0
DEFAULT_RETREAT_COOLDOWN_S: float = 1.5

_DEPLOY_ALIASES: frozenset[str] = frozenset(
    {"deploy", "deploytoken", "deploysummon"}
)
_RETREAT_ALIASES: frozenset[str] = frozenset(
    {"retreat", "retreat_token", "retreattoken", "retreatsummon"}
)
_VIRTUAL_ACTION_TYPES: frozenset[str] = frozenset(
    {"DeployToken", "DeploySummon", "RetreatToken", "RetreatSummon"}
)


def normalize_cooldown_action_type(action_type: str) -> str:
    """将动作类型字符串归一化为标准冷却类别（``deploy`` / ``retreat`` 等）。"""
    raw = str(action_type or "").strip()
    low = raw.lower()
    if low in _DEPLOY_ALIASES:
        return "deploy"
    if low in _RETREAT_ALIASES:
        return "retreat"
    return low


def _normalize_slot_key(slot_key: Any) -> str:
    if slot_key is None:
        return ""
    if isinstance(slot_key, numbers.Integral) and not isinstance(slot_key, bool):
        return f"slot:{int(slot_key)}"
    return str(slot_key).strip()


def _normalize_cell_idx(cell_idx: Any) -> Any:
    if cell_idx is None:
        return None
    if isinstance(cell_idx, numbers.Integral) and not isinstance(cell_idx, bool):
        return int(cell_idx)
    if isinstance(cell_idx, (list, tuple)) and len(cell_idx) == 2:
        a, b = cell_idx[0], cell_idx[1]
        if (
            isinstance(a, numbers.Integral)
            and not isinstance(a, bool)
            and isinstance(b, numbers.Integral)
            and not isinstance(b, bool)
        ):
            return (int(a), int(b))
    return str(cell_idx).strip()


def _validate_nonneg_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} 必须是实数，收到 {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} 必须为非负有限数，收到 {value!r}")
    return fval


def extract_action_cooldown_key(
    action: Mapping[str, Any],
) -> tuple[str, str, Any, bool]:
    """从标准动作字典提取 ``(action_type, slot_key, cell_idx, is_virtual_slot)``。

    - 若动作包含 ``cell_idx``，直接沿用；否则从 ``location=[col, row]`` 或
      ``row``/``col`` 转换为 ``(row, col)`` 元组；
    - ``DeployToken`` / ``DeploySummon`` / ``RetreatToken`` / ``RetreatSummon``、
      ``v9_kind`` 为虚拟实体或显式 ``is_virtual_slot=True`` 时判定为虚拟槽位。
    """
    atype = str(action.get("type") or "").strip()
    v9_kind = str(action.get("v9_kind") or "").strip().lower()
    eid = str(action.get("token_id") or action.get("id") or "").strip()

    is_virtual = bool(
        action.get("is_virtual_slot")
        or atype in _VIRTUAL_ACTION_TYPES
        or v9_kind in ("token", "stage_token", "summon")
        or eid.startswith("trap_")
    )

    raw_slot: Any = None
    for key_name in ("slot_key", "card_key", "token_id", "id", "name", "slot_index"):
        val = action.get(key_name)
        if val is not None and (not isinstance(val, str) or val.strip()):
            raw_slot = val
            break
    slot_key = _normalize_slot_key(raw_slot)

    cell_idx: Any = action.get("cell_idx")
    if cell_idx is None:
        loc = action.get("location")
        if (
            isinstance(loc, (list, tuple))
            and len(loc) == 2
            and isinstance(loc[0], numbers.Integral)
            and not isinstance(loc[0], bool)
            and isinstance(loc[1], numbers.Integral)
            and not isinstance(loc[1], bool)
        ):
            # MAA location 约定为 [col, row] -> 统一转为 (row, col)
            cell_idx = (int(loc[1]), int(loc[0]))
        else:
            r = action.get("row")
            c = action.get("col")
            if (
                isinstance(r, numbers.Integral)
                and not isinstance(r, bool)
                and isinstance(c, numbers.Integral)
                and not isinstance(c, bool)
            ):
                cell_idx = (int(r), int(c))

    return atype, slot_key, _normalize_cell_idx(cell_idx), is_virtual


class ActionCooldownGate:
    """执行层 ``Deploy`` / ``Retreat`` 最小冷却节流门控。"""

    def __init__(
        self,
        *,
        min_deploy_cooldown_s: float = DEFAULT_DEPLOY_COOLDOWN_S,
        min_retreat_cooldown_s: float = DEFAULT_RETREAT_COOLDOWN_S,
        speedup_scale: float = 1.0,
        clock_fn: Callable[[], float] = time.monotonic,
        extra_cooldowns_s: Mapping[str, float] | None = None,
    ) -> None:
        self.min_deploy_cooldown_s = _validate_nonneg_finite(
            "min_deploy_cooldown_s", min_deploy_cooldown_s
        )
        self.min_retreat_cooldown_s = _validate_nonneg_finite(
            "min_retreat_cooldown_s", min_retreat_cooldown_s
        )
        self.speedup_scale = _validate_nonneg_finite("speedup_scale", speedup_scale)
        if not callable(clock_fn):
            raise TypeError("clock_fn 必须可调用")
        self._clock_fn = clock_fn
        self._extra_cooldowns_s: dict[str, float] = {}
        if extra_cooldowns_s is not None:
            for k, v in extra_cooldowns_s.items():
                norm_k = normalize_cooldown_action_type(k)
                self._extra_cooldowns_s[norm_k] = _validate_nonneg_finite(
                    f"extra_cooldowns_s[{k!r}]", v
                )
        self._last_executed_ts: dict[tuple[str, str, bool, Any], float] = {}

    def reset(self) -> None:
        """清空所有冷却时间戳记录（新开一局时调用）。"""
        self._last_executed_ts.clear()

    def set_speedup_scale(self, speedup_scale: float) -> None:
        """动态更新全局倍速缩放系数（如 2x 倍速设为 ``0.5``）。"""
        self.speedup_scale = _validate_nonneg_finite("speedup_scale", speedup_scale)

    def _make_key(
        self,
        action_type: str,
        slot_key: Any,
        *,
        cell_idx: Any = None,
        is_virtual_slot: bool = False,
    ) -> tuple[str, str, bool, Any]:
        norm_type = normalize_cooldown_action_type(action_type)
        norm_slot = _normalize_slot_key(slot_key)
        is_virt = bool(is_virtual_slot)
        norm_cell = _normalize_cell_idx(cell_idx) if is_virt else None
        return (norm_type, norm_slot, is_virt, norm_cell)

    def effective_cooldown_s(
        self,
        action_type: str,
        *,
        speedup_scale: float | None = None,
        in_speedup: bool | None = None,
    ) -> float:
        """计算给定动作在当前倍速缩放下的有效冷却时长（秒）。"""
        norm_type = normalize_cooldown_action_type(action_type)
        if norm_type == "deploy":
            base = self.min_deploy_cooldown_s
        elif norm_type == "retreat":
            base = self.min_retreat_cooldown_s
        else:
            base = self._extra_cooldowns_s.get(norm_type, 0.0)

        if base <= 0.0:
            return 0.0

        if speedup_scale is not None:
            scale = _validate_nonneg_finite("speedup_scale", speedup_scale)
        elif in_speedup is not None:
            if in_speedup:
                scale = 0.5 if abs(self.speedup_scale - 1.0) < 1e-9 else self.speedup_scale
            else:
                scale = 1.0
        else:
            scale = self.speedup_scale
        return max(0.0, base * scale)

    def record_executed(
        self,
        action_type: str,
        slot_key: Any,
        cell_idx: Any = None,
        is_virtual_slot: bool = False,
        *,
        timestamp_s: float | None = None,
    ) -> float:
        """仅在触控已实际下发并确认成功生效后记录执行时间戳。

        费用不足、未弹出确认菱形、或触控失败的动作**严禁**调用本方法。
        """
        ts = float(self._clock_fn() if timestamp_s is None else timestamp_s)
        key = self._make_key(
            action_type,
            slot_key,
            cell_idx=cell_idx,
            is_virtual_slot=is_virtual_slot,
        )
        self._last_executed_ts[key] = ts
        return ts

    def clear_record(
        self,
        action_type: str,
        slot_key: Any,
        cell_idx: Any = None,
        is_virtual_slot: bool = False,
    ) -> bool:
        """清除指定键的冷却记录（如外部核验回滚幽灵部署时使用）。"""
        key = self._make_key(
            action_type,
            slot_key,
            cell_idx=cell_idx,
            is_virtual_slot=is_virtual_slot,
        )
        return self._last_executed_ts.pop(key, None) is not None

    def remaining_cooldown_s(
        self,
        action_type: str,
        slot_key: Any,
        cell_idx: Any = None,
        is_virtual_slot: bool = False,
        *,
        speedup_scale: float | None = None,
        in_speedup: bool | None = None,
        now_s: float | None = None,
    ) -> float:
        """查询当前剩余冷却秒数（只读，不修改账本）；未受冷却返回 ``0.0``。"""
        cd_s = self.effective_cooldown_s(
            action_type, speedup_scale=speedup_scale, in_speedup=in_speedup
        )
        if cd_s <= 0.0:
            return 0.0
        key = self._make_key(
            action_type,
            slot_key,
            cell_idx=cell_idx,
            is_virtual_slot=is_virtual_slot,
        )
        last_ts = self._last_executed_ts.get(key)
        if last_ts is None:
            return 0.0
        cur_ts = float(self._clock_fn() if now_s is None else now_s)
        elapsed = cur_ts - last_ts
        if elapsed < 0.0 or elapsed >= cd_s:
            return 0.0
        return cd_s - elapsed

    def is_suppressed(
        self,
        action_type: str,
        slot_key: Any,
        cell_idx: Any = None,
        is_virtual_slot: bool = False,
        *,
        speedup_scale: float | None = None,
        in_speedup: bool | None = None,
        now_s: float | None = None,
    ) -> bool:
        """判断目标动作/槽位当前是否处于冷却节流抑制窗内。"""
        return (
            self.remaining_cooldown_s(
                action_type,
                slot_key,
                cell_idx=cell_idx,
                is_virtual_slot=is_virtual_slot,
                speedup_scale=speedup_scale,
                in_speedup=in_speedup,
                now_s=now_s,
            )
            > 0.0
        )

    def is_action_suppressed(
        self,
        action: Mapping[str, Any],
        *,
        speedup_scale: float | None = None,
        in_speedup: bool | None = None,
        now_s: float | None = None,
    ) -> bool:
        """针对标准动作字典直接判断是否处于冷却抑制窗内。"""
        atype, slot_key, cell_idx, is_virtual = extract_action_cooldown_key(action)
        return self.is_suppressed(
            atype,
            slot_key,
            cell_idx=cell_idx,
            is_virtual_slot=is_virtual,
            speedup_scale=speedup_scale,
            in_speedup=in_speedup,
            now_s=now_s,
        )

    def record_action_executed(
        self,
        action: Mapping[str, Any],
        *,
        timestamp_s: float | None = None,
    ) -> float:
        """针对标准动作字典记录已生效执行时间戳。"""
        atype, slot_key, cell_idx, is_virtual = extract_action_cooldown_key(action)
        return self.record_executed(
            atype,
            slot_key,
            cell_idx=cell_idx,
            is_virtual_slot=is_virtual,
            timestamp_s=timestamp_s,
        )

    def clear_action_record(self, action: Mapping[str, Any]) -> bool:
        """清除标准动作字典对应的冷却记录。"""
        atype, slot_key, cell_idx, is_virtual = extract_action_cooldown_key(action)
        return self.clear_record(
            atype,
            slot_key,
            cell_idx=cell_idx,
            is_virtual_slot=is_virtual,
        )

    def apply_cooldown_mask(
        self,
        candidates: Sequence[Any],
        mask: Sequence[bool] | None = None,
        *,
        action_type: str | None = None,
        slot_key_fn: Callable[[Any], Any] | None = None,
        cell_idx_fn: Callable[[Any], Any] | None = None,
        is_virtual_slot_fn: Callable[[Any], bool] | None = None,
        speedup_scale: float | None = None,
        in_speedup: bool | None = None,
        now_s: float | None = None,
    ) -> list[bool]:
        """对候选动作或槽位序列应用冷却掩码，冷却窗内候选置为 ``False``。

        支持两类候选元素：
        1. ``Mapping`` 动作/候选字典（自动提取 ``type``/``slot_key``/``cell_idx``/
           ``is_virtual_slot``，亦可用参数覆盖）；
        2. 原始 ``slot_key`` 值（如干员名或槽位索引，需提供 ``action_type``）。
        """
        if mask is not None and len(mask) != len(candidates):
            raise ValueError(
                f"mask 长度 ({len(mask)}) 与 candidates 长度 ({len(candidates)}) 不一致"
            )
        cur_ts = float(self._clock_fn() if now_s is None else now_s)
        out: list[bool] = []
        for idx, cand in enumerate(candidates):
            allowed = bool(mask[idx]) if mask is not None else True
            if not allowed:
                out.append(False)
                continue

            if isinstance(cand, Mapping):
                c_type, c_slot, c_cell, c_virt = extract_action_cooldown_key(cand)
                eff_type = action_type if action_type is not None else c_type
                eff_slot = slot_key_fn(cand) if slot_key_fn is not None else c_slot
                eff_cell = cell_idx_fn(cand) if cell_idx_fn is not None else c_cell
                eff_virt = (
                    bool(is_virtual_slot_fn(cand))
                    if is_virtual_slot_fn is not None
                    else c_virt
                )
            else:
                if action_type is None:
                    raise ValueError(
                        "非 Mapping 候选序列必须显式传入 action_type 参数"
                    )
                eff_type = action_type
                eff_slot = slot_key_fn(cand) if slot_key_fn is not None else cand
                eff_cell = cell_idx_fn(cand) if cell_idx_fn is not None else None
                eff_virt = (
                    bool(is_virtual_slot_fn(cand))
                    if is_virtual_slot_fn is not None
                    else False
                )

            suppressed = self.is_suppressed(
                eff_type,
                eff_slot,
                cell_idx=eff_cell,
                is_virtual_slot=eff_virt,
                speedup_scale=speedup_scale,
                in_speedup=in_speedup,
                now_s=cur_ts,
            )
            out.append(not suppressed)
        return out

    def snapshot(self) -> dict[str, float]:
        """返回可读调试快照（不暴露内部可变字典）。"""
        out: dict[str, float] = {}
        for (atype, slot_key, is_virt, cell_idx), ts in self._last_executed_ts.items():
            if is_virt:
                out[f"{atype}:{slot_key}@cell={cell_idx!r}"] = ts
            else:
                out[f"{atype}:{slot_key}"] = ts
        return out


__all__ = [
    "DEFAULT_DEPLOY_COOLDOWN_S",
    "DEFAULT_RETREAT_COOLDOWN_S",
    "ActionCooldownGate",
    "extract_action_cooldown_key",
    "normalize_cooldown_action_type",
]
