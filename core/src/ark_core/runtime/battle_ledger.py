"""跨拍在场台账与部署生效/幽灵回滚核验（``bridge`` 与 ``client`` 唯一共用实现）。

职责：
1. 维护已部署编队干员的 ``(name, slot_index, row, col, direction)`` 跨拍台账；
2. 响应 ``Deploy`` / ``Retreat`` 更新在场记录与占格集合；
3. 提供「部署后下一拍 DP 未下降且手牌数未减少则回滚幽灵部署」的统一核验逻辑
   （与 ``bridge/loop_runner.py`` 的 ``_cost_dropped_ok`` 口径一致）；
4. 与 ``PerceptionStateBuilder.build_dynamic_raw(..., deployed=...)`` 直接对接，
   防止无台账导致同格重复部署或 ``slot_cell == -1`` 屏蔽技能/撤退。
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_PLAUSIBLE_DP: int = 99
_DIRECTION_TO_INDEX: dict[str, int] = {
    "RIGHT": 0,
    "DOWN": 1,
    "LEFT": 2,
    "UP": 3,
}


def direction_to_index(direction: str | int | None) -> int:
    """将朝向字符串（RIGHT/DOWN/LEFT/UP）或整数规范化为 0..3。"""
    if isinstance(direction, int) and not isinstance(direction, bool):
        return direction if 0 <= direction < 4 else 0
    return _DIRECTION_TO_INDEX.get(str(direction or "RIGHT").strip().upper(), 0)


@dataclass(frozen=True)
class DeployedUnitRecord:
    """在场编队干员单条台账记录。"""

    name: str
    slot_index: int
    row: int
    col: int
    direction: str = "RIGHT"
    skill_ready: bool = False
    hp_ratio_coarse: float = 1.0
    under_pressure: int = 0

    def to_state_dict(self, *, cols: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "slot_index": int(self.slot_index),
            "row": int(self.row),
            "col": int(self.col),
            "direction": str(self.direction),
            "direction_index": direction_to_index(self.direction),
            "skill_ready": bool(self.skill_ready),
            "hp_ratio_coarse": float(self.hp_ratio_coarse),
            "under_pressure": int(self.under_pressure),
        }
        if cols is not None and int(cols) > 0:
            out["cell_index"] = int(self.row) * int(cols) + int(self.col)
        return out


@dataclass(frozen=True)
class PendingDeployCheck:
    """待下一拍视觉核验的刚下发部署记录。"""

    name: str
    slot_index: int
    row: int
    col: int
    direction: str
    dp_before: int | None
    hand_count_before: int | None
    expected_cost: int | None = None
    tick_issued: int = 0


def is_dp_drop_confirmed(
    dp_before: int | None,
    dp_after: int | None,
    *,
    expected_cost: int | None = None,
    min_drop: int = 1,
) -> bool:
    """判定部署后是否观测到可信 DP 下降（含 ``DP > 99`` 脏读保护）。"""
    if dp_before is None or dp_after is None:
        return False
    if dp_before < 0 or dp_before > MAX_PLAUSIBLE_DP:
        return False
    if dp_after < 0 or dp_after > MAX_PLAUSIBLE_DP:
        return False
    drop = dp_before - dp_after
    if expected_cost is not None and expected_cost > 0:
        # 考虑拍间 1~3 点自然回费，允许观测降幅略小于标称费用
        return drop >= max(min_drop, int(expected_cost) - 3)
    return drop >= min_drop


def synthesize_operator_deployments(
    squad_names: Sequence[str],
    history: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """纯函数：从编队名册与动作历史合成常规干员在场映射（name -> {name,row,col,direction}）。"""
    squad_set = set(squad_names)
    deployed: dict[str, dict[str, Any]] = {}
    for act in history:
        atype = str(act.get("type") or "")
        name = str(act.get("name") or "")
        v9_kind = str(act.get("v9_kind") or "").strip().lower()
        if (
            not name
            or name not in squad_set
            or atype not in ("Deploy", "Retreat")
            or v9_kind in ("token", "stage_token", "summon", "stage_device")
        ):
            continue
        if atype == "Deploy":
            entry: dict[str, Any] = {"name": name}
            loc = act.get("location")
            if isinstance(loc, (list, tuple)) and len(loc) == 2:
                col_raw, row_raw = loc[0], loc[1]
                if (
                    isinstance(col_raw, numbers.Integral)
                    and not isinstance(col_raw, bool)
                    and isinstance(row_raw, numbers.Integral)
                    and not isinstance(row_raw, bool)
                ):
                    entry["row"] = int(row_raw)
                    entry["col"] = int(col_raw)
            elif "row" in act and "col" in act:
                row_raw, col_raw = act["row"], act["col"]
                if (
                    isinstance(row_raw, numbers.Integral)
                    and not isinstance(row_raw, bool)
                    and isinstance(col_raw, numbers.Integral)
                    and not isinstance(col_raw, bool)
                ):
                    entry["row"] = int(row_raw)
                    entry["col"] = int(col_raw)
            direction = act.get("direction")
            if isinstance(direction, str) and direction:
                entry["direction"] = direction
            deployed[name] = entry
        elif atype == "Retreat":
            deployed.pop(name, None)
    return deployed


class BattleLedger:
    """跨拍在场干员台账与部署未生效自动回滚器（``bridge`` 与 ``client`` 共用）。"""

    def __init__(self) -> None:
        self._deployed_by_slot: dict[int, DeployedUnitRecord] = {}
        self._pending_deploy: PendingDeployCheck | None = None
        self.ghost_rollbacks: int = 0

    def reset(self) -> None:
        self._deployed_by_slot.clear()
        self._pending_deploy = None
        self.ghost_rollbacks = 0

    @property
    def deployed_by_slot(self) -> dict[int, DeployedUnitRecord]:
        return dict(self._deployed_by_slot)

    @property
    def pending_deploy(self) -> PendingDeployCheck | None:
        return self._pending_deploy

    def occupied_cells(self, cols: int) -> set[int]:
        """返回当前台账已占用的扁平格索引集合 ``{row * cols + col}``。"""
        c = max(1, int(cols))
        return {rec.row * c + rec.col for rec in self._deployed_by_slot.values()}

    def deployed_records(self, *, cols: int | None = None) -> list[dict[str, Any]]:
        """返回按槽位升序排列的在场单位字典列表，可直接传入 ``build_dynamic_raw``。"""
        return [
            self._deployed_by_slot[k].to_state_dict(cols=cols)
            for k in sorted(self._deployed_by_slot)
        ]

    def record_deploy(
        self,
        *,
        slot_index: int,
        row: int,
        col: int,
        direction: str = "RIGHT",
        name: str = "",
        dp_before: int | None = None,
        hand_count_before: int | None = None,
        expected_cost: int | None = None,
        tick_index: int = 0,
    ) -> DeployedUnitRecord:
        """登记一次已下发部署，并挂起下一拍生效核验（若下一拍判定未生效则回滚）。"""
        s_idx = int(slot_index)
        eff_name = str(name).strip() or f"slot_{s_idx}"
        rec = DeployedUnitRecord(
            name=eff_name,
            slot_index=s_idx,
            row=int(row),
            col=int(col),
            direction=str(direction or "RIGHT"),
        )
        self._deployed_by_slot[s_idx] = rec
        self._pending_deploy = PendingDeployCheck(
            name=eff_name,
            slot_index=s_idx,
            row=int(row),
            col=int(col),
            direction=rec.direction,
            dp_before=dp_before,
            hand_count_before=hand_count_before,
            expected_cost=expected_cost,
            tick_issued=int(tick_index),
        )
        return rec

    def record_retreat(
        self,
        *,
        slot_index: int | None = None,
        row: int | None = None,
        col: int | None = None,
    ) -> DeployedUnitRecord | None:
        """撤退指定槽位或指定坐标格上的在场单位。"""
        if slot_index is not None and int(slot_index) in self._deployed_by_slot:
            removed = self._deployed_by_slot.pop(int(slot_index))
            if self._pending_deploy and self._pending_deploy.slot_index == removed.slot_index:
                self._pending_deploy = None
            return removed
        if row is not None and col is not None:
            for s_idx, rec in list(self._deployed_by_slot.items()):
                if rec.row == int(row) and rec.col == int(col):
                    self._deployed_by_slot.pop(s_idx)
                    if self._pending_deploy and self._pending_deploy.slot_index == s_idx:
                        self._pending_deploy = None
                    return rec
        return None

    def verify_or_rollback_pending_deploy(
        self,
        *,
        dp_now: int | None,
        hand_count_now: int | None,
    ) -> bool:
        """在下一拍核验挂起的部署是否生效；返回 ``True`` 表示触发了幽灵回滚。

        规则：
        - 只要 DP 出现可信下降（``is_dp_drop_confirmed``）或手牌数严格减少，即确认生效；
        - 若 DP 与手牌数均可用、且 DP 未下降同时手牌数未减少，判定为未落位并回滚该条台账。
        """
        pend = self._pending_deploy
        if pend is None:
            return False
        self._pending_deploy = None

        dp_dropped = is_dp_drop_confirmed(
            pend.dp_before,
            dp_now,
            expected_cost=pend.expected_cost,
        )
        hand_decreased = (
            pend.hand_count_before is not None
            and hand_count_now is not None
            and int(hand_count_now) < int(pend.hand_count_before)
        )
        if dp_dropped or hand_decreased:
            return False

        has_dp_evidence = (
            pend.dp_before is not None
            and dp_now is not None
            and 0 <= pend.dp_before <= MAX_PLAUSIBLE_DP
            and 0 <= dp_now <= MAX_PLAUSIBLE_DP
        )
        has_hand_evidence = pend.hand_count_before is not None and hand_count_now is not None
        if has_dp_evidence and has_hand_evidence:
            cur = self._deployed_by_slot.get(pend.slot_index)
            if cur is not None and cur.row == pend.row and cur.col == pend.col:
                self._deployed_by_slot.pop(pend.slot_index, None)
                self.ghost_rollbacks += 1
                return True
        return False


__all__ = [
    "MAX_PLAUSIBLE_DP",
    "BattleLedger",
    "DeployedUnitRecord",
    "PendingDeployCheck",
    "direction_to_index",
    "is_dp_drop_confirmed",
    "synthesize_operator_deployments",
]
