"""优先复用成功操作轴，拒绝动作后交回本地策略调整。"""

import hashlib
import json
from copy import deepcopy
from typing import Any


class StrategyPolicy:
    """既可接人提供的轴，也可复用AI已成功的轴；无轴时由本地策略决策。"""

    def __init__(self, local_policy: Any) -> None:
        self.local = local_policy
        self.axis, self.position, self.waiting = [], 0, False
        self.decision_source = "unknown"
        self.decision_deadline_ns: int | None = None

    def reset(self, stage: dict, team: list) -> None:
        self.local.reset(stage, team)
        self.decision_source = "unknown"
        self.decision_deadline_ns = None
        self.axis_source = stage.get("axis_source", "provided_axis")
        self.axis = (
            []
            if stage.get("teacher_only") is True
            else deepcopy(stage.get("preferred_axis") or stage.get("axis") or [])
        )
        previous = -1
        for step in self.axis:
            if (
                type(step.get("at_ms")) is not int
                or step["at_ms"] < previous
                or not isinstance(step.get("action"), dict)
            ):
                raise ValueError("操作轴必须包含有序时刻和明确动作")
            previous = step["at_ms"]
        self.position, self.waiting = 0, False

    def candidates(self, observation: Any, history: list[dict]) -> list[dict]:
        self.decision_deadline_ns = None
        if not self.axis:
            choices = self.local.candidates(observation, history)
            self.decision_source = getattr(self.local, "decision_source", "unknown")
            self.decision_deadline_ns = getattr(self.local, "decision_deadline_ns", None)
            return choices
        if self.position >= len(self.axis) or self.waiting:
            return []
        now = (observation.features or {}).get("t_ms")
        if type(now) is not int:
            return []
        step = self.axis[self.position]
        if now < step["at_ms"]:
            return []
        # 约束只从当前明确字段判断，未知不当作费用够或技能就绪。
        current = (observation.features or {}).get("observed", {})
        for name, required in step.get("minimum_observed", {}).items():
            value = current.get(name)
            if type(value) not in (int, float) or value < required:
                return []
        self.waiting = True
        self.decision_source = self.axis_source
        return [dict(step["action"])]

    def _axis_digest(self) -> str:
        return hashlib.sha256(json.dumps(self.axis, sort_keys=True).encode()).hexdigest()

    def paused_state(self) -> dict | None:
        if self.axis:
            if self.waiting:
                return None
            return {"axis_digest": self._axis_digest(), "position": self.position}
        callback = getattr(self.local, "paused_state", None)
        state = callback() if callable(callback) else None
        return {"local": state} if state is not None else None

    def restore_paused_state(self, state: dict) -> None:
        if "local" in state:
            self.local.restore_paused_state(state["local"])
            self.axis = []
            return
        position = state.get("position")
        if not self.axis or state.get("axis_digest") != self._axis_digest():
            raise ValueError("暂停前后的操作轴不一致")
        if type(position) is not int or not 0 <= position <= len(self.axis):
            raise ValueError("暂停记录缺少可核实的操作轴进度")
        self.position, self.waiting = position, False

    def acknowledge(self, applied: bool | None) -> None:
        if not self.axis:
            if hasattr(self.local, "acknowledge"):
                self.local.acknowledge(applied)
            return
        if applied is True:
            self.position += 1
            self.waiting = False
        elif applied is False:
            self.axis = []  # 当前轴被明确拒绝，下一观察交给本地策略重新决策。
            self.waiting = False
