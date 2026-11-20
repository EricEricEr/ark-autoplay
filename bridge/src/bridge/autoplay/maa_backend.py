"""复用MAA导航、编队壳和逐动作通道，补给与界面读数必须有明确绑定。"""

import json
import time
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

from ark_core.autoplay.evidence_contract import (
    CONTRACT_VERSION,
    execution_receipt,
    execution_snapshot,
    frame_matches,
    frame_ref,
    snapshot_observation,
    unit_location,
)
from ark_core.autoplay.features import action_allowed
from ark_core.autoplay.runtime import Observation
from ark_core.autoplay.team import Selection


class MaaGameBackend:
    """界面观察器返回可核实事实；未知暂停状态不盲点暂停键。"""

    evidence_contract_version = 2

    def __init__(
        self,
        driver,
        observer: Callable[[], Observation],
        work: Path,
        *,
        device_key: str,
        navigate: Callable[[dict], bool],
        pause_xy: tuple[int, int],
        supply: Callable[[str], bool | None],
        recover: Callable[[], bool],
        exit_battle: Callable[[], bool | None],
        channel_factory=None,
        resume_xy: tuple[int, int] | None = None,
    ):
        self.driver, self.observer, self.work = driver, observer, Path(work).resolve()
        if self.work.drive.upper() == "C:":
            raise ValueError("项目资料请选择非C盘目录")
        if (
            not device_key
            or len(pause_xy) != 2
            or any(type(v) is not int or v < 0 for v in pause_xy)
        ):
            raise ValueError("设备身份或已校准暂停位置无效")
        self.device_key, self.navigate, self.pause_xy = device_key, navigate, pause_xy
        self.supply_handler, self.recover_handler, self.exit_handler = (
            supply,
            recover,
            exit_battle,
        )
        self.channel_factory = channel_factory
        self.channel = None
        self.shell = None
        self.team = []
        self.resume_xy = resume_xy
        self.observed_operations: dict[str, bool | None] = {}
        self.requested_locations: dict[str, list[int]] = {}
        self.command_receipts: list[dict] = []
        self.execution_context: dict[str, tuple[dict, Observation]] = {}
        self.expected_account: str | None = None
        self.last_confirmation_observation: Observation | None = None
        self.last_entry_observation: Observation | None = None
        self.verified_briefing: Observation | None = None
        self.control_handoff_verified = True
        self._journal: Callable[[str, str, dict | bool | None], None] | None = None
        self._identity: Callable[[], dict] | None = None

    def configure_observation_contract(
        self,
        journal: Callable[[str, str, dict | bool | None], None],
        identity: Callable[[], dict],
    ) -> None:
        self._journal, self._identity = journal, identity

    def observe(self) -> Observation:
        return self.observer()

    def prepare(self, stage: dict, team: list[Selection]) -> None:
        """只导航到准备界面；开战由预算持久化后的begin独立执行。"""
        if not stage.get("stage_code"):
            raise ValueError("开发者资料缺少真实游戏关卡编号")
        if not self.navigate(stage):
            raise RuntimeError("未核实进入目标关卡准备界面")
        if self.evidence_contract_version == CONTRACT_VERSION:
            proof = self.observe()
            raw = (proof.features or {}).get("observed", {})
            if (
                proof.account != self.expected_account
                or proof.stage_code != stage["stage_code"]
                or proof.operation_type != stage.get("operation_type", "normal")
                or proof.in_battle is not False
                or proof.result is not None
                or raw.get("stage_preview") is not True
                or raw.get("auto_deploy_active") is not False
            ):
                raise PermissionError("准备页的关卡、难度、账号或代理关闭状态尚未核实")
            self.verified_briefing = proof
        operators = []
        for choice in team:
            slot = stage.get("skill_slots", {}).get(choice.name, {}).get(choice.skill)
            if slot is None and choice.skill in ("1", "2", "3"):
                slot = int(choice.skill)
            if type(slot) is not int or slot not in (1, 2, 3):
                raise ValueError("所选技能缺少已确认的游戏槽位")
            operators.append({"name": choice.name, "skill": slot})
        self.work.mkdir(parents=True, exist_ok=True)
        self.shell = self.work / "formation.json"
        self.shell.write_text(
            json.dumps(
                {
                    "stage_name": stage["stage_code"],
                    "opers": operators,
                    "actions": [],
                    "minimum_required": "v4.0.0",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.team = list(team)
        self.requested_locations.clear()
        self.bind_stage_channel(stage)

    def bind_stage_channel(self, stage: dict) -> None:
        if self.channel_factory:
            self.channel = self.channel_factory(stage["stage_code"])
        else:
            from bridge.loop_runner import MaaAppendPerActionChannel

            self.channel = MaaAppendPerActionChannel(self.driver, stage["stage_code"], 15.0, 0.0)

    def begin(self, stage: dict) -> bool | None:
        if self.shell is None:
            raise RuntimeError("尚未完成编队准备")
        borrowed = [choice for choice in self.team if choice.borrowed]
        self.last_entry_observation = None
        self.control_handoff_verified = True
        if len(borrowed) > 1:
            raise ValueError("现有MAA执行通道仅支持一名指定助战")
        params = {
            "filename": str(self.shell),
            "formation": True,
            "support_unit_usage": 2 if borrowed else 0,
            "use_sanity_potion": False,
        }
        if "formation_index" in stage:
            index = stage["formation_index"]
            if type(index) is not int or index not in (1, 2, 3, 4):
                raise ValueError("编队编号必须为1到4")
            params["formation_index"] = index
        if borrowed:
            params["support_unit_name"] = borrowed[0].name
        mark = self.driver.mark()
        if self.driver.append_task("Copilot", params) <= 0 or not self.driver.start():
            return None  # 接口拒绝不能证明游戏完全没有扣费。
        # 空动作编队链可能很晚才退出；首次确认战斗画面就交给策略，
        # 不把整条链的结束时刻当成开战时刻。
        deadline = time.monotonic() + stage.get("formation_timeout_s", 120)
        cursor = mark
        while time.monotonic() < deadline:
            observation = self.observe()
            if observation.in_battle is True:
                if (
                    self.expected_account is not None
                    and observation.account != self.expected_account
                ):
                    return None
                self.last_entry_observation = observation
                running = getattr(self.driver, "running", None)
                if callable(running) and running():
                    # 此任务由本后端生成且actions为空；确认开战后结束编队宿主，
                    # 让逐动作通道取得SDK，而不是把战斗等待到自然结束。
                    self.control_handoff_verified = False
                    if self.driver.stop():
                        while running() and time.monotonic() < deadline:
                            time.sleep(stage.get("formation_poll_s", 0.2))
                        self.control_handoff_verified = not running()
                return True
            events = getattr(self.driver, "events_since", None)
            if callable(events):
                fresh, cursor = cast(tuple[list[Any], int], events(cursor))
                if any(event.msg in ("TaskChainError", "TaskChainStopped") for event in fresh):
                    return None
            time.sleep(stage.get("formation_poll_s", 0.2))
        return None

    def pause_game(self) -> bool:
        before = self.observe()
        if before.paused is True:
            return True
        if before.in_battle is not True or before.paused is not False:
            return False
        self.driver.tap(*self.pause_xy)
        return self.observe().paused is True

    def execute_timed(self, action: dict, operation: str, deadline_ns: int) -> bool | None:
        return self.execute(action, operation, deadline_ns=deadline_ns)

    def execute(
        self, action: dict, operation: str, *, deadline_ns: int | None = None
    ) -> bool | None:
        if action.get("type") not in (
            "Deploy",
            "Skill",
            "Retreat",
            "SpeedUp",
            "BulletTime",
        ):
            raise ValueError("教师不能通过战术动作绕过任务资源管理")
        if operation in self.observed_operations:
            return self.observed_operations[operation]
        if deadline_ns is not None and time.monotonic_ns() > deadline_ns:
            return False
        if self.channel is None:
            raise RuntimeError("逐动作通道尚未准备")
        if not self.control_handoff_verified:
            raise PermissionError("编队链尚未确认交出控制，未下发战术命令")
        before = self.observe()
        if self.expected_account is not None and before.account != self.expected_account:
            raise PermissionError("命令前的独立截图未确认任务账号，未下发操作")
        if before.in_battle is not True:
            raise PermissionError("命令前未确认战斗画面，未下发操作")
        if before.paused is not False:
            raise PermissionError("命令前未确认游戏正在运行，未下发操作")
        strict = self.evidence_contract_version == CONTRACT_VERSION
        if strict and (
            self._journal is None
            or self._identity is None
            or not frame_matches(frame_ref(before), **self._identity())
        ):
            raise PermissionError("命令缺少同局当前画面支持，未下发")
        if strict and (
            not isinstance(before.features, dict) or not action_allowed(before.features, action)
        ):
            # 新画面已让原候选失效。此时没有启动执行器，可在下一帧重新决策。
            return False
        command = dict(action)
        location_basis = None
        if action["type"] in ("Skill", "Retreat") and (strict or "location" not in command):
            raw = (before.features or {}).get("observed", {})
            location = unit_location(raw, action.get("name"))
            if location is not None:
                command["location"] = location
                location_basis = "current_observation"
            elif strict:
                return False
            elif action.get("name") in self.requested_locations:
                # An execution target is an attempted location, not an observed unit.
                # Never insert this fallback into the model's live-state fields.
                command["location"] = self.requested_locations[action["name"]].copy()
                location_basis = "last_submitted_deploy_actual_position_unconfirmed"
        journal = self._journal
        if deadline_ns is not None and time.monotonic_ns() > deadline_ns:
            return False
        if strict:
            if journal is None:
                raise RuntimeError("动作写前日志未绑定")
            journal(operation, "started", execution_snapshot(before, action))
        self.on_command_before(operation, action, before)
        if deadline_ns is not None and time.monotonic_ns() > deadline_ns:
            if strict and journal is not None:
                journal(operation, "not_submitted", False)
            return False
        self.observed_operations[operation] = None
        self.execution_context[operation] = (deepcopy(action), before)
        receipt = {
            "schema": f"autoplay_execution/{self.evidence_contract_version}",
            "operation": operation,
            "action": deepcopy(action),
            "command": command,
            "location_basis": location_basis,
            "submitted": True,
            "transport_acknowledged": None,
            "applied": None,
            "actual_action_success_verified": False,
            "receipt_scope": "pending_observation",
        }
        self.command_receipts.append(receipt)
        transport = self.channel.push_actions([command])
        receipt["transport_acknowledged"] = transport
        if strict and journal is not None:
            journal(operation, "transport", transport)
        if action["type"] == "Deploy" and action.get("name") and "location" in action:
            self.requested_locations[action["name"]] = list(action["location"])
        self.resolve_execution(operation)
        return self.observed_operations[operation]

    def on_command_before(self, operation: str, action: dict, before: Observation) -> None:
        """保存证据的后端可在这里处理同一张下发前画面。"""

    def execution_receipt(self, operation: str) -> dict | None:
        """读回独立回执，调用方不能据SDK布尔值写入执行历史。"""
        rows = [row for row in self.command_receipts if row["operation"] == operation]
        return deepcopy(rows[-1]) if rows else None

    def resolve_execution(self, operation: str) -> bool | None:
        """用较新的画面继续核对既有命令；永远不重发该操作。"""
        if operation not in self.execution_context:
            return None
        if self.observed_operations.get(operation) is True:
            return True
        action, before = self.execution_context[operation]
        record = next(
            row for row in reversed(self.command_receipts) if row["operation"] == operation
        )
        try:
            after = self.observe()
        except (OSError, RuntimeError, TimeoutError) as error:
            record["effect_reason"] = "命令下发后无法取得确认画面：" + str(error)
            return None
        self.last_confirmation_observation = after
        proof = execution_receipt(
            operation,
            action,
            before,
            after,
            record["transport_acknowledged"],
            version=self.evidence_contract_version,
        )
        record.update(proof)
        self.observed_operations[operation] = proof["applied"]
        return self.observed_operations[operation]

    def observe_for_verification(
        self, identity: dict, pending: dict | None
    ) -> tuple[Observation, dict | None]:
        """读取当前画面及持久化前帧，不从恢复流程调用通道。"""
        after = self.observe()
        if not pending or pending.get("transport_acknowledged") is not True:
            return after, None
        snapshot = pending.get("before_snapshot") or {}
        if not frame_matches(snapshot.get("frame"), **identity):
            return after, None
        proof = execution_receipt(
            pending["id"],
            pending["action"],
            snapshot_observation(snapshot),
            after,
            True,
            version=CONTRACT_VERSION,
        )
        return after, proof

    def resume_game(self) -> bool:
        before = self.observe()
        if before.paused is False:
            return True
        if before.paused is not True or self.resume_xy is None:
            return False
        self.driver.tap(*self.resume_xy)
        return self.observe().paused is False

    def supply(self, kind: str, operation: str) -> bool | None:
        if operation in self.observed_operations:
            return self.observed_operations[operation]
        if kind not in ("medicine", "originite"):
            raise ValueError("未知补给类型")
        self.observed_operations[operation] = None
        self.observed_operations[operation] = self.supply_handler(kind)
        return self.observed_operations[operation]

    def recover(self) -> bool:
        """由服务的共享15分钟窗口限流后，才调用已配置恢复流程。"""
        return self.recover_handler()

    def exit_battle(self) -> bool | None:
        return self.exit_handler()
