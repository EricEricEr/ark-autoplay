"""将任务状态机、编队、策略与游戏后端连接；后端可用离线回放验收。"""

import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .evidence_contract import CONTRACT_VERSION, frame_ref, settlement_verified
from .review import fingerprint, remember_plan, review_failure, successful_plan
from .store import TaskStore
from .task import Task
from .team import (
    Operator,
    Selection,
    TeamRules,
    may_change_preset,
    plan_team,
    validate_team,
)


@dataclass
class Observation:
    """只有已核实身份才填account；None不自动变成任务账号。"""

    account: str | None
    in_battle: bool | None
    paused: bool | None = None
    sanity: int | None = None
    supplies: dict[str, int] = field(default_factory=dict)
    result: dict | None = None
    features: Any = None
    evidence: list[dict] = field(default_factory=list)
    frame_id: str | None = None
    capture_ns: int | None = None
    attempt_scope: str | None = None
    stage_code: str | None = None
    operation_type: str | None = None
    pixels_sha256: str | None = None


class GameBackend(Protocol):
    """真实后端仅使用截图、现有MAA接口和模拟输入。"""

    device_key: str

    def observe(self) -> Observation: ...
    def prepare(self, stage: dict, team: list[Selection]) -> None: ...
    def begin(self, stage: dict) -> bool | None: ...
    def pause_game(self) -> bool: ...
    def resume_game(self) -> bool: ...
    def execute(self, action: dict, operation: str) -> bool | None: ...
    def supply(self, kind: str, operation: str) -> bool | None: ...
    def recover(self) -> bool: ...
    def exit_battle(self) -> bool | None: ...


class Policy(Protocol):
    """策略可以为本地教师或已有操作轴，不接受云端模型代打。"""

    def reset(self, stage: dict, team: list[Selection]) -> None: ...
    def candidates(self, observation: Observation, history: list[dict]) -> list[dict]: ...


class AutoplayService:
    """所有输入前先持久化预算或操作编号；UI与运行线程共享互斥锁。"""

    def __init__(
        self,
        store: TaskStore,
        task: Task,
        backend: GameBackend,
        policy: Policy,
        roster: list[Operator],
        clock: Callable[[], float] = time.time,
    ):
        self.store, self.task, self.backend, self.policy, self.roster, self.clock = (
            store,
            task,
            backend,
            policy,
            roster,
            clock,
        )
        self.lock = threading.RLock()
        self.current_plan: dict | None = None
        self.last_observation: Observation | None = None
        self.pause_signal = threading.Event()
        if getattr(backend, "simulation_only", False):
            self.task.simulation_only = True
        version = getattr(backend, "evidence_contract_version", None)
        if type(version) is int and version in (2, CONTRACT_VERSION):
            self.task.evidence_contract_version = version
            setattr(backend, "expected_account", self.task.account)
        if version == CONTRACT_VERSION:
            configure = getattr(backend, "configure_observation_contract", None)
            if not callable(configure):
                raise TypeError("新版后端须连接动作持久化与本局身份")
            configure(self._save_transport, self.task.evidence_identity)

    def _save_transport(self, operation: str, phase: str, value: dict | bool | None) -> None:
        if phase == "started" and self.pause_signal.is_set():
            raise PermissionError("暂停请求已到达，命令尚未提交")
        self.task.record_input_transport(operation, phase, value)
        self.save()

    def save(self) -> None:
        self.store.save(self.task)

    def refresh_permissions(self) -> None:
        auth = self.store.account_authorization(self.task.account)
        self.task.resources.medicine_allowed = auth["medicine"]
        self.task.resources.originite_allowed = auth["originite"]
        self.task.support_enabled = self.store.global_support()

    def user_start(self, *, one_stage: bool = False) -> None:
        with self.lock:
            readiness = getattr(self.backend, "validation_readiness", None)
            if callable(readiness):
                report = readiness()
                if not isinstance(report, dict) or report.get("ready") is not True:
                    self.task.state, self.task.reason = (
                        "paused",
                        "实时观测尚不能核实动作效果，未开始新对局",
                    )
                    self.save()
                    return
            observation = self.backend.observe()
            self.last_observation = observation
            self.task.observe_account(observation.account)
            self.task.continue_mode = "one" if one_stage else "all"
            self.refresh_permissions()
            if (
                observation.account is None
                and self.task.active is not None
                and self.task.requires_battle_choice
                and (observation.in_battle is not False or observation.paused is True)
            ):
                self.task.state, self.task.reason = (
                    "awaiting_battle_choice",
                    "请核对当前账号并选择继续战斗或退出重开",
                )
                self.save()
                return
            self.task.start(user_requested=True, current_battle=observation.in_battle)
            self.save()
            if self.task.state == "running" and observation.paused is True:
                self._resume_game()

    def _resume_game(self) -> None:
        try:
            observation = self.backend.observe()
            if not self.task.observe_account(observation.account):
                self.task.state, self.task.reason = "paused", "账号尚未核对，任务继续暂停"
            else:
                if self.task.active and self.task.active.pop("paused_continuity", None):
                    self.save()
                if not self.backend.resume_game():
                    self.task.state, self.task.reason = "paused", "游戏恢复尚未确认，任务继续暂停"
        except (OSError, RuntimeError) as error:
            self.task.state, self.task.reason = "paused", str(error)
        self.save()

    def user_pause(self) -> None:
        self.pause_signal.set()
        with self.lock:
            self.task.request_pause()
            self.pause_signal.clear()
            self.save()

    def note_human_input(self) -> None:
        """由实际输入监听器调用，不把点击接管按钮当成已进行战术操作。"""
        with self.lock:
            self.task.mark_human_input()
            self.save()

    def user_take_over(self) -> None:
        with self.lock:
            self.task.take_over(user_requested=True)
            self.save()

    def user_hand_back(self) -> None:
        with self.lock:
            self.task.hand_back(user_requested=True)
            self.save()
            observation = self.backend.observe()
            if observation.paused is True:
                self._resume_game()

    def user_battle_choice(self, choice: str, *, account_confirmed: bool = False) -> None:
        with self.lock:
            if self.task.last_account_observation is None and account_confirmed is True:
                callback = getattr(self.backend, "confirm_account", None)
                if not callable(callback):
                    raise PermissionError("当前后端不能确认账号")
                callback(self.task.account)
                self.task.observe_account(self.task.account)
                self.task.notices.append(
                    {"kind": "account_confirmed_by_user", "account": self.task.account}
                )
            self.task.choose_battle(choice, user_requested=True)
            self.save()
            if choice == "restart":
                result = self.backend.exit_battle()
                if result is not True:
                    self.task.state, self.task.reason = (
                        "paused",
                        "退出重开执行结果未确认",
                    )
                    self.save()
                elif self.task.active is None:
                    self.task.state, self.task.reason = "running", ""
                    self.save()
            else:
                active = self.task.active
                if active is None:
                    raise PermissionError("缺少当前战斗归属")
                key = active["stage"]
                plan = active.get("plan")
                if plan:
                    self.current_plan = plan
                    restore = getattr(self.backend, "restore_context", None)
                    team = [Selection(**s) for s in plan["team"]]
                    try:
                        restored = (
                            restore(self.task.stages[key], team) if callable(restore) else None
                        )
                    except (PermissionError, ValueError, OSError, RuntimeError) as error:
                        self.task.state = "awaiting_battle_choice"
                        self.task.requires_battle_choice = True
                        self.task.reason = str(error)
                        self.save()
                        return
                    if restored is not True:
                        self.policy.reset(self.task.stages[key], team)
                elif callable(getattr(self.backend, "restore_context", None)):
                    self.task.state = "awaiting_battle_choice"
                    self.task.requires_battle_choice = True
                    self.task.reason = "已保存对局缺少可核实的编队及策略状态"
                    self.save()
                    return
                if self.backend.observe().paused is True:
                    self._resume_game()

    def _team(self, stage: dict) -> list[Selection]:
        raw = dict(stage.get("team_rules", {}))
        raw["allow_support"] = self.task.support_enabled
        for name in ("banned_operators", "banned_support", "locked_support"):
            raw[name] = set(raw.get(name, []))
        raw["banned_skills"] = {tuple(x) for x in raw.get("banned_skills", [])}
        rules = TeamRules(**raw)
        preset = [Selection(**row) for row in stage.get("preset", [])]
        reviews = [
            e
            for result in self.task.results
            if result["stage"] == stage["key"]
            for e in result["evidence"]
        ]
        if stage.get("mode", "preset") == "preset" and not may_change_preset(
            rules, stage["failures"], reviews
        ):
            validate_team(preset, self.roster, rules)
            return preset
        reused = successful_plan(stage)
        if reused:
            team = [Selection(**x) for x in reused["team"]]
            try:
                validate_team(team, self.roster, rules)
                return team
            except (ValueError, PermissionError):
                pass  # 旧经验不越过当前账号、禁用、锁定及助战权限。
        # 同等机制覆盖下，降低反复失败阵容中成员的优先级；不穷举全部组合。
        penalties = {}
        for record in stage.get("plans", []):
            if record["successes"]:
                continue
            for selected in record["plan"]["team"]:
                penalties[selected["name"]] = (
                    penalties.get(selected["name"], 0) + record["failures"]
                )

        def score(op, skill):
            priority = stage.get("operator_priorities", {}).get(op.name, 0)
            return float(priority) - float(penalties.get(op.name, 0))

        team, rationale = plan_team(
            self.roster,
            rules,
            set(stage.get("required_tags", [])),
            score,
            consider_support=stage["failures"] > 0,
        )
        stage["last_team_rationale"] = rationale
        return team

    def _start_next(self, observation: Observation) -> None:
        key = self.task.next_stage()
        self.save()
        if key is None:
            return
        stage = self.task.stages[key]
        if stage["consumes_sanity"] and (
            observation.sanity is None or observation.sanity < stage["sanity_cost"]
        ):
            if observation.sanity is None:
                self.task.state, self.task.reason = "paused", "当前理智尚未核实"
                self.save()
                return
            kind = self.task.resources.next_supply(self.task.account, observation.supplies)
            if kind is None:
                self.task.insufficient_sanity()
                self.save()
                return
            import uuid

            operation = uuid.uuid4().hex
            self.task.resources.reserve(operation, self.task.account, kind, observation.supplies)
            self.save()
            used = self.backend.supply(kind, operation)
            self.task.resources.confirm(operation, used)
            if used is None:
                self.task.state, self.task.reason = (
                    "paused",
                    "补给结果未知，核实前不重复补给",
                )
            self.save()
            return  # 下一拍重新读取理智，不按预计恢复量推算。
        try:
            team = self._team(stage)
        except (ValueError, PermissionError, TypeError) as error:
            self.task.state, self.task.reason = "paused", str(error)
            self.save()
            return
        reused = successful_plan(stage)
        if reused and reused.get("team") == [asdict(x) for x in team]:
            reference_axis = reused.get("axis", [])
            axis_source = "reused_axis"
        else:
            reference_axis = stage.get("axis", [])
            axis_source = "provided_axis"
        self.current_plan = {
            "team": [asdict(x) for x in team],
            "mode": stage.get("mode", "preset"),
            "axis": [],
            "timing_basis": "observation_before_command_not_exact_click",
        }
        # 编队导航期间没有开战扣费；只有准备成功后才预占。
        self.backend.prepare(stage, team)
        refreshed = self.backend.observe()
        if not self.task.observe_account(refreshed.account):
            self.save()
            return
        if self.pause_signal.is_set():
            self.pause_signal.clear()
            self.task.request_pause()
            self.save()
            return
        self.task.begin_attempt(key, refreshed.sanity)
        active = self.task.active
        if active is None:
            raise RuntimeError("开战预占没有产生对应任务尝试")
        active["plan"] = self.current_plan
        self.policy.reset(
            {**stage, "preferred_axis": reference_axis, "axis_source": axis_source}, team
        )
        active["teacher_checkpoint_sha256"] = getattr(
            self.policy, "teacher_checkpoint_sha256", None
        )
        self.save()
        entered = self.backend.begin(stage)
        if entered is True:
            entry = getattr(self.backend, "last_entry_observation", None)
            self.task.entered_battle(evidence=frame_ref(entry) if entry is not None else None)
            if self.task.evidence_contract_version == CONTRACT_VERSION and not active.get(
                "entry_observation"
            ):
                self.task.state, self.task.reason = (
                    "paused",
                    "已看到战斗画面，关卡与难度归属仍需核实",
                )
            if getattr(self.backend, "control_handoff_verified", True) is not True:
                self.task.state, self.task.reason = (
                    "paused",
                    "已确认开战，编队链尚未交出控制，保留对局等待核实",
                )
        elif entered is False:
            self.task.finish_attempt(
                victory=None,
                refund=stage["sanity_cost"],
                evidence=[
                    {
                        "kind": "not_entered",
                        "verified": True,
                        "evidence_id": "backend_begin_rejected",
                    }
                ],
            )
        else:
            self.task.state, self.task.reason = "paused", "开战结果未知，已保留扣费预占"
        self.save()

    def tick(self) -> None:
        """一次观察及至多一次战术输入；不在暂停状态后台恢复。"""
        with self.lock:
            if self.task.state not in ("running", "pausing", "manual", "restarting"):
                return
            try:
                if self.pause_signal.is_set():
                    self.task.request_pause()
                    self.pause_signal.clear()
                    self.save()
                observation = self.backend.observe()
                self.last_observation = observation
                if not self.task.observe_account(observation.account):
                    self.save()
                    return
                self.refresh_permissions()
                if observation.result is not None and self.task.active:
                    if self.task.evidence_contract_version == 2:
                        entry = self.task.active.get("entry_observation", {})
                        if not settlement_verified(
                            observation, self.task.account, entry.get("attempt_scope")
                        ):
                            self.task.state, self.task.reason = (
                                "paused",
                                "结算字段缺少同帧画面证据，保留对局待核实",
                            )
                            self.save()
                            return
                    plan = self.current_plan or self.task.active.get("plan", {})
                    result = self.task.finish_attempt(
                        **observation.result, evidence=observation.evidence
                    )
                    stage = self.task.stages[result["stage"]]
                    review = review_failure(observation.evidence)
                    stage["last_review"] = review
                    if (
                        result["entered"]
                        and plan
                        and (
                            self.task.evidence_contract_version < CONTRACT_VERSION
                            or result.get("action_effects_unverified") == 0
                        )
                    ):
                        remember_plan(
                            stage,
                            plan,
                            success=result["passed"],
                            result_id=result["attempt"],
                            review=review,
                        )
                    if not result["passed"] and stage.get("alternate_same_stage_modes") is True:
                        siblings = [
                            key
                            for key in self.task.queue
                            if key != result["stage"]
                            and self.task.stages[key]["stage_id"] == stage["stage_id"]
                            and self.task.stages[key].get("alternate_same_stage_modes") is True
                        ]
                        if len(siblings) == 1 and len(self.task.queue) == 2:
                            self.task.queue = [siblings[0], result["stage"]]
                    self.current_plan = None
                    self.save()
                    return
                if self.task.state in ("manual", "restarting"):
                    return
                if self.task.state == "pausing":
                    self.task.pause_result(observation.paused is True or self.backend.pause_game())
                    checkpoint = getattr(self.backend, "save_pause_continuity", None)
                    if self.task.state == "paused" and self.task.active and callable(checkpoint):
                        checkpoint(observation)
                    self.save()
                    if self.task.state != "pausing":
                        return
                if self.task.active is None:
                    self._start_next(observation)
                    return
                if observation.in_battle is None:
                    self.task.reason = "等待战斗或结算画面识别，暂不下发动作"
                    self.save()
                    return
                if observation.in_battle is not True:
                    self.task.state, self.task.reason = (
                        "paused",
                        "战斗状态或结算证据未知，等待核实",
                    )
                    self.save()
                    return
                self.task.entered_battle(evidence=frame_ref(observation))
                if (
                    self.task.evidence_contract_version == CONTRACT_VERSION
                    and isinstance(observation.features, dict)
                    and observation.features.get("observed", {}).get("auto_deploy_active") is True
                ):
                    self.task.active["auto_deploy_seen"] = True
                    self.task.state, self.task.reason = (
                        "paused",
                        "检测到游戏代理已打开，暂停自主控制",
                    )
                    self.save()
                    return
                if observation.paused is not False:
                    return
                if not self.task.ai_input_allowed:
                    return
                # 失败证据只排除明确被拒的动作，不伪造可行落点或损伤数值。
                bad = set()
                stage = self.task.stages[self.task.active["stage"]]
                for record in stage.get("plans", []):
                    for review in record["reviews"]:
                        bad.update(review["avoid_action_fingerprints"])
                choices = self.policy.candidates(observation, self.task.executed_history)
                if self.pause_signal.is_set():
                    self.task.request_pause()
                    self.pause_signal.clear()
                    self.save()
                    return  # 推理期间收到暂停，先让下一控制拍尝试暂停游戏。
                action = next((a for a in choices if fingerprint(a) not in bad), None)
                if action is None:
                    callback = getattr(self.policy, "acknowledge", None)
                    if choices and callable(callback):
                        callback(False)
                    return
                source = getattr(self.policy, "decision_source", "unknown")
                deadline_ns = getattr(self.policy, "decision_deadline_ns", None)
                operation = self.task.issue_input(action, source=source)
                self.save()
                execute_timed = getattr(self.backend, "execute_timed", None)
                if deadline_ns is not None and callable(execute_timed):
                    timed_result = execute_timed(action, operation, deadline_ns)
                    applied = timed_result if isinstance(timed_result, bool) else None
                else:
                    applied = self.backend.execute(action, operation)
                if applied is False and self.task.cancel_unsubmitted_input():
                    callback = getattr(self.policy, "acknowledge", None)
                    if callable(callback):
                        callback(False)
                    self.save()
                    return
                receipt = None
                if self.task.evidence_contract_version >= 2:
                    from .evidence_contract import valid_execution

                    reader = getattr(self.backend, "execution_receipt", None)
                    value = reader(operation) if callable(reader) else None
                    receipt = value if isinstance(value, dict) else None
                    applied = True if valid_execution(receipt, operation, action) else None
                applied = self.task.input_receipt(operation, applied, evidence=receipt)
                accepted = getattr(self.backend, "accept_verified_action", None)
                if applied is True and callable(accepted):
                    accepted(action)
                if applied is True and self.task.active and self.current_plan is not None:
                    timing = (
                        (observation.features or {}).get("t_ms")
                        if isinstance(observation.features, dict)
                        else None
                    )
                    if type(timing) is int:
                        self.current_plan["axis"].append({"at_ms": timing, "action": dict(action)})
                callback = getattr(self.policy, "acknowledge", None)
                if callable(callback):
                    callback(applied)
                self.save()

            except (OSError, TimeoutError, ConnectionError) as error:
                if self.task.state == "manual":
                    self.task.reason = "人工接管期间观测中断，自动输入保持停止"
                    self.save()
                    return
                allowed, window = self.store.claim_recovery(self.backend.device_key, self.clock())
                self.task.recovery = window
                if not allowed:
                    self.task.state, self.task.reason = (
                        "paused",
                        "15分钟内恢复次数已达3次，等待用户处理",
                    )
                    self.save()
                    return
                self.save()
                try:
                    recovered = self.backend.recover()
                except (OSError, TimeoutError, ConnectionError, RuntimeError):
                    recovered = False
                self.task.recovery_result(recovered)
                if self.task.state != "paused":
                    self.task.reason = str(error) if not recovered else ""
                if self.task.pending_input:
                    self.task.state, self.task.reason = (
                        "paused",
                        "连接已处理，但上次输入结果未知，核实前不重复下发",
                    )
                elif any(row["state"] == "pending" for row in self.task.resources.uses.values()):
                    self.task.state, self.task.reason = (
                        "paused",
                        "补给结果仍未确认，核实前不重复补给",
                    )
                self.save()
            except (
                ValueError,
                PermissionError,
                KeyError,
                TypeError,
                RuntimeError,
            ) as error:
                self.task.cancel_unsubmitted_input()
                self.task.state, self.task.reason = "paused", str(error)
                self.save()

    def verify_pending_input(self) -> bool | None:
        """只核对既有待确认操作，不重发、不恢复暂停任务。"""
        with self.lock:
            pending = self.task.pending_input
            if self.task.evidence_contract_version == CONTRACT_VERSION:
                return self._verify_current_attempt(pending)
            callback = getattr(self.backend, "resolve_execution", None)
            if pending is None or not callable(callback):
                return None
            callback(pending["id"])
            reader = getattr(self.backend, "execution_receipt", None)
            value = reader(pending["id"]) if callable(reader) else None
            receipt = value if isinstance(value, dict) else None
            from .evidence_contract import valid_execution

            applied = True if valid_execution(receipt, pending["id"], pending["action"]) else None
            applied = self.task.input_receipt(pending["id"], applied, evidence=receipt)
            acknowledged = getattr(self.policy, "acknowledge", None)
            if callable(acknowledged):
                acknowledged(applied)
            confirmation = getattr(self.backend, "last_confirmation_observation", None)
            if confirmation is not None and confirmation.result is not None and self.task.active:
                from .evidence_contract import settlement_verified

                entry = self.task.active.get("entry_observation", {})
                if settlement_verified(confirmation, self.task.account, entry.get("attempt_scope")):
                    # 能核实结局不等于能追认上一条命令的效果；两类事实分别记账。
                    self.task.finish_attempt(**confirmation.result, evidence=confirmation.evidence)
                    self.current_plan = None
            self.save()
            return applied

    def _verify_current_attempt(self, pending: dict | None) -> bool | None:
        if self.task.active is None:
            return None
        if self.task.state not in ("paused", "awaiting_battle_choice"):
            raise PermissionError("请在任务暂停时核对")
        applied = None
        if pending and self.task.cancel_unsubmitted_input():
            # 先落盘再重新观察。重启后也不会推送原来未提交的命令。
            self.save()
            pending = None
        reconcile = getattr(self.backend, "observe_for_verification", None)
        if not callable(reconcile):
            raise RuntimeError("后端尚未绑定只读核对入口")
        result = reconcile(self.task.evidence_identity(), pending)
        if (
            not isinstance(result, tuple)
            or len(result) != 2
            or not isinstance(result[0], Observation)
        ):
            raise TypeError("只读核对返回无效观测")
        observation, evidence = result
        self.last_observation = observation
        if not self.task.observe_account(observation.account):
            self.save()
            return None
        if pending:
            receipt = evidence if isinstance(evidence, dict) else None
            applied = self.task.input_receipt(pending["id"], None, evidence=receipt)
            accepted = getattr(self.backend, "accept_verified_action", None)
            if applied is True and callable(accepted):
                accepted(pending["action"])
            callback = getattr(self.policy, "acknowledge", None)
            if callable(callback):
                callback(applied)
        if observation.result is not None:
            try:
                self.task.finish_attempt(**observation.result, evidence=observation.evidence)
            except ValueError as error:
                self.task.reason = str(error)
            else:
                self.current_plan = None
        self.save()
        return applied
