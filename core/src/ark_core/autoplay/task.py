"""自主战斗任务状态机：预算、同意边界、尝试结果和中断接续。"""

import re
import uuid
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict

from .budget import BudgetLedger, StageBudget, amount
from .evidence_contract import CONTRACT_VERSION, frame_matches, later_frame, settlement_for_attempt
from .permissions import RecoveryWindow, ResourcePolicy, natural


class Task:
    """状态变更由服务逐次持久化；构造与读取本身不产生任何游戏输入。"""

    def __init__(
        self,
        task_id: str,
        account: str,
        stages: list[dict],
        *,
        total_budget: int | None = None,
        resources: ResourcePolicy | None = None,
        report_every: int = 5,
        continue_mode: str = "all",
    ):
        if not task_id or not account or not stages:
            raise ValueError("必须指定任务、账号及真实关卡资料")
        natural(report_every, "失败汇报间隔")
        if not report_every or continue_mode not in ("all", "one"):
            raise ValueError("失败汇报间隔或继续模式无效")
        self.id, self.account, self.revision = task_id, account, 0
        self.state, self.reason = "paused", "等待用户开始"
        self.resources = resources or ResourcePolicy(account)
        if self.resources.account != account:
            raise ValueError("资源授权必须属于任务账号")
        self.recovery = RecoveryWindow()
        self.report_every, self.continue_mode = report_every, continue_mode
        self.ledger = BudgetLedger(None if total_budget is None else amount(total_budget))
        self.stages: dict[str, dict] = {}
        self.queue: list[str] = []
        self.active: dict | None = None
        self.results: list[dict] = []
        self.notices: list[dict] = []
        self.pause_failures = 0
        self.support_enabled = False
        self.recording_enabled = False
        self.upload_enabled = False
        self.last_account_observation: str | None = None
        self.pending_input: dict | None = None
        self.executed_history: list[dict] = []
        self.simulation_only = False
        self.evidence_contract_version = 1
        self.execution_receipts: list[dict] = []
        self.requires_battle_choice = False
        for stage in stages:
            self._add(stage)
        self.ledger.rebalance()

    def _add(self, spec: dict) -> str:
        row = deepcopy(spec)
        key = str(row.get("key") or row.get("stage_id") or "")
        if not key or key in self.stages or not row.get("stage_id"):
            raise ValueError("关卡身份缺失或任务条目编号重复")
        cost = natural(row.get("sanity_cost", 0), "开战理智")
        if type(row.get("consumes_sanity", cost > 0)) is not bool:
            raise ValueError("理智消耗类型无效")
        consumes = row.get("consumes_sanity", cost > 0)
        if consumes and not cost:
            raise ValueError("消耗理智的关卡必须提供已确认的开战费用")
        if not consumes and cost:
            raise ValueError("无理智消耗关卡的开战费用必须为零")
        if row.get("mode", "preset") not in ("preset", "ai"):
            raise ValueError("编队模式无效")
        row.update(
            key=key,
            sanity_cost=cost,
            consumes_sanity=consumes,
            status="pending",
            failures=0,
            entered_attempts=0,
            plans=[],
        )
        self.stages[key] = row
        self.queue.append(key)
        explicit = None if row.get("budget") is None else amount(row["budget"])
        self.ledger.stages[key] = StageBudget(key, consumes, explicit)
        return key

    @property
    def ai_input_allowed(self) -> bool:
        return (
            self.state in ("running", "pausing")
            and self.active is not None
            and self.last_account_observation == self.account
            and self.pending_input is None
        )

    def observe_account(self, identifier: str | None) -> bool:
        """未知身份不冒充已识别；发现不符立即撤销输入许可。"""
        self.last_account_observation = identifier
        if identifier is not None and identifier != self.account:
            self.state, self.reason = "paused", "账号与任务不符，等待用户确认"
            self.notices.append({"kind": "account_mismatch"})
            return False
        return identifier == self.account

    def start(self, *, user_requested: bool, current_battle: bool | None = None) -> None:
        if user_requested is not True:
            raise PermissionError("只有用户明确开始或继续才能恢复")
        if self.last_account_observation != self.account:
            raise PermissionError("请先核对当前任务账号")
        self.ledger.validate()
        if self.state == "manual":
            raise PermissionError("人工接管后必须明确交回AI")
        if (current_battle is True and self.active is None) or (
            self.requires_battle_choice and self.active is not None
        ):
            self.state, self.reason = (
                "awaiting_battle_choice",
                "请选择继续当前战斗或退出重开",
            )
            return
        if current_battle is None:
            self.state, self.reason = "paused", "尚未核实游戏是否存在未结束的战斗"
            return
        if self.pending_input:
            raise PermissionError("存在执行结果未确认的输入，请先核实")
        self.state, self.reason = "running", ""

    def restore_after_restart(self) -> None:
        self.last_account_observation = None
        self.state = "paused"
        self.reason = "软件重启，等待用户继续并核对当前战斗"
        self.requires_battle_choice = self.active is not None
        if self.active and self.active.get("entry_observation"):
            self.active["observation_gap"] = True

    def choose_battle(self, choice: str, *, user_requested: bool) -> str:
        if self.state != "awaiting_battle_choice" or user_requested is not True:
            raise PermissionError("当前战斗必须由用户直接选择处理方式")
        if choice not in ("continue", "restart"):
            raise ValueError("请选择继续当前战斗或退出重开")
        if self.last_account_observation != self.account:
            raise PermissionError("账号未核对")
        if self.active is None and choice == "continue":
            raise PermissionError("缺少该战斗的任务归属，请先由用户核对")
        if self.pending_input:
            raise PermissionError("须先核实中断时未确认的输入")
        self.requires_battle_choice = False
        self.state = "running" if choice == "continue" else "restarting"
        self.reason = "" if choice == "continue" else "用户已选择退出重开，等待退出及结算证据"
        return choice

    def request_pause(self) -> None:
        if self.state in ("awaiting_battle_choice", "restarting"):
            return
        if self.active is not None and self.state == "running":
            self.state, self.reason = "pausing", "正在暂停游戏"
            self.pause_failures = 0
        elif self.state != "manual":
            self.state, self.reason = "paused", "用户暂停"

    def pause_result(self, paused: bool) -> None:
        if self.state != "pausing":
            raise PermissionError("当前没有暂停游戏的请求")
        if paused:
            self.state, self.reason = "paused", "游戏已暂停，AI停止输入"
        else:
            self.pause_failures += 1
            if self.pause_failures == 4:
                self.notices.append({"kind": "pause_retry_exceeded", "attempts": 4})

    def take_over(self, *, user_requested: bool) -> None:
        if user_requested is not True or self.state != "paused":
            raise PermissionError("请先从软件暂停，暂停成功后再接管")
        self.state, self.reason = "manual", "用户接管，等待明确交回AI"
        if self.active:
            self.active["manual_control_requested"] = True

    def mark_human_input(self) -> None:
        if self.state != "manual":
            raise PermissionError("实际人工输入须处于手动接管状态")
        if self.active:
            self.active["human_input"] = True

    def mark_human_prompt(self) -> None:
        if self.active:
            self.active["human_prompt"] = True

    def hand_back(self, *, user_requested: bool) -> None:
        if user_requested is not True or self.state != "manual":
            raise PermissionError("必须由用户明确点击交回AI")
        if self.last_account_observation != self.account or self.pending_input:
            raise PermissionError("账号或未确认输入仍需核对")
        if self.active and self.active["human_input"]:
            self.active["returned_to_ai"] = True
        self.state, self.reason = "running", ""

    def next_stage(self) -> str | None:
        if self.state != "running" or self.active:
            return None
        for key in list(self.queue):
            stage = self.stages[key]
            if stage["status"] != "pending":
                continue
            if not stage.get("available", True):
                stage.update(status="unavailable", reason="关卡未开放或未解锁")
                continue
            if not stage.get("materials_ready", False):
                stage.update(status="missing_materials", reason="开发者资料缺失，该关暂停")
                self.notices.append({"kind": "missing_materials", "stage": key})
                continue
            if not self.ledger.can_start(key, stage["sanity_cost"]):
                stage.update(status="budget_blocked", reason="剩余预算不足以支付下一次开战")
                continue
            return key
        self.state = (
            "finished"
            if all(s["status"] == "succeeded" for s in self.stages.values())
            else "paused"
        )
        self.reason = (
            "指定关卡全部完成" if self.state == "finished" else "暂无可继续关卡，请查看各关状态"
        )
        return None

    def begin_attempt(self, key: str, sanity: int | None) -> str:
        if self.state != "running" or self.active or self.last_account_observation != self.account:
            raise PermissionError("任务未获准开始战斗")
        if self.next_stage() != key:
            raise PermissionError("必须按用户指定顺序挑战")
        stage = self.stages[key]
        if stage["consumes_sanity"]:
            if sanity is None:
                self.state, self.reason = "paused", "当前理智尚未核实"
                raise PermissionError(self.reason)
            natural(sanity, "当前理智")
            if sanity < stage["sanity_cost"]:
                raise PermissionError("理智不足，请按授权及用量限制补给；无法补给时暂停任务")
        attempt = uuid.uuid4().hex
        self.ledger.reserve(attempt, key, stage["sanity_cost"])
        self.active = {
            "id": attempt,
            "stage": key,
            "entered": False,
            "human_input": False,
            "human_prompt": False,
            "returned_to_ai": False,
            "support_enabled_at_start": self.support_enabled,
        }
        stage["status"] = "running"
        self.executed_history = []
        return attempt

    def evidence_identity(self) -> dict:
        if self.active is None:
            raise PermissionError("没有当前对局")
        stage = self.stages[self.active["stage"]]
        return {
            "account": self.account,
            "attempt": self.active["id"],
            "stage_code": stage.get("stage_code"),
            "operation_type": stage.get("operation_type", "normal"),
        }

    def entered_battle(self, *, evidence: dict | None = None) -> None:
        if self.active is None:
            raise PermissionError("缺少战斗尝试")
        if not self.active["entered"]:
            self.stages[self.active["stage"]]["entered_attempts"] += 1
            self.active["entered"] = True
        if self.evidence_contract_version == CONTRACT_VERSION:
            if (
                evidence
                and evidence.get("in_battle") is True
                and frame_matches(evidence, **self.evidence_identity())
                and not self.active.get("entry_observation")
            ):
                self.active["entry_observation"] = deepcopy(evidence)
            return
        if (
            evidence
            and not self.active.get("entry_observation")
            and evidence.get("account") == self.account
            and evidence.get("frame_id")
            and evidence.get("attempt_scope")
        ):
            self.active["entry_observation"] = deepcopy(evidence)

    def insufficient_sanity(self) -> None:
        self.state, self.reason = "paused", "理智不足且无法按授权补给；等待用户手动继续"

    def request_recovery(self, now: float) -> bool:
        if self.state not in ("running", "pausing"):
            return False
        allowed = self.recovery.request(now)
        if not allowed:
            self.state, self.reason = "paused", "15分钟内恢复次数已达3次，等待用户处理"
        return allowed

    def recovery_result(self, success: bool) -> None:
        if not success and self.recovery.attempts >= 3:
            self.state, self.reason = "paused", "恢复失败且已达窗口上限，等待用户处理"

    def issue_input(self, action: dict, *, source: str | None = None) -> str:
        if not self.ai_input_allowed or self.active is None:
            raise PermissionError("当前状态禁止AI输入")
        identifier = uuid.uuid4().hex
        self.pending_input = {
            "id": identifier,
            "action": deepcopy(action),
            "attempt": self.active["id"],
            "source": source or "unknown",
            "phase": "intent",
            "contract": self.evidence_contract_version,
        }
        return identifier

    def record_input_transport(self, operation: str, phase: str, value: dict | bool | None) -> None:
        """写前日志。只有已持久化前帧的命令才允许进入执行器。"""
        pending = self.pending_input
        if not pending or pending["id"] != operation:
            raise ValueError("命令运输回执与待确认操作不符")
        if phase == "started" and pending["phase"] == "intent" and isinstance(value, dict):
            entry = (self.active or {}).get("entry_observation")
            frame = value.get("frame")
            if (
                not entry
                or not frame_matches(frame, **self.evidence_identity())
                or frame["in_battle"] is not True
                or (
                    frame.get("frame_id") != entry.get("frame_id")
                    and not later_frame(entry, frame, require_change=False)
                )
            ):
                raise PermissionError("命令前缺少当前对局的独立画面")
            pending["before_snapshot"] = deepcopy(value)
            pending["phase"] = "started"
            return
        if phase == "not_submitted" and pending["phase"] == "started" and value is False:
            pending.pop("before_snapshot", None)
            pending["phase"] = "intent"
            return
        if (
            phase == "transport"
            and pending["phase"] == "started"
            and (value is None or type(value) is bool)
        ):
            pending["transport_acknowledged"] = value
            pending["phase"] = "transport"
            return
        raise ValueError("无效的命令运输状态")

    def cancel_unsubmitted_input(self) -> bool:
        """仅撤销本版本写前日志确认完全未提交的意图。"""
        pending = self.pending_input
        if (
            pending
            and pending.get("contract") == CONTRACT_VERSION
            and pending.get("phase") == "intent"
        ):
            self.pending_input = None
            return True
        return False

    def input_receipt(
        self, identifier: str, applied: bool | None, *, evidence: dict | None = None
    ) -> bool | None:
        if not self.pending_input or self.pending_input["id"] != identifier:
            raise ValueError("输入回执不匹配")
        if self.evidence_contract_version >= 2:
            from .evidence_contract import valid_execution

            entry = (self.active or {}).get("entry_observation", {})
            applied = (
                True
                if entry
                and valid_execution(
                    evidence,
                    identifier,
                    self.pending_input["action"],
                    self.account,
                    entry.get("attempt_scope"),
                )
                else None
            )
            if applied and self.evidence_contract_version == CONTRACT_VERSION:
                first = (evidence or {}).get("before")
                last = (evidence or {}).get("after")
                saved = self.pending_input.get("before_snapshot", {}).get("frame")
                identity = self.evidence_identity()
                if not (
                    self.pending_input.get("transport_acknowledged") is True
                    and (evidence or {}).get("schema") == "autoplay_execution/3"
                    and first == saved
                    and frame_matches(first, **identity)
                    and frame_matches(last, **identity)
                    and first["in_battle"] is True
                    and last["in_battle"] is True
                    and later_frame(first, last)
                ):
                    applied = None
            record = deepcopy(
                evidence
                or {
                    "schema": f"autoplay_execution/{self.evidence_contract_version}",
                    "operation": identifier,
                    "applied": None,
                    "actual_action_success_verified": False,
                }
            )
            # 被本任务拒绝的回执仍可审计，但不能留下后端的成功标记。
            record.update(
                operation=identifier,
                source=self.pending_input.get("source", "unknown"),
                action_kind=self.pending_input["action"].get("type"),
                applied=applied,
                actual_action_success_verified=applied is True,
                receipt_scope="observed_game_effect" if applied is True else "pending_observation",
            )
            record["attempt"] = self.pending_input["attempt"]
            self.execution_receipts = [
                r for r in self.execution_receipts if r.get("operation") != identifier
            ]
            self.execution_receipts.append(record)
        if applied is None:
            self.state, self.reason = "paused", "输入执行结果未知，核实前不重复下发"
            return
        if type(applied) is not bool:
            raise ValueError("执行回执必须为布尔或未知")
        if applied:
            self.executed_history.append(deepcopy(self.pending_input["action"]))
        self.pending_input = None
        return applied

    def finish_attempt(
        self,
        *,
        victory: bool | None,
        stars: int | None = None,
        kills: int | None = None,
        refund: int | None = None,
        evidence: list[dict] | None = None,
    ) -> dict:
        if self.active is None:
            raise PermissionError("没有待结算的尝试")
        if victory is not None and type(victory) is not bool:
            raise ValueError("胜负必须来自明确结算证据或保留未知")
        if self.evidence_contract_version == CONTRACT_VERSION:
            result_fields = dict(victory=victory, stars=stars, kills=kills, refund=refund)
            entry = self.active.get("entry_observation")
            if (stars is not None and (type(stars) is not int or not 0 <= stars <= 3)) or (
                kills is not None and (type(kills) is not int or kills < 0)
            ):
                raise ValueError("结算星数或击杀量无效")
            if (
                victory is None
                or not entry
                or not settlement_for_attempt(result_fields, evidence or [], entry)
            ):
                raise ValueError("结算须是本关本难度在入场之后的同帧画面，缺少证据时保留本局")
        if self.evidence_contract_version == 2 and victory is not None:
            from .evidence_contract import settlement_evidence_verified

            if not settlement_evidence_verified(
                dict(victory=victory, stars=stars, kills=kills),
                evidence or [],
                account=self.account,
                attempt_scope=(self.active.get("entry_observation") or {}).get("attempt_scope"),
            ):
                raise ValueError("结算结果缺少对应截图及字段证据")
        active = self.active
        stage = self.stages[active["stage"]]
        self.ledger.settle(active["id"], refund)
        if stage.get("kind") == "annihilation":
            goal = stage.get("annihilation_target")
            passed = victory is True and type(goal) is int and type(kills) is int and kills >= goal
            complete_result = victory is not None and (
                victory is False or (goal is not None and kills is not None)
            )
        else:
            passed = victory is True and stars == 3
            complete_result = victory is not None and (victory is False or stars is not None)
        passed = passed and active["entered"]
        manual_unknown = active.get("manual_control_requested", False) and not active["human_input"]
        label = (
            ("人工参与完成" if active["returned_to_ai"] else "人工完成")
            if active["human_input"]
            else (
                "人工操作情况待核实"
                if manual_unknown
                else "人工提示辅助完成"
                if active["human_prompt"]
                else "AI完成"
            )
        )
        result = {
            "attempt": active["id"],
            "stage": active["stage"],
            "entered": active["entered"],
            "victory": victory,
            "stars": stars,
            "kills": kills,
            "passed": passed,
            "label": label,
            "evidence": deepcopy(evidence or []),
            "simulation_only": self.simulation_only,
            "automatic_acceptance": passed
            and not active["human_input"]
            and not manual_unknown
            and not self.simulation_only,
        }
        if self.evidence_contract_version >= 2:
            receipts = [r for r in self.execution_receipts if r.get("attempt") == active["id"]]
            unresolved_ids = {
                r["operation"]
                for r in receipts
                if r.get("actual_action_success_verified") is not True
            }
            if self.pending_input:
                unresolved_ids.add(self.pending_input["id"])
            unresolved = len(unresolved_ids)
            result["action_effects_unverified"] = unresolved
            result["evidence_contract_version"] = self.evidence_contract_version
            result["automatic_acceptance"] = result["automatic_acceptance"] and unresolved == 0
            result["action_sources"] = sorted({r.get("source", "unknown") for r in receipts})
            result["teacher_tactical_actions"] = sum(
                r.get("actual_action_success_verified") is True
                and r.get("source") == "teacher"
                and r.get("action_kind") in ("Deploy", "Skill", "Retreat")
                for r in receipts
            )
        if self.simulation_only:
            result["label"] = "离线流程演示"
        result["autonomy_verified"] = bool(
            result["automatic_acceptance"]
            and not active["human_prompt"]
            and self.evidence_contract_version == CONTRACT_VERSION
            and active.get("entry_observation")
            and active["entry_observation"].get("auto_deploy_disabled_observed") is True
            and result.get("action_sources") == ["teacher"]
            and result.get("teacher_tactical_actions", 0) > 0
            and not active.get("observation_gap")
            and not active.get("auto_deploy_seen")
            and re.fullmatch("[0-9a-f]{64}", active.get("teacher_checkpoint_sha256") or "")
        )
        if (
            result.get("passed")
            and not self.simulation_only
            and self.evidence_contract_version >= 2
        ):
            if result.get("action_sources") and set(result["action_sources"]) - {
                "teacher",
                "unknown",
            }:
                if not active["human_input"] and not active["human_prompt"]:
                    result["label"] = "操作轴辅助通关"
            elif not result["autonomy_verified"] and result["label"] == "AI完成":
                result["label"] = "通关，执行方式待核实"
        result["entry_verified"] = bool(active.get("entry_observation"))
        if self.evidence_contract_version == CONTRACT_VERSION:
            result["stage_identity"] = self.evidence_identity()
            result["teacher_checkpoint_sha256"] = active.get("teacher_checkpoint_sha256")
        self.results.append(result)
        was_pausing = self.state in ("pausing", "paused", "manual", "restarting")
        self.active, self.pending_input, self.executed_history = None, None, []
        stage["status"] = "pending"
        if passed and (active["human_input"] or manual_unknown):
            stage["status"] = "manual_choice"
            self.state, self.reason = (
                "paused",
                "人工参与取得三星，请用户选择结束该关或继续AI挑战",
            )
        elif passed:
            stage["status"] = "succeeded"
            self.ledger.finish(stage["key"])
            self._requeue_funded()
            if was_pausing or self.continue_mode == "one":
                self.state, self.reason = "paused", "该关已完成，任务暂停"
        else:
            if complete_result and active["entered"]:
                stage["failures"] += 1
                if stage["failures"] % self.report_every == 0:
                    self.notices.append(
                        {
                            "kind": "failure_report",
                            "stage": stage["key"],
                            "failures": stage["failures"],
                            "evidence": deepcopy(evidence or []),
                        }
                    )
            if was_pausing:
                self.state, self.reason = "paused", "战斗已结束，保留任务暂停状态"
        return result

    def _requeue_funded(self) -> None:
        for key in list(self.queue):
            stage = self.stages[key]
            if stage["status"] == "budget_blocked" and self.ledger.can_start(
                key, stage["sanity_cost"]
            ):
                stage["status"] = "pending"
                self.queue.remove(key)
                self.queue.append(key)
                self.notices.append({"kind": "budget_restored_queued_last", "stage": key})

    def confirm_refund(self, attempt: str, refund: int) -> None:
        self.ledger.settle(attempt, refund)
        self._requeue_funded()

    def resolve_manual_completion(self, key: str, finish: bool, *, user_requested: bool) -> None:
        if user_requested is not True or self.stages[key]["status"] != "manual_choice":
            raise PermissionError("人工完成后的处理须由用户选择")
        self.stages[key]["status"] = "succeeded" if finish else "pending"
        if finish:
            self.ledger.finish(key)
            self._requeue_funded()

    def edit_future(
        self,
        *,
        add: Sequence[dict] = (),
        remove: Sequence[str] = (),
        budgets: dict[str, int | None] | None = None,
        total_budget="unchanged",
    ) -> None:
        """用户增删后续关卡；失败时整体回滚，当前战斗配置不变。"""
        backup = deepcopy(self.__dict__)
        try:
            active_key = self.active["stage"] if self.active else None
            touched = set(remove) | set(budgets or {})
            if active_key in touched:
                raise PermissionError("运行中的当前关卡不能按后续关卡修改")
            for key in remove:
                self.queue.remove(key)
                self.stages[key]["status"] = "removed"
                self.ledger.stages[key].finished = True
            for spec in add:
                self._add(spec)
            for key, value in (budgets or {}).items():
                self.ledger.stages[key].explicit = None if value is None else amount(value)
            if total_budget != "unchanged":
                self.ledger.total = None if total_budget is None else amount(total_budget)
            self.ledger.rebalance()
            self._requeue_funded()
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(backup)
            raise

    def reorder(self, order: list[str], *, user_approved: bool) -> None:
        if user_approved is not True:
            raise PermissionError("调整关卡顺序前须获得用户同意")
        if len(order) != len(self.queue) or set(order) != set(self.queue):
            raise ValueError("新顺序必须完整保留当前关卡列表")
        self.queue = list(order)

    def to_dict(self) -> dict:
        return {
            "schema": 3,
            "id": self.id,
            "account": self.account,
            "revision": self.revision,
            "state": self.state,
            "reason": self.reason,
            "ledger": self.ledger.to_dict(),
            "resources": asdict(self.resources),
            "recovery": asdict(self.recovery),
            "report_every": self.report_every,
            "continue_mode": self.continue_mode,
            "stages": deepcopy(self.stages),
            "queue": list(self.queue),
            "active": deepcopy(self.active),
            "results": deepcopy(self.results),
            "notices": deepcopy(self.notices),
            "pause_failures": self.pause_failures,
            "support_enabled": self.support_enabled,
            "recording_enabled": self.recording_enabled,
            "upload_enabled": self.upload_enabled,
            "last_account_observation": self.last_account_observation,
            "simulation_only": self.simulation_only,
            "requires_battle_choice": self.requires_battle_choice,
            "evidence_contract_version": self.evidence_contract_version,
            "execution_receipts": deepcopy(self.execution_receipts)
            if self.recording_enabled
            else [
                {k: deepcopy(v) for k, v in r.items() if k not in ("action", "command")}
                for r in self.execution_receipts
            ],
            "pending_input": deepcopy(self.pending_input),
            "executed_history": deepcopy(self.executed_history) if self.recording_enabled else [],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "Task":
        if raw.get("schema") not in (1, 2, 3):
            raise ValueError("不支持的任务数据版本")
        result = cls.__new__(cls)
        result.__dict__.update(deepcopy({k: v for k, v in raw.items() if k != "schema"}))
        result.ledger = BudgetLedger.from_dict(raw["ledger"])
        result.resources = ResourcePolicy(**raw["resources"])
        result.recovery = RecoveryWindow(**raw["recovery"])
        result.simulation_only = raw.get("simulation_only", False)
        result.requires_battle_choice = raw.get("requires_battle_choice", False)
        result.evidence_contract_version = raw.get("evidence_contract_version", 1)
        result.execution_receipts = deepcopy(raw.get("execution_receipts", []))
        return result
