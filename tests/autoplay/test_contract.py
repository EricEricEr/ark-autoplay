"""用跨阶段、重启和回执交错场景验证用户确认的任务约束。"""

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from ark_core.autoplay.permissions import RecoveryWindow, ResourcePolicy
from ark_core.autoplay.store import ConcurrentChange, TaskStore
from ark_core.autoplay.task import Task
from ark_core.autoplay.team import (
    Operator,
    Selection,
    TeamRules,
    may_change_preset,
    plan_team,
    validate_team,
)


def stage(key="1-1", cost=6, **extra):
    ids = {"1-1": "main_01-01", "1-2": "main_01-02", "1-3": "main_01-03", "camp_01": "camp_01"}
    return {
        "key": key,
        "stage_id": ids[key],
        "sanity_cost": cost,
        "materials_ready": True,
        **extra,
    }


def running(stages=None, **kwargs):
    task = Task("test-task", "account-a", stages or [stage()], **kwargs)
    task.observe_account("account-a")
    task.start(user_requested=True, current_battle=False)
    return task


class BudgetContract(unittest.TestCase):
    def test_explicit_is_deducted_before_equal_share(self):
        task = running([stage(budget=12), stage("1-2"), stage("1-3")], total_budget=30)
        self.assertEqual([s.cap for s in task.ledger.stages.values()], [12, 9, 9])

    def test_zero_cost_stage_does_not_take_share(self):
        task = running([stage(cost=0), stage("1-2")], total_budget=12)
        self.assertIsNone(task.ledger.stages["1-1"].cap)
        self.assertEqual(task.ledger.stages["1-2"].cap, 12)

    def test_fractional_share_does_not_spend_rounding_remainder(self):
        task = running([stage(), stage("1-2"), stage("1-3")], total_budget=20)
        self.assertEqual(task.ledger.stages["1-1"].cap, Fraction(20, 3))
        self.assertTrue(task.ledger.can_start("1-1", 6))
        self.assertFalse(task.ledger.can_start("1-1", 7))

    def test_invalid_explicit_total_prevents_start(self):
        with self.assertRaises(ValueError):
            running([stage(budget=12), stage("1-2", budget=12)], total_budget=20)

    def test_absent_budgets_allow_start_but_not_unauthorized_supply(self):
        task = running()
        task.begin_attempt("1-1", 6)
        self.assertIsNone(task.ledger.total)
        self.assertIsNone(
            task.resources.next_supply("account-a", {"medicine": 100, "originite": 100})
        )

    def test_unknown_refund_stays_reserved_then_is_returned_once(self):
        task = running(total_budget=12)
        attempt = task.begin_attempt("1-1", 6)
        task.entered_battle()
        task.finish_attempt(victory=False, refund=None)
        self.assertEqual(task.ledger.used(), 6)
        task.confirm_refund(attempt, 5)
        task.confirm_refund(attempt, 5)
        self.assertEqual(task.ledger.used(), 1)
        with self.assertRaises(ValueError):
            task.confirm_refund(attempt, 4)

    def test_pending_charge_counts_against_next_attempt(self):
        task = running(total_budget=10)
        task.begin_attempt("1-1", 10)
        task.entered_battle()
        task.finish_attempt(victory=False)
        self.assertIsNone(task.next_stage())
        self.assertEqual(task.stages["1-1"]["status"], "budget_blocked")

    def test_success_releases_remainder_and_keeps_explicit_later_cap(self):
        task = running([stage(), stage("1-2", budget=8), stage("1-3")], total_budget=28)
        task.begin_attempt("1-1", 20)
        task.entered_battle()
        task.finish_attempt(victory=True, stars=3, refund=0)
        self.assertEqual(task.ledger.stages["1-2"].cap, 8)
        self.assertEqual(task.ledger.stages["1-3"].cap, 14)

    def test_budget_blocked_stage_is_requeued_after_later_refund(self):
        task = running([stage(), stage("1-2")], total_budget=12)
        attempt = task.begin_attempt("1-1", 20)
        task.entered_battle()
        task.finish_attempt(victory=False)
        self.assertEqual(task.next_stage(), "1-2")
        self.assertEqual(task.stages["1-1"]["status"], "budget_blocked")
        task.confirm_refund(attempt, 6)
        self.assertEqual(task.queue, ["1-2", "1-1"])

    def test_edit_later_queue_preserves_active_attempt_and_reservation(self):
        task = running([stage(), stage("1-2")], total_budget=24)
        attempt = task.begin_attempt("1-1", 20)
        task.edit_future(add=[stage("1-3")])
        self.assertEqual(task.active["id"], attempt)
        self.assertEqual(task.ledger.used(), 6)
        with self.assertRaises(PermissionError):
            task.edit_future(remove=["1-1"])

    def test_invalid_edit_rolls_back_all_changes(self):
        task = running([stage(), stage("1-2")], total_budget=20)
        before = task.to_dict()
        with self.assertRaises(ValueError):
            task.edit_future(budgets={"1-2": 30})
        self.assertEqual(task.to_dict(), before)


class ResourceContract(unittest.TestCase):
    def test_medicine_first_and_task_limits(self):
        policy = ResourcePolicy("account-a", True, True, 1, 1)
        self.assertEqual(
            policy.next_supply("account-a", {"medicine": 2, "originite": 2}), "medicine"
        )
        policy.reserve("m1", "account-a", "medicine", {"medicine": 2, "originite": 2})
        self.assertEqual(
            policy.next_supply("account-a", {"medicine": 2, "originite": 2}),
            "originite",
        )
        policy.reserve("s1", "account-a", "originite", {"medicine": 2, "originite": 2})
        self.assertIsNone(policy.next_supply("account-a", {"medicine": 2, "originite": 2}))

    def test_unknown_supply_result_does_not_free_allowance(self):
        policy = ResourcePolicy("account-a", True, False, 1, 0)
        policy.reserve("m1", "account-a", "medicine", {"medicine": 1})
        policy.confirm("m1", None)
        self.assertEqual(policy.used("medicine"), 1)
        policy.confirm("m1", False)
        self.assertEqual(policy.used("medicine"), 0)

    def test_revocation_and_other_account_are_enforced(self):
        policy = ResourcePolicy("account-a", True, True, 3, 3)
        with self.assertRaises(PermissionError):
            policy.next_supply("account-b", {"medicine": 1})
        policy.medicine_allowed = False
        with self.assertRaises(PermissionError):
            policy.reserve("m1", "account-a", "medicine", {"medicine": 1})

    def test_no_string_or_negative_permissions(self):
        with self.assertRaises(ValueError):
            ResourcePolicy("account-a", "false")
        with self.assertRaises(ValueError):
            ResourcePolicy("account-a", medicine_limit=-1)

    def test_recovery_window_resets_after_fifteen_minutes(self):
        limiter = RecoveryWindow()
        self.assertEqual(
            [limiter.request(t) for t in (100, 200, 300, 400)],
            [True, True, True, False],
        )
        self.assertTrue(limiter.request(1000))
        self.assertEqual(limiter.attempts, 1)

    def test_clock_rollback_does_not_reset_recovery(self):
        limiter = RecoveryWindow()
        for t in (100, 101, 102):
            self.assertTrue(limiter.request(t))
        self.assertFalse(limiter.request(-1000))


class ControlContract(unittest.TestCase):
    def test_no_action_on_import_start_without_account_or_user(self):
        task = Task("t", "account-a", [stage()])
        with self.assertRaises(PermissionError):
            task.start(user_requested=True, current_battle=False)
        task.observe_account("account-a")
        with self.assertRaises(PermissionError):
            task.start(user_requested=False, current_battle=False)

    def test_unfinished_battle_needs_direct_user_choice(self):
        task = running()
        task.begin_attempt("1-1", 10)
        task.restore_after_restart()
        task.observe_account("account-a")
        task.start(user_requested=True, current_battle=True)
        self.assertFalse(task.ai_input_allowed)
        with self.assertRaises(PermissionError):
            task.choose_battle("continue", user_requested=False)
        task.choose_battle("continue", user_requested=True)
        self.assertTrue(task.ai_input_allowed)

    def test_pause_keeps_battling_until_game_is_paused(self):
        task = running()
        task.begin_attempt("1-1", 20)
        task.request_pause()
        for _ in range(5):
            task.pause_result(False)
            self.assertTrue(task.ai_input_allowed)
        self.assertEqual(len(task.notices), 1)
        task.pause_result(True)
        self.assertFalse(task.ai_input_allowed)

    def test_battle_finishes_during_pause_no_next_stage(self):
        task = running([stage(), stage("1-2")])
        task.begin_attempt("1-1", 20)
        task.entered_battle()
        task.request_pause()
        task.finish_attempt(victory=True, stars=3, refund=0)
        self.assertEqual(task.state, "paused")
        self.assertIsNone(task.next_stage())

    def test_manual_control_requires_explicit_hand_back(self):
        task = running()
        task.begin_attempt("1-1", 20)
        task.entered_battle()
        task.request_pause()
        task.pause_result(True)
        task.take_over(user_requested=True)
        task.mark_human_input()
        self.assertFalse(task.ai_input_allowed)
        with self.assertRaises(PermissionError):
            task.start(user_requested=True, current_battle=True)
        task.hand_back(user_requested=True)
        self.assertTrue(task.ai_input_allowed)
        row = task.finish_attempt(victory=True, stars=3, refund=0)
        self.assertEqual(row["label"], "人工参与完成")
        self.assertFalse(row["automatic_acceptance"])
        self.assertEqual(task.stages["1-1"]["status"], "manual_choice")

    def test_human_prompt_is_labeled_and_counts_for_acceptance(self):
        task = running()
        task.begin_attempt("1-1", 20)
        task.entered_battle()
        task.mark_human_prompt()
        row = task.finish_attempt(victory=True, stars=3, refund=0)
        self.assertEqual(row["label"], "人工提示辅助完成")
        self.assertTrue(row["automatic_acceptance"])

    def test_two_star_victory_is_not_passed(self):
        task = running()
        task.begin_attempt("1-1", 20)
        task.entered_battle()
        row = task.finish_attempt(victory=True, stars=2, refund=0)
        self.assertFalse(row["passed"])
        self.assertEqual(task.stages["1-1"]["failures"], 1)

    def test_annihilation_needs_full_known_kill_target(self):
        task = running([stage("camp_01", cost=25, kind="annihilation", annihilation_target=400)])
        task.begin_attempt("camp_01", 60)
        row = task.finish_attempt(victory=True, kills=399, refund=0)
        self.assertFalse(row["passed"])

    def test_report_every_five_and_continue(self):
        task = running([stage(cost=0)])
        for _ in range(10):
            task.begin_attempt("1-1", 0)
            task.entered_battle()
            task.finish_attempt(victory=False, refund=0)
        self.assertEqual([n["failures"] for n in task.notices], [5, 10])
        self.assertEqual(task.state, "running")

    def test_unknown_outcome_never_becomes_success_or_failure_label(self):
        task = running()
        task.begin_attempt("1-1", 20)
        task.entered_battle()
        row = task.finish_attempt(victory=None)
        self.assertFalse(row["passed"])
        self.assertEqual(task.stages["1-1"]["failures"], 0)

    def test_single_stage_mode_stops_after_success(self):
        task = running([stage(), stage("1-2")], continue_mode="one")
        task.begin_attempt("1-1", 20)
        task.entered_battle()
        task.finish_attempt(victory=True, stars=3, refund=0)
        self.assertEqual(task.state, "paused")

    def test_mismatched_account_immediately_blocks_input(self):
        task = running()
        task.begin_attempt("1-1", 20)
        self.assertFalse(task.observe_account("account-b"))
        with self.assertRaises(PermissionError):
            task.issue_input({"type": "Skill", "name": "芬"})

    def test_pending_input_does_not_replay_after_restart(self):
        task = running()
        task.begin_attempt("1-1", 20)
        operation = task.issue_input({"type": "Deploy", "name": "芬"})
        task.input_receipt(operation, None)
        restored = Task.from_dict(task.to_dict())
        restored.restore_after_restart()
        self.assertEqual(restored.pending_input["id"], operation)
        self.assertFalse(restored.ai_input_allowed)
        self.assertEqual(restored.executed_history, [])

    def test_recording_off_keeps_progress_without_action_log(self):
        task = running()
        task.begin_attempt("1-1", 20)
        operation = task.issue_input({"type": "Skill", "name": "芬"})
        task.input_receipt(operation, True)
        self.assertEqual(len(task.executed_history), 1)
        self.assertEqual(task.to_dict()["executed_history"], [])

    def test_missing_or_closed_stage_moves_to_next(self):
        task = running([stage(materials_ready=False), stage("1-2", available=False), stage("1-3")])
        self.assertEqual(task.next_stage(), "1-3")
        self.assertEqual(task.stages["1-1"]["status"], "missing_materials")
        self.assertEqual(task.stages["1-2"]["status"], "unavailable")

    def test_reorder_requires_approval(self):
        task = running([stage(), stage("1-2")])
        with self.assertRaises(PermissionError):
            task.reorder(["1-2", "1-1"], user_approved=False)
        self.assertEqual(task.queue, ["1-1", "1-2"])


class TeamContract(unittest.TestCase):
    def setUp(self):
        self.roster = [
            Operator("芬", ("一技能",), frozenset({"block"})),
            Operator("安赛尔", ("一技能",), frozenset({"heal"})),
            Operator("克洛丝", ("一技能",), frozenset({"air"})),
            Operator("能天使", ("三技能",), frozenset({"air"}), owned=False),
        ]

    def test_default_support_off_and_initial_plan_all_owned(self):
        rules = TeamRules(3, allow_support=True)
        team, _ = plan_team(self.roster, rules, {"air", "heal"})
        self.assertFalse(any(s.borrowed for s in team))
        self.assertFalse(TeamRules(3).allow_support)

    def test_locks_and_bans_are_not_silently_removed(self):
        rules = TeamRules(3, locked={"芬": "一技能"}, banned_operators={"芬"})
        with self.assertRaises(PermissionError):
            plan_team(self.roster, rules, {"block"})

    def test_banned_skill_cannot_be_selected(self):
        with self.assertRaises(PermissionError):
            validate_team(
                [Selection("芬", "一技能")],
                self.roster,
                TeamRules(3, banned_skills={("芬", "一技能")}),
            )

    def test_unconfirmed_skill_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_team([Selection("芬", "三技能")], self.roster, TeamRules(3))

    def test_preset_change_requires_six_failures_and_evidence(self):
        rules = TeamRules(3)
        proof = [
            {
                "verified": True,
                "evidence_id": "observation-1",
                "kind": "missing_coverage",
                "reason": "已核实的路线覆盖缺口",
            }
        ]
        self.assertFalse(may_change_preset(rules, 5, proof))
        self.assertFalse(may_change_preset(rules, 6, []))
        self.assertTrue(may_change_preset(rules, 6, proof))
        rules.never_change_preset = True
        self.assertFalse(may_change_preset(rules, 100, proof))

    def test_unknown_coverage_is_not_declared_clearable(self):
        _, review = plan_team(self.roster, TeamRules(3), {"unconfirmed-mechanism"})
        self.assertFalse(review["proven_clearable"])
        self.assertEqual(review["unconfirmed_requirements"], ["unconfirmed-mechanism"])


class PersistenceContract(unittest.TestCase):
    def test_restart_keeps_usage_and_requires_user_continue(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = TaskStore(Path(temporary) / "tasks.sqlite")
            task = running()
            task.resources = ResourcePolicy("account-a", True, False, 2)
            task.resources.reserve("m1", "account-a", "medicine", {"medicine": 2})
            task.begin_attempt("1-1", 20)
            task.entered_battle()
            store.save(task)
            restored = store.load(task.id)
            self.assertEqual(restored.ledger.used(), 6)
            self.assertEqual(restored.resources.used("medicine"), 1)
            self.assertEqual(restored.stages["1-1"]["entered_attempts"], 1)
            self.assertEqual(restored.state, "paused")
            self.assertFalse(restored.ai_input_allowed)

    def test_stale_controller_cannot_overwrite_spending(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = TaskStore(Path(temporary) / "tasks.sqlite")
            task = running()
            store.save(task)
            old = store.load(task.id, after_restart=False)
            task.begin_attempt("1-1", 20)
            store.save(task)
            with self.assertRaises(ConcurrentChange):
                store.save(old)
            self.assertEqual(store.load(task.id).ledger.used(), 6)

    def test_global_support_default_and_per_account_authorization(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = TaskStore(Path(temporary) / "tasks.sqlite")
            self.assertFalse(store.global_support())
            store.set_global_support(True)
            self.assertTrue(store.global_support())
            store.authorize_account("account-a", medicine=True, originite=False)
            self.assertEqual(
                store.account_authorization("account-a"),
                {"medicine": True, "originite": False},
            )
            self.assertEqual(
                store.account_authorization("account-b"),
                {"medicine": False, "originite": False},
            )


if __name__ == "__main__":
    unittest.main()
