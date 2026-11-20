"""合成后端验证控制链，合成胜负不作为真实通关成绩。"""

import tempfile
import unittest
from pathlib import Path

from ark_core.autoplay.review import review_failure
from ark_core.autoplay.runtime import AutoplayService, Observation
from ark_core.autoplay.store import TaskStore
from ark_core.autoplay.task import Task
from ark_core.autoplay.team import Operator
from test_contract import stage


class FakeBackend:
    device_key = "test-mumu"

    def __init__(self):
        self.account = "account-a"
        self.in_battle = False
        self.paused = False
        self.sanity = 60
        self.result = None
        self.evidence = []
        self.executions = []
        self.teams = []
        self.begin_calls = 0
        self.pause_ok = True
        self.pause_calls = 0
        self.recover_calls = 0
        self.error = False
        self.applied = True
        self.supplied = []
        self.supplies = {"medicine": 1, "originite": 1}

    def observe(self):
        if self.error:
            raise OSError("synthetic connection failure")
        result, self.result = self.result, None
        return Observation(
            self.account,
            self.in_battle,
            self.paused,
            self.sanity,
            self.supplies.copy(),
            result,
            {},
            self.evidence,
        )

    def prepare(self, stage, team):
        self.teams.append(team)

    def begin(self, stage):
        self.begin_calls += 1
        self.in_battle = True
        self.sanity -= stage["sanity_cost"]
        return True

    def pause_game(self):
        self.pause_calls += 1
        self.paused = self.pause_ok
        return self.pause_ok

    def resume_game(self):
        self.paused = False
        return True

    def execute(self, action, operation):
        self.executions.append((action, operation))
        return self.applied

    def supply(self, kind, operation):
        self.supplied.append(kind)
        self.supplies[kind] -= 1
        self.sanity += 20
        return True

    def recover(self):
        self.recover_calls += 1
        return False

    def exit_battle(self):
        self.in_battle = False
        return True

    def finish(self, *, victory=False, stars=None, refund=0):
        self.in_battle = False
        self.result = {"victory": victory, "stars": stars, "refund": refund}


class FakePolicy:
    def __init__(self):
        self.reset_calls = 0
        self.acknowledged = []
        self.hook = None

    def reset(self, stage, team):
        self.reset_calls += 1

    def candidates(self, observation, history):
        if self.hook:
            self.hook()
        return [{"type": "Skill", "name": "芬"}]

    def acknowledge(self, applied):
        self.acknowledged.append(applied)


class RuntimeContract(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = TaskStore(Path(self.temporary.name) / "tasks.sqlite")
        self.backend, self.policy = FakeBackend(), FakePolicy()
        self.roster = [
            Operator("芬", ("1",), frozenset({"block"})),
            Operator("香草", ("1",), frozenset({"block"})),
            Operator("安赛尔", ("1",), frozenset({"heal"})),
        ]
        self.task = Task(
            "runtime-task",
            "account-a",
            [
                stage(
                    mode="preset",
                    team_rules={"max_size": 2},
                    preset=[{"name": "芬", "skill": "1"}],
                )
            ],
        )
        self.service = AutoplayService(
            self.store,
            self.task,
            self.backend,
            self.policy,
            self.roster,
            clock=lambda: 100.0,
        )

    def start_battle(self):
        self.service.user_start()
        self.service.tick()
        self.assertEqual(self.backend.begin_calls, 1)

    def test_pipeline_persists_before_action_and_records_receipt(self):
        self.start_battle()
        self.assertEqual(self.store.load(self.task.id).ledger.used(), 6)
        self.service.tick()
        self.assertEqual(len(self.backend.executions), 1)
        self.assertEqual(self.policy.acknowledged, [True])

    def test_failure_builds_review_and_keeps_retrying(self):
        self.start_battle()
        self.backend.evidence = [
            {
                "kind": "enemy_remaining_hp",
                "enemy_id": "enemy_1001_slime",
                "hp": 120,
                "verified": True,
                "evidence_id": "frame-1",
            }
        ]
        self.backend.finish(victory=False, refund=5)
        self.service.tick()
        review = self.task.stages["1-1"]["last_review"]
        self.assertEqual(review["damage_gaps"][0]["observed_remaining_hp"], 120)
        self.assertIsNone(review["damage_gaps"][0]["required_raw_damage"])
        self.assertEqual(self.task.ledger.used(), 1)
        self.service.tick()
        self.assertEqual(self.backend.begin_calls, 2)

    def test_preset_is_preserved_before_default_failure_gate(self):
        for _ in range(6):
            if self.task.state == "paused":
                self.service.user_start()
            self.service.tick()
            self.assertEqual([op.name for op in self.backend.teams[-1]], ["芬"])
            self.backend.evidence = [
                {
                    "verified": True,
                    "evidence_id": "observed-formation-gap",
                    "kind": "missing_coverage",
                    "reason": "已核实的治疗覆盖缺口",
                }
            ]
            self.backend.finish(victory=False, refund=6)
            self.service.tick()
        self.service.tick()
        self.assertEqual(len(self.backend.teams[-1]), 2)

    def test_ai_mode_can_adjust_after_first_failure(self):
        self.task.stages["1-1"]["mode"] = "ai"
        self.task.stages["1-1"]["team_rules"]["max_size"] = 1
        self.task.stages["1-1"]["required_tags"] = ["block"]
        self.start_battle()
        first = self.backend.teams[-1][0].name
        self.backend.finish(victory=False, refund=6)
        self.service.tick()
        self.service.tick()
        self.assertNotEqual(self.backend.teams[-1][0].name, first)

    def test_pause_failures_keep_policy_active_then_stop_on_success(self):
        self.start_battle()
        self.backend.pause_ok = False
        self.service.user_pause()
        for _ in range(4):
            self.service.tick()
        self.assertEqual(len(self.backend.executions), 4)
        self.assertEqual(self.task.pause_failures, 4)
        self.backend.pause_ok = True
        self.service.tick()
        self.assertEqual(self.task.state, "paused")
        self.assertEqual(len(self.backend.executions), 4)

    def test_pause_requested_during_inference_is_not_lost(self):
        self.start_battle()
        self.policy.hook = self.service.pause_signal.set
        self.service.tick()
        self.assertEqual(len(self.backend.executions), 0)
        self.assertEqual(self.task.state, "pausing")

    def test_three_failed_recoveries_pause_and_do_not_reset_each_tick(self):
        self.start_battle()
        self.backend.error = True
        for _ in range(6):
            self.service.tick()
        self.assertEqual(self.backend.recover_calls, 3)
        self.assertEqual(self.task.state, "paused")

    def test_recovery_window_shared_with_other_task_on_same_device(self):
        for _ in range(3):
            self.assertTrue(self.store.claim_recovery("same-device", 100)[0])
        second = TaskStore(self.store.path)
        self.assertFalse(second.claim_recovery("same-device", 101)[0])
        self.assertTrue(second.claim_recovery("same-device", 1000)[0])

    def test_unknown_execution_pauses_and_is_never_resent(self):
        self.start_battle()
        self.backend.applied = None
        for _ in range(3):
            self.service.tick()
        self.assertEqual(len(self.backend.executions), 1)
        self.assertIsNotNone(self.store.load(self.task.id).pending_input)

    def test_account_change_prevents_any_further_input(self):
        self.start_battle()
        self.backend.account = "account-b"
        self.service.tick()
        self.assertEqual(self.task.state, "paused")
        self.assertEqual(len(self.backend.executions), 0)

    def test_unauthorized_sanity_shortage_pauses_task_without_exiting(self):
        self.backend.sanity = 0
        self.service.user_start()
        self.service.tick()
        self.assertEqual(self.task.state, "paused")
        self.assertEqual(self.backend.begin_calls, 0)
        self.assertEqual(self.backend.supplied, [])
        self.assertTrue(self.store.load(self.task.id).reason)

    def test_authorized_supplies_are_medicine_first(self):
        self.backend.sanity = 0
        self.store.authorize_account("account-a", medicine=True, originite=True)
        self.task.resources.medicine_limit = self.task.resources.originite_limit = 1
        self.service.user_start()
        self.service.tick()
        self.assertEqual(self.backend.supplied, ["medicine"])
        self.assertEqual(self.task.resources.used("medicine"), 1)
        self.service.tick()
        self.assertEqual(self.backend.begin_calls, 1)

    def test_new_task_does_not_implicitly_start_old_battle(self):
        self.backend.in_battle = True
        self.service.user_start()
        self.service.tick()
        self.assertEqual(self.task.state, "awaiting_battle_choice")
        self.assertEqual(len(self.backend.executions), 0)
        self.assertEqual(self.backend.begin_calls, 0)

    def test_no_damage_measurement_is_invented(self):
        review = review_failure(
            [
                {
                    "kind": "enemy_remaining_hp",
                    "hp": 10,
                    "enemy_id": "enemy_1001_slime",
                    "verified": False,
                }
            ]
        )
        self.assertEqual(review["damage_gaps"], [])
        self.assertTrue(review["damage_gap_unknown"])
        self.assertFalse(review["condition_insufficient_confirmed"])

    def test_successful_team_is_reused_under_current_permissions(self):
        self.task.stages["1-1"]["mode"] = "ai"
        self.start_battle()
        first = self.backend.teams[-1]
        self.backend.finish(victory=True, stars=3)
        self.service.tick()
        self.assertTrue(self.task.stages["1-1"]["plans"][0]["successes"])
        self.assertEqual(self.service._team(self.task.stages["1-1"]), first)
