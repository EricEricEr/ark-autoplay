"""验证链语义回归：SDK回执、独立画面、持久化与整局结果分别计数。"""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ark_core.autoplay.evaluation import evaluate_task
from ark_core.autoplay.evidence_contract import (
    action_effect,
    execution_receipt,
    frame_ref,
    settlement_verified,
)
from ark_core.autoplay.runtime import AutoplayService, Observation
from ark_core.autoplay.store import TaskStore
from ark_core.autoplay.task import Task
from ark_core.autoplay.team import Operator, Selection
from bridge.autoplay.maa_backend import MaaGameBackend
from bridge.autoplay.vision import ScreenshotObserver, ZeroStarResult
from PIL import Image
from test_contract import running, stage
from test_maa_backend import Channel, Driver
from test_runtime import FakePolicy

# 实机截图属于游戏素材，不入库；仅在本地实验存档可用时运行 ExistingFrameContract。
# ARK_AUTOPLAY_ROUND_DIR 指向存档中对应轮次目录（含 calibration/zero-result.local.json）。
_ROUND_DIR = os.environ.get("ARK_AUTOPLAY_ROUND_DIR")
ROOT = Path(_ROUND_DIR) if _ROUND_DIR else None


def observation(
    sequence, raw=None, *, account="account-a", scope="attempt-a", result=None, active=True
):
    identifier = f"frame-{sequence}"
    evidence = [
        {
            "kind": "screenshot_observation",
            "verified": True,
            "frame_id": identifier,
            "pixels_sha256": "a" * 64,
            "account": account,
            "attempt_scope": scope,
        }
    ]
    if result:
        evidence.append(
            {
                "kind": "settlement",
                "verified": True,
                "frame_id": identifier,
                "victory": result["victory"],
                "stars": result.get("stars"),
                "kills": result.get("kills"),
            }
        )
    return Observation(
        account,
        active,
        False,
        60,
        {},
        result,
        {"observed": raw or {}, "t_ms": sequence * 500},
        evidence,
        identifier,
        sequence + 1,
        scope,
    )


def deployed(name="芬", x=1, y=2, **extra):
    return {"name": name, "col": x, "row": y, **extra}


class EffectContract(unittest.TestCase):
    def test_observed_change_without_transport_confirmation_is_still_pending(self):
        before = observation(1, {"deployed": [], "deployed_complete": True})
        after = observation(2, {"deployed": [deployed()]})
        receipt = execution_receipt(
            "one", {"type": "Deploy", "name": "芬", "location": [1, 2]}, before, after, None
        )
        self.assertTrue(receipt["effect_observed"])
        self.assertIsNone(receipt["applied"])
        self.assertFalse(receipt["actual_action_success_verified"])

    def test_deploy_requires_independent_observed_appearance_at_requested_cell(self):
        before = observation(1, {"deployed": [], "deployed_complete": True})
        after = observation(2, {"deployed": [deployed()]})
        self.assertTrue(
            action_effect(
                {"type": "Deploy", "name": "芬", "location": [1, 2]}, before, after
            ).applied
        )

    def test_already_present_unit_does_not_confirm_a_new_deploy(self):
        before = observation(1, {"deployed": [deployed()], "deployed_complete": True})
        after = observation(2, {"deployed": [deployed()]})
        self.assertIsNone(
            action_effect(
                {"type": "Deploy", "name": "芬", "location": [1, 2]}, before, after
            ).applied
        )

    def test_same_frame_or_stale_frame_does_not_confirm_effect(self):
        before = observation(2, {"deployed": [], "deployed_complete": True})
        after = observation(2, {"deployed": [deployed()]})
        action = {"type": "Deploy", "name": "芬", "location": [1, 2]}
        self.assertIsNone(action_effect(action, before, after).applied)
        after.frame_id = "different-id"
        after.capture_ns = 1
        self.assertIsNone(action_effect(action, before, after).applied)

    def test_account_and_attempt_scope_must_match(self):
        before = observation(1, {"deployed": [], "deployed_complete": True})
        after = observation(2, {"deployed": [deployed()]}, account="account-b")
        action = {"type": "Deploy", "name": "芬", "location": [1, 2]}
        self.assertIsNone(action_effect(action, before, after).applied)
        after.account = before.account
        after.attempt_scope = "another-attempt"
        self.assertIsNone(action_effect(action, before, after).applied)

    def test_partial_absence_does_not_confirm_retreat(self):
        before = observation(1, {"deployed": [deployed()]})
        after = observation(2, {"deployed": []})
        action = {"type": "Retreat", "name": "芬"}
        self.assertIsNone(action_effect(action, before, after).applied)
        after.features["observed"]["deployed_complete"] = True
        self.assertTrue(action_effect(action, before, after).applied)

    def test_ready_disappearance_alone_does_not_confirm_skill(self):
        before = observation(1, {"deployed": [deployed(skill_ready=True)]})
        after = observation(2, {"deployed": [deployed(skill_ready=False)]})
        self.assertIsNone(action_effect({"type": "Skill", "name": "芬"}, before, after).applied)

    def test_observed_skill_activation_confirms_effect(self):
        before = observation(1, {"deployed": [deployed(skill_active=False)]})
        after = observation(2, {"deployed": [deployed(skill_active=True)]})
        self.assertTrue(action_effect({"type": "Skill", "name": "芬"}, before, after).applied)

    def test_instant_skill_needs_ready_and_finite_sp_consumption(self):
        before = observation(1, {"deployed": [deployed(skill_ready=True, sp_current=20)]})
        after = observation(2, {"deployed": [deployed(skill_ready=False, sp_current=0)]})
        self.assertTrue(action_effect({"type": "Skill", "name": "芬"}, before, after).applied)
        before.features["observed"]["deployed"][0]["sp_current"] = float("inf")
        self.assertIsNone(action_effect({"type": "Skill", "name": "芬"}, before, after).applied)

    def test_duplicate_named_units_are_not_arbitrarily_matched(self):
        before = observation(1, {"deployed": [], "deployed_complete": True})
        after = observation(2, {"deployed": [deployed(), deployed(x=2)]})
        self.assertIsNone(
            action_effect(
                {"type": "Deploy", "name": "芬", "location": [1, 2]}, before, after
            ).applied
        )

    def test_control_needs_observed_change(self):
        before = observation(1, {"in_speedup": False})
        after = observation(2, {"in_speedup": True})
        self.assertTrue(action_effect({"type": "SpeedUp"}, before, after).applied)
        after.features["observed"] = {}
        self.assertIsNone(action_effect({"type": "SpeedUp"}, before, after).applied)


class BackendReceiptContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.driver, self.channel = Driver(), Channel()
        self.frames = [observation(1), observation(2)]
        self.backend = MaaGameBackend(
            self.driver,
            lambda: self.frames.pop(0) if len(self.frames) > 1 else self.frames[0],
            Path(self.temp.name),
            device_key="offline-contract",
            navigate=lambda _: True,
            pause_xy=(1, 1),
            supply=lambda _: None,
            recover=lambda: False,
            exit_battle=lambda: None,
            channel_factory=lambda _: self.channel,
        )
        self.backend.prepare({"stage_code": "1-1"}, [Selection("芬", "1")])

    def test_sdk_ack_without_effect_stays_unknown_and_is_not_resent(self):
        action = {"type": "Deploy", "name": "芬", "location": [1, 2]}
        self.assertIsNone(self.backend.execute(action, "one"))
        self.assertIsNone(self.backend.execute(action, "one"))
        self.assertEqual(self.channel.calls, 1)
        receipt = self.backend.execution_receipt("one")
        self.assertTrue(receipt["transport_acknowledged"])
        self.assertFalse(receipt["actual_action_success_verified"])

    def test_later_effect_can_be_confirmed_without_another_command(self):
        self.frames[:] = [
            observation(1, {"deployed": [], "deployed_complete": True}),
            observation(2),
        ]
        self.backend.execute({"type": "Deploy", "name": "芬", "location": [1, 2]}, "one")
        self.frames[:] = [observation(3, {"deployed": [deployed()]})]
        self.assertTrue(self.backend.resolve_execution("one"))
        self.assertEqual(self.channel.calls, 1)

    def test_last_submitted_location_is_not_confirmation(self):
        self.backend.requested_locations["芬"] = [1, 2]
        self.assertIsNone(self.backend.execute({"type": "Skill", "name": "芬"}, "one"))
        self.assertEqual(
            self.backend.execution_receipt("one")["location_basis"],
            "last_submitted_deploy_actual_position_unconfirmed",
        )

    def test_account_change_blocks_command_before_submission(self):
        self.backend.expected_account = "account-a"
        self.frames[:] = [observation(1, account="account-b")]
        with self.assertRaises(PermissionError):
            self.backend.execute({"type": "SpeedUp"}, "one")
        self.assertEqual(self.channel.calls, 0)

    def test_pause_between_policy_and_execution_blocks_submission(self):
        self.frames[0].paused = True
        with self.assertRaises(PermissionError):
            self.backend.execute({"type": "SpeedUp"}, "one")
        self.assertEqual(self.channel.calls, 0)

    def test_first_battle_frame_hands_off_without_waiting_for_chain_end(self):
        self.backend.shell = Path(self.temp.name) / "formation.json"
        with patch.object(self.driver, "wait_chain", side_effect=AssertionError("must not wait")):
            self.assertTrue(self.backend.begin({"stage_code": "1-1"}))

    def test_empty_formation_chain_releases_sdk_after_battle_is_seen(self):
        state = {"running": True, "stops": 0}
        self.driver.running = lambda: state["running"]

        def stop():
            state["running"] = False
            state["stops"] += 1
            return True

        self.driver.stop = stop
        self.backend.shell = Path(self.temp.name) / "formation.json"
        self.assertTrue(self.backend.begin({"stage_code": "1-1"}))
        self.assertTrue(self.backend.control_handoff_verified)
        self.assertEqual(state["stops"], 1)

    def test_failed_sdk_handoff_does_not_allow_tactical_submission(self):
        self.driver.running = lambda: True
        self.driver.stop = lambda: False
        self.backend.shell = Path(self.temp.name) / "formation.json"
        self.assertTrue(self.backend.begin({"stage_code": "1-1"}))
        self.assertFalse(self.backend.control_handoff_verified)
        with self.assertRaises(PermissionError):
            self.backend.execute({"type": "SpeedUp"}, "one")
        self.assertEqual(self.channel.calls, 0)


class PersistedEvidenceContract(unittest.TestCase):
    def task(self):
        task = running()
        task.evidence_contract_version = 2
        task.begin_attempt("1-1", 6)
        task.entered_battle(evidence=frame_ref(observation(0)))
        return task

    def proof(self, action, operation):
        return execution_receipt(
            operation,
            action,
            observation(1, {"deployed": [], "deployed_complete": True}),
            observation(2, {"deployed": [deployed()]}),
            True,
        )

    def test_raw_true_receipt_does_not_enter_strict_execution_history(self):
        task = self.task()
        operation = task.issue_input({"type": "SpeedUp"})
        task.input_receipt(operation, True)
        self.assertEqual(task.executed_history, [])
        self.assertEqual(task.pending_input["id"], operation)
        self.assertEqual(task.state, "paused")

    def test_receipt_from_another_account_cannot_rewrite_this_task(self):
        task = self.task()
        action = {"type": "Deploy", "name": "芬", "location": [1, 2]}
        operation = task.issue_input(action)
        receipt = self.proof(action, operation)
        receipt["before"]["account"] = receipt["after"]["account"] = "account-b"
        task.input_receipt(operation, True, evidence=receipt)
        self.assertEqual(task.executed_history, [])
        self.assertIsNotNone(task.pending_input)

    def test_verified_receipt_persists_and_old_schema_migrates(self):
        task = self.task()
        task.recording_enabled = True
        action = {"type": "Deploy", "name": "芬", "location": [1, 2]}
        operation = task.issue_input(action)
        task.input_receipt(operation, True, evidence=self.proof(action, operation))
        restored = Task.from_dict(task.to_dict())
        self.assertEqual(restored.executed_history, [action])
        self.assertEqual(restored.evidence_contract_version, 2)
        old = task.to_dict()
        old["schema"] = 1
        old.pop("evidence_contract_version")
        old.pop("execution_receipts")
        self.assertEqual(Task.from_dict(old).evidence_contract_version, 1)

    def test_settlement_boolean_without_frame_proof_is_rejected(self):
        task = self.task()
        with self.assertRaises(ValueError):
            task.finish_attempt(victory=True, stars=3)
        self.assertIsNotNone(task.active)

    def test_result_fields_must_match_their_frame_evidence(self):
        sample = observation(3, result={"victory": True, "stars": 3}, active=False)
        self.assertTrue(settlement_verified(sample))
        sample.result["stars"] = 2
        self.assertFalse(settlement_verified(sample))

    def test_another_accounts_settlement_cannot_close_this_attempt(self):
        task = self.task()
        sample = observation(
            3, account="account-b", result={"victory": False, "stars": 0}, active=False
        )
        with self.assertRaises(ValueError):
            task.finish_attempt(victory=False, stars=0, evidence=sample.evidence)
        self.assertIsNotNone(task.active)

    def test_missing_live_unit_reader_blocks_start_before_any_game_input(self):
        task = running()
        task.state = "paused"
        backend = SimpleNamespace(validation_readiness=lambda: {"ready": False})
        with tempfile.TemporaryDirectory() as directory:
            service = AutoplayService(
                TaskStore(Path(directory) / "tasks.sqlite"), task, backend, FakePolicy(), []
            )
            service.user_start()
        self.assertIsNone(task.active)
        self.assertEqual(task.state, "paused")

    def test_unverified_command_does_not_become_verified_from_a_win(self):
        task = self.task()
        operation = task.issue_input({"type": "Skill", "name": "芬"})
        task.input_receipt(operation, None)
        sample = observation(3, result={"victory": True, "stars": 3}, active=False)
        result = task.finish_attempt(victory=True, stars=3, evidence=sample.evidence)
        self.assertTrue(result["passed"])
        self.assertFalse(result["autonomy_verified"])
        self.assertEqual(result["action_effects_unverified"], 1)

    def test_simulation_and_human_prompt_do_not_count_as_verified_autonomy(self):
        for mode in ["simulation", "prompt"]:
            task = self.task()
            if mode == "simulation":
                task.simulation_only = True
            else:
                task.mark_human_prompt()
            sample = observation(3, result={"victory": True, "stars": 3}, active=False)
            task.finish_attempt(victory=True, stars=3, evidence=sample.evidence)
            self.assertEqual(evaluate_task(task)["real_verified_autonomous_wins"], 0)

    def test_effect_reconciliation_preserves_pause_and_does_not_resubmit(self):
        task = self.task()
        action = {"type": "Deploy", "name": "芬", "location": [1, 2]}
        operation = task.issue_input(action)
        task.input_receipt(operation, None)

        class Backend:
            evidence_contract_version = 2
            calls = 0

            def resolve_execution(inner, key):
                inner.calls += 1
                return True

            def execution_receipt(inner, key):
                return self.proof(action, key)

        with tempfile.TemporaryDirectory() as directory:
            backend = Backend()
            service = AutoplayService(
                TaskStore(Path(directory) / "tasks.sqlite"), task, backend, FakePolicy(), []
            )
            self.assertTrue(service.verify_pending_input())
            self.assertEqual(task.state, "paused")
            self.assertEqual(task.executed_history, [action])
            self.assertEqual(backend.calls, 1)


class UnifiedLoopContract(unittest.TestCase):
    def service(self, directory, *, show_effect=True):
        world = SimpleNamespace(active=False, units=[], result=None, frames=0)

        def read():
            world.frames += 1
            return observation(
                world.frames,
                {"deployed": copy.deepcopy(world.units), "deployed_complete": True},
                active=world.active,
                result=copy.deepcopy(world.result),
            )

        class LocalDriver(Driver):
            def start(inner):
                world.active = True
                return True

        class LocalChannel(Channel):
            def push_actions(inner, actions):
                inner.calls += 1
                if show_effect:
                    if actions[0]["type"] == "Deploy":
                        world.units = [deployed(skill_active=False, direction="Right")]
                    elif actions[0]["type"] == "Skill":
                        world.units[0]["skill_active"] = True
                return True

        class LocalPolicy:
            def reset(inner, stage, team):
                pass

            def acknowledge(inner, applied):
                pass

            def candidates(inner, current, history):
                return (
                    [{"type": "Deploy", "name": "芬", "location": [1, 2], "direction": "Right"}]
                    if not history
                    else [{"type": "Skill", "name": "芬"}]
                )

        channel = LocalChannel()
        backend = MaaGameBackend(
            LocalDriver(),
            read,
            Path(directory) / "backend",
            device_key="synthetic-chain",
            navigate=lambda _: True,
            pause_xy=(1, 1),
            supply=lambda _: None,
            recover=lambda: False,
            exit_battle=lambda: None,
            channel_factory=lambda _: channel,
        )
        backend.simulation_only = True
        specification = stage(
            stage_code="1-1", team_rules={"max_size": 1}, preset=[{"name": "芬", "skill": "1"}]
        )
        task = Task("unified-contract", "account-a", [specification])
        service = AutoplayService(
            TaskStore(Path(directory) / "task.sqlite"),
            task,
            backend,
            LocalPolicy(),
            [Operator("芬", ("1",), frozenset({"block"}))],
        )
        service.user_start(one_stage=True)
        service.tick()
        return service, world, channel

    def test_observe_propose_execute_confirm_settle_and_evaluate_use_one_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            service, world, channel = self.service(directory)
            service.tick()
            service.tick()
            self.assertEqual(len(service.task.executed_history), 2)
            self.assertTrue(
                all(r["actual_action_success_verified"] for r in service.task.execution_receipts)
            )
            world.active = False
            world.result = {"victory": True, "stars": 3, "refund": 0}
            service.tick()
            report = evaluate_task(service.task)
            self.assertEqual(channel.calls, 2)
            self.assertEqual(report["simulation_attempts"], 1)
            self.assertEqual(report["real_verified_autonomous_wins"], 0)
            self.assertEqual(report["attempts"][0]["effects_verified"], 2)

    def test_ack_without_effect_is_not_a_successful_axis_or_history_step(self):
        with tempfile.TemporaryDirectory() as directory:
            service, _, channel = self.service(directory, show_effect=False)
            service.tick()
            service.tick()
            service.tick()
            self.assertEqual(channel.calls, 1)
            self.assertEqual(service.task.executed_history, [])
            self.assertEqual(service.current_plan["axis"], [])
            self.assertEqual(service.task.state, "paused")

    def test_later_settlement_does_not_retroactively_confirm_an_unknown_action(self):
        with tempfile.TemporaryDirectory() as directory:
            service, world, channel = self.service(directory, show_effect=False)
            service.tick()
            world.active = False
            world.result = {"victory": False, "stars": 0, "refund": 0}
            self.assertIsNone(service.verify_pending_input())
            self.assertIsNone(service.task.active)
            self.assertEqual(channel.calls, 1)
            self.assertFalse(service.task.results[0]["autonomy_verified"])
            self.assertEqual(service.task.results[0]["action_effects_unverified"], 1)


class ExistingFrameContract(unittest.TestCase):
    def setUp(self):
        if ROOT is None or not (ROOT / "calibration/zero-result.local.json").is_file():
            self.skipTest("需要本地实验存档中的实机截图；设置 ARK_AUTOPLAY_ROUND_DIR 后运行")
        self.spec = json.loads(
            (ROOT / "calibration/zero-result.local.json").read_text(encoding="utf-8")
        )
        self.source = Image.open(self.spec["source_frame"]).convert("RGB")

    def test_previously_missed_zero_star_result_is_recognized(self):
        self.assertTrue(ZeroStarResult(self.spec).matches(self.source))

    def test_paused_battle_is_not_a_zero_star_result(self):
        frame = (
            ROOT.parent
            / "autoplay-implementation-20261114"
            / "inspection/first-attempt-diagnosis/active-frame-3900.png"
        )
        self.assertFalse(ZeroStarResult(self.spec).matches(Image.open(frame)))

    def test_colored_star_negative_and_wrong_header_are_rejected(self):
        classifier = ZeroStarResult(self.spec)
        array = np.array(self.source.resize((1280, 720)))
        array[292:349, 71:275] = [220, 170, 20]
        self.assertFalse(classifier.matches(Image.fromarray(array)))
        array = np.array(self.source.resize((1280, 720)))
        array[176:282, 52:366] = 0
        self.assertFalse(classifier.matches(Image.fromarray(array)))

    def test_observer_keeps_fresh_refs_and_starts_clock_at_first_battle_frame(self):
        observer = ScreenshotObserver.__new__(ScreenshotObserver)
        observer.attempt_scope = "attempt"
        observer.elapsed_ns = 0
        observer.running_frame_ns = None
        observer.capture_index = 0
        observer.was_active = False
        observer.driver = SimpleNamespace(screencap=lambda: self.source)
        active = SimpleNamespace(
            active=False, home=False, result=None, scores={"result_marker": 0.4}
        )
        observer.lifecycle = SimpleNamespace(observe=lambda frame: active)
        observer.frame_begin = None
        observer.zero_result = None
        observer.pause_reader = lambda _: False
        observer.state_reader = lambda _: {}
        observer.feature_builder = lambda frame, raw, timestamp: {
            "observed": raw,
            "t_ms": timestamp,
        }
        observer.account_reader = lambda _: "account-a"
        observer.sanity_reader = lambda _: None
        observer.supply_reader = lambda _: {}
        observer.refund_reader = lambda _: None
        observer.annihilation_reader = None
        observer.verified_briefing = Observation(
            "account-a", False, stage_code="6-14", operation_type="normal",
            features={"observed": {"auto_deploy_active": False}},
        )
        canonical = [{"name": "芬", "col": 4, "row": 1}]
        observer.feature_builder = lambda frame, raw, timestamp: {
            "observed": {"deployed": canonical}, "t_ms": timestamp,
        }
        with patch(
            "bridge.autoplay.vision.time.monotonic_ns",
            side_effect=[1000, 99_000_000_000, 100_000_000_000],
        ):
            before = observer()
            active.active = True
            first = observer()
            second = observer()
        self.assertEqual(before.features["t_ms"], 0)
        self.assertEqual(first.features["t_ms"], 0)
        self.assertEqual(second.features["t_ms"], 1000)
        self.assertNotEqual(first.frame_id, second.frame_id)
        self.assertEqual(second.features["observed"]["deployed"], canonical)
        self.assertIs(second.features["observed"]["auto_deploy_active"], False)
        self.assertEqual(
            second.features["clock_basis"], "observed_running_battle_time"
        )


if __name__ == "__main__":
    unittest.main()
