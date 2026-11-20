"""复现项目排查中发现的误验收、错误回执和重启问题。"""

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ark_core.autoplay.axis import StrategyPolicy
from ark_core.autoplay.evaluation import evaluate_task
from ark_core.autoplay.evidence_contract import (
    action_effect,
    execution_receipt,
    execution_snapshot,
    frame_ref,
    snapshot_observation,
)
from ark_core.autoplay.features import Scene, action_allowed, current_features
from ark_core.autoplay.runtime import AutoplayService, Observation
from ark_core.autoplay.store import TaskStore
from ark_core.autoplay.task import Task
from ark_core.autoplay.team import Operator
from bridge.autoplay.maa_backend import MaaGameBackend
from bridge.autoplay.unit_reader import ScreenUnits
from PIL import Image

ACCOUNT = "fixture-account"
WEIGHT_ID = "1" * 64
DEPLOY = {"type": "Deploy", "name": "芬", "location": [0, 0], "direction": "Right"}


def read_frame(
    task: Task,
    capture: int,
    *,
    stage: str = "1-1",
    operation: str = "normal",
    facing: str | None = None,
    outcome: bool | None = None,
    attempt: str | None = None,
) -> Observation:
    assert task.active
    scope = attempt or task.active["id"]
    value = {
        "auto_deploy_active": False,
        "deployed_complete": True,
        "deployed": []
        if facing is None
        else [{"name": "芬", "col": 0, "row": 0, "direction": facing}],
    }
    frame_id = f"fixture-frame-{capture}"
    sha = hashlib.sha256(frame_id.encode()).hexdigest()
    evidence = [
        {
            "kind": "screenshot_observation",
            "verified": True,
            "frame_id": frame_id,
            "capture_ns": capture,
            "account": ACCOUNT,
            "attempt_scope": scope,
            "pixels_sha256": sha,
            "stage_code": stage,
            "operation_type": operation,
            "in_battle": outcome is None,
        }
    ]
    result = None
    if outcome is not None:
        result = {"victory": outcome, "stars": 3 if outcome else 0, "refund": 0}
        evidence.append({"kind": "settlement", "verified": True, "frame_id": frame_id, **result})
    return Observation(
        ACCOUNT,
        outcome is None,
        False,
        result=result,
        features={"observed": value, "t_ms": capture},
        evidence=evidence,
        frame_id=frame_id,
        capture_ns=capture,
        attempt_scope=scope,
        stage_code=stage,
        operation_type=operation,
        pixels_sha256=sha,
    )


def new_attempt() -> Task:
    task = Task(
        "verified-attempt-fixture",
        ACCOUNT,
        [
            {
                "stage_id": "main_01-01",
                "stage_code": "1-1",
                "operation_type": "normal",
                "sanity_cost": 6,
                "materials_ready": True,
            }
        ],
    )
    task.evidence_contract_version = 3
    task.observe_account(ACCOUNT)
    task.start(user_requested=True, current_battle=False)
    task.begin_attempt("main_01-01", 60)
    assert task.active
    task.active["teacher_checkpoint_sha256"] = WEIGHT_ID
    task.entered_battle(evidence=frame_ref(read_frame(task, 10)))
    return task


def write_operation(task, source="teacher"):
    identifier = task.issue_input(DEPLOY, source=source)
    before = read_frame(task, 20)
    task.record_input_transport(identifier, "started", execution_snapshot(before, DEPLOY))
    task.record_input_transport(identifier, "transport", True)
    return identifier, before


class TimedInput(unittest.TestCase):
    def test_expiry_after_writing_snapshot_does_not_leave_unresolved_submission(self):
        task = new_attempt()
        identifier = task.issue_input(DEPLOY, source="teacher")
        frame = read_frame(task, 20)
        task.record_input_transport(identifier, "started", execution_snapshot(frame, DEPLOY))
        task.record_input_transport(identifier, "not_submitted", False)
        self.assertTrue(task.cancel_unsubmitted_input())
        self.assertIsNone(task.pending_input)
        self.assertEqual(task.executed_history, [])

    def test_deploy_can_verify_an_exact_observed_transition_with_a_partial_board(self):
        task = new_attempt()
        before = read_frame(task, 20)
        before.features["observed"].update(
            deployed_complete=False,
            observed_empty_cells=[[0, 0]],
            costs=10,
            hand=[{"name": "芬", "cost": 9, "available": True}],
        )
        after = read_frame(task, 25, facing="Right")
        after.features["observed"]["deployed_complete"] = False
        restored = snapshot_observation(execution_snapshot(before, DEPLOY))
        self.assertIs(action_effect(DEPLOY, restored, after, strict=True).applied, True)
        unacknowledged = execution_receipt("test", DEPLOY, restored, after, None, version=3)
        self.assertIsNone(unacknowledged["applied"])
        after.features["observed"]["deployed"][0]["direction"] = "Left"
        self.assertIsNone(action_effect(DEPLOY, restored, after, strict=True).applied)
        after.features["observed"]["deployed"][0]["direction"] = "Right"
        raw = before.features["observed"]
        raw["observed_occupied_cells"] = [[0, 0]]
        self.assertIsNone(action_effect(DEPLOY, before, after, strict=True).applied)
        raw.pop("observed_occupied_cells")
        raw["hand"].append({"name": "芬", "cost": 9, "available": False})
        self.assertIsNone(action_effect(DEPLOY, before, after, strict=True).applied)
        raw["hand"].pop()
        raw["hand"][0]["field_observed_mask"] = {"available": False}
        restored = snapshot_observation(execution_snapshot(before, DEPLOY))
        self.assertIsNone(action_effect(DEPLOY, restored, after, strict=True).applied)
        raw["hand"][0].pop("field_observed_mask")
        raw["costs"] = 8
        self.assertIsNone(action_effect(DEPLOY, before, after, strict=True).applied)


class Outcomes(unittest.TestCase):
    def test_wrong_stage_difficulty_and_old_screenshot_cannot_close_attempt(self):
        task = new_attempt()
        for frame in (
            read_frame(task, 30, stage="1-2", outcome=True),
            read_frame(task, 30, operation="challenge", outcome=True),
            read_frame(task, 5, outcome=True),
        ):
            with self.assertRaisesRegex(ValueError, "结算须是本关"):
                task.finish_attempt(**frame.result, evidence=frame.evidence)
            self.assertIsNotNone(task.active)
        self.assertEqual(task.ledger.used(), 6)

    def test_refund_must_match_evidence(self):
        task = new_attempt()
        frame = read_frame(task, 30, outcome=False)
        with self.assertRaises(ValueError):
            task.finish_attempt(victory=False, stars=0, refund=6, evidence=frame.evidence)
        self.assertEqual(task.ledger.used(), 6)

    def test_no_commands_or_only_axis_cannot_count_as_unseen_autonomy(self):
        for source in (None, "provided_axis", "reused_axis"):
            task = new_attempt()
            if source:
                identifier, before = write_operation(task, source=source)
                receipt = execution_receipt(
                    identifier,
                    DEPLOY,
                    before,
                    read_frame(task, 25, facing="Right"),
                    True,
                    version=3,
                )
                self.assertTrue(task.input_receipt(identifier, True, evidence=receipt))
            frame = read_frame(task, 30, outcome=True)
            row = task.finish_attempt(**frame.result, evidence=frame.evidence)
            self.assertTrue(row["passed"])
            self.assertFalse(row["autonomy_verified"])
            score = evaluate_task(task, {"main_01-01"}, teacher_checkpoint_sha256=WEIGHT_ID)
            self.assertEqual(score["verified_unseen_stage_wins"], 0)

    def test_live_model_identity_must_match_held_out_evaluation(self):
        task = new_attempt()
        identifier, before = write_operation(task)
        proof = execution_receipt(
            identifier,
            DEPLOY,
            before,
            read_frame(task, 25, facing="Right"),
            True,
            version=3,
        )
        self.assertTrue(task.input_receipt(identifier, True, evidence=proof))
        frame = read_frame(task, 30, outcome=True)
        self.assertTrue(
            task.finish_attempt(**frame.result, evidence=frame.evidence)["autonomy_verified"]
        )
        self.assertEqual(
            evaluate_task(task, {"main_01-01"}, teacher_checkpoint_sha256=WEIGHT_ID)[
                "verified_unseen_stage_wins"
            ],
            1,
        )
        self.assertEqual(evaluate_task(task, {"main_01-01"})["verified_unseen_stage_wins"], 0)

    def test_missing_receipt_stays_unverified_when_result_is_known(self):
        task = new_attempt()
        write_operation(task)
        frame = read_frame(task, 30, outcome=True)
        row = task.finish_attempt(**frame.result, evidence=frame.evidence)
        self.assertEqual(row["action_effects_unverified"], 1)
        self.assertFalse(row["autonomy_verified"])


class Recovery(unittest.TestCase):
    def test_direction_and_scope_must_match(self):
        for facing, wrong_scope in (("Left", False), (None, False), ("Right", True)):
            task = new_attempt()
            identifier, before = write_operation(task)
            if wrong_scope:
                before.attempt_scope = "other-attempt"
            after = read_frame(task, 25, facing=facing, attempt=before.attempt_scope)
            evidence = execution_receipt(identifier, DEPLOY, before, after, True, version=3)
            self.assertEqual(evidence["applied"], True if wrong_scope else None)
            self.assertIsNone(task.input_receipt(identifier, True, evidence=evidence))
            self.assertFalse(task.execution_receipts[-1]["actual_action_success_verified"])
            self.assertEqual(task.executed_history, [])

    def test_after_restart_can_reconcile_without_calling_transport(self):
        task = new_attempt()
        identifier, _ = write_operation(task)
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            store = TaskStore(work / "tasks.sqlite")
            store.save(task)
            restored = store.load(task.id)
            self.assertEqual(evaluate_task(restored)["real_entered_unfinished_attempts"], 1)
            frame = read_frame(restored, 25, facing="Right")
            backend = MaaGameBackend(
                SimpleNamespace(),
                lambda: frame,
                work,
                device_key="fixture",
                navigate=lambda _: False,
                pause_xy=(0, 0),
                supply=lambda _: None,
                recover=lambda: False,
                exit_battle=lambda: None,
            )
            backend.evidence_contract_version = 3
            service = AutoplayService(store, restored, backend, SimpleNamespace(), [])
            self.assertTrue(service.verify_pending_input())
            self.assertIsNone(backend.channel)
            self.assertEqual(restored.state, "paused")
            self.assertIsNone(restored.pending_input)
            saved = TaskStore.read_only(work / "tasks.sqlite", task.id)
            self.assertEqual(saved.execution_receipts[0]["operation"], identifier)
            self.assertTrue(saved.execution_receipts[0]["actual_action_success_verified"])


class Observations(unittest.TestCase):
    def test_matching_card_templates_do_not_bypass_individual_price_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pixels = np.random.default_rng(42).integers(0, 256, (8, 8, 3), dtype=np.uint8)
            frame = Image.fromarray(pixels)
            path = root / "card.png"
            frame.save(path)
            evidence = {
                "image": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "threshold": 0.99,
            }
            templates = [
                {
                    **evidence,
                    "value": {
                        "name": "芬",
                        "cost": 9,
                        "available": True,
                        "cost_match_field": proof,
                    },
                }
                for proof in ("price_a", "price_b")
            ]
            spec = {
                "6-3|normal": {
                    "rows": 5,
                    "cols": 11,
                    "board_visible_field": "board",
                    "hand": [{"roi": [0, 0, 8, 8], "templates": templates}],
                }
            }
            reader = ScreenUnits(spec, root, (8, 8))
            partial = reader.read(frame, "6-3|normal", {"board": True, "price_a": True})
            self.assertEqual(partial["hand"], [{"name": "芬"}])
            complete = reader.read(
                frame,
                "6-3|normal",
                {"board": True, "price_a": True, "price_b": True},
            )
            self.assertEqual(complete["hand"], [{"name": "芬", "cost": 9, "available": True}])

    def test_field_reader_keeps_occupancy_when_identity_or_skill_is_ambiguous(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(42)
            board = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8))
            sprite = root / "sprite.png"
            board.save(sprite)
            template = {
                "image": sprite.name,
                "sha256": hashlib.sha256(sprite.read_bytes()).hexdigest(),
                "threshold": 0.99,
            }

            def read(*options, values=None):
                stage = {
                    "rows": 5,
                    "cols": 11,
                    "board_visible_field": "map",
                    "deployed": [
                        {
                            "cell": [6, 2],
                            "roi": [0, 0, 8, 8],
                            "templates": [{**template, "value": label} for label in options],
                        }
                    ],
                }
                reader = ScreenUnits({"6-3|normal": stage}, root, (8, 8))
                return reader.read(board, "6-3|normal", {"map": True, **(values or {})})

            identity = {"name": "红云", "direction": "Left"}
            result = read({**identity, "skill_ready": True}, {**identity, "skill_ready": False})
            self.assertEqual(result["deployed"], [{**identity, "col": 6, "row": 2}])
            self.assertEqual(result["observed_occupied_cells"], [[6, 2]])
            self.assertFalse(result["deployed_complete"])

            result = read(identity, {"name": "梓兰"})
            self.assertEqual(result["deployed"], [])
            self.assertEqual(result["observed_occupied_cells"], [[6, 2]])
            self.assertFalse(result["deployed_complete"])

            result = read(identity, None)
            self.assertEqual(result["observed_occupied_cells"], [])
            self.assertEqual(result["observed_empty_cells"], [])

            result = read(
                {**identity, "skill_fields": {"skill_ready": "redcloud_ready"}},
                values={"redcloud_ready": True},
            )
            self.assertIs(result["deployed"][0]["skill_ready"], True)
            result = read(
                {**identity, "skill_fields": {"skill_ready": ["ready_a", "ready_b"]}},
                values={"ready_a": True, "ready_b": False},
            )
            self.assertNotIn("skill_ready", result["deployed"][0])

    def test_unknown_hands_and_board_do_not_make_legal_tactical_commands(self):
        grid = np.zeros((1, 11), np.float32)
        grid[:, 1:3] = 1
        scene = Scene(
            1,
            1,
            grid,
            ["芬"],
            np.ones((1, 2)),
            np.ones((1, 2), bool),
            np.zeros((1, 8)),
            np.zeros((1, 8), bool),
            np.zeros((1, 8), bool),
            [],
            np.array([1], dtype=np.int8),
        )
        unknown = current_features(scene, {"costs": 30}, 0, require_observed=True)
        self.assertFalse(unknown["legal_target"][:3].any())
        hand = {"hand": [{"name": "芬", "cost": 8, "available": True}], "costs": 30}
        no_cell = current_features(scene, hand, 1, require_observed=True)
        self.assertFalse(action_allowed(no_cell, DEPLOY))
        known = current_features(
            scene, {**hand, "observed_empty_cells": [[0, 0]]}, 2, require_observed=True
        )
        self.assertTrue(action_allowed(known, DEPLOY))

    def test_visual_templates_distinguish_positive_unit_empty_and_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rng = np.random.default_rng(42)
            images = {}
            for name in ("unit", "empty", "unmatched"):
                image = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8))
                image.save(root / f"{name}.png")
                images[name] = image
            labels = []
            for name, value in (
                (
                    "unit",
                    {"name": "芬", "direction": "Left", "skill_ready": True, "skill_active": False},
                ),
                ("empty", None),
            ):
                path = root / f"{name}.png"
                labels.append(
                    {
                        "image": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "threshold": 0.999,
                        "value": value,
                    }
                )
            spec = {
                "1-1|normal": {
                    "rows": 1,
                    "cols": 1,
                    "board_visible_field": "visible",
                    "deployed": [{"cell": [0, 0], "roi": [0, 0, 8, 8], "templates": labels}],
                }
            }
            reader = ScreenUnits(spec, root, (8, 8))

            def read(name):
                return reader.read(images[name], "1-1|normal", {"visible": True})

            self.assertTrue(read("unit")["deployed"][0]["skill_ready"])
            self.assertTrue(read("empty")["deployed_complete"])
            self.assertFalse(read("unmatched")["deployed_complete"])
            self.assertEqual(reader.read(images["unit"], "1-1|normal", {}), {})

    def test_teacher_only_mode_never_uses_provided_axis(self):
        class Policy:
            decision_source = "teacher"

            def reset(self, stage, team):
                pass

            def candidates(self, observation, history):
                return [DEPLOY]

        p = StrategyPolicy(Policy())
        p.reset({"teacher_only": True, "axis": [{"at_ms": 10, "action": {"type": "SpeedUp"}}]}, [])
        self.assertEqual(
            p.candidates(Observation(ACCOUNT, True, features={"t_ms": 10}), []), [DEPLOY]
        )
        self.assertEqual(p.decision_source, "teacher")


class MainEntryRegression(unittest.TestCase):
    def test_v3_tick_persists_before_submission_and_places_verified_action(self):
        stage = {
            "stage_id": "main_01-01",
            "stage_code": "1-1",
            "sanity_cost": 6,
            "materials_ready": True,
            "team_rules": {"max_size": 1},
            "preset": [{"name": "芬", "skill": "1"}],
        }
        grid = np.zeros((1, 11), np.float32)
        grid[:, 1:3] = 1
        scene = Scene(
            1,
            1,
            grid,
            ["芬"],
            np.ones((1, 2)),
            np.ones((1, 2), bool),
            np.zeros((1, 8)),
            np.zeros((1, 8), bool),
            np.zeros((1, 8), bool),
            [],
            np.array([1], dtype=np.int8),
        )
        task = Task("main-entry-fixture", ACCOUNT, [stage])
        state = SimpleNamespace(
            active=False,
            deployed=False,
            settled=False,
            time=0,
            costs=30,
            drop_cost_once=True,
        )

        def observe():
            state.time += 10
            if not task.active:
                return Observation(
                    ACCOUNT,
                    False,
                    False,
                    60,
                    stage_code="1-1",
                    operation_type="normal",
                    features={"observed": {"auto_deploy_active": False, "stage_preview": True}},
                )
            frame = read_frame(
                task,
                state.time,
                facing="Right" if state.deployed else None,
                outcome=True if state.settled else None,
            )
            raw = frame.features["observed"]
            raw.update(
                costs=state.costs,
                deployed_complete=False,
                deployment_slots=7 if state.deployed else 8,
                observed_empty_cells=[] if state.deployed else [[0, 0]],
                hand=[] if state.deployed else [{"name": "芬", "cost": 8, "available": True}],
            )
            frame.features.update(current_features(scene, raw, state.time, require_observed=True))
            frame.sanity = 60
            return frame

        class Driver:
            def mark(self):
                return 0

            def append_task(self, name, config):
                return 1

            def start(self):
                state.active = True
                return True

        class Channel:
            def push_actions(self, actions):
                running_task = TaskStore.read_only(db, task.id)
                assert running_task.pending_input["phase"] == "started"
                assert running_task.pending_input["before_snapshot"]["frame"]["stage_code"] == "1-1"
                proof = running_task.pending_input["before_snapshot"]["observed"]
                assert not proof["deployed_complete"] and proof["observed_empty_cells"] == [[0, 0]]
                assert actions == [DEPLOY]
                state.deployed = True
                return True

        class Policy:
            decision_source = "teacher"
            teacher_checkpoint_sha256 = WEIGHT_ID

            def reset(self, stage, team):
                pass

            def candidates(self, current, history):
                if state.drop_cost_once:
                    state.costs = 0
                    state.drop_cost_once = False
                return [] if history else [DEPLOY]

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            db = directory / "tasks.sqlite"
            backend = MaaGameBackend(
                Driver(),
                observe,
                directory,
                device_key="fixture",
                navigate=lambda _: True,
                pause_xy=(0, 0),
                supply=lambda _: None,
                recover=lambda: False,
                exit_battle=lambda: None,
                channel_factory=lambda _: Channel(),
            )
            backend.evidence_contract_version = 3
            backend.simulation_only = True
            service = AutoplayService(
                TaskStore(db),
                task,
                backend,
                Policy(),
                [
                    Operator("芬", ("1",), frozenset({"block"})),
                ],
            )
            service.user_start(one_stage=True)
            service.tick()
            service.tick()
            self.assertIsNone(task.pending_input)
            self.assertEqual(task.executed_history, [])
            self.assertEqual(task.state, "running")
            state.costs = 30
            service.tick()
            self.assertEqual(task.executed_history, [DEPLOY])
            state.settled = True
            service.tick()
            result = evaluate_task(TaskStore.read_only(db, task.id))
            self.assertEqual(result["attempts"][0]["effects_verified"], 1)
            self.assertTrue(result["attempts"][0]["passed"])
            self.assertEqual(result["simulation_attempts"], 1)
            self.assertEqual(result["real_verified_autonomous_wins"], 0)
