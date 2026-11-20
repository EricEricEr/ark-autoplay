"""实时输入的未知掩码、时机门控和防止重复决策。"""

import copy
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from ark_core.autoplay.features import Scene, current_features, preprocess_rgb
from ark_core.autoplay.runtime import Observation
from ark_core.autoplay.teacher import OnlineTeacher, TeacherPolicyAdapter


class FeatureContract(unittest.TestCase):
    def setUp(self):
        grid = np.zeros((4, 11), np.float32)
        grid[:, 2] = 1
        grid[:, 5:7] = [[0, 0], [0, 1], [1, 0], [1, 1]]
        self.scene = Scene(
            2,
            2,
            grid,
            ["芬", "安赛尔"],
            np.zeros((2, 147), np.float32),
            np.ones((2, 147), bool),
            np.zeros((2, 8), np.float32),
            np.zeros((2, 8), bool),
            np.zeros((2, 8), bool),
            [],
        )

    def test_current_action_answers_and_future_fields_are_ignored(self):
        raw = {
            "costs": 10,
            "hand": [{"name": "芬", "cost": 8, "available": True}],
            "hand_complete": True,
        }
        clean = current_features(self.scene, raw, 100)
        hostile = copy.deepcopy(raw)
        hostile.update(type=2, target=200, cell=300, future_frames=["answer"], future_outcome="win")
        changed = current_features(self.scene, hostile, 100)
        for key in (
            "state",
            "candidates",
            "cells",
            "history",
            "legal_target",
            "legal_cells",
        ):
            np.testing.assert_array_equal(clean[key], changed[key])

    def test_unknown_skill_readiness_does_not_become_false(self):
        data = current_features(self.scene, {"deployed": [{"name": "芬", "row": 0, "col": 1}]}, 100)
        self.assertFalse(data["candidates"][:, -17:][:, 11].any())
        self.assertTrue(data["legal_target"][1, 2])
        self.assertFalse(data["legal_cells"][1])

    def test_known_cost_and_cooldown_are_respected(self):
        raw = {
            "costs": 5,
            "hand": [
                {"name": "芬", "cost": 8, "available": True},
                {"name": "安赛尔", "cooling": True},
            ],
            "hand_complete": True,
        }
        data = current_features(self.scene, raw, 100)
        self.assertFalse(data["legal_target"][0, 2])
        self.assertFalse(data["legal_target"][0, 3])

    def test_unknown_conditions_are_masked(self):
        self.scene.conditions[:] = 999
        data = current_features(self.scene, {}, 100)
        self.assertFalse(data["candidates"][:, 294:302].any())

    def test_future_hp_maximum_is_not_used(self):
        raw = {
            "_frame_id": 1,
            "deployed": [{"name": "芬", "hp_current": 10, "hp_max": 20, "hp_max_source_frame": 3}],
        }
        data = current_features(self.scene, raw, 100)
        self.assertEqual(data["candidates"][0, -17 + 12], 0)

    def test_preprocessing_keeps_both_edges(self):
        image = np.zeros((4, 8, 3), np.uint8)
        image[:, 0] = [255, 0, 0]
        image[:, -1] = [0, 255, 0]
        output = preprocess_rgb(image, (4, 8))
        self.assertGreater(output[0, 0, 0], 2)
        self.assertGreater(output[1, 0, -1], 2)

    def test_nonfinite_map_is_rejected(self):
        self.scene.grid[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            current_features(self.scene, {}, 100)


class FakeTeacher:
    def reset(self):
        self.calls = 0

    def encode_prefix(self, prefix, features):
        self.calls += 1
        return None

    def ranked_actions(self, encoded, features):
        return [{"type": "Skill", "name": "芬"}], 0.2

    original_actions = ranked_actions


class TimingContract(unittest.TestCase):
    def test_paused_recurrent_state_can_restore_without_resetting_observation_clock(self):
        model = SimpleNamespace(temporal=SimpleNamespace(num_layers=1, hidden_size=2))
        teacher = OnlineTeacher(model)
        policy = TeacherPolicyAdapter(teacher)
        teacher.hidden = torch.tensor([[[0.5, -0.25]]])
        policy.last_frame = 1300000000
        checkpoint = policy.paused_state()

        restored_teacher = OnlineTeacher(model)
        restored = TeacherPolicyAdapter(restored_teacher)
        restored.restore_paused_state(checkpoint)
        torch.testing.assert_close(restored_teacher.hidden, teacher.hidden)
        self.assertEqual(restored.last_frame, 1300000000)
        self.assertIsNone(restored.decision_deadline_ns)

    def test_original_decoder_is_default_and_joint_search_is_explicit(self):
        teacher = FakeTeacher()
        teacher.original_actions = lambda encoded, features: ([{"type": "SpeedUp"}], 0.0)
        teacher.ranked_actions = lambda encoded, features: ([{"type": "BulletTime"}], 0.0)
        policy = TeacherPolicyAdapter(teacher)
        policy.reset({}, [])
        observation = Observation("account-a", True, features={"t_ms": 1, "prefix": "prefix"})
        self.assertEqual(policy.candidates(observation, []), [{"type": "SpeedUp"}])
        joint = TeacherPolicyAdapter(teacher, decoding="joint")
        joint.reset({}, [])
        self.assertEqual(joint.candidates(observation, []), [{"type": "BulletTime"}])

    def test_latest_estimate_controls_trigger_and_frame_cannot_fire_twice(self):
        teacher = FakeTeacher()
        policy = TeacherPolicyAdapter(teacher)
        policy.reset({}, [])

        def observe(t):
            return Observation("account-a", True, features={"t_ms": t, "prefix": "existing-prefix"})

        teacher.original_actions = lambda _, f: (
            [{"type": "Skill", "name": "芬"}],
            {
                100: 8.0,
                200: 1.0,
                300: 0.0,
                400: 8.0,
                600: 0.0,
            }[f["t_ms"]],
        )
        self.assertEqual(policy.candidates(observe(100), []), [])
        self.assertEqual(policy.candidates(observe(200), []), [])
        self.assertTrue(policy.candidates(observe(300), []))
        self.assertEqual(policy.candidates(observe(300), []), [])
        policy.acknowledge(True)
        self.assertEqual(policy.candidates(observe(400), []), [])
        self.assertTrue(policy.candidates(observe(600), []))
        self.assertEqual(teacher.calls, 5)
