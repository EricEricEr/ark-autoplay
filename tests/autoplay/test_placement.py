import unittest
from types import SimpleNamespace

import numpy as np
import torch
from ark_core.autoplay.evidence_contract import unit_location
from ark_core.autoplay.features import Scene, action_allowed, current_features
from ark_core.autoplay.teacher import OnlineTeacher


def deploy(name, cell):
    return {"type": "Deploy", "name": name, "location": [cell, 0], "direction": "Right"}


class PlacementChecks(unittest.TestCase):
    def setUp(self):
        grid = np.zeros((6, 11), dtype=np.float32)
        # Height and build category can differ; the first cell is a high ground-only cell.
        grid[:, 0] = [1, 0, 0, 0, 0, 0]
        grid[:, 1] = [1, 2, 3, 3, 3, -1]
        grid[:, 2] = [1, 1, 1, 0, 1, 1]
        self.names = ["芬", "克洛丝", "翎羽"]
        self.scene = Scene(
            1,
            6,
            grid,
            self.names,
            np.zeros((3, 2), dtype=np.float32),
            np.zeros((3, 2), dtype=bool),
            np.zeros((3, 8), dtype=np.float32),
            np.zeros((3, 8), dtype=bool),
            np.zeros((3, 8), dtype=bool),
            ["弩炮"],
            np.array([1, 2, 0], dtype=np.int8),
        )
        self.raw = {
            "costs": 30,
            "hand": [
                {"name": name, "available": True, "cost": 10} for name in [*self.names, "弩炮"]
            ],
            "deployed": [{"name": "米格鲁", "location": [4, 0]}],
            "observed_empty_cells": [[index, 0] for index in range(6)],
        }

    def test_observed_target_masks_and_submission(self):
        features = current_features(self.scene, self.raw, 1, require_observed=True)
        for name, allowed in {"芬": {0, 2}, "克洛丝": {1, 2}, "翎羽": set(), "弩炮": set()}.items():
            for cell in range(6):
                self.assertEqual(action_allowed(features, deploy(name, cell)), cell in allowed)

    def test_target_with_no_verified_compatible_empty_tile_cannot_deploy(self):
        features = current_features(
            self.scene, {**self.raw, "observed_empty_cells": [[1, 0]]}, 1, require_observed=True
        )
        self.assertFalse(features["legal_target"][0, features["names"].index("芬")])
        self.assertTrue(action_allowed(features, deploy("克洛丝", 1)))

    def test_confirmed_empty_cell_is_shared_with_model_and_submission(self):
        features = current_features(self.scene, self.raw, 1, require_observed=True)
        self.assertTrue(action_allowed(features, deploy("芬", 0)))
        np.testing.assert_array_equal(features["cells"][0, -2:], [0, 1])
        np.testing.assert_array_equal(features["cells"][4, -2:], [1, 1])

    def test_duplicate_hand_identities_cannot_make_a_ready_deploy_target(self):
        raw = {
            **self.raw,
            "hand": [
                {"name": "芬", "available": False, "cost": 8},
                {"name": "芬", "available": True, "cost": 8},
                {"name": "克洛丝", "available": True, "cost": 9},
            ],
        }
        features = current_features(self.scene, raw, 1, require_observed=True)
        self.assertFalse(action_allowed(features, deploy("芬", 0)))
        self.assertTrue(action_allowed(features, deploy("克洛丝", 1)))

    def test_occupied_cell_with_unknown_unit_is_not_available_for_deployment(self):
        raw = {**self.raw, "observed_occupied_cells": [[0, 0]]}
        features = current_features(self.scene, raw, 1, require_observed=True)
        self.assertFalse(action_allowed(features, deploy("芬", 0)))
        np.testing.assert_array_equal(features["cells"][0, -2:], [1, 1])

    def test_full_deployment_quota_blocks_candidate_and_fresh_recheck(self):
        self.scene.deployed_limit = 1
        raw = {**self.raw, "deployed": [{"name": "克洛丝", "location": [1, 0]}]}
        features = current_features(self.scene, raw, 1, require_observed=True)
        self.assertFalse(features["legal_target"][0].any())
        self.assertFalse(action_allowed(features, deploy("芬", 0)))
        direct_zero = current_features(
            self.scene, {**self.raw, "deployment_slots": 0}, 1, require_observed=True
        )
        self.assertFalse(action_allowed(direct_zero, deploy("芬", 0)))

    def test_partial_board_does_not_prove_a_free_deployment_slot(self):
        self.scene.deployed_limit = 8
        self.assertFalse(
            action_allowed(
                current_features(self.scene, self.raw, 1, require_observed=True),
                deploy("芬", 0),
            )
        )
        for evidence in ({"deployment_slots": 1}, {"deployed_complete": True}):
            features = current_features(
                self.scene,
                {**self.raw, **evidence},
                1,
                require_observed=True,
            )
            self.assertTrue(action_allowed(features, deploy("芬", 0)))

    def test_same_frame_review_normalizes_skill_target_for_executor(self):
        raw = {
            "_reviewed_unit_evidence": [
                {
                    "name": "芬",
                    "fields": {"on_field": True, "row": 0, "col": 0, "skill_ready": True},
                }
            ]
        }
        features = current_features(self.scene, raw, 1, require_observed=True)
        self.assertTrue(action_allowed(features, {"type": "Skill", "name": "芬"}))
        self.assertEqual(unit_location(features["observed"], "芬"), [0, 0])
        self.assertFalse(features["observed"]["deployed_complete"])

    def test_conflicting_coordinates_fail_closed(self):
        raw = {
            "deployed": [
                {"name": "芬", "col": 0, "row": 0, "location": [2, 0], "skill_ready": True}
            ]
        }
        features = current_features(self.scene, raw, 1, require_observed=True)
        self.assertFalse(action_allowed(features, {"type": "Skill", "name": "芬"}))
        self.assertIsNone(unit_location(features["observed"], "芬"))
        self.assertFalse(features["candidates"][0, -17 + 5 : -17 + 7].any())

    def test_old_scene_without_verified_categories_can_only_decode_for_diagnostics(self):
        self.scene.deployment_categories = None
        strict = current_features(self.scene, self.raw, 1, require_observed=True)
        self.assertFalse(strict["legal_target"][0].any())
        diagnostic = current_features(self.scene, self.raw, 1)
        self.assertTrue(diagnostic["legal_target"][0].any())
        self.assertNotIn("deploy_cells_by_target", diagnostic)
        self.assertFalse(action_allowed(diagnostic, deploy("芬", 0)))

    def test_original_decoder_recomputes_direction_for_compatible_cell(self):
        preferences = torch.tensor([[7.0, 10.0, 3.0, 20.0, 20.0, 20.0]])
        calls = []

        def decode(encoded, data, teacher=False):
            mask = data["legal_cells"]
            calls.append(mask[0].tolist())
            cell_logits = preferences.masked_fill(~mask, -torch.inf)
            direction_logits = torch.zeros((1, 5))
            direction_logits[0, int(cell_logits.argmax())] = 1
            return {
                "delay_s": torch.tensor([0.2]),
                "type_logits": torch.tensor([[1, 0, 0, 0, 0]]),
                "target_logits": torch.tensor([[0, 0, 0, 2, 1, 0]]),
                "cell_logits": cell_logits,
                "direction_logits": direction_logits,
                "valid_action": torch.tensor([True]),
            }

        teacher = OnlineTeacher(SimpleNamespace(decode=decode))
        features = current_features(self.scene, self.raw, 1, require_observed=True)
        actions, _ = teacher.original_actions((torch.zeros(1),) * 3, features)
        self.assertEqual(actions, [deploy("芬", 0)])
        self.assertEqual(
            calls,
            [[True, True, True, False, False, False], [True, False, True, False, False, False]],
        )
        self.assertTrue(action_allowed(features, actions[0]))

    def test_ranked_decoder_never_emits_incompatible_cells(self):
        def rows(matrix):
            return SimpleNamespace(weight=torch.tensor(matrix, dtype=torch.float32))

        model = SimpleNamespace(
            global_objects=rows([[0], [0], [0]]),
            action_kind=rows([[0]] * 5),
            type_head=lambda _: torch.tensor([1.0, 0, 0, 0, 0]),
            target_query=lambda _: torch.ones(1),
            cell_query=lambda _: torch.ones(1),
            direction_head=lambda values: torch.zeros((len(values), 5)),
            width=1,
            delay_head=lambda _: torch.tensor([0.2]),
        )
        teacher = OnlineTeacher(model)
        features = current_features(self.scene, self.raw, 1, require_observed=True)
        features["legal_target"][3:] = False  # 纯战术模式由适配器排除界面动作。
        actions, _ = teacher.ranked_actions(
            (torch.zeros(1), torch.arange(6).reshape(-1, 1).float(), torch.ones((3, 1))), features
        )
        self.assertEqual(
            {(a["name"], tuple(a["location"])) for a in actions},
            {("芬", (0, 0)), ("芬", (2, 0)), ("克洛丝", (1, 0)), ("克洛丝", (2, 0))},
        )
        self.assertTrue(all(action_allowed(features, a) for a in actions))

    def test_v4_decoder_waits_when_only_a_different_kind_is_legal(self):
        features = current_features(
            self.scene,
            {"deployed": [{"name": "芬", "location": [0, 0]}]},
            1,
            require_observed=True,
        )
        features["tactical_only"] = True
        self.assertTrue(features["legal_target"][2].any())
        self.assertFalse(features["legal_target"][0].any())

        def decode(encoded, data, teacher=False):
            self.assertFalse(data["legal_target"].any())
            return {"valid_action": torch.tensor([False]), "delay_s": torch.tensor([0.2])}

        model = SimpleNamespace(
            decode=decode,
            type_head=lambda _: torch.tensor([5.0, 0.0, 2.0, 0.0, 0.0]),
            delay_head=lambda _: torch.tensor([0.2]),
            global_objects=SimpleNamespace(weight=torch.zeros((3, 1))),
        )
        teacher = OnlineTeacher(model, cfg={"input_schema_version": 4})
        encoded = (torch.zeros(1), torch.zeros((6, 1)), torch.zeros((3, 1)))
        self.assertEqual(teacher.original_actions(encoded, features)[0], [])
        self.assertEqual(teacher.ranked_actions(encoded, features)[0], [])
