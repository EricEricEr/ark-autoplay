"""Live binding regressions: unknown pause state and per-skill conditioning."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ark_core.autoplay.team import Selection
from bridge.autoplay.readers import FrameReaders
from bridge.autoplay.session import SceneBinding
from bridge.autoplay.unit_reader import _patch_vectors, _template_scores
from bridge.battle_lifecycle import normalized_template_score
from PIL import Image


class PauseText:
    text = ""

    def read(self, images):
        return {"paused": self.text}


class LiveBindingContract(unittest.TestCase):
    def test_integer_templates_keep_zero_and_decline_ambiguous_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            samples = [Image.fromarray(rng.integers(0, 256, (8, 8, 3), np.uint8)) for _ in range(2)]
            options = []
            for value, sample in enumerate(samples):
                path = root / f"{value}.png"
                sample.save(path)
                options.append(
                    {
                        "image": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "value": value,
                    }
                )
            config = {
                "resolution": [8, 8],
                "fields": {
                    "deployment_slots": {
                        "kind": "integer_template",
                        "roi": [0, 0, 8, 8],
                        "templates": options,
                        "threshold": 0.99,
                        "max_mean_pixel_error": 1,
                    }
                },
            }
            reader = FrameReaders(config, root, None)
            reader.begin(samples[0], active=True, home=False)
            self.assertEqual(reader.state()["deployment_slots"], 0)
            reader.begin(samples[1], active=True, home=False)
            self.assertEqual(reader.get("deployment_slots"), 1)
            options.append({**options[0], "value": 8})
            reader = FrameReaders(config, root, None)
            reader.begin(samples[0], active=True, home=False)
            self.assertIsNone(reader.get("deployment_slots"))

    def test_batched_scores_match_individual_comparisons(self):
        rng = np.random.default_rng(20261118)
        crop = rng.integers(0, 256, (15, 21, 3), dtype=np.uint8)
        for height, width in ((15, 21), (11, 17)):
            templates = np.stack(
                [
                    crop[-height:, -width:],
                    rng.integers(0, 256, (height, width, 3), dtype=np.uint8),
                    np.zeros((height, width, 3), np.uint8),
                ]
            )
            np.testing.assert_allclose(
                _template_scores(crop, (height, width), _patch_vectors(templates)),
                [normalized_template_score(crop, reference) for reference in templates],
                atol=1e-10,
            )

    def test_interface_gate_drops_stale_values_and_requires_positive_unchecked_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            icon = np.random.default_rng(42).integers(0, 256, (8, 8, 3), np.uint8)
            matching = Image.fromarray(icon)
            matching.save(root / "preview.png")
            calls = []

            class Ocr:
                def read(self, images):
                    calls.append(set(images))
                    return {"stage_code": "6-14"}

            panel = {
                "kind": "positive_template",
                "roi": [0, 0, 8, 8],
                "true": "preview.png",
                "threshold": 0.99,
            }
            config = {
                "resolution": [8, 8],
                "fields": {
                    "stage_preview": panel,
                    "stage_code": {
                        "kind": "text",
                        "roi": [0, 0, 8, 8],
                        "requires": "stage_preview",
                        "stable_frames": 1,
                        "pattern": r"(?P<value>\d+-\d+)",
                    },
                    "auto_deploy_active": {
                        **panel,
                        "matched_value": False,
                        "requires": "stage_preview",
                    },
                },
            }
            reader = FrameReaders(config, root, Ocr())
            reader.begin(matching, active=False, home=False)
            self.assertEqual(reader.get("stage_code"), "6-14")
            self.assertIs(reader.get("auto_deploy_active"), False)
            reader.begin(Image.new("RGB", (8, 8)), active=True, home=False)
            self.assertIsNone(reader.get("stage_code"))
            self.assertIsNone(reader.get("auto_deploy_active"))
            self.assertEqual(calls, [{"stage_code"}])

    def test_pause_requires_positive_text_or_running_icon(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            icon = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            Image.fromarray(icon).save(root / "running.png")
            config = {
                "resolution": [8, 8],
                "fields": {
                    "paused": {
                        "kind": "pause_indicator",
                        "roi": [0, 0, 8, 8],
                        "false": "running.png",
                        "threshold": 0.99,
                        "text_roi": [0, 0, 8, 8],
                        "true_pattern": "(?i)PAUSE",
                    }
                },
            }
            ocr = PauseText()
            reader = FrameReaders(config, root, ocr)
            reader.begin(Image.new("RGB", (8, 8)), active=True, home=False)
            self.assertIsNone(reader.get("paused"))
            ocr.text = "PAUSE"
            reader.begin(Image.new("RGB", (8, 8)), active=False, home=False)
            self.assertIs(reader.get("paused"), True)
            reader.begin(Image.fromarray(icon), active=True, home=False)
            self.assertIsNone(reader.get("paused"))  # Conflicting evidence remains unknown.
            ocr.text = ""
            reader.begin(Image.fromarray(icon), active=True, home=False)
            self.assertIs(reader.get("paused"), False)

    def test_changing_skill_does_not_reuse_mastery_or_mutate_scene_source(self):
        data = {
            "rows": 1,
            "cols": 1,
            "grid": np.zeros((1, 11), np.float32),
            "names": ["芬"],
            "global_names": [],
            "deployment_categories": np.array([1], dtype=np.int8),
            "static_features": np.zeros((1, 147), np.float32),
            "static_known": np.zeros((1, 147), bool),
            "conditions": np.zeros((1, 8), np.float32),
            "conditions_observed": np.zeros((1, 8), bool),
            "conditions_default": np.zeros((1, 8), bool),
            "condition_feature_offset": 123,
            "condition_scales": [2, 90, 3, 7, 3, 3, 6, 200],
        }
        binding = SceneBinding({"main_01-01": data}, None, None)
        binding.select({"stage_id": "main_01-01"}, [Selection("芬", "2")])
        self.assertEqual(binding.scene.conditions[0, 2], 2)
        np.testing.assert_array_equal(binding.scene.deployment_categories, [1])
        self.assertTrue(binding.scene.conditions_observed[0, 2])
        self.assertFalse(binding.scene.conditions_observed[0, 4])
        self.assertAlmostEqual(binding.scene.static_features[0, 125], 2 / 3)
        self.assertFalse(data["conditions_observed"].any())
        self.assertFalse(data["static_features"].any())
