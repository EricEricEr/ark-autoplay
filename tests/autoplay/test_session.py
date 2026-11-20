"""启动链、实时读数与配置失败路径；不用DLL、ADB或真实窗口。"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ark_core.autoplay.runtime import Observation
from ark_core.autoplay.team import Operator
from bridge.autoplay.profile import preflight
from bridge.autoplay.readers import FrameReaders, roi
from bridge.autoplay.session import ControlRecipes, LazyDriver, build_session, load_inputs
from PIL import Image

try:
    import launch  # 实验轮次的开发入口脚本，保留在本地实验存档，不入库
except ImportError:
    launch = None


class Ocr:
    def __init__(self):
        self.values = {"account": "UID123", "sanity": "60/135"}

    def read(self, images):
        return self.values.copy()


class ReaderContract(unittest.TestCase):
    def setUp(self):
        self.ocr = Ocr()
        self.config = {
            "resolution": [8, 8],
            "fields": {
                "account": {
                    "kind": "identity",
                    "roi": [0, 0, 4, 4],
                    "pattern": r"UID(?P<value>\d+)",
                    "identities": {"123": "account-a"},
                    "stable_frames": 2,
                },
                "sanity": {
                    "kind": "integer",
                    "roi": [0, 4, 4, 4],
                    "pattern": r"(?P<value>\d+)/\d+",
                },
            },
        }
        self.reader = FrameReaders(self.config, Path("."), self.ocr)
        self.image = Image.new("RGB", (8, 8))

    def test_no_fixed_account_or_sanity_before_consistent_read(self):
        self.reader.begin(self.image, active=False, home=True)
        self.assertIsNone(self.reader.get("account"))
        self.assertIsNone(self.reader.get("sanity"))
        self.reader.begin(self.image, active=False, home=True)
        self.assertEqual(self.reader.get("account"), "account-a")
        self.assertEqual(self.reader.get("sanity"), 60)

    def test_ambiguous_or_malformed_number_stays_unknown(self):
        self.ocr.values["sanity"] = "6O/135"
        for _ in range(2):
            self.reader.begin(self.image, active=False, home=True)
        self.assertIsNone(self.reader.get("sanity"))

    def test_home_or_recovery_invalidates_inherited_identity(self):
        for _ in range(2):
            self.reader.begin(self.image, active=False, home=True)
        self.ocr.values["account"] = ""
        self.reader.begin(self.image, active=True, home=False)
        self.assertEqual(self.reader.get("account"), "account-a")
        self.reader.begin(self.image, active=False, home=True)
        self.assertIsNone(self.reader.get("account"))
        self.reader.invalidate_identity()
        self.assertIsNone(self.reader.identity)

    def test_new_recognized_uid_cannot_inherit_old_account(self):
        for _ in range(2):
            self.reader.begin(self.image, active=True, home=False)
        self.ocr.values["account"] = "UID999"
        for _ in range(2):
            self.reader.begin(self.image, active=True, home=False)
        self.assertNotEqual(self.reader.get("account"), "account-a")
        self.assertTrue(self.reader.get("account").startswith("unmapped:"))

    def test_resolution_change_invalidates_identity(self):
        self.reader.identity = "account-a"
        with self.assertRaises(ValueError):
            self.reader.begin(Image.new("RGB", (9, 8)), active=True, home=False)
        self.assertIsNone(self.reader.identity)

    def test_controlled_navigation_preserves_verified_account_until_battle(self):
        for _ in range(2):
            self.reader.begin(self.image, active=False, home=True)
        self.reader.begin_transition()
        self.ocr.values["account"] = ""
        self.reader.begin(self.image, active=False, home=False)
        self.assertEqual(self.reader.get("account"), "account-a")
        self.reader.begin(self.image, active=True, home=False)
        self.reader.begin(self.image, active=False, home=False)
        self.assertEqual(self.reader.get("account"), "account-a")
        self.reader.begin(self.image, active=False, home=True)
        self.assertIsNone(self.reader.get("account"))

    def test_identity_transition_cannot_start_from_unknown_account(self):
        with self.assertRaises(PermissionError):
            self.reader.begin_transition()

    def test_recovery_clears_battle_and_navigation_identity(self):
        self.reader.confirm_identity("account-a")
        self.reader.begin_transition()
        self.reader.invalidate_identity()
        self.assertIsNone(self.reader.identity)
        self.assertIsNone(self.reader.battle_identity)
        self.assertFalse(self.reader.controlled_transition)

    def test_roi_outside_calibration_is_rejected(self):
        with self.assertRaises(ValueError):
            roi([7, 7, 3, 3], (8, 8))


class StartupContract(unittest.TestCase):
    def test_complete_assembly_remains_paused_without_driver_or_model_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "nav.json").write_text("{}", encoding="utf-8")
            profile = {
                "schema": "autoplay_session/1",
                "instance": "instance.yaml",
                "data_root": "data",
                "readers": {"resolution": [8, 8], "fields": {}},
                "teacher": {"experiment": "teacher", "kind": "dinov2_b", "seed": 42},
                "powershell": "powershell.exe",
                "controls": {"pause": [1, 1], "resume": [1, 1]},
                "navigation": "nav.json",
                "recipes": {},
            }
            path = root / "session.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            spec = {
                "task_id": "test-startup",
                "account": "account-a",
                "stages": [{"stage_id": "main_01-01", "sanity_cost": 6, "materials_ready": True}],
            }
            config = {
                "maa_dir": str(root),
                "adb_host": "127.0.0.1",
                "adb_port": 16416,
                "resource_policy": {"allow_originite": True},
            }
            created = []
            with (
                patch("bridge.autoplay.session.preflight", return_value={"ready": True}),
                patch(
                    "bridge.autoplay.session.load_inputs",
                    return_value=(spec, [Operator("芬", ("1",))], {}),
                ),
                patch("bridge.maa_driver.load_instance_config", return_value=config),
                patch(
                    "bridge.autoplay.vision.ScreenshotObserver",
                    return_value=lambda: Observation("account-a", False),
                ),
            ):
                service = build_session(
                    path, execute=True, driver_factory=lambda: created.append("driver")
                )
            self.assertEqual(service.task.state, "paused")
            self.assertEqual(created, [])
            self.assertFalse(service.task.resources.originite_allowed)
            self.assertFalse(config["resource_policy"]["allow_originite"])

    def test_scene_pack_preserves_unknown_boolean_masks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savez(
                root / "scene.npz",
                grid=np.zeros((4, 11), np.float32),
                static_features=np.zeros((1, 147), np.float32),
                static_known=np.zeros((1, 147), bool),
                conditions=np.zeros((1, 8), np.float32),
                conditions_observed=np.zeros((1, 8), bool),
                conditions_default=np.zeros((1, 8), bool),
                deployment_categories=np.array([1], dtype=np.int8),
            )
            from ark_core.autoplay.teacher import sha256

            values = {
                "task.json": {"account": "account-a", "stages": [{"stage_id": "main_01-01"}]},
                "roster.json": {
                    "account": "account-a",
                    "operators": [{"name": "芬", "skills": ["1"]}],
                },
                "scenes.json": {
                    "account": "account-a",
                    "stages": {
                        "main_01-01": {
                            "rows": 2,
                            "cols": 2,
                            "file": "scene.npz",
                            "sha256": sha256(root / "scene.npz"),
                            "names": ["芬"],
                            "global_names": [],
                        }
                    },
                },
            }
            for name, value in values.items():
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            task, operators, scenes = load_inputs(
                {"task": "task.json", "roster": "roster.json", "scenes": "scenes.json"}, root
            )
            self.assertEqual(operators[0].name, "芬")
            self.assertFalse(scenes["main_01-01"]["static_known"].any())
            np.testing.assert_array_equal(scenes["main_01-01"]["deployment_categories"], [1])

    def test_profile_readiness_failure_never_constructs_driver(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "session.json"
            path.write_text(json.dumps({"schema": "autoplay_session/1"}), encoding="utf-8")
            with patch(
                "bridge.maa_driver.MaaDriver", side_effect=AssertionError("must not connect")
            ):
                report = preflight(path)
            self.assertFalse(report["ready"])
            self.assertFalse(report["game_connected"])
            self.assertFalse(report["dll_loaded"])

    def test_session_command_without_execute_is_read_only(self):
        if launch is None:
            self.skipTest("需要实验存档中的 launch.py（加入 PYTHONPATH 后运行）")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "session.json"
            path.write_text(json.dumps({"schema": "autoplay_session/1"}), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(launch.main(["session", str(path)]), 0)
            report = json.loads(output.getvalue())
            self.assertFalse(report["ready"])
            self.assertFalse(report["game_connected"])

    def test_execute_switch_is_required_before_assembly(self):
        with self.assertRaises(PermissionError):
            build_session(Path("not-read.json"))

    def test_even_ready_profile_does_not_execute_without_switch(self):
        if launch is None:
            self.skipTest("需要实验存档中的 launch.py（加入 PYTHONPATH 后运行）")
        with (
            patch(
                "bridge.autoplay.profile.preflight",
                return_value={"ready": True, "game_connected": False},
            ),
            patch(
                "bridge.autoplay.session.build_session",
                side_effect=AssertionError("must not build"),
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(launch.main(["session", "not-read.json"]), 0)
        self.assertTrue(json.loads(output.getvalue())["ready"])
        self.assertFalse(json.loads(output.getvalue())["game_connected"])

    def test_lazy_driver_connects_only_on_first_real_operation(self):
        created = []

        class Device:
            def connect(self):
                created.append("connect")
                return True

            def screencap(self):
                return "current-image"

        proxy = LazyDriver(lambda: Device())
        self.assertEqual(created, [])
        self.assertEqual(proxy.screencap(), "current-image")
        self.assertEqual(proxy.screencap(), "current-image")
        self.assertEqual(created, ["connect"])

    def test_explicit_lazy_connect_is_not_called_twice(self):
        calls = []

        class Device:
            def connect(self):
                calls.append("connect")
                return True

            def close(self):
                calls.append("close")

        proxy = LazyDriver(lambda: Device())
        proxy.close()
        self.assertEqual(calls, [])
        proxy.connect()
        self.assertEqual(calls, ["connect"])
        proxy.close()
        self.assertEqual(calls, ["connect", "close"])

    def test_account_mismatch_in_materials_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, content in (
                ("task.json", {"account": "account-a", "stages": []}),
                ("roster.json", {"account": "account-b", "operators": []}),
                ("scenes.json", {"account": "account-a", "stages": {}}),
            ):
                (root / name).write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_inputs(
                    {"task": "task.json", "roster": "roster.json", "scenes": "scenes.json"}, root
                )

    def test_resource_flow_does_not_confirm_another_resource(self):
        tapped = []

        class Driver:
            def tap(self, *point):
                tapped.append(point)

        class Readers:
            def get(self, name):
                return True

        recipe = ControlRecipes(
            {
                "recipes": {
                    "medicine": [
                        {
                            "kind": "confirm_resource",
                            "resource": "originite",
                            "require": "dialog",
                            "xy": [1, 1],
                        }
                    ]
                }
            },
            Driver(),
            Readers(),
            lambda: Observation("account-a", False, sanity=0),
        )
        with self.assertRaises(PermissionError):
            recipe.run("medicine", "medicine")
        self.assertEqual(tapped, [])

    def test_same_frame_readers_do_not_accept_nan_stock(self):
        parser = Ocr()
        parser.values["sanity"] = "nan/135"
        readers = FrameReaders(
            {
                "resolution": [8, 8],
                "fields": {
                    "sanity": {
                        "kind": "integer",
                        "roi": [0, 0, 8, 8],
                        "pattern": r"(?P<value>\d+)/\d+",
                    }
                },
            },
            Path("."),
            parser,
        )
        readers.begin(Image.new("RGB", (8, 8)), active=False, home=True)
        self.assertIsNone(readers.get("sanity"))
