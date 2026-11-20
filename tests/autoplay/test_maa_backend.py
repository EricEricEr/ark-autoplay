"""MAA接口参数与幂等性，不调用DLL或ADB。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ark_core.autoplay.runtime import Observation
from ark_core.autoplay.team import Selection
from bridge.autoplay.maa_backend import MaaGameBackend
from bridge.autoplay.vision import ScreenshotObserver


class Driver:
    def __init__(self):
        self.tasks, self.taps = [], []

    def mark(self):
        return 0

    def append_task(self, kind, params):
        self.tasks.append((kind, params))
        return 1

    def start(self):
        return True

    def wait_chain(self, *args, **kwargs):
        return None

    def tap(self, *point):
        self.taps.append(point)


class Channel:
    def __init__(self):
        self.calls = 0

    def push_actions(self, actions):
        self.calls += 1
        return True


class MaaBindingContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.driver, self.channel = Driver(), Channel()
        self.observations = [
            Observation("account-a", True, False),
            Observation("account-a", True, True),
        ]
        self.supplies = []

        def observe():
            return self.observations.pop(0) if len(self.observations) > 1 else self.observations[0]

        self.backend = MaaGameBackend(
            self.driver,
            observe,
            Path(self.temp.name),
            device_key="test-mumu",
            navigate=lambda stage: True,
            pause_xy=(1200, 40),
            supply=lambda kind: self.supplies.append(kind) is None,
            recover=lambda: True,
            exit_battle=lambda: True,
            channel_factory=lambda stage: self.channel,
        )

    def test_specific_support_and_disabled_automatic_supply(self):
        self.backend.prepare({"stage_code": "1-1"}, [Selection("能天使", "3", True)])
        self.backend.begin({"stage_code": "1-1"})
        params = self.driver.tasks[0][1]
        self.assertEqual(params["support_unit_usage"], 2)
        self.assertEqual(params["support_unit_name"], "能天使")
        self.assertFalse(params["use_sanity_potion"])

    def test_unknown_pause_state_is_not_blindly_clicked(self):
        self.observations[:] = [Observation("account-a", True, None)]
        self.assertFalse(self.backend.pause_game())
        self.assertEqual(self.driver.taps, [])

    def test_pause_is_checked_after_click(self):
        self.assertTrue(self.backend.pause_game())
        self.assertEqual(self.driver.taps, [(1200, 40)])

    def test_duplicate_input_is_not_executed_twice(self):
        self.backend.prepare({"stage_code": "1-1"}, [Selection("芬", "1")])
        for _ in range(2):
            self.backend.execute({"type": "Skill", "name": "芬"}, "operation-1")
        self.assertEqual(self.channel.calls, 1)

    def test_expired_action_is_cancelled_even_during_pre_submit_work(self):
        self.backend.prepare({"stage_code": "1-1"}, [Selection("芬", "1")])
        action = {"type": "Deploy", "name": "芬", "location": [0, 0], "direction": "Right"}
        with patch("bridge.autoplay.maa_backend.time.monotonic_ns", side_effect=[0, 1, 3]):
            self.assertFalse(self.backend.execute_timed(action, "expired", deadline_ns=2))
        self.assertEqual(self.channel.calls, 0)
        self.assertIsNone(self.backend.execution_receipt("expired"))

    def test_duplicate_supply_is_not_used_twice(self):
        self.backend.supply("medicine", "resource-1")
        self.backend.supply("medicine", "resource-1")
        self.assertEqual(self.supplies, ["medicine"])

    def test_missing_skill_slot_is_not_guessed(self):
        with self.assertRaises(ValueError):
            self.backend.prepare({"stage_code": "1-1"}, [Selection("芬", "未知技能")])

    def test_tactical_action_cannot_inject_resource_task(self):
        with self.assertRaises(ValueError):
            self.backend.execute({"type": "Fight", "stone": 100}, "invalid-resource")

    def test_screenshot_runtime_error_is_recoverable_connection_error(self):
        class UnavailableDriver:
            def screencap(self):
                raise RuntimeError("adb unavailable")

        observer = ScreenshotObserver.__new__(ScreenshotObserver)
        observer.driver = UnavailableDriver()
        with self.assertRaises(ConnectionError):
            observer()
