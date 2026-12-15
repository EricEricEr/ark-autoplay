"""关卡模式、精确地图与导航回执回归；只使用合成记录和画面。"""

import copy
from types import SimpleNamespace

import pytest
from PIL import Image

from bridge.nav_maa import NavigationError, navigate_only
from bridge.stage_modes import execution_mode_plan, stage_mode


def _entry(stage: str, code: str) -> dict:
    return {
        "source": {
            "job_id": 1,
            "stage_id_raw": stage,
            "lineup_raw": [{"name": "synthetic_op"}],
        },
        "maa_job": {
            "stage_name": code,
            "opers": [{"name": "synthetic_op", "skill": 1}],
            "actions": [
                {
                    "type": "Deploy",
                    "name": "synthetic_op",
                    "location": [1, 1],
                    "direction": "Right",
                }
            ],
        },
    }


@pytest.mark.parametrize(
    ("stage", "code", "mode", "nav", "confirm"),
    [
        ("main_01-07", "1-7", "normal", "1-7", ""),
        ("main_01-07#f#", "1-7", "challenge", "1-7", ""),
        ("act1_01#f#", "EV-1", "challenge", "EV-1", ""),
        (
            "main_11-06",
            "11-6",
            "standard",
            "11-6-Normal",
            "EnterChapterDifficultyNormal",
        ),
        ("tough_11-06", "11-6", "tough", "11-6-Hard", "EnterChapterDifficultyHard"),
        ("main_15-08", "15-9", "regular", "15-9-Normal", "NormalConfirm"),
        ("main_15-08#s", "15-9", "perilous", "15-9-Hard", "RaidConfirm"),
        ("hard_10-01", "H10-1", "extreme", "H10-1-Hard", "EnterChapterDifficultyHard"),
    ],
)
def test_modes_keep_source_and_select_matching_navigation(
    stage, code, mode, nav, confirm
):
    job = _entry(stage=stage, code=code)
    job["source"]["stage_metadata"] = {"difficulty": "NORMAL"}
    original = copy.deepcopy(job)
    plan = execution_mode_plan(job)
    assert plan["mode"] == mode and plan["navigation"] == nav
    assert plan["navigation_confirm"] == confirm and not plan["reason"]
    assert job == original


def test_ninth_chapter_and_story_are_distinct_from_challenge():
    assert stage_mode("main_09-08", "9-10") == "standard"
    assert stage_mode("main_09-08#f#", "9-10") == "challenge"
    assert stage_mode("easy_09-08", "9-10") == "story"


class ModeDriver:
    """模拟成功与失败回执；有完成链事件也不自动代表切换成功。"""

    def __init__(self, navigation, selection=(), color=(0, 90, 220)):
        self.script = [navigation, selection]
        self.events = []
        self.calls = []
        self.color = color

    def append_task(self, task, params):
        self.calls.append((task, params))
        return 1

    def mark(self):
        return len(self.events)

    def start(self):
        for task in self.script.pop(0):
            self.events.append(
                SimpleNamespace(
                    msg="SubTaskCompleted", details={"details": {"task": task}}
                )
            )
        self.events.append(SimpleNamespace(msg="TaskChainCompleted", details={}))
        return True

    def events_since(self, mark):
        return self.events[mark:], len(self.events)

    def running(self):
        return False

    def screencap(self):
        return Image.new("RGB", (8, 8), self.color)


def navigation(driver, stage, code):
    plan = execution_mode_plan(_entry(stage=stage, code=code))
    return navigate_only(
        driver,
        plan["navigation"],
        timeout_s=1,
        endpoint_cfg={"region": [0, 0, 8, 8], "threshold": 0.25},
        mode_plan=plan,
    )


def test_chain_success_without_environment_selection_cannot_start_battle(monkeypatch):
    monkeypatch.setattr("bridge.nav_maa.time.sleep", lambda _: None)
    assert not navigation(ModeDriver([]), "tough_11-06", "11-6")
    assert not navigation(ModeDriver(["Return"]), "main_11-06", "11-6")
    assert not navigation(ModeDriver(["RaidConfirm"]), "main_15-08", "15-9")


def test_environment_confirm_and_button_color_must_agree(monkeypatch):
    monkeypatch.setattr("bridge.nav_maa.time.sleep", lambda _: None)
    correct = ModeDriver(["EnterChapterDifficultyHard"], color=(180, 30, 30))
    assert navigation(correct, "tough_11-06", "11-6")
    wrong = ModeDriver(["EnterChapterDifficultyHard"])
    assert not navigation(wrong, "tough_11-06", "11-6")


def test_already_selected_tough_mode_requires_explicit_text_and_button(monkeypatch):
    monkeypatch.setattr("bridge.nav_maa.time.sleep", lambda _: None)
    correct = ModeDriver(
        ["ChapterDifficultyHard", "Return"], ["VerifyTough"], (180, 30, 30)
    )
    assert navigation(correct, "tough_11-06", "11-6")
    assert correct.calls[1] == ("Custom", {"task_names": ["ArkMode@VerifyTough"]})
    assert not navigation(
        ModeDriver(["ChapterDifficultyHard", "Return"], ["Return"], (180, 30, 30)),
        "tough_11-06",
        "11-6",
    )
    wrong_button = ModeDriver(["ChapterDifficultyHard", "Return"], ["VerifyTough"])
    assert not navigation(wrong_button, "tough_11-06", "11-6")


def test_challenge_uses_explicit_mode_selection_and_confirmation(monkeypatch):
    monkeypatch.setattr("bridge.nav_maa.time.sleep", lambda _: None)
    driver = ModeDriver([], ["ChangeToRaidDifficulty", "RaidConfirm"], (180, 30, 30))
    assert navigation(driver, "main_01-07#f#", "1-7")
    assert driver.calls[1] == (
        "Custom",
        {"task_names": ["RaidConfirm", "ChangeToRaidDifficulty"]},
    )
    assert not navigation(
        ModeDriver([], ["ChangeToRaidDifficulty"]), "main_01-07#f#", "1-7"
    )


def test_navigation_skip_cannot_bypass_mode_verification(monkeypatch):
    monkeypatch.setenv("ARK_NAV_SKIP", "1")
    with pytest.raises(NavigationError, match="模式回执"):
        navigation(ModeDriver([]), "tough_11-06", "11-6")
