"""两种编队共用任务服务的离线演示，结果永久标记为合成数据。"""

import json
import uuid
from pathlib import Path

from ark_core.autoplay.runtime import AutoplayService, Observation
from ark_core.autoplay.store import TaskStore
from ark_core.autoplay.task import Task
from ark_core.autoplay.team import Operator


class DemoBackend:
    """不加载MAA、ADB或截图接口。"""

    simulation_only = True
    device_key = "offline-demo"

    def __init__(self):
        self.in_battle = False
        self.actions = 0
        self.t_ms = 0

    def observe(self):
        self.t_ms += 1000
        result = None
        if self.in_battle and self.actions >= 2:
            result = {"victory": True, "stars": 3, "refund": 0}
            self.in_battle = False
        return Observation(
            "demo-account",
            self.in_battle,
            False,
            60,
            {},
            result,
            {"t_ms": self.t_ms},
            [],
        )

    def prepare(self, stage, team):
        pass

    def begin(self, stage):
        self.in_battle, self.actions = True, 0
        return True

    def execute(self, action, operation):
        self.actions += 1
        return True

    def pause_game(self):
        return True

    def resume_game(self):
        return True

    def supply(self, kind, operation):
        return False

    def recover(self):
        return False

    def exit_battle(self):
        return True


class DemoPolicy:
    def reset(self, stage, team):
        pass

    def candidates(self, observation, history):
        return [{"type": "Skill", "name": "芬"}]


def run_demo(output: Path):
    output = Path(output).resolve()
    if output.drive.upper() == "C:":
        raise ValueError("演示资料请选择非C盘目录")
    output.parent.mkdir(parents=True, exist_ok=True)
    task = Task(
        "offline-" + uuid.uuid4().hex,
        "demo-account",
        [
            {
                "stage_id": "main_01-01",
                "stage_code": "1-1",
                "sanity_cost": 6,
                "materials_ready": True,
                "mode": "preset",
                "team_rules": {"max_size": 2},
                "preset": [{"name": "芬", "skill": "1"}],
            },
            {
                "stage_id": "main_01-02",
                "stage_code": "1-2",
                "sanity_cost": 6,
                "materials_ready": True,
                "mode": "ai",
                "team_rules": {"max_size": 2},
            },
        ],
        total_budget=24,
    )
    store = TaskStore(output.with_suffix(".sqlite"))
    service = AutoplayService(
        store,
        task,
        DemoBackend(),
        DemoPolicy(),
        [
            Operator("芬", ("1",), frozenset({"block"})),
            Operator("安赛尔", ("1",), frozenset({"heal"})),
        ],
    )
    service.user_start()
    for _ in range(20):
        service.tick()
        if task.state == "finished":
            break
    result = {
        "simulation_only": True,
        "game_connected": False,
        "state": task.state,
        "modes": [s["mode"] for s in task.stages.values()],
        "synthetic_results": task.results,
        "actual_gameplay_passes": 0,
        "net_sanity_in_simulation": str(task.ledger.used()),
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
