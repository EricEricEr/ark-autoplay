"""本地打关调度器，暂停与恢复以持久任务状态为准。"""

import threading
from typing import Any


class Scheduler:
    """按真实观测推进，不按固定战斗时长或动作数截断。"""

    def __init__(self, service: Any, interval_s: float = 0.2) -> None:
        if interval_s <= 0:
            raise ValueError("观察间隔必须为正")
        self.service, self.interval_s = service, interval_s
        self.closed = threading.Event()
        self.closing = False

    def step(self) -> None:
        self.service.tick()

    def run(self) -> None:
        while not self.closed.is_set():
            self.step()
            if self.closing and self.service.task.state != "pausing":
                self.closed.set()
            self.closed.wait(self.interval_s)

    def close(self) -> None:
        self.service.user_pause()
        self.closing = True
        if self.service.task.state != "pausing":
            self.closed.set()
