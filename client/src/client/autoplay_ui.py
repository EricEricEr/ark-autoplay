"""自主战斗控制窗口；界面暂停和交回AI均发送明确的用户操作。"""

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk


class AutoplayWindow(tk.Toplevel):
    """与采集窗口分开管理打关任务，关闭窗口不退出整个软件。"""

    def __init__(self, parent, service):
        super().__init__(parent)
        self.service = service
        self.title("自主战斗")
        self.geometry("900x620")
        self.messages = queue.SimpleQueue()
        self.busy = False
        self.status = tk.StringVar()
        ttk.Label(self, textvariable=self.status, wraplength=850).pack(fill="x", padx=12, pady=12)
        row = ttk.Frame(self)
        row.pack(fill="x", padx=12)
        for title, callback in (
            ("开始／继续", self.start),
            ("只继续一关", self.start_one),
            ("暂停任务", self.pause),
            ("核对当前画面", lambda: self.call(self.service.verify_pending_input)),
            ("手动接管", self.take_over),
            ("交回AI", self.hand_back),
            ("继续当前战斗", lambda: self.battle_choice("continue")),
            ("退出重开", lambda: self.battle_choice("restart")),
        ):
            ttk.Button(row, text=title, command=callback).pack(side="left", padx=2)
        self.tree = ttk.Treeview(
            self,
            columns=("stage", "mode", "status", "budget", "spent", "attempts"),
            show="headings",
        )
        for column, name in zip(
            self.tree["columns"],
            ("关卡", "编队模式", "状态", "理智上限", "已用／预占", "实际挑战"),
        ):
            self.tree.heading(column, text=name)
            self.tree.column(column, width=130)
        self.tree.pack(fill="both", expand=True, padx=12, pady=10)
        self.detail = tk.Text(self, height=10, wrap="word", state="disabled")
        self.detail.pack(fill="both", padx=12, pady=(0, 12))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(200, self.poll)

    def call(self, function):
        if self.busy:
            return
        self.busy = True

        def work():
            try:
                function()
            except Exception as error:
                self.messages.put(str(error))
            finally:
                self.busy = False

        threading.Thread(target=work, daemon=True).start()

    def start(self):
        self.call(self.service.user_start)

    def start_one(self):
        self.call(lambda: self.service.user_start(one_stage=True))

    def pause(self):
        self.service.pause_signal.set()
        threading.Thread(target=self.service.user_pause, daemon=True).start()

    def take_over(self):
        self.call(self.service.user_take_over)

    def hand_back(self):
        self.call(self.service.user_hand_back)

    def battle_choice(self, choice):
        confirmed = False
        if self.service.task.last_account_observation is None:
            confirmed = messagebox.askyesno(
                "核对当前账号",
                f"当前画面无法读取账号。请核对已登录的是任务账号：{self.service.task.account}，再执行所选处理方式。",
                parent=self,
            )
            if not confirmed:
                return
        self.call(lambda: self.service.user_battle_choice(choice, account_confirmed=confirmed))

    def close(self):
        self.service.user_pause()
        if self.service.task.state == "pausing":
            messagebox.showinfo(
                "正在暂停", "正在尝试暂停游戏。暂停成功后可以关闭此窗口。", parent=self
            )
            return
        self.destroy()

    def poll(self):
        # A slow native task must not block the UI's pause/take-over buttons.
        if not self.winfo_exists():
            return
        if not self.service.lock.acquire(blocking=False):
            self.after(200, self.poll)
            return
        try:
            self._poll_locked()
        finally:
            self.service.lock.release()

    def _poll_locked(self):
        if not self.winfo_exists():
            return
        while not self.messages.empty():
            messagebox.showerror("任务提示", self.messages.get(), parent=self)
        with self.service.lock:
            task = self.service.task
            labels = {
                "paused": "已暂停",
                "running": "打关中",
                "pausing": "正在暂停游戏",
                "manual": "人工接管中",
                "restarting": "正在退出重开",
                "awaiting_battle_choice": "等待选择当前战斗的处理方式",
                "finished": "已完成",
            }
            self.status.set(f"任务：{labels.get(task.state, '等待处理')}　{task.reason}")
            current = set(self.tree.get_children())
            for key in task.queue:
                row = task.stages[key]
                stage_labels = {
                    "pending": "待挑战",
                    "running": "挑战中",
                    "succeeded": "已完成",
                    "unavailable": "未开放或未解锁",
                    "missing_materials": "资料缺失",
                    "budget_blocked": "预算不足",
                    "manual_choice": "待确认人工完成结果",
                }
                values = (
                    row.get("stage_code") or row["stage_id"],
                    "AI编队" if row.get("mode") == "ai" else "预设编队",
                    stage_labels.get(row["status"], "待处理"),
                    str(task.ledger.stages[key].cap)
                    if task.ledger.stages[key].cap is not None
                    else "未限制",
                    str(task.ledger.used(key)),
                    row["entered_attempts"],
                )
                if key in current:
                    self.tree.item(key, values=values)
                else:
                    self.tree.insert("", "end", iid=key, values=values)
            for key in current - set(task.queue):
                self.tree.delete(key)
            lines = []
            for key, row in task.stages.items():
                review = row.get("last_review")
                if not review:
                    continue
                lines.append(
                    f"{row.get('stage_code') or row['stage_id']}：已确认失败{row['failures']}次。"
                )
                for gap in review["damage_gaps"]:
                    lines.append(
                        f"敌人{gap['enemy_id']}已观察到剩余生命{gap['observed_remaining_hp']}；所需面板伤害尚无法确认。"
                    )
                if review["damage_gap_unknown"]:
                    lines.append("当前证据无法准确确认伤害缺口。")
            for notice in task.notices[-10:]:
                if notice["kind"] == "failure_report":
                    lines.append(
                        f"关卡{notice['stage']}已失败{notice['failures']}次，继续在预算内尝试。"
                    )
                elif notice["kind"] == "pause_retry_exceeded":
                    lines.append("暂停游戏已重试超过3次，将继续重试；暂停成功前继续战斗。")
                elif notice["kind"] == "missing_materials":
                    lines.append(f"关卡{notice['stage']}资料缺失，已暂停该关。")
            self.detail.configure(state="normal")
            self.detail.delete("1.0", "end")
            self.detail.insert("1.0", "\n".join(lines) or "暂无需要处理的提示。")
            self.detail.configure(state="disabled")
        if not self.busy and self.service.task.state in (
            "running",
            "pausing",
            "manual",
            "restarting",
        ):
            self.call(self.service.tick)
        self.after(200, self.poll)
