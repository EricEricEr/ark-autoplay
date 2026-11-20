"""云端协作设置：玩家明确选择服务和上传范围，不需要命令行。"""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import messagebox, ttk


class CloudWindow(tk.Toplevel):
    """云端账号别名与连接信息的本地编辑窗口。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("云端协作")
        self.geometry(f"690x{min(760, self.winfo_screenheight() - 100)}")
        self.transient(parent)
        options = parent.service.settings.extras.get("cloud", {})
        canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        body = ttk.Frame(canvas, padding=20)
        window = canvas.create_window(0, 0, anchor="nw", window=body)
        body.bind(
            "<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.bind(
            "<Configure>", lambda event: canvas.itemconfigure(window, width=event.width)
        )
        canvas.bind(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(int(-event.delta / 120), "units"),
        )
        ttk.Label(
            body,
            text="按练度领取任务、上传已完成资料",
            font=("Microsoft YaHei UI", 14, "bold"),
        ).pack(anchor="w")
        self.enabled = tk.BooleanVar(value=bool(options.get("enabled")))
        ttk.Checkbutton(
            body, text="启用云端协作，每24小时自动同步", variable=self.enabled
        ).pack(anchor="w", pady=12)
        self.values = {}
        for key, title, value, secret in (
            ("url", "服务器HTTPS地址", options.get("url", ""), False),
            ("alias", "当前采集账号别名", parent.service.settings.nickname, False),
            ("enrollment", "采集接入码（已保存可留空）", "", True),
            (
                "main_progress",
                "已解锁的普通主线进度，例如12-18",
                options.get("main_progress", ""),
                False,
            ),
            (
                "stages",
                "可进入的活动/其他关卡代码，用逗号分隔",
                ", ".join(options.get("accessible_stages", [])),
                False,
            ),
        ):
            ttk.Label(body, text=title).pack(anchor="w", pady=(7, 3))
            variable = tk.StringVar(value=value)
            self.values[key] = variable
            ttk.Entry(body, textvariable=variable, show="•" if secret else "").pack(
                fill="x"
            )
        ttk.Label(body, text="原始截图上传范围（必须明确选择）").pack(
            anchor="w", pady=(10, 3)
        )
        self.images = tk.StringVar(
            value={
                "include": "上传原始截图",
                "omit": "截图保留本地，仅上传结构化记录",
            }.get(options.get("images"), "请选择")
        )
        ttk.Combobox(
            body,
            textvariable=self.images,
            state="readonly",
            values=("上传原始截图", "截图保留本地，仅上传结构化记录"),
        ).pack(fill="x")
        ttk.Label(
            body,
            text="只上传当前账号已结束的资料，按设定采集与日常游玩分开。\n"
            "登录凭据和本机设置不进入上传包；原件保留。新任务在局末衔接。",
            wraplength=630,
        ).pack(anchor="w", pady=14)
        self.status = tk.StringVar(value=parent.service.cloud_message)
        ttk.Label(body, textvariable=self.status, wraplength=630).pack(
            anchor="w", pady=6
        )
        row = ttk.Frame(body)
        row.pack(fill="x", pady=12)
        ttk.Button(row, text="保存设置", command=self.save).pack(side="left")
        ttk.Button(row, text="同步并领取任务", command=self.synchronize).pack(
            side="left", padx=12
        )
        ttk.Button(row, text="关闭", command=self.destroy).pack(side="right")
        ttk.Button(
            body, text="交还未完成的云端任务（保留采集资料）", command=self.release
        ).pack(anchor="w", pady=4)

    def save(self):
        """接入码另存本机档案，其他设置才进入采集选项。"""
        try:
            if self.parent.service.is_running():
                raise ValueError("请在本轮采集结束后修改云端设置")
            images = {
                "上传原始截图": "include",
                "截图保留本地，仅上传结构化记录": "omit",
            }.get(self.images.get(), "")
            options = {
                "enabled": self.enabled.get(),
                "url": self.values["url"].get().strip(),
                "main_progress": self.values["main_progress"].get().strip(),
                "accessible_stages": [
                    value
                    for value in re.split(r"[,，\s]+", self.values["stages"].get())
                    if value
                ],
                "images": images,
            }
            self.parent.service.configure_cloud(
                options, self.values["enrollment"].get().strip()
            )
            self.parent.service.settings.nickname = (
                self.values["alias"].get().strip() or "采集账号"
            )
            self.parent.service.save()
            self.parent.profile_text.set(self.parent.service.settings.nickname)
            self.values["enrollment"].set("")
            self.status.set("设置已保存")
            return True
        except Exception as error:
            messagebox.showerror("云端设置", str(error), parent=self)
            return False

    def synchronize(self):
        """明确点击后领取云端任务，采集中仅保留待衔接队列。"""
        if self.save():
            self.parent.sync_cloud(force=True, activate=True)
            self.status.set("正在同步，进度可在采集面板查看")

    def release(self):
        """只有明确点击才释放未完成占用，原件及完成结果保留。"""
        if self.parent.service.is_running() or self.parent.service.cloud_busy:
            messagebox.showinfo(
                "正在采集或同步", "请先结束当前操作，再交还未完成任务。", parent=self
            )
            return
        self.parent.background(
            self.parent.service.release_cloud_tasks,
            lambda _: (
                self.status.set("未完成任务已交还，采集资料保留"),
                self.parent.refresh_tasks(),
            ),
            exclusive=True,
        )
