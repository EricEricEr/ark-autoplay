"""诊断导出覆盖旧根、两类分库与本机档案；无日志时仍给出可核验环境摘要。"""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Callable
from pathlib import Path

from bridge.collection_origin import DATASETS

from . import VERSION


def diagnostic_payloads(
    root: Path, home: Path, *, cancelled: Callable[[], bool] | None = None
) -> list[tuple[str, bytes]]:
    """仅读取明确的日志和状态，不导出配置原文、凭据、游戏画面或真实名册。"""
    from .exporting import redact_text

    payloads = []
    unreadable = []
    locations = [root, *(root / "datasets" / key for key in DATASETS)]
    candidates = []
    for location in locations:
        if not location.resolve().is_relative_to(root):
            continue
        candidates.extend(
            (path, "diagnostics/" + path.relative_to(root).as_posix())
            for path in (location / "runs").rglob("*")
            if path.is_file()
            and path.resolve().is_relative_to(root)
            and (
                path.suffix == ".log"
                or path.name.endswith((".result.json", ".fatal.json", ".notice.json"))
                or path.name in ("status.json", "recovery_events.jsonl")
            )
        )
    candidates.extend(
        (path, "diagnostics/profile/" + path.name)
        for path in (home / "app_errors.log", home / "operbox.log")
        if path.is_file() and path.resolve().is_relative_to(home.resolve())
    )
    candidates.extend(
        (path, "diagnostics/profile/live/" + path.name)
        for path in (home / "live").glob("*.json")
        if path.is_file() and path.resolve().is_relative_to(home.resolve())
    )
    for path, relative in sorted(candidates, key=lambda pair: pair[1]):
        if cancelled is not None and cancelled():
            raise RuntimeError("导出已取消，原始资料保留")
        try:
            value = path.read_text(encoding="utf-8", errors="replace")
            payloads.append((relative, redact_text(value, root).encode("utf-8")))
        except OSError as error:
            unreadable.append({"file": relative, "error_type": type(error).__name__})
    summary = {
        "schema": "collector_diagnostics/1",
        "version": VERSION,
        "platform": platform.system(),
        "python": platform.python_version(),
        "log_files": len(payloads),
        "no_runtime_logs_found": not payloads,
        "unreadable_files": unreadable,
        "settings_file_exists": (home / "settings.local.json").is_file(),
        "settings_directory_writable_reported": os.access(home, os.W_OK),
        "run_locations_exist": {
            "legacy": (root / "runs").is_dir(),
            **{key: (root / "datasets" / key / "runs").is_dir() for key in DATASETS},
        },
        "credentials_or_settings_contents_included": False,
    }
    payloads.append(
        (
            "diagnostics/environment.json",
            json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"),
        )
    )
    return payloads
