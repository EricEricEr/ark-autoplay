"""受限目录、退出与诊断回归：保存失败不锁死窗口，只回收本软件创建的任务。"""

import json
import queue
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from bridge.collector.app import CollectorApp
from bridge.collector.exporting import export_data
from bridge.collector.service import CollectorService
from bridge.collector.storage import Settings, write_json


def test_settings_permission_failure_remains_recoverable(tmp_path, monkeypatch):
    service = CollectorService(tmp_path / "profile")
    service.settings.nickname = "SYNTHETIC"
    original = Settings.save
    monkeypatch.setattr(
        Settings, "save", lambda *a: (_ for _ in ()).throw(PermissionError("blocked"))
    )
    assert service.save() is False
    assert service.persistence_notice and service.settings.nickname == "SYNTHETIC"
    monkeypatch.setattr(Settings, "save", original)
    service.set_profile_directory(tmp_path / "writable-settings")
    assert service.save() and not service.persistence_notice


def test_startup_settings_denied_can_still_choose_another_directory(
    tmp_path, monkeypatch
):
    original = Path.mkdir
    home = tmp_path / "blocked-profile"

    def mkdir(path, *args, **kwargs):
        if path == home:
            raise PermissionError("blocked")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    service = CollectorService(home)
    assert service.startup_notice and not service.settings.allow_originite
    service.set_profile_directory(tmp_path / "writable-profile")
    assert service.save()


def test_packaged_profile_selection_is_reused_only_by_same_user(tmp_path, monkeypatch):
    from bridge.collector.storage import app_home

    executable = tmp_path / "app/ArkCollector.exe"
    executable.parent.mkdir()
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr("sys.executable", str(executable))
    service = CollectorService(tmp_path / "old")
    service.set_profile_directory(tmp_path / "chosen")
    assert app_home() == tmp_path / "chosen"
    marker = executable.parent / "collector-profile.local.json"
    value = json.loads(marker.read_text(encoding="utf-8"))
    value["user"] = "SYN_DIFFERENT_USER"
    write_json(marker, value)
    assert app_home() != tmp_path / "chosen"


def test_close_releases_window_even_when_settings_save_fails(tmp_path):
    calls = []
    events = queue.Queue()
    service = SimpleNamespace(
        is_running=lambda: False,
        request_shutdown=lambda: None,
        shutdown=lambda: calls.append("shutdown"),
        save=lambda: (_ for _ in ()).throw(PermissionError("blocked")),
    )
    window = SimpleNamespace(
        closing_app=False,
        running_action=False,
        service=service,
        events=events,
        detail_text=SimpleNamespace(set=lambda value: None),
        destroy=lambda: calls.append("destroy"),
    )
    CollectorApp.close_app(window)
    callback, value, _ = events.get(timeout=5)
    callback(value)
    assert calls == ["shutdown", "destroy"]


def test_repeated_permission_error_does_not_open_dialog_forever(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "bridge.collector.app.messagebox.showerror", lambda *a, **k: calls.append(True)
    )
    window = SimpleNamespace(
        closing_app=False,
        _error_dialog_open=False,
        _last_error_key=None,
        detail_text=SimpleNamespace(set=lambda text: None),
        service=SimpleNamespace(home=tmp_path / "profile"),
    )
    for _ in range(5):
        CollectorApp.error(window, PermissionError("SYNTHETIC denied"))
    assert calls == [True]


def test_shutdown_can_clean_owned_worker_when_control_file_is_denied(
    tmp_path, monkeypatch
):
    service = CollectorService(tmp_path / "profile")
    stopped = []
    process = SimpleNamespace(
        poll=lambda: None,
        wait=lambda **kwargs: (_ for _ in ()).throw(
            subprocess.TimeoutExpired("synthetic", 0)
        ),
    )
    service.process = process
    monkeypatch.setattr(
        service, "send", lambda cmd: (_ for _ in ()).throw(PermissionError("blocked"))
    )
    monkeypatch.setattr(
        "bridge.collector.worker.stop_owned_process",
        lambda owned: stopped.append(owned),
    )
    service.shutdown(grace_s=0)
    assert stopped == [process] and service.closing.is_set()


def test_idle_exit_cannot_stop_other_processes(tmp_path, monkeypatch):
    service = CollectorService(tmp_path / "profile")
    monkeypatch.setattr(
        "bridge.collector.worker.stop_owned_process",
        lambda process: pytest.fail("no owned process"),
    )
    service.shutdown(grace_s=0)


def test_diagnostics_contains_both_dataset_logs_and_summary(tmp_path):
    root, profile = tmp_path / "data", tmp_path / "profile"
    for dataset in ("prescribed", "everyday"):
        run = root / "datasets" / dataset / "runs/one"
        write_json(run / "status.json", {"status": "error"})
        (run / "worker.log").write_text('token="SYN_SECRET" failed\n', encoding="utf-8")
    archive = tmp_path / "diagnostics.zip"
    counts = export_data(root, archive, diagnostics_home=profile, diagnostics_only=True)
    assert counts["diagnostic_logs"] == 4
    with zipfile.ZipFile(archive) as bundle:
        assert (
            len([name for name in bundle.namelist() if name.endswith("worker.log")])
            == 2
        )
        environment = json.loads(bundle.read("diagnostics/environment.json"))
        assert (
            environment["log_files"] == 4 and not environment["no_runtime_logs_found"]
        )
        assert all(b"SYN_SECRET" not in bundle.read(name) for name in bundle.namelist())


def test_first_use_diagnostics_reports_missing_logs_instead_of_empty_package(tmp_path):
    archive = tmp_path / "diagnostics.zip"
    export_data(
        tmp_path / "data",
        archive,
        diagnostics_home=tmp_path / "profile",
        diagnostics_only=True,
    )
    with zipfile.ZipFile(archive) as bundle:
        assert json.loads(bundle.read("diagnostics/environment.json"))[
            "no_runtime_logs_found"
        ]


def test_cancelled_export_does_not_leave_partial_package(tmp_path):
    data = tmp_path / "data"
    write_json(data / "episodes/SYN/one/episode.json", {"synthetic": True})
    target = tmp_path / "cancelled.zip"
    with pytest.raises(RuntimeError, match="取消"):
        export_data(data, target, cancelled=lambda: True)
    assert not target.exists()
