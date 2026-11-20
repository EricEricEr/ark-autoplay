"""一键领任务与关闭窗口竞态：网络返回后不可创建新的采集进程。"""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from bridge.collector.app import CollectorApp
from bridge.collector.service import CollectorService
from bridge.collector.storage import write_json


def ready_service(tmp_path):
    """仅准备合成练度和本地设置，不连接真实账号或游戏。"""
    service = CollectorService(tmp_path / "profile")
    service.settings.roster_file = str(tmp_path / "roster.json")
    write_json(Path(service.settings.roster_file), {"own_opers": []})
    service.settings.data_dir = str(tmp_path / "data")
    service.settings.accepted_notice = True
    service.settings.extras["cloud"] = {
        "url": "http://127.0.0.1:19995",
        "images": "omit",
    }
    return service


def test_close_while_getting_tasks_cancels_start_after_network_returns(
    tmp_path, monkeypatch
):
    service = ready_service(tmp_path)
    fetching, returned = threading.Event(), threading.Event()

    def fetch(**options):
        fetching.set()
        assert returned.wait(5)
        return {"queue_file": "synthetic-queue"}

    monkeypatch.setattr(service, "cloud_synchronize", fetch)
    monkeypatch.setattr(
        service, "start", lambda **kw: pytest.fail("closed app started")
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(service.get_data_and_collect)
        assert fetching.wait(5)
        service.shutdown(grace_s=0)
        returned.set()
        with pytest.raises(RuntimeError, match="退出"):
            result.result(timeout=5)


def test_closed_service_rejects_all_worker_entry_points_before_side_effects(tmp_path):
    service = ready_service(tmp_path)
    service.request_shutdown()
    for action in (service.get_data_and_collect, service.start, service.start_manual):
        with pytest.raises(RuntimeError, match="退出"):
            action()
    assert not (tmp_path / "data").exists()


def test_closing_window_sets_cancellation_before_shutdown_thread_runs(
    tmp_path, monkeypatch
):
    service = ready_service(tmp_path)
    calls = []
    monkeypatch.setattr(
        "bridge.collector.app.messagebox.askyesnocancel", lambda *a, **k: False
    )
    monkeypatch.setattr(
        service, "shutdown", lambda: calls.append(service.closing.is_set())
    )
    window = SimpleNamespace(
        closing_app=False,
        running_action=True,
        service=service,
        detail_text=SimpleNamespace(set=lambda value: None),
        events=SimpleNamespace(put=lambda value: None),
    )
    CollectorApp.close_app(window)
    assert service.closing.is_set()


def test_shutdown_captures_worker_created_at_same_time(tmp_path, monkeypatch):
    service = ready_service(tmp_path)
    launching, release = threading.Event(), threading.Event()
    process = SimpleNamespace(poll=lambda: None, wait=lambda **kw: None)

    def create(*args, **kwargs):
        launching.set()
        assert release.wait(5)
        return process

    monkeypatch.setattr("bridge.collector.service.subprocess.Popen", create)
    commands = []
    monkeypatch.setattr(service, "send", commands.append)
    directory = tmp_path / "run"
    directory.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        started = pool.submit(service.launch_worker, directory, tmp_path, "--run")
        assert launching.wait(5)
        stopped = pool.submit(service.shutdown, grace_s=0)
        release.set()
        started.result(timeout=5)
        stopped.result(timeout=5)
    assert service.closing.is_set() and commands == ["stop_now"]
    assert service.process is process
