"""选错数据目录、缺图或损坏模板时，采集入口不得启动空录制。"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from bridge.battle_lifecycle import BattleLifecycleObserver
from bridge.collector import app, discovery
from bridge.collector.service import CollectorService


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """使用合成图及隔离的DLL摘要，验证真实目录和图像加载链路。"""
    directory = tmp_path / "配套运行库"
    templates = directory / "resource/template/Battle/Nested"
    templates.mkdir(parents=True)
    (directory / "MaaCore.dll").write_bytes(b"synthetic-not-executable")
    binding = directory / "Python/asst/asst.py"
    binding.parent.mkdir(parents=True)
    binding.write_text("# synthetic", encoding="utf-8")
    reference = Path(discovery.__file__).parent / "resources/runtime_compatibility.json"
    digest = json.loads(reference.read_text(encoding="utf-8"))["accepted_core_sha256"][
        0
    ]
    monkeypatch.setattr(discovery, "runtime_hash", lambda path: digest)
    config = json.loads(
        (
            Path(discovery.__file__).parent.parent / "resources/battle_lifecycle.json"
        ).read_text(encoding="utf-8")
    )
    rng = np.random.default_rng(33)
    for group in config["templates"].values():
        for name in group["names"]:
            pixels = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(templates / name)
    return directory


def test_nested_runtime_templates_are_loaded_and_validated(runtime):
    assert discovery.check_runtime(runtime)["core_sha256"]
    observer = BattleLifecycleObserver(runtime)
    assert len(observer.templates) == 8
    assert all(template.shape == (8, 8, 3) for template in observer.templates.values())


@pytest.mark.parametrize(
    "name",
    [
        "StageDrops-Stars-2.png",
        "StageDrops-Stars-3.png",
        "StageDrops-Stars-Adverse.png",
        "EndOfAction.png",
        "SwitchTheme@ToggleSettingsMenu.png",
        "BattleCostFlag.png",
        "BattleHpFlag.png",
        "BattleHpFlag2.png",
    ],
)
def test_core_hash_alone_cannot_accept_missing_battle_templates(runtime, name):
    next((runtime / "resource/template").rglob(name)).unlink()
    with pytest.raises(ValueError, match=name):
        discovery.check_runtime(runtime)


def test_corrupt_template_is_rejected_before_recording(runtime):
    path = next(runtime.rglob("StageDrops-Stars-2.png"))
    path.write_bytes(b"incomplete-png")
    with pytest.raises(ValueError, match="模板无法读取：StageDrops-Stars-2.png"):
        discovery.check_runtime(runtime)


def test_data_folder_is_rejected_before_spawning_or_creating_capture(
    tmp_path, monkeypatch
):
    service = CollectorService(tmp_path / "profile")
    data = tmp_path / "日常游玩数据"
    data.mkdir()
    keep = data / "keep.json"
    keep.write_text("{}", encoding="utf-8")
    service.settings.data_dir = service.settings.maa_dir = str(data)
    service.settings.adb_path = "synthetic-adb.exe"
    service.settings.device_addr = "127.0.0.1:19997"
    monkeypatch.setattr(
        "bridge.collector.service.subprocess.Popen",
        lambda *a, **k: pytest.fail("运行库无效时不得创建工作进程或连接设备"),
    )
    with pytest.raises(ValueError, match="数据保存目录.*不能代替运行库"):
        service.start_manual()
    assert not (data / "datasets").exists()
    assert not service.settings.last_run_dir
    assert "last_capture_mode" not in service.settings.extras
    assert keep.read_text(encoding="utf-8") == "{}"


def test_invalid_runtime_selection_preserves_previous_settings(tmp_path, monkeypatch):
    service = CollectorService(tmp_path / "profile")
    service.settings.maa_dir = str(tmp_path / "previous-runtime")
    service.save()
    errors = []
    window = SimpleNamespace(service=service, error=errors.append)
    selected = tmp_path / "data"
    selected.mkdir()
    monkeypatch.setattr(app.filedialog, "askdirectory", lambda **kwargs: str(selected))
    app.CollectorApp.choose_folder(window, "maa_dir")
    assert len(errors) == 1
    assert "运行库目录无效" in str(errors[0])
    assert service.settings.maa_dir == str(tmp_path / "previous-runtime")
    assert CollectorService(service.home).settings.maa_dir == service.settings.maa_dir


def test_direct_observer_reports_how_to_correct_wrong_directory(tmp_path):
    with pytest.raises(ValueError, match="任务与设置 → 采集运行库"):
        BattleLifecycleObserver(tmp_path)
