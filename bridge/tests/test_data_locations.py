"""项目数据目录非 C 盘校验回归；失败必须发生在写文件或连接游戏前。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from bridge import maa_driver
from bridge.convert_episodes import convert
from bridge.data_paths import data_path
from bridge.nav_maa import _tap_camp_entry


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "C:/synthetic-data",
        "c:\\synthetic-data",
        "C:relative",
        "\\\\?\\C:\\synthetic-data",
        "\\\\.\\C:\\synthetic-data",
    ],
)
def test_invalid_data_locations_are_rejected_without_writing(value, tmp_path):
    before = list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="C盘"):
        data_path(value)
    assert list(tmp_path.iterdir()) == before


def test_resolved_junction_target_on_c_is_rejected(monkeypatch):
    monkeypatch.setattr(Path, "resolve", lambda self: Path("C:/synthetic-target"))
    with pytest.raises(ValueError, match="C盘"):
        data_path("Z:/synthetic-alias")


def test_conversion_rejects_c_before_reading_sources(tmp_path):
    with pytest.raises(ValueError, match="C盘"):
        convert(tmp_path / "not-read", Path("C:/synthetic-output"))


def test_annihilation_scroll_uses_current_driver(monkeypatch):
    calls = []
    driver = SimpleNamespace(
        swipe=lambda *args: calls.append(("swipe", args)),
        tap=lambda *args: calls.append(("tap", args)),
    )
    monkeypatch.setattr("bridge.nav_maa.time.sleep", lambda _: None)
    _tap_camp_entry(driver, "camp_01")
    assert calls[:3] == [("swipe", (1466, 380, 1466, 1000, 260))] * 3
    assert calls[3] == ("tap", (1466, 657))


def test_cli_requires_explicit_instance_before_control(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["synthetic"])
    with pytest.raises(SystemExit) as stopped:
        maa_driver.main()
    assert stopped.value.code == 2
    assert "--instance" in capsys.readouterr().err
