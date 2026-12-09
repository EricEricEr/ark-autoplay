"""首次启动风险告知（不可跳过）与零 MaaCore 进程自检测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from client.risk_notice import (
    RISK_NOTICE_TEXT,
    RISK_NOTICE_VERSION,
    RiskNoticeNotAcceptedError,
    RiskNoticeStore,
    compute_risk_notice_sha256,
)
from client.runtime.zero_maa import assert_zero_maacore_loaded


def test_risk_notice_text_contains_required_disclosures() -> None:
    assert "账号风险" in RISK_NOTICE_TEXT
    assert "承担" in RISK_NOTICE_TEXT or "自负" in RISK_NOTICE_TEXT
    assert "非官方" in RISK_NOTICE_TEXT
    assert "鹰角" in RISK_NOTICE_TEXT
    assert "MuMu" in RISK_NOTICE_TEXT
    # 合规红线：不得出现承诺或暗示可规避处罚的表述
    assert "规避" not in RISK_NOTICE_TEXT


def test_risk_notice_store_cannot_skip_and_persists_record(tmp_path: Path) -> None:
    store_path = tmp_path / "cfg" / "risk.json"
    store = RiskNoticeStore(store_path)

    assert not store.is_accepted()
    with pytest.raises(RiskNoticeNotAcceptedError):
        store.require_accepted()

    with pytest.raises(ValueError):
        store.accept("   ")

    record = store.accept("ui_checkbox")
    assert record.version == RISK_NOTICE_VERSION
    assert record.method == "ui_checkbox"
    assert record.text_sha256 == compute_risk_notice_sha256()
    assert store.is_accepted()
    assert store.require_accepted() == record

    raw = json.loads(store_path.read_text(encoding="utf-8"))
    assert raw["version"] == RISK_NOTICE_VERSION
    assert raw["text_sha256"] == record.text_sha256


def test_risk_notice_invalidated_on_version_or_hash_mismatch(tmp_path: Path) -> None:
    store_path = tmp_path / "risk.json"
    store = RiskNoticeStore(store_path)
    store.accept("cli_confirm")

    assert not store.is_accepted(version="9.9.9")

    # 篡改 text_sha256 必须触发未确认拒绝
    data = json.loads(store_path.read_text(encoding="utf-8"))
    data["text_sha256"] = "0" * 64
    store_path.write_text(json.dumps(data), encoding="utf-8")
    assert not store.is_accepted()
    with pytest.raises(RiskNoticeNotAcceptedError):
        store.require_accepted()


def test_assert_zero_maacore_rejects_forbidden_sys_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import subprocess

    assert assert_zero_maacore_loaded(check_bridge=False)["zero_maacore_verified"] is True

    fake_asst = ModuleType("asst")
    monkeypatch.setitem(sys.modules, "asst", fake_asst)
    with pytest.raises(RuntimeError, match="asst"):
        assert_zero_maacore_loaded(check_bridge=False)

    # 在全新子进程测试注入 bridge 必被 assert_zero_maacore_loaded() 默认拦截
    code = (
        "import sys; from types import ModuleType; "
        "from client.runtime.zero_maa import assert_zero_maacore_loaded; "
        "sys.modules['bridge'] = ModuleType('bridge'); "
        "assert_zero_maacore_loaded()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert proc.returncode != 0
    assert "bridge" in (proc.stdout + proc.stderr)
