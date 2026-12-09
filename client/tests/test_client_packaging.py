"""桌面端打包配置（build_client.py）校验、排除模块与产物安全扫描测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_build_module() -> object:
    script_path = Path(__file__).resolve().parents[1] / "installer" / "build_client.py"
    spec = importlib.util.spec_from_file_location("client_installer_build", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_client_rejects_repo_output_and_excludes_heavy_modules(tmp_path: Path) -> None:
    mod = _load_build_module()
    repo_root = Path(__file__).resolve().parents[2]

    with pytest.raises(ValueError, match="Git"):
        mod.validate_output_dir(repo_root / "client" / "dist_bad")  # type: ignore[attr-defined]

    out_dir = tmp_path / "isolated_build"
    dry = mod.build_client_bundle(out_dir=out_dir, dry_run=True)  # type: ignore[attr-defined]
    assert dry["dry_run"] is True
    excluded = set(dry["excluded_modules"])
    for must_exclude in ("pyarrow", "torch", "bridge", "asst", "MaaCore", "ark_core.datapipe"):
        assert must_exclude in excluded

    args_str = " ".join(dry["pyinstaller_args"])
    assert "--onedir" in args_str
    assert "--windowed" in args_str
    assert "--noupx" in args_str


def test_collect_licenses_icon_and_privacy_scan(tmp_path: Path) -> None:
    mod = _load_build_module()
    lic_dir = tmp_path / "THIRD_PARTY_LICENSES"
    collected = mod.collect_third_party_licenses(lic_dir)  # type: ignore[attr-defined]
    assert any("numpy" in item.lower() for item in collected)

    icon_path = mod.build_client_icon(tmp_path / "ark_client.ico")  # type: ignore[attr-defined]
    assert icon_path.is_file() and icon_path.stat().st_size > 0

    fake_app = tmp_path / "dist" / "ArkClient"
    fake_app.mkdir(parents=True)
    (fake_app / "readme.txt").write_text("clean bundle", encoding="utf-8")
    manifest, priv, forb = mod.scan_bundle_privacy_and_forbidden(fake_app)  # type: ignore[attr-defined]
    assert "readme.txt" in manifest
    assert priv == []
    assert forb == []

    # 放入个人目录字面量或 MaaCore.dll 必须触发拦截
    (fake_app / "leak.txt").write_text(str(Path.home()), encoding="utf-8")
    (fake_app / "MaaCore.dll").write_bytes(b"stub")
    _m2, priv2, forb2 = mod.scan_bundle_privacy_and_forbidden(fake_app)  # type: ignore[attr-defined]
    assert "leak.txt" in priv2
    assert "MaaCore.dll" in forb2
