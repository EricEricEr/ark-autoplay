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
    assert "--collect-all webview" in args_str
    assert "--collect-all pythonnet" in args_str
    assert "--collect-all clr_loader" in args_str
    assert "--collect-submodules ark_core.runtime" in args_str
    assert "client/ui/web" in args_str
    assert "loadFromRemoteSources" in mod.DOTNET_EXE_CONFIG_XML  # type: ignore[attr-defined]


def test_collect_licenses_icon_and_privacy_scan(tmp_path: Path) -> None:
    mod = _load_build_module()
    lic_dir = tmp_path / "THIRD_PARTY_LICENSES"
    collected = mod.collect_third_party_licenses(lic_dir)  # type: ignore[attr-defined]
    assert any("numpy" in item.lower() for item in collected)
    assert any("pywebview" in item.lower() for item in collected)

    icon_path = mod.build_client_icon(tmp_path / "ark_client.ico")  # type: ignore[attr-defined]
    assert icon_path.is_file() and icon_path.stat().st_size > 0

    fake_app = tmp_path / "dist" / "ArkClient"
    fake_app.mkdir(parents=True)
    (fake_app / "readme.txt").write_text("clean bundle", encoding="utf-8")
    manifest, priv, forb = mod.scan_bundle_privacy_and_forbidden(fake_app)  # type: ignore[attr-defined]
    assert "readme.txt" in manifest
    assert priv == []
    assert forb == []

    # 放入个人目录字面量或 MaaCore.dll / polars / transformers / cv2 必拦截，普通单词放行
    (fake_app / "pytorch_notes.txt").write_text("clean doc", encoding="utf-8")
    (fake_app / "bridge_design.txt").write_text("clean doc", encoding="utf-8")
    (fake_app / "leak.txt").write_text(str(Path.home()), encoding="utf-8")
    (fake_app / "MaaCore.dll").write_bytes(b"stub")
    (fake_app / "polars").mkdir()
    (fake_app / "polars" / "__init__.py").write_text("", encoding="utf-8")
    (fake_app / "_internal" / "transformers").mkdir(parents=True)
    (fake_app / "_internal" / "transformers" / "modeling.py").write_text("", encoding="utf-8")
    (fake_app / "_internal" / "cv2").mkdir(parents=True)
    (fake_app / "_internal" / "cv2" / "cv2.pyd").write_bytes(b"stub")
    _m2, priv2, forb2 = mod.scan_bundle_privacy_and_forbidden(fake_app)  # type: ignore[attr-defined]
    assert "leak.txt" in priv2
    assert "MaaCore.dll" in forb2
    assert "polars/__init__.py" in forb2
    assert "_internal/transformers/modeling.py" in forb2
    assert "_internal/cv2/cv2.pyd" in forb2
    assert "pytorch_notes.txt" not in forb2
    assert "bridge_design.txt" not in forb2


def test_build_client_m4_triplet_assets_dry_run_and_cli(tmp_path: Path) -> None:
    import json

    mod = _load_build_module()
    v11_onnx = tmp_path / "v11_lite_int8.onnx"
    squad_onnx = tmp_path / "squad_builder_int8.onnx"
    text_pack = tmp_path / "text_sem_pack.npz"
    v11_onnx.write_bytes(b"v11-bytes")
    squad_onnx.write_bytes(b"squad-bytes")
    text_pack.write_bytes(b"text-bytes")

    out_dir = tmp_path / "m4_dist"
    dry = mod.build_client_bundle(  # type: ignore[attr-defined]
        out_dir=out_dir,
        onnx_path=v11_onnx,
        squad_onnx_path=squad_onnx,
        text_pack_path=text_pack,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert "transformers" in set(dry["excluded_modules"])
    assert dry["max_assets_bytes"] == int(54.0 * 1024 * 1024)
    assert dry["onnx_path"] == "v11_lite_int8.onnx"
    assert dry["squad_onnx_path"] == "squad_builder_int8.onnx"
    assert dry["text_pack_path"] == "text_sem_pack.npz"
    planned = dry["bundled_assets_planned"]
    assert set(planned.keys()) == {
        "models/v11_lite_int8.onnx",
        "models/squad_builder_int8.onnx",
        "models/text_sem_pack.npz",
    }
    assert dry["bundled_assets_total_bytes"] == len(b"v11-bytes") + len(b"squad-bytes") + len(
        b"text-bytes"
    )
    args_str = " ".join(dry["pyinstaller_args"])
    assert "--collect-submodules ark_core.features" in args_str
    assert "--collect-submodules ark_core.squad" in args_str
    assert "--collect-submodules ark_core.protocol" in args_str

    # 缺失资产必须立即抛出 FileNotFoundError
    with pytest.raises(FileNotFoundError):
        mod.build_client_bundle(  # type: ignore[attr-defined]
            out_dir=out_dir,
            squad_onnx_path=tmp_path / "missing_squad.onnx",
            dry_run=True,
        )

    # 随包资产 > 54 MiB 硬门禁拦截并落盘 bundle_report.json
    oversized = tmp_path / "oversized_v11.onnx"
    oversized.write_bytes(b"\x00" * (55 * 1024 * 1024))
    over_out = tmp_path / "over_assets_dist"
    with pytest.raises(RuntimeError, match="总体积超限"):
        mod.build_client_bundle(  # type: ignore[attr-defined]
            out_dir=over_out,
            onnx_path=oversized,
            dry_run=False,
        )
    rep_file = over_out / "bundle_report.json"
    assert rep_file.is_file()
    rep_obj = json.loads(rep_file.read_text(encoding="utf-8"))
    assert rep_obj["bundled_assets_total_bytes"] == 55 * 1024 * 1024
    assert rep_obj["max_assets_bytes"] == 54 * 1024 * 1024

    # 个人路径注入 report 检查
    with pytest.raises(RuntimeError, match="个人用户目录"):
        mod._assert_report_no_personal_paths({"leak": str(Path.home())})  # type: ignore[attr-defined]

    # CLI 参数解析与 --dry-run 退出 0
    rc = mod.main(  # type: ignore[attr-defined]
        [
            "--out",
            str(out_dir),
            "--onnx",
            str(v11_onnx),
            "--squad-onnx",
            str(squad_onnx),
            "--text-pack",
            str(text_pack),
            "--max-assets-mb",
            "54.0",
            "--dry-run",
        ]
    )
    assert rc == 0
