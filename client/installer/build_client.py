"""玩家端桌面客户端打包脚本（PyInstaller --onedir --windowed --noupx）。

安全与合规约束：
1. 输出目录（``--out``）严禁落在任何 Git 仓库树内部；
2. 强制剔除 ``pyarrow``（85+ MiB）、``torch``、``cv2``、``bridge``、``asst``、``MaaCore``、
   ``ark_core.datapipe`` 等重型与隔离模块；
3. 收集第三方开源许可证至 ``THIRD_PARTY_LICENSES/``；
4. 构建后扫描全部产出文件个人路径字面量（发现即中止）、验证无 ``MaaCore.dll``/``pyarrow``，
   生成 ``build_report.json`` 与 ``ArkClient-Windows-x64.zip`` 并校验压缩包体积 ``<= 100 MiB``。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

DEFAULT_OUT_DIR = Path("E:/ark/_build/ark_client_dist")
DEFAULT_MAX_ZIP_MB = 100.0
ZIP_FILENAME = "ArkClient-Windows-x64.zip"

EXCLUDED_MODULES: tuple[str, ...] = (
    "pyarrow",
    "torch",
    "torchvision",
    "torchaudio",
    "ultralytics",
    "cv2",
    "matplotlib",
    "scipy",
    "polars",
    "pandas",
    "sympy",
    "triton",
    "bridge",
    "asst",
    "maacore",
    "MaaCore",
    "ark_core.datapipe",
    "pytest",
    "ruff",
    "pyright",
    "IPython",
    "jupyter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
)

LICENSE_DISTRIBUTIONS: tuple[str, ...] = (
    "numpy",
    "onnxruntime",
    "pillow",
    "PyYAML",
    "pydantic",
)


def _is_inside_git_repo(path: Path) -> bool:
    cur = path.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return True
    return False


def validate_output_dir(out_dir: str | Path) -> Path:
    """校验打包输出目录绝不落在 Git 仓库树内部。"""
    resolved = Path(out_dir).expanduser().resolve()
    if _is_inside_git_repo(resolved):
        raise ValueError(
            f"禁止将打包输出目录置于 Git 仓库树内部: {resolved}；"
            "请指定非仓构建目录（例如 E:\\ark\\_build\\ark_client_dist）。"
        )
    return resolved


def collect_third_party_licenses(licenses_dir: Path) -> list[str]:
    """收集 Python、Tcl/Tk 及关键第三方运行时依赖的开源许可证文件。"""
    licenses_dir.mkdir(parents=True, exist_ok=True)
    collected: list[str] = []

    for pkg in LICENSE_DISTRIBUTIONS:
        try:
            dist = importlib.metadata.distribution(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
        for item in dist.files or ():
            if item.name.casefold().startswith(("license", "copying", "notice")):
                src_path = Path(str(dist.locate_file(item)))
                if src_path.is_file():
                    dst = licenses_dir / pkg / item.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_path, dst)
                    collected.append(f"{pkg}/{item.name}")

    base_prefix = Path(sys.base_prefix)
    for out_name, src in (
        ("Python.txt", base_prefix / "LICENSE.txt"),
        ("Tcl.txt", base_prefix / "tcl" / "tcl8.6" / "license.terms"),
        ("Tk.txt", base_prefix / "tcl" / "tk8.6" / "license.terms"),
    ):
        if src.is_file():
            shutil.copy2(src, licenses_dir / out_name)
            collected.append(out_name)

    return sorted(set(collected))


def build_client_icon(icon_path: Path) -> Path:
    """使用 Pillow 生成轻量化客户端桌面图标 ``.ico``。"""
    from PIL import Image, ImageDraw

    icon_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (256, 256), "#0f172a")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((16, 16, 240, 240), radius=44, fill="#1d4ed8")
    draw.polygon(
        [(128, 52), (196, 188), (160, 188), (128, 120), (96, 188), (60, 188)],
        fill="white",
    )
    draw.rectangle((100, 152, 156, 174), fill="#93c5fd")
    image.save(
        icon_path,
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return icon_path


def _build_pyinstaller_args(
    *,
    client_root: Path,
    repo_root: Path,
    output_dir: Path,
    icon_path: Path,
) -> list[str]:
    core_src = repo_root / "core" / "src"
    client_src = client_root / "src"
    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--windowed",
        "--onedir",
        "--noupx",
        "--name",
        "ArkClient",
        "--icon",
        str(icon_path),
        "--paths",
        str(client_src),
        "--paths",
        str(core_src),
        "--collect-submodules",
        "client",
        "--hidden-import",
        "ark_core",
        "--hidden-import",
        "ark_core.perception",
        "--hidden-import",
        "ark_core.perception.hud",
        "--hidden-import",
        "ark_core.perception.tile_map",
        "--hidden-import",
        "ark_core.perception.state_builder",
        "--hidden-import",
        "ark_core.protocol",
        "--hidden-import",
        "ark_core.protocol.state",
        "--hidden-import",
        "ark_core.protocol.version",
        "--hidden-import",
        "ark_core.export",
        "--hidden-import",
        "ctypes.util",
        "--hidden-import",
        "tkinter",
        "--hidden-import",
        "tkinter.ttk",
        "--hidden-import",
        "tkinter.filedialog",
        "--hidden-import",
        "tkinter.messagebox",
    ]

    if (core_src / "ark_core" / "stage45").is_dir():
        args.extend(["--collect-submodules", "ark_core.stage45"])
    if (core_src / "ark_core" / "perception" / "roster_visual.py").is_file():
        args.extend(["--hidden-import", "ark_core.perception.roster_visual"])

    for mod in EXCLUDED_MODULES:
        args.extend(["--exclude-module", mod])

    args.extend(
        [
            "--distpath",
            str(output_dir / "dist"),
            "--workpath",
            str(output_dir / "build"),
            "--specpath",
            str(output_dir / "spec"),
            str(client_root / "installer" / "client_entry.py"),
        ]
    )
    return args


def scan_bundle_privacy_and_forbidden(app_dir: Path) -> tuple[dict[str, str], list[str], list[str]]:
    """扫描构建目录：计算 SHA-256 清单、检出个人用户路径字面量与禁止组件。"""
    home_str = str(Path.home())
    personal_patterns = [
        home_str.encode("utf-8"),
        home_str.replace("\\", "/").encode("utf-8"),
        home_str.encode("utf-16-le"),
    ]
    manifest: dict[str, str] = {}
    privacy_findings: list[str] = []
    forbidden_hits: list[str] = []

    for file in sorted(app_dir.rglob("*")):
        if not file.is_file():
            continue
        rel = file.relative_to(app_dir).as_posix()
        rel_low = rel.lower()
        if any(tok in rel_low for tok in ("maacore", "pyarrow", "/torch/", "/bridge/")):
            forbidden_hits.append(rel)
        content = file.read_bytes()
        manifest[rel] = hashlib.sha256(content).hexdigest()
        if any(pat in content for pat in personal_patterns):
            privacy_findings.append(rel)

    return manifest, privacy_findings, forbidden_hits


def build_client_bundle(
    *,
    out_dir: Path,
    onnx_path: Path | None = None,
    max_zip_mb: float = DEFAULT_MAX_ZIP_MB,
    clean: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """执行完整的桌面端构建、隐私扫描、许可证打包与 zip 压缩校验。"""
    output = validate_output_dir(out_dir)
    if onnx_path is not None:
        onnx_path = Path(onnx_path).expanduser().resolve()
        if not onnx_path.is_file():
            raise FileNotFoundError(f"指定的 ONNX 模型文件不存在: {onnx_path}")

    client_root = Path(__file__).resolve().parents[1]
    repo_root = client_root.parent

    if clean and output.exists() and not dry_run:
        shutil.rmtree(output)

    stage = output / "stage"
    licenses_dir = stage / "THIRD_PARTY_LICENSES"
    icon_path = stage / "ark_client.ico"
    pyinstaller_args = _build_pyinstaller_args(
        client_root=client_root,
        repo_root=repo_root,
        output_dir=output,
        icon_path=icon_path,
    )

    if dry_run:
        return {
            "dry_run": True,
            "output_dir": str(output),
            "onnx_path": str(onnx_path) if onnx_path else None,
            "excluded_modules": list(EXCLUDED_MODULES),
            "pyinstaller_args": pyinstaller_args,
            "max_zip_bytes": int(max_zip_mb * 1024 * 1024),
        }

    output.mkdir(parents=True, exist_ok=True)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    collected_licenses = collect_third_party_licenses(licenses_dir)
    build_client_icon(icon_path)
    repo_license = repo_root / "LICENSE"
    if repo_license.is_file():
        shutil.copy2(repo_license, stage / "LICENSE.txt")

    env = os.environ.copy()
    cache = output / "cache"
    temporary = output / "tmp"
    cache.mkdir(parents=True, exist_ok=True)
    temporary.mkdir(parents=True, exist_ok=True)
    env.update(
        PYINSTALLER_CONFIG_DIR=str(cache),
        TEMP=str(temporary),
        TMP=str(temporary),
    )
    extra_paths = f"{client_root / 'src'}{os.pathsep}{repo_root / 'core' / 'src'}"
    prev_py = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{extra_paths}{os.pathsep}{prev_py}" if prev_py else extra_paths

    subprocess.run(pyinstaller_args, check=True, env=env)

    app_dir = output / "dist" / "ArkClient"
    if not (app_dir / "ArkClient.exe").is_file():
        raise RuntimeError(f"PyInstaller 未生成预期可执行文件: {app_dir / 'ArkClient.exe'}")

    shutil.copytree(licenses_dir, app_dir / "THIRD_PARTY_LICENSES", dirs_exist_ok=True)
    if (stage / "LICENSE.txt").is_file():
        shutil.copy2(stage / "LICENSE.txt", app_dir / "LICENSE.txt")

    bundled_onnx: str | None = None
    if onnx_path is not None:
        models_dir = app_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        dst_onnx = models_dir / onnx_path.name
        shutil.copy2(onnx_path, dst_onnx)
        bundled_onnx = dst_onnx.relative_to(app_dir).as_posix()

    manifest, privacy_findings, forbidden_hits = scan_bundle_privacy_and_forbidden(app_dir)
    total_uncompressed_bytes = sum((app_dir / rel).stat().st_size for rel in manifest)

    report: dict[str, Any] = {
        "schema": "ark_client_build/1",
        "pyinstaller": importlib.metadata.version("pyinstaller"),
        "python": sys.version.split()[0],
        "onnx_bundled": bundled_onnx,
        "collected_licenses": collected_licenses,
        "excluded_modules": list(EXCLUDED_MODULES),
        "privacy_findings": privacy_findings,
        "forbidden_hits": forbidden_hits,
        "file_count": len(manifest),
        "total_uncompressed_bytes": total_uncompressed_bytes,
        "files": manifest,
    }
    report_path = output / "build_report.json"

    if privacy_findings:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise RuntimeError(f"构建产物命中个人用户路径字面量，中止分发: {privacy_findings}")
    if forbidden_hits:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise RuntimeError(f"构建产物包含禁止依赖文件，中止分发: {forbidden_hits}")

    archive_path = output / ZIP_FILENAME
    if archive_path.exists():
        archive_path.unlink()
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for rel in sorted(manifest):
            zf.write(app_dir / rel, Path("ArkClient") / rel)

    zip_bytes = archive_path.stat().st_size
    max_zip_bytes = int(float(max_zip_mb) * 1024 * 1024)
    report["zip_path"] = str(archive_path)
    report["zip_bytes"] = zip_bytes
    report["zip_mib"] = round(zip_bytes / (1024 * 1024), 3)
    report["max_zip_bytes"] = max_zip_bytes
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if zip_bytes > max_zip_bytes:
        raise RuntimeError(
            f"打包体积超限: {zip_bytes} bytes ({report['zip_mib']} MiB) > {max_zip_bytes} bytes"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建玩家端便携版分发包（<= 100 MiB）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="仓库外构建输出目录")
    parser.add_argument("--onnx", type=Path, default=None, help="可选一并打包的 ONNX 模型文件")
    parser.add_argument("--max-zip-mb", type=float, default=DEFAULT_MAX_ZIP_MB)
    parser.add_argument("--clean", action="store_true", help="构建前清理输出目录")
    parser.add_argument(
        "--dry-run", action="store_true", help="仅检查配置与命令行参数，不调用 PyInstaller"
    )
    args = parser.parse_args(argv)

    summary = build_client_bundle(
        out_dir=args.out,
        onnx_path=args.onnx,
        max_zip_mb=args.max_zip_mb,
        clean=args.clean,
        dry_run=args.dry_run,
    )
    print(
        json.dumps(
            {
                "dry_run": summary.get("dry_run", False),
                "zip_path": summary.get("zip_path"),
                "zip_bytes": summary.get("zip_bytes"),
                "zip_mib": summary.get("zip_mib"),
                "total_uncompressed_bytes": summary.get("total_uncompressed_bytes"),
                "privacy_findings": summary.get("privacy_findings", []),
                "forbidden_hits": summary.get("forbidden_hits", []),
            },
            ensure_ascii=True,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
