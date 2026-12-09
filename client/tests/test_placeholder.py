"""包结构可导入、静态 AST 隔离与全新子进程零 bridge / 零 MaaCore.dll 冒烟测试。"""

from __future__ import annotations

import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from client.runtime.zero_maa import assert_zero_maacore_loaded

_MODULES = [
    "client",
    "client.bootstrap",
    "client.bootstrap.data_init",
    "client.capture",
    "client.runtime",
    "client.runtime.zero_maa",
    "client.input",
    "client.ui",
    "client.ui.app",
    "client.scheduler",
    "client.risk_notice",
]

_FORBIDDEN_IMPORTS = frozenset({"bridge", "asst", "maacore", "MaaCore", "pyarrow"})


@pytest.mark.parametrize("module", _MODULES)
def test_module_importable(module: str) -> None:
    """冒烟测试：每个 client 包/模块均可独立导入且无 MaaCore.dll。"""
    importlib.import_module(module)
    check_bridge = "bridge" not in sys.modules or "pytest" not in sys.modules
    status = assert_zero_maacore_loaded(check_bridge=check_bridge)
    assert status["zero_maacore_verified"] is True
    assert status["maacore_loaded"] is False


def test_client_source_ast_has_zero_forbidden_imports() -> None:
    """静态 AST 扫描：client/src 与 client/installer 严禁 import bridge/asst/MaaCore/pyarrow。"""
    client_root = Path(__file__).resolve().parents[1]
    py_files = [
        *(client_root / "src").rglob("*.py"),
        *(client_root / "installer").rglob("*.py"),
    ]
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in _FORBIDDEN_IMPORTS, f"{py_file}: import {alias.name}"
                    assert not alias.name.startswith("ark_core.datapipe"), str(py_file)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top not in _FORBIDDEN_IMPORTS, f"{py_file}: from {node.module}"
                assert not node.module.startswith("ark_core.datapipe"), str(py_file)


def test_fresh_subprocess_imports_all_client_modules_without_bridge_or_pyarrow() -> None:
    """在全新隔离子进程导入全部 client 模块，断言零 bridge、零 pyarrow、零 MaaCore.dll。"""
    mods_literal = repr(_MODULES)
    code = (
        "import importlib, sys\n"
        "from client.runtime.zero_maa import assert_zero_maacore_loaded\n"
        f"for m in {mods_literal}:\n"
        "    importlib.import_module(m)\n"
        "assert 'bridge' not in sys.modules\n"
        "assert 'pyarrow' not in sys.modules\n"
        "assert 'ark_core.datapipe' not in sys.modules\n"
        "st = assert_zero_maacore_loaded()\n"
        "assert st['zero_maacore_verified'] is True\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert proc.returncode == 0, proc.stderr
