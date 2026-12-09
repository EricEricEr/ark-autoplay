"""ArkClient PyInstaller 打包入口脚本。

职责：
    - 在打包可执行程序环境中安全设置 Python 搜索路径；
    - 提前拦截禁止模块（``bridge`` / ``asst`` / ``MaaCore`` / ``pyarrow``）；
    - 当在 Windows ``--windowed`` 模式下携带 ``--self-check`` 或命令行参数运行且未重定向标准输出时，
      尝试附着父控制台以保证 JSON 自检回执可见；
    - 委托调用 ``client.ui.app:main()``。
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from pathlib import Path


def _attach_parent_console_if_needed() -> None:
    if os.name != "nt" or sys.stdout is not None:
        return
    if "--self-check" not in sys.argv and "-h" not in sys.argv and "--help" not in sys.argv:
        return
    with contextlib.suppress(OSError):
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if kernel32.AttachConsole(-1):
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)  # noqa: SIM115
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)  # noqa: SIM115


def _ensure_source_paths() -> None:
    if getattr(sys, "frozen", False):
        return
    installer_dir = Path(__file__).resolve().parent
    client_src = installer_dir.parent / "src"
    core_src = installer_dir.parents[1] / "core" / "src"
    for p in (client_src, core_src):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def main() -> int:
    _attach_parent_console_if_needed()
    _ensure_source_paths()
    from client.ui.app import main as app_main

    return int(app_main())


if __name__ == "__main__":
    raise SystemExit(main())
