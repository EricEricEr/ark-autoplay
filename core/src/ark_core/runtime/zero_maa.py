"""进程级零 ``MaaCore.dll`` 自检（bridge 与 client 共用的唯一实现）。

铁律：本模块严禁导入 ``bridge``、``asst``、``maacore``、``MaaCore``、``torch``、``pyarrow``。
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

#: 任何运行期都不允许出现的 MAA 相关 Python 模块名。
MAA_PYTHON_MODULES: tuple[str, ...] = ("asst", "maacore", "MaaCore")


def list_loaded_dll_names_windows() -> list[str]:
    """在 Windows 下通过 Win32 API 枚举当前进程已加载的全部 DLL 文件名（去重，保序）。"""
    if os.name != "nt":
        return []
    names: list[str] = []
    seen: set[str] = set()

    def _add(raw_name: str) -> None:
        cleaned = raw_name.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            names.append(cleaned)

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    get_handle = kernel32.GetModuleHandleW
    get_handle.argtypes = [ctypes.c_wchar_p]
    get_handle.restype = ctypes.c_void_p
    for probe in ("MaaCore.dll", "MaaCore"):
        if get_handle(probe):
            _add(probe)

    h_process = kernel32.GetCurrentProcess()
    h_process_void = ctypes.c_void_p(h_process)
    enum_fn = getattr(kernel32, "K32EnumProcessModules", None)
    if enum_fn is None:
        with contextlib.suppress(OSError):
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            enum_fn = getattr(psapi, "EnumProcessModules", None)
    if enum_fn is None:
        return names

    arr_len = 2048
    mod_array_type = ctypes.c_void_p * arr_len
    mod_array = mod_array_type()
    cb_needed = ctypes.c_ulong(0)
    enum_fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    enum_fn.restype = ctypes.c_int
    ok = enum_fn(
        h_process_void,
        ctypes.byref(mod_array),
        ctypes.sizeof(mod_array),
        ctypes.byref(cb_needed),
    )
    if not ok:
        return names

    count = min(arr_len, int(cb_needed.value) // max(1, ctypes.sizeof(ctypes.c_void_p)))
    get_filename = kernel32.GetModuleFileNameW
    get_filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong]
    get_filename.restype = ctypes.c_ulong
    buf = ctypes.create_unicode_buffer(1024)
    for idx in range(count):
        h_mod = mod_array[idx]
        if not h_mod:
            continue
        n_chars = get_filename(ctypes.c_void_p(h_mod), buf, len(buf))
        if n_chars > 0:
            _add(os.path.basename(buf.value[:n_chars]))
    return names


def list_loaded_shared_objects_posix() -> list[str]:
    """在 POSIX 系统上从 ``/proc/self/maps`` 提取已映射的动态库文件名（尽力而为）。"""
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return []
    found: set[str] = set()
    with contextlib.suppress(OSError):
        for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split(None, 5)
            if len(parts) == 6 and "/" in parts[5]:
                found.add(os.path.basename(parts[5]))
    return sorted(found)


def list_loaded_native_modules() -> list[str]:
    """按平台枚举当前进程已加载的原生动态库文件名。"""
    if os.name == "nt":
        return list_loaded_dll_names_windows()
    return list_loaded_shared_objects_posix()


def check_zero_maacore(
    *,
    forbidden_python_modules: Iterable[str] = MAA_PYTHON_MODULES,
) -> dict[str, Any]:
    """进程级零 MAA 门禁：违背时抛出 ``RuntimeError``，通过时返回核验摘要。

    Parameters
    ----------
    forbidden_python_modules:
        ``sys.modules`` 中不允许出现的顶层模块名（及其子模块）。客户端会额外传入 ``"bridge"``。
    """
    forbidden = tuple(forbidden_python_modules)
    prefixes = tuple(f"{m}." for m in forbidden)
    loaded_py = sorted(
        mod_name
        for mod_name in list(sys.modules.keys())
        if mod_name in forbidden or mod_name.startswith(prefixes)
    )
    if loaded_py:
        raise RuntimeError(f"零 MAA 门禁失败：sys.modules 中存在禁止模块 {loaded_py}")

    native_modules = list_loaded_native_modules()
    hit_dlls = sorted({m for m in native_modules if "maacore" in m.strip().lower()})
    if hit_dlls:
        raise RuntimeError(f"零 MAA 门禁失败：当前进程已加载原生 MaaCore 动态库 {hit_dlls}")

    return {
        "zero_maacore_verified": True,
        "maacore_loaded": False,
        "asst_imported": False,
        "forbidden_python_modules": [],
        "forbidden_native_modules": [],
        "native_module_count": len(native_modules),
    }


__all__ = [
    "MAA_PYTHON_MODULES",
    "check_zero_maacore",
    "list_loaded_dll_names_windows",
    "list_loaded_native_modules",
    "list_loaded_shared_objects_posix",
]
