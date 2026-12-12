"""runtime.zero_maa：玩家端运行期零 ``MaaCore.dll`` 与零 ``bridge`` 自检模块。

铁律：
1. 本模块严禁导入 ``bridge``、``asst``、``maacore``、``MaaCore`` 或 ``pyarrow``；
2. 原生动态库枚举与 MAA 门禁的唯一实现位于 ``ark_core.runtime.zero_maa``（与 bridge 共用），
   本模块只在其上叠加客户端特有的“零 ``bridge``”检查与返回字段。
"""

from __future__ import annotations

import sys
from typing import Any

from ark_core.runtime.zero_maa import (
    MAA_PYTHON_MODULES,
    check_zero_maacore,
    list_loaded_dll_names_windows,
    list_loaded_shared_objects_posix,
)

_FORBIDDEN_PYTHON_MODULES: tuple[str, ...] = (*MAA_PYTHON_MODULES, "bridge")


def assert_zero_maacore_loaded(*, check_bridge: bool = True) -> dict[str, Any]:
    """进程级零 MAA 与零 ``bridge`` 门禁校验；违背时抛出 ``RuntimeError``。"""
    forbidden_mods = _FORBIDDEN_PYTHON_MODULES if check_bridge else MAA_PYTHON_MODULES
    report = check_zero_maacore(forbidden_python_modules=forbidden_mods)
    bridge_in_sys = "bridge" in sys.modules or any(k.startswith("bridge.") for k in sys.modules)
    return {
        "zero_maacore_verified": report["zero_maacore_verified"],
        "maacore_loaded": report["maacore_loaded"],
        "asst_imported": report["asst_imported"],
        "bridge_imported": bridge_in_sys,
        "forbidden_python_modules": report["forbidden_python_modules"],
        "forbidden_native_modules": report["forbidden_native_modules"],
        "native_module_count": report["native_module_count"],
    }


__all__ = [
    "assert_zero_maacore_loaded",
    "list_loaded_dll_names_windows",
    "list_loaded_shared_objects_posix",
]
