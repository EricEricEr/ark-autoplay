"""读取采集者分发配置；实际接入码只放在源码之外的本机私有文件。"""

from __future__ import annotations

import sys
from pathlib import Path

from bridge.cloud.protocol import endpoint

from .storage import read_json


def cloud_bootstrap(home: Path) -> dict:
    """先用当前档案配置，再用程序旁的分发配置；读取本身不联网。"""
    candidates = [home / "collector-cloud.local.json"]
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).parent / "collector-cloud.local.json")
    for path in candidates:
        if not path.is_file():
            continue
        value = read_json(path)
        if (
            not isinstance(value, dict)
            or value.get("schema") != "collector_cloud_bootstrap/1"
        ):
            raise ValueError("采集服务接入配置格式不正确")
        return {
            "url": endpoint(str(value.get("url", ""))),
            "enrollment_key": str(value.get("enrollment_key", "")),
        }
    return {}
