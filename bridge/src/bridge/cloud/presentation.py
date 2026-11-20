"""公开进度的关卡名称和顺序；只使用单独导入的游戏显示元数据。"""

from __future__ import annotations

import json
import re
from pathlib import Path


def load_presentation(path: Path) -> dict[str, dict]:
    """只取固定显示字段；原始表、账号资料与任意附加字段不进入公开响应。"""
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("schema") != "collector_stage_presentation/1":
            raise ValueError
        result = {}
        for stage, row in value["stages"].items():
            if not isinstance(stage, str) or not isinstance(row, dict):
                raise ValueError
            order = row.get("order")
            if not isinstance(order, int) or isinstance(order, bool) or order < 0:
                raise ValueError
            clean = {"order": order}
            for field in ("name", "display_code", "group_name", "category"):
                if not isinstance(row.get(field, ""), str):
                    raise ValueError
                clean[field] = row.get(field, "").strip()
            result[stage] = clean
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError("关卡显示元数据格式不正确") from error


def natural(value: str) -> tuple:
    """缺少显示索引时仍按关卡数字排序，不使用验收计数改变位置。"""
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", value)
    )


def stage_order(stage: str, code: str, presentation: dict) -> tuple:
    """经核验的显示顺序优先；缺少索引时主线章节仍保持数值顺序。"""
    if stage in presentation:
        return (0, presentation[stage]["order"], (), "")
    match = re.match(r"(?:main|sub|hard|tough|easy)_(\d+)-", stage)
    if match:
        return (1, int(match[1]), natural(code), stage)
    return (2, 0, natural(code), stage)


def display_fields(stage: str, code: str, presentation: dict) -> dict:
    """显示字段与原始关卡代码分开，避免影响任务执行或统计身份。"""
    info = presentation.get(stage, {})
    return {
        "name": info.get("name", ""),
        "display_code": info.get("display_code") or code,
        "group_name": info.get("group_name", ""),
        "category": info.get("category", ""),
    }
