"""从原始关卡身份解析模式，并给出可核验的导航与地图身份。"""

from __future__ import annotations

import re

MODE_LABELS = {
    "normal": "普通",
    "challenge": "突袭",
    "story": "剧情体验",
    "standard": "标准实战",
    "tough": "磨难险地",
    "regular": "常规作战",
    "perilous": "险地作战",
    "extreme": "绝境作战",
}


def stage_mode(stage: str, code: str = "") -> str:
    """优先解释变体身份；tough 的 NORMAL、#s 的 SIX_STAR 不能当普通。"""
    if stage.startswith("easy_"):
        return "story"
    if stage.startswith("tough_"):
        return "tough"
    if "#f#" in stage:
        return "challenge"
    if re.search(r"#s(?:$|#)", stage):
        return "perilous"
    if stage.startswith("hard_") or re.fullmatch(r"H\d+-\d+", code):
        return "extreme"
    chapter = re.match(r"main_(\d+)-", stage)
    if chapter:
        number = int(chapter[1])
        if number >= 15:
            return "regular"
        if number >= 9:
            return "standard"
    return "normal"


def execution_mode_plan(entry: dict) -> dict:
    """原件保持不变；执行副本使用精确地图ID和显式难度切换回执。"""
    source, job = entry["source"], entry["maa_job"]
    stage, code = str(source["stage_id_raw"]), str(job["stage_name"])
    mode = stage_mode(stage, code)
    plan = {
        "mode": mode,
        "label": MODE_LABELS[mode],
        "navigation": code,
        "map_stage": stage.replace("#f#", ""),
        "navigation_confirm": "",
        "select_tasks": [],
        "selection_confirm": "",
        "reason": "",
    }
    chapter_match = re.match(r"(?:main|tough|easy|hard)_(\d+)-", stage)
    chapter = int(chapter_match[1]) if chapter_match else None
    if mode == "story" or (mode == "standard" and chapter == 9):
        # 现有运行库没有第9章标准/剧情环境的独立选择与复验链。
        plan["reason"] = "mode_entry_unverified"
    elif mode == "tough" or (mode == "extreme" and chapter and 10 <= chapter <= 14):
        if chapter is None or not 10 <= chapter <= 14:
            plan["reason"] = "mode_entry_unverified"
        else:
            plan["navigation"] = code + "-Hard"
            plan["navigation_confirm"] = "EnterChapterDifficultyHard"
    elif mode == "standard":
        plan["navigation"] = code + "-Normal"
        plan["navigation_confirm"] = "EnterChapterDifficultyNormal"
    elif mode in ("regular", "perilous"):
        if chapter is None or chapter < 15:
            plan["reason"] = "mode_entry_unverified"
        else:
            hard = mode == "perilous"
            plan["navigation"] = code + ("-Hard" if hard else "-Normal")
            plan["navigation_confirm"] = "RaidConfirm" if hard else "NormalConfirm"
    elif mode == "challenge":
        plan["select_tasks"] = ["RaidConfirm", "ChangeToRaidDifficulty"]
        plan["selection_confirm"] = "RaidConfirm"
    return plan
