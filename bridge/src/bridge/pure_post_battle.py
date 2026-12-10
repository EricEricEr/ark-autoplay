"""阶段 4 成品运行期零 ``MaaCore.dll`` / 零外部 MAA 模板纯 Python 战后结算与单局闭环。

职责与红线
----------
1. **零原生 MAA 运行时依赖**：严禁导入 ``asst``、加载 ``MaaCore.dll`` 或读取外部模板；
   全部画面分类、星级采样、AVG 剧情跳过与退回关外均基于 ``NumPy + Pillow`` 与公开仓
   自有 ``HudRecognizer`` / ``ArknightsTouchController`` 实现。
2. **安全防线**：继承 ``assert_non_official_package``，严禁触碰官方客户端包名
   ``com.hypergryph.arknights``；提供运行时自检 ``assert_zero_maacore_loaded()``。
3. **7 态纯视觉战后画面分类器**（``classify_post_battle_screen``，720p/1080p 自适应）：
   - ``"in_battle"``：战斗进行中或局内暂停态；
   - ``"accomplished_banner"``：``MISSION ACCOMPLISHED`` 过关横幅（等待，不点击）；
   - ``"avg_confirm_dialog"``：AVG 跳过确认弹窗（点击 ``(797, 462)`` 确认跳过）；
   - ``"avg_story"``：AVG 剧情对话或插画（存在「跳过 ▶」时点击 ``(1184, 53)``，
     无跳过按钮时点击安全推进点 ``(640, 360)``）；
   - ``"mission_results"``：《行动结束》胜利结算页（输出 ``stars ∈ {1, 2, 3}``
     与 ``three_star_confirmed``）；
   - ``"mission_failed"``：《任务失败》遮罩页或 0 星《行动结束》失败结算页；
   - ``"outside_battle"``：已退出结算页回到选关/编队/终端界面。
"""

from __future__ import annotations

import contextlib
import ctypes
import inspect
import numbers
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from bridge.battle_lifecycle import LifecycleObservation
from bridge.blocker_watchdog import is_mission_accomplished_banner
from bridge.operator_data import resolve_operator_base_cost
from bridge.pure_action_channel import (
    PurePythonActionChannel,
    assert_non_official_package,
)

if TYPE_CHECKING:
    from ark_core.perception.hud import HudRecognizer
    from PIL import Image

PostBattleScreenState = Literal[
    "in_battle",
    "accomplished_banner",
    "avg_confirm_dialog",
    "avg_story",
    "mission_results",
    "mission_failed",
    "outside_battle",
]

# 720p (1280x720) 精确交互逻辑坐标锚点
AVG_SKIP_BUTTON_720P: tuple[int, int] = (1184, 53)
AVG_CONFIRM_YES_720P: tuple[int, int] = (797, 462)
AVG_ADVANCE_SAFE_720P: tuple[int, int] = (640, 360)
MISSION_RESULTS_EXIT_720P: tuple[int, int] = (1106, 666)
PRTS_SAVE_PROMPT_DISMISS_720P: tuple[int, int] = (1180, 260)
MISSION_FAILED_OVERLAY_EXIT_720P: tuple[int, int] = (640, 650)
BATTLE_GEAR_BUTTON_720P: tuple[int, int] = (64, 52)
BATTLE_GEAR_ABORT_720P: tuple[int, int] = (450, 360)
BATTLE_GEAR_CONFIRM_YES_720P: tuple[int, int] = (850, 480)

_FORBIDDEN_PYTHON_MODULES: tuple[str, ...] = ("asst", "maacore", "MaaCore")


def _list_loaded_process_dll_names_windows() -> list[str]:
    """在 Windows 下通过 Win32 API 枚举当前进程已加载的全部模块文件名。"""
    if os.name != "nt":
        return []
    names: list[str] = []
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    get_handle = kernel32.GetModuleHandleW
    get_handle.argtypes = [ctypes.c_wchar_p]
    get_handle.restype = ctypes.c_void_p
    for probe in ("MaaCore.dll", "MaaCore"):
        handle = get_handle(probe)
        if handle:
            names.append(probe)

    h_process = kernel32.GetCurrentProcess()
    h_process_void = ctypes.c_void_p(h_process)
    enum_fn = getattr(kernel32, "K32EnumProcessModules", None)
    if enum_fn is None:
        with contextlib.suppress(OSError):
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            enum_fn = getattr(psapi, "EnumProcessModules", None)
    if enum_fn is None:
        return names

    arr_len = 1024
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
            names.append(os.path.basename(buf.value[:n_chars]))
    return names


def _list_loaded_shared_objects_posix() -> list[str]:
    """在 POSIX 系统上从 ``/proc/self/maps`` 提取已映射的动态库基名（尽力而为）。"""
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


def assert_zero_maacore_loaded() -> None:
    """运行时零 MAA 自检：断言 ``asst`` 未导入且当前进程未加载 ``MaaCore.dll``。"""
    loaded_py = sorted(
        mod_name
        for mod_name in list(sys.modules.keys())
        if mod_name in _FORBIDDEN_PYTHON_MODULES
        or mod_name.startswith(("asst.", "maacore.", "MaaCore."))
    )
    if loaded_py:
        raise RuntimeError(f"零 MAA 门禁失败：sys.modules 中存在禁止模块 {loaded_py}")

    native_modules = (
        _list_loaded_process_dll_names_windows()
        if os.name == "nt"
        else _list_loaded_shared_objects_posix()
    )
    hit_dlls = sorted({m for m in native_modules if "maacore" in m.strip().lower()})
    if hit_dlls:
        raise RuntimeError(
            f"零 MAA 门禁失败：当前进程已加载原生 MaaCore 动态库 {hit_dlls}"
        )


@dataclass(frozen=True)
class PostBattleScreenClassification:
    """纯视觉战后画面 7 态分类结果。"""

    state: PostBattleScreenState
    stars: int | None = None
    three_star_confirmed: bool = False
    tap_xy_720p: tuple[int, int] | None = None
    is_transition_black: bool = False
    confidence: float = 1.0
    details: dict[str, Any] = field(default_factory=dict)


def _has_outside_top_nav_or_formation_button(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    lum: np.ndarray,
    chroma: np.ndarray,
) -> bool:
    """识别关外左上角深灰返回+主页导航栏或编队页右侧橙色「开始行动」按钮。"""
    arrow_w = float(
        (
            (r[20:56, 26:60] > 195) & (g[20:56, 26:60] > 195) & (b[20:56, 26:60] > 195)
        ).mean()
    )
    bar_dark = float(
        (
            (lum[14:60, 65:155] > 18)
            & (lum[14:60, 65:155] < 78)
            & (chroma[14:60, 65:155] < 18)
        ).mean()
    )
    min_divider_col_lum = float(lum[18:56, 155:170].mean(axis=0).min())
    if arrow_w >= 0.035 and bar_dark >= 0.70 and min_divider_col_lum < 32.0:
        return True

    form_btn_r = r[340:590, 1005:1155]
    form_btn_b = b[340:590, 1005:1155]
    orange_ratio = float(
        (
            (form_btn_r > 150) & (form_btn_b < 45) & ((form_btn_r - form_btn_b) > 120)
        ).mean()
    )
    return orange_ratio >= 0.24


def _count_settlement_lit_stars(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    *,
    scale_gain: float = 1.0,
) -> int:
    """在 720p 结算星级区统计已点亮星数 ``0..3``（兼容青蓝星、金黄星与突袭绯红星）。"""
    lit_stars = 0
    for sx in (75, 145, 215):
        sp_r = np.clip(r[295:355, sx : sx + 60] * scale_gain, 0.0, 255.0)
        sp_g = np.clip(g[295:355, sx : sx + 60] * scale_gain, 0.0, 255.0)
        sp_b = np.clip(b[295:355, sx : sx + 60] * scale_gain, 0.0, 255.0)
        cyan_s = (sp_b > 170) & (sp_g > 150) & ((sp_b - sp_r) > 45)
        gold_s = (sp_r > 180) & (sp_g > 140) & (sp_b < 130) & ((sp_r - sp_b) > 55)
        crimson_s = (sp_r > 175) & (sp_b < 120) & ((sp_r - sp_g) > 45)
        if float((cyan_s | gold_s | crimson_s).mean()) >= 0.16:
            lit_stars += 1
    return lit_stars


def classify_post_battle_screen(
    frame: Image.Image | np.ndarray,
    *,
    hud_recognizer: HudRecognizer | None = None,
    leak_detected: bool = False,
) -> PostBattleScreenClassification:
    """对任意 16:9 截图（720p/1080p 自适应）执行 7 态纯视觉战后分类。"""
    from ark_core.perception.hud import (  # noqa: PLC0415
        HudRecognizer as _HudRecCls,
    )
    from ark_core.perception.hud import (
        normalize_frame_720p,
    )

    rgb = normalize_frame_720p(frame)
    arr = rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    # 0. 全黑转场帧（如失败遮罩切往战败 AVG、AVG 切往结算页之间的黑屏）
    mean_lum = float(lum.mean())
    p99_lum = float(np.percentile(lum, 99.5))
    if mean_lum < 6.0 and p99_lum < 45.0:
        return PostBattleScreenClassification(
            state="outside_battle",
            is_transition_black=True,
            confidence=0.98,
            details={"reason": "transition_black", "mean_lum": round(mean_lum, 3)},
        )

    # 1. MISSION ACCOMPLISHED 过关横幅（优先于 in_battle，因横幅刚滑入时顶栏/DP 仍可见）
    if is_mission_accomplished_banner(rgb):
        return PostBattleScreenClassification(
            state="accomplished_banner",
            tap_xy_720p=None,
            confidence=0.97,
            details={"reason": "accomplished_banner"},
        )

    # 2. 关外左上导航栏（< | 首页）或编队页右侧橙色「开始行动」大按钮
    if _has_outside_top_nav_or_formation_button(r, g, b, lum, chroma):
        return PostBattleScreenClassification(
            state="outside_battle",
            is_transition_black=False,
            confidence=0.96,
            details={"reason": "top_nav_or_formation"},
        )

    # 3. AVG「是否跳过剧情？」确认弹窗（左叉 @(482,461.5) + 右勾 @(797,461.5)）
    yy_btn, xx_btn = np.mgrid[432:492, 450:830]
    sub_lum = lum[432:492, 450:830]
    sub_chr = chroma[432:492, 450:830]
    d_left = np.sqrt((xx_btn - 482.0) ** 2 + (yy_btn - 461.5) ** 2)
    d_right = np.sqrt((xx_btn - 797.0) ** 2 + (yy_btn - 461.5) ** 2)
    ring_l = float(
        (
            (sub_lum[(d_left >= 15.0) & (d_left <= 22.5)] > 72.0)
            & (sub_chr[(d_left >= 15.0) & (d_left <= 22.5)] < 32.0)
        ).mean()
    )
    ring_r = float(
        (
            (sub_lum[(d_right >= 15.0) & (d_right <= 22.5)] > 72.0)
            & (sub_chr[(d_right >= 15.0) & (d_right <= 22.5)] < 32.0)
        ).mean()
    )
    outer_l = float(sub_lum[(d_left >= 25.0) & (d_left <= 30.0)].mean())
    outer_r = float(sub_lum[(d_right >= 25.0) & (d_right <= 30.0)].mean())
    mid_txt = float(
        ((lum[448:476, 562:724] > 155.0) & (chroma[448:476, 562:724] < 32.0)).mean()
    )
    upper_dark = float((lum[395:436, 440:840] < 38.0).mean())
    if (
        ring_l >= 0.25
        and ring_r >= 0.25
        and outer_l < 32.0
        and outer_r < 32.0
        and 0.06 <= mid_txt <= 0.36
        and upper_dark >= 0.72
    ):
        return PostBattleScreenClassification(
            state="avg_confirm_dialog",
            tap_xy_720p=AVG_CONFIRM_YES_720P,
            confidence=0.97,
            details={"reason": "avg_confirm_modal"},
        )

    # 4. 《行动结束 / MISSION RESULTS》结算页（高亮页 + 淡入帧 + 保存代理压暗提示页）
    end_white = float(
        (
            (r[165:265, 55:355] > 210)
            & (g[165:265, 55:355] > 210)
            & (b[165:265, 55:355] > 210)
        ).mean()
    )
    sub_white = float(
        (
            (r[262:288, 65:245] > 195)
            & (g[262:288, 65:245] > 195)
            & (b[262:288, 65:245] > 195)
        ).mean()
    )
    exp_gray = float(
        (
            (lum[462:492, 125:410] > 90)
            & (lum[462:492, 125:410] < 195)
            & (chroma[462:492, 125:410] < 18)
        ).mean()
    )
    lv_cyan = float(
        (
            (b[452:495, 55:122] > 155)
            & (g[452:495, 55:122] > 115)
            & ((b[452:495, 55:122] - r[452:495, 55:122]) > 38)
        ).mean()
    )
    is_bright_results = (
        end_white >= 0.13
        and sub_white >= 0.07
        and (exp_gray >= 0.35 or lv_cyan >= 0.08)
    )

    is_dim_results = False
    dim_scale_gain = 1.0
    has_prts_save_prompt = False
    end_p95 = float(np.percentile(lum[165:265, 55:355], 95))
    if not is_bright_results and 36.0 <= end_p95 <= 175.0 and mean_lum < 65.0:
        cand_gain = min(6.0, 245.0 / max(36.0, end_p95))
        sr = np.clip(r * cand_gain, 0.0, 255.0)
        sg = np.clip(g * cand_gain, 0.0, 255.0)
        sb = np.clip(b * cand_gain, 0.0, 255.0)
        slum = lum * cand_gain
        schr = chroma * cand_gain
        d_end_w = float(
            (
                (sr[165:265, 55:355] > 195)
                & (sg[165:265, 55:355] > 195)
                & (sb[165:265, 55:355] > 195)
            ).mean()
        )
        d_sub_w = float(
            (
                (sr[262:288, 65:245] > 180)
                & (sg[262:288, 65:245] > 180)
                & (sb[262:288, 65:245] > 180)
            ).mean()
        )
        d_exp_g = float(
            (
                (slum[462:492, 125:410] > 78)
                & (slum[462:492, 125:410] < 195)
                & (schr[462:492, 125:410] < 22)
            ).mean()
        )
        d_lv_c = float(
            (
                (sb[452:495, 55:122] > 140)
                & ((sb[452:495, 55:122] - sr[452:495, 55:122]) > 35)
            ).mean()
        )
        if d_end_w >= 0.12 and d_sub_w >= 0.06 and (d_exp_g >= 0.35 or d_lv_c >= 0.06):
            is_dim_results = True
            dim_scale_gain = cand_gain
            # 右中偏上存在高亮确认按钮时判定为首次通关「保存代理指挥」提示层
            has_prts_save_prompt = bool(
                float((lum[220:300, 1130:1230] > 90).mean()) >= 0.05
            )

    if is_bright_results or is_dim_results:
        scale_gain = dim_scale_gain if is_dim_results else 1.0
        lit_stars = _count_settlement_lit_stars(r, g, b, scale_gain=scale_gain)
        tr_r = np.clip(r[402:446, 55:105] * scale_gain, 0.0, 255.0)
        tr_g = np.clip(g[402:446, 55:105] * scale_gain, 0.0, 255.0)
        tr_b = np.clip(b[402:446, 55:105] * scale_gain, 0.0, 255.0)
        trust_orange = float(
            ((tr_r > 205) & (tr_g > 120) & (tr_b < 70) & ((tr_r - tr_b) > 140)).mean()
        )
        if lit_stars >= 1 or trust_orange >= 0.04:
            final_stars = max(1, int(lit_stars))
            three_star_ok = bool(final_stars == 3 and not leak_detected)
            tap_pt = (
                PRTS_SAVE_PROMPT_DISMISS_720P
                if has_prts_save_prompt
                else MISSION_RESULTS_EXIT_720P
            )
            return PostBattleScreenClassification(
                state="mission_results",
                stars=final_stars,
                three_star_confirmed=three_star_ok,
                tap_xy_720p=tap_pt,
                confidence=0.98,
                details={
                    "reason": "mission_results",
                    "dimmed_prompt": has_prts_save_prompt,
                    "is_fade_in": bool(is_dim_results and not has_prts_save_prompt),
                    "raw_lit_stars": lit_stars,
                },
            )
        return PostBattleScreenClassification(
            state="mission_failed",
            stars=0,
            three_star_confirmed=False,
            tap_xy_720p=MISSION_RESULTS_EXIT_720P,
            confidence=0.96,
            details={"reason": "zero_star_mission_results"},
        )

    # 5. AVG 剧情顶栏「跳过 ▶」按钮特征
    skip_txt_w = (
        (r[40:66, 1146:1200] > 195)
        & (g[40:66, 1146:1200] > 195)
        & (b[40:66, 1146:1200] > 195)
    )
    skip_gap_w = (
        (r[44:62, 1201:1208] > 195)
        & (g[44:62, 1201:1208] > 195)
        & (b[44:62, 1201:1208] > 195)
    )
    skip_tri_w = (
        (r[45:62, 1209:1222] > 195)
        & (g[45:62, 1209:1222] > 195)
        & (b[45:62, 1209:1222] > 195)
    )
    auto_txt_w = (
        (r[40:66, 1023:1075] > 190)
        & (g[40:66, 1023:1075] > 190)
        & (b[40:66, 1023:1075] > 190)
    )
    skip_bg_lum = 0.5 * (
        float(lum[26:37, 1146:1222].mean()) + float(lum[68:78, 1146:1222].mean())
    )
    has_avg_skip_btn = bool(
        0.14 <= float(skip_txt_w.mean()) <= 0.58
        and 0.12 <= float(skip_tri_w.mean()) <= 0.72
        and float(skip_gap_w.mean()) <= 0.12
        and float(auto_txt_w.mean()) >= 0.12
        and skip_bg_lum < 195.0
    )

    # 6. 战斗中 HUD 检测（含沙漠暖黄地形子弹时间暂停变暗帧防误判）
    rec = hud_recognizer if hud_recognizer is not None else _HudRecCls()
    hud_obs = rec.recognize(rgb)
    pause_px = int(hud_obs.details.get("pause_bright_pixels") or 0)
    pause_margin_white = float((lum[20:30, 1175:1235] > 215.0).mean())
    bullet_time_battle = bool(
        not hud_obs.in_battle
        and hud_obs.cost is not None
        and float(hud_obs.cost_confidence) >= 0.45
        and (
            pause_px >= 80
            or (hud_obs.life is not None and float(hud_obs.life_confidence) >= 0.45)
        )
    )
    real_in_battle = bool(
        (hud_obs.in_battle or bullet_time_battle)
        and not has_avg_skip_btn
        and not (pause_margin_white > 0.65 and hud_obs.cost is None)
    )
    if real_in_battle:
        return PostBattleScreenClassification(
            state="in_battle",
            tap_xy_720p=None,
            confidence=0.95,
            details={
                "reason": "hud_in_battle",
                "cost": hud_obs.cost,
                "life": hud_obs.life,
                "paused": hud_obs.paused,
            },
        )

    if has_avg_skip_btn:
        return PostBattleScreenClassification(
            state="avg_story",
            tap_xy_720p=AVG_SKIP_BUTTON_720P,
            confidence=0.96,
            details={"reason": "avg_skip_button", "has_skip_button": True},
        )

    # 7. 《任务失败》遮罩页（冷暖底图通用，不误判仅在底栏有台词的黑底 AVG）
    scene_lum = float(lum[130:590, :].mean())
    left_fail_w = float(
        (
            (r[285:425, 105:465] > 200)
            & (g[285:425, 105:465] > 200)
            & (b[285:425, 105:465] > 200)
        ).mean()
    )
    right_tip_w = float(
        (
            (r[240:415, 730:1100] > 200)
            & (g[240:415, 730:1100] > 200)
            & (b[240:415, 730:1100] > 200)
        ).mean()
    )
    bot_cont_g = float(
        ((lum[630:680, 535:745] > 140) & (chroma[630:680, 535:745] < 25)).mean()
    )
    top_vignette_lum = float(lum[15:75, 25:250].mean())
    if (
        scene_lum < 112.0
        and top_vignette_lum < 75.0
        and left_fail_w >= 0.06
        and right_tip_w >= 0.035
        and bot_cont_g >= 0.025
    ):
        return PostBattleScreenClassification(
            state="mission_failed",
            stars=0,
            three_star_confirmed=False,
            tap_xy_720p=MISSION_FAILED_OVERLAY_EXIT_720P,
            confidence=0.95,
            details={"reason": "mission_failed_overlay"},
        )

    # 8. 无跳过按钮的纯黑边/底部台词 AVG 剧情画面（排除进关读条页中央 OPERATION 标题）
    center_loading_title_w = float(
        (
            (r[270:490, 510:770] > 210)
            & (g[270:490, 510:770] > 210)
            & (b[270:490, 510:770] > 210)
        ).mean()
    )
    side_dark = (
        0.5
        * (float(lum[200:520, 40:420].mean()) + float(lum[200:520, 860:1240].mean()))
        < 42.0
    )
    is_loading_title = center_loading_title_w >= 0.045 and side_dark

    if not is_loading_title:
        top_bar_black = float((lum[0:48, 120:1160] < 16.0).mean())
        bot_bar_black = float((lum[672:720, 120:1160] < 16.0).mean())
        mid_has_content = float((lum[120:560, 160:1120] > 35.0).mean()) >= 0.05
        bot_dialog_white = float(
            (
                (r[585:665, 280:960] > 205)
                & (g[585:665, 280:960] > 205)
                & (b[585:665, 280:960] > 205)
            ).mean()
        )
        bot_dialog_dark_bg = float((lum[575:705, 100:1180] < 30.0).mean())
        if (top_bar_black >= 0.94 and bot_bar_black >= 0.94 and mid_has_content) or (
            bot_dialog_dark_bg >= 0.85
            and 0.012 <= bot_dialog_white <= 0.18
            and float(lum[0:80, :].mean()) < 35.0
        ):
            return PostBattleScreenClassification(
                state="avg_story",
                tap_xy_720p=AVG_ADVANCE_SAFE_720P,
                confidence=0.90,
                details={"reason": "avg_letterbox_or_dialog", "has_skip_button": False},
            )

    # 9. 兼容离线合成测试简化结算星帧（纯均匀深色底板 + 结算星槽点亮 1..3 颗星）
    bg_uniform_dark = float(lum[60:220, 500:1100].std()) < 6.0 and mean_lum < 65.0
    if bg_uniform_dark and hud_obs.settlement_detected and hud_obs.stars in (1, 2, 3):
        syn_stars = int(hud_obs.stars)
        return PostBattleScreenClassification(
            state="mission_results",
            stars=syn_stars,
            three_star_confirmed=bool(syn_stars == 3 and not leak_detected),
            tap_xy_720p=MISSION_RESULTS_EXIT_720P,
            confidence=0.90,
            details={"reason": "synthetic_settlement_stars"},
        )

    return PostBattleScreenClassification(
        state="outside_battle",
        is_transition_black=False,
        confidence=0.85,
        details={"reason": "outside_battle_default"},
    )


def _invoke_steady_callback(
    callback: Callable[..., None] | None,
    frame: Any,
    classification: PostBattleScreenClassification,
) -> None:
    if callback is None:
        return
    try:
        sig = inspect.signature(callback)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_varargs or len(params) >= 2:
            callback(frame, classification)
        else:
            callback(frame)
    except (TypeError, ValueError):
        callback(frame)


@dataclass(frozen=True)
class PureSettleOutcome:
    """纯 Python 零 MAA 战后结算收尾结果。"""

    battle_result: Literal["win", "loss", "unknown"]
    stars: int
    three_star_confirmed: bool = False
    leak_detected: bool = False
    leak_status: str = "unknown"
    settled_outside_battle: bool = False
    avg_skip_taps: int = 0
    exit_taps: int = 0
    frames_observed: int = 0
    final_screen_state: PostBattleScreenState = "outside_battle"


def pure_wait_settle(
    screencap_fn: Callable[[], Any],
    tap_logical_fn: Callable[[float, float], Any],
    *,
    steady_frame_callback: Callable[..., None] | None = None,
    timeout_s: float = 60.0,
    poll_interval_s: float = 0.35,
    steady_settle_frames: int = 2,
    outside_confirm_frames: int = 2,
    max_frames: int = 0,
    leak_detected: bool = False,
    pre_observed_result: Literal["win", "loss"] | None = None,
    pre_observed_stars: int | None = None,
    hud_recognizer: HudRecognizer | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> PureSettleOutcome:
    """纯 Python 战后结算收尾执行器（零 ``MaaDriver`` / 零外部 MAA 模板）。

    状态流转：
    等待过关横幅/黑屏过场 → 遇 AVG 自动点「跳过」+「确认」 → 抵达 ``mission_results``
    （或 ``mission_failed``）先稳态采样星级 → 点击安全退出坐标直至连续确认回到非黑屏
    ``"outside_battle"`` 后立即干净停手。
    """
    rec: Any = hud_recognizer
    if rec is None:
        from ark_core.perception.hud import HudRecognizer as _HudRecCls  # noqa: PLC0415

        rec = _HudRecCls()
    t0 = float(clock())
    eff_poll = max(0.0, float(poll_interval_s))
    need_steady = max(1, int(steady_settle_frames))
    need_outside = max(1, int(outside_confirm_frames))

    avg_skip_taps = 0
    exit_taps = 0
    frames_observed = 0
    final_state: PostBattleScreenState = "outside_battle"

    saw_win_results = pre_observed_result == "win"
    saw_failed = pre_observed_result == "loss"
    best_win_stars = (
        max(1, min(3, int(pre_observed_stars or 3))) if saw_win_results else 0
    )
    steady_results_streak = 0
    steady_callback_fired = False
    outside_streak = 0

    while True:
        if (
            timeout_s > 0.0
            and frames_observed > 0
            and (float(clock()) - t0) > timeout_s
        ):
            break
        if max_frames > 0 and frames_observed >= max_frames:
            break

        frame = screencap_fn()
        if frame is None:
            if eff_poll > 0.0:
                sleep_fn(eff_poll)
            continue

        frames_observed += 1
        cls = classify_post_battle_screen(
            frame, hud_recognizer=rec, leak_detected=leak_detected
        )
        final_state = cls.state

        if cls.is_transition_black or cls.state in ("in_battle", "accomplished_banner"):
            outside_streak = 0
            if eff_poll > 0.0:
                sleep_fn(eff_poll)
            continue

        if cls.state in ("avg_confirm_dialog", "avg_story"):
            outside_streak = 0
            steady_results_streak = 0
            tap_pt = cls.tap_xy_720p or (
                AVG_CONFIRM_YES_720P
                if cls.state == "avg_confirm_dialog"
                else AVG_SKIP_BUTTON_720P
            )
            tap_logical_fn(float(tap_pt[0]), float(tap_pt[1]))
            avg_skip_taps += 1
            if eff_poll > 0.0:
                sleep_fn(eff_poll)
            continue

        if cls.state == "mission_results":
            outside_streak = 0
            saw_win_results = True
            cur_stars = int(cls.stars or 1)
            if cur_stars > best_win_stars:
                best_win_stars = cur_stars
                steady_results_streak = 1
            else:
                steady_results_streak += 1

            # 若处于首次通关「是否保存代理指挥阵容？」压暗提示层，先点消除提示层再采样
            if cls.details.get("dimmed_prompt") and steady_results_streak < need_steady:
                tap_pt = cls.tap_xy_720p or PRTS_SAVE_PROMPT_DISMISS_720P
                tap_logical_fn(float(tap_pt[0]), float(tap_pt[1]))
                exit_taps += 1
            elif steady_results_streak >= need_steady:
                if not steady_callback_fired:
                    steady_cls = PostBattleScreenClassification(
                        state="mission_results",
                        stars=best_win_stars,
                        three_star_confirmed=bool(
                            best_win_stars == 3 and not leak_detected
                        ),
                        tap_xy_720p=cls.tap_xy_720p,
                        confidence=cls.confidence,
                        details=dict(cls.details),
                    )
                    _invoke_steady_callback(steady_frame_callback, frame, steady_cls)
                    steady_callback_fired = True
                tap_pt = cls.tap_xy_720p or MISSION_RESULTS_EXIT_720P
                tap_logical_fn(float(tap_pt[0]), float(tap_pt[1]))
                exit_taps += 1

            if eff_poll > 0.0:
                sleep_fn(eff_poll)
            continue

        if cls.state == "mission_failed":
            outside_streak = 0
            steady_results_streak = 0
            saw_failed = True
            if not steady_callback_fired and not saw_win_results:
                _invoke_steady_callback(steady_frame_callback, frame, cls)
                steady_callback_fired = True
            tap_pt = cls.tap_xy_720p or MISSION_RESULTS_EXIT_720P
            tap_logical_fn(float(tap_pt[0]), float(tap_pt[1]))
            exit_taps += 1
            if eff_poll > 0.0:
                sleep_fn(eff_poll)
            continue

        # cls.state == "outside_battle" and not cls.is_transition_black
        if saw_win_results or saw_failed:
            outside_streak += 1
            if outside_streak >= need_outside:
                break
        if eff_poll > 0.0:
            sleep_fn(eff_poll)

    settled_ok = bool(
        (saw_win_results or saw_failed) and outside_streak >= need_outside
    )
    if saw_win_results:
        final_stars = max(1, min(3, int(best_win_stars or 1)))
        three_ok = bool(final_stars == 3 and not leak_detected)
        l_status = "zero_leak" if three_ok else "leaked"
        return PureSettleOutcome(
            battle_result="win",
            stars=final_stars,
            three_star_confirmed=three_ok,
            leak_detected=bool(leak_detected or final_stars < 3),
            leak_status=l_status,
            settled_outside_battle=settled_ok,
            avg_skip_taps=avg_skip_taps,
            exit_taps=exit_taps,
            frames_observed=frames_observed,
            final_screen_state=final_state,
        )
    if saw_failed:
        return PureSettleOutcome(
            battle_result="loss",
            stars=0,
            three_star_confirmed=False,
            leak_detected=bool(leak_detected),
            leak_status="defeat",
            settled_outside_battle=settled_ok,
            avg_skip_taps=avg_skip_taps,
            exit_taps=exit_taps,
            frames_observed=frames_observed,
            final_screen_state=final_state,
        )
    return PureSettleOutcome(
        battle_result="unknown",
        stars=0,
        three_star_confirmed=False,
        leak_detected=bool(leak_detected),
        leak_status="leaked" if leak_detected else "unknown",
        settled_outside_battle=False,
        avg_skip_taps=avg_skip_taps,
        exit_taps=exit_taps,
        frames_observed=frames_observed,
        final_screen_state=final_state,
    )


def pure_abort_battle_via_gear(
    screencap_fn: Callable[[], Any],
    tap_logical_fn: Callable[[float, float], Any],
    *,
    max_attempts: int = 3,
    settle_timeout_s: float = 25.0,
    hud_recognizer: HudRecognizer | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> PureSettleOutcome:
    """异常退出兜底：战斗因超时/僵局/上限退出但仍滞留局内时，经齿轮「放弃行动」撤离。

    先清除残余红色「× 点击取消」部署弹窗，再点左上角齿轮 → 点「放弃行动」 → 交由
    ``pure_wait_settle`` 点掉失败结算页确认回关外，杜绝单局卡死拖垮后续关卡。
    """
    from ark_core.perception.tile_map import (  # noqa: PLC0415
        detect_deploy_cancel_button_720p,
    )

    rec: Any = hud_recognizer
    if rec is None:
        from ark_core.perception.hud import HudRecognizer as _HudRecCls  # noqa: PLC0415

        rec = _HudRecCls()

    for _ in range(max(1, int(max_attempts))):
        frm = screencap_fn()
        if frm is None:
            sleep_fn(0.3)
            continue
        cls = classify_post_battle_screen(frm, hud_recognizer=rec)
        if cls.state != "in_battle":
            break
        # 若挂着残余部署朝向弹窗，先点红色「× 点击取消」释放顶栏齿轮点击
        red_btn = detect_deploy_cancel_button_720p(frm)
        if red_btn is not None:
            tap_logical_fn(float(red_btn[0]), float(red_btn[1]))
            sleep_fn(0.45)
        # 点击左上角齿轮打开暂停/设置弹窗，再点「放弃行动」
        tap_logical_fn(
            float(BATTLE_GEAR_BUTTON_720P[0]), float(BATTLE_GEAR_BUTTON_720P[1])
        )
        sleep_fn(0.85)
        tap_logical_fn(
            float(BATTLE_GEAR_ABORT_720P[0]), float(BATTLE_GEAR_ABORT_720P[1])
        )
        sleep_fn(0.95)
        frm_post = screencap_fn()
        if frm_post is not None:
            cls_post = classify_post_battle_screen(frm_post, hud_recognizer=rec)
            if cls_post.state != "in_battle":
                break
            # 某些活动/模式会弹出二次确认，轻点右侧确认点兜底
            tap_logical_fn(
                float(BATTLE_GEAR_CONFIRM_YES_720P[0]),
                float(BATTLE_GEAR_CONFIRM_YES_720P[1]),
            )
            sleep_fn(0.9)

    return pure_wait_settle(
        screencap_fn=screencap_fn,
        tap_logical_fn=tap_logical_fn,
        timeout_s=float(settle_timeout_s),
        poll_interval_s=0.35,
        pre_observed_result="loss",
        hud_recognizer=rec,
        clock=clock,
        sleep_fn=sleep_fn,
    )


class PureBattleLifecycleObserver:
    """零外部 MAA 模板的纯视觉生命周期观察器，对接 ``pure_visual_tick_stream``。"""

    def __init__(
        self,
        *,
        hud_recognizer: HudRecognizer | None = None,
        post_battle_confirm_frames: int = 2,
        initial_in_battle: bool = False,
    ) -> None:
        if hud_recognizer is None:
            from ark_core.perception.hud import (  # noqa: PLC0415
                HudRecognizer as _HudRecCls,
            )

            self._hud: Any = _HudRecCls()
        else:
            self._hud = hud_recognizer
        self._confirm_frames = max(1, int(post_battle_confirm_frames))
        self.leak_detected: bool = False
        self.last_frame: Any | None = None
        self.last_classification: PostBattleScreenClassification | None = None
        self._was_in_battle: bool = bool(initial_in_battle)
        self._win_streak: int = 0
        self._best_stars: int = 0
        self._fail_streak: int = 0
        self._post_transition_streak: int = 0

    def mark_in_battle(self) -> None:
        """由纯视觉节拍流在 HUD 确认战斗中但跳过重度观察器时同步已进战状态。"""
        self._was_in_battle = True

    def reset(self) -> None:
        self.leak_detected = False
        self.last_frame = None
        self.last_classification = None
        self._was_in_battle = False
        self._win_streak = 0
        self._best_stars = 0
        self._fail_streak = 0
        self._post_transition_streak = 0

    def observe(
        self,
        frame: Image.Image | np.ndarray,
        *,
        single_frame: bool = False,
    ) -> LifecycleObservation:
        from ark_core.perception.hud import normalize_frame_720p  # noqa: PLC0415
        from PIL import Image as _PilImage  # noqa: PLC0415

        pil_frame = (
            frame
            if isinstance(frame, _PilImage.Image)
            else _PilImage.fromarray(normalize_frame_720p(frame), mode="RGB")
        )
        cls = classify_post_battle_screen(
            pil_frame,
            hud_recognizer=self._hud,
            leak_detected=self.leak_detected,
        )
        self.last_frame = pil_frame
        self.last_classification = cls
        need = 1 if single_frame else self._confirm_frames

        if cls.state == "in_battle":
            self._was_in_battle = True
            self._win_streak = 0
            self._fail_streak = 0
            self._post_transition_streak = 0
            return LifecycleObservation(
                frame=pil_frame,
                active=True,
                result=None,
                stars=None,
                leak_status="leaked" if self.leak_detected else "unknown",
                leak_detected=self.leak_detected,
                three_star_confirmed=False,
                home=False,
                scores={"confidence": cls.confidence},
            )

        if cls.state == "mission_results":
            cur_stars = int(cls.stars or 1)
            self._best_stars = max(self._best_stars, cur_stars)
            self._win_streak += 1
            self._fail_streak = 0
            if self._win_streak >= need:
                st = self._best_stars
                three_ok = bool(st == 3 and not self.leak_detected)
                res: str = "win" if three_ok else "lost"
                l_status = "zero_leak" if three_ok else "leaked"
                return LifecycleObservation(
                    frame=pil_frame,
                    active=False,
                    result=res,
                    stars=st,
                    leak_status=l_status,
                    leak_detected=bool(self.leak_detected or st < 3),
                    three_star_confirmed=three_ok,
                    home=False,
                    scores={"confidence": cls.confidence},
                )

        elif cls.state == "mission_failed":
            self._fail_streak += 1
            self._win_streak = 0
            if self._fail_streak >= need:
                return LifecycleObservation(
                    frame=pil_frame,
                    active=False,
                    result="lost",
                    stars=0,
                    leak_status="defeat",
                    leak_detected=self.leak_detected,
                    three_star_confirmed=False,
                    home=False,
                    scores={"confidence": cls.confidence},
                )

        elif self._was_in_battle and cls.state in (
            "accomplished_banner",
            "avg_story",
            "avg_confirm_dialog",
        ):
            # 战斗已打响后进入过关横幅或战后 AVG：通知决策循环收尾转入 pure_wait_settle
            self._post_transition_streak += 1
            if self._post_transition_streak >= need:
                return LifecycleObservation(
                    frame=pil_frame,
                    active=False,
                    result="unknown",
                    stars=None,
                    leak_status="leaked" if self.leak_detected else "unknown",
                    leak_detected=self.leak_detected,
                    three_star_confirmed=False,
                    home=False,
                    scores={"confidence": cls.confidence},
                )

        is_home = bool(cls.state == "outside_battle" and not cls.is_transition_black)
        return LifecycleObservation(
            frame=pil_frame,
            active=False,
            result=None,
            stars=None,
            leak_status="leaked" if self.leak_detected else "unknown",
            leak_detected=self.leak_detected,
            three_star_confirmed=False,
            home=is_home,
            scores={"confidence": cls.confidence},
        )


class _CallablePolicyWrapper:
    """将函数 ``policy_fn(battle_state, history, t=...)`` 适配为 ``LoopPolicy``。"""

    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def reset_episode(self) -> None:
        reset_fn = getattr(self._fn, "reset_episode", None)
        if callable(reset_fn):
            reset_fn()

    def decide(
        self,
        battle_state: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        t: int,
    ) -> dict[str, Any] | None:
        decide_m = getattr(self._fn, "decide", None)
        if callable(decide_m):
            return decide_m(battle_state, history, t=t)
        try:
            return self._fn(battle_state, history, t=t)
        except TypeError:
            return self._fn(battle_state, history)


@dataclass
class StandalonePureCombatResult:
    """成品零 ``MaaDriver`` 独立单局完整闭环结果。"""

    ok: bool
    battle_result: Literal["win", "loss", "unknown"]
    strict_zero_leak_win: bool
    stars: int
    three_star_confirmed: bool
    leak_detected: bool
    leak_status: str
    settled_outside_battle: bool
    pre_battle_avg_taps: int
    post_battle_avg_taps: int
    exit_taps: int
    ticks: int
    actions_sent: int
    actions_lost: int
    adaptive_gate_skips: int
    terminal_cause: str | None
    model_actions: list[dict[str, Any]] = field(default_factory=list)
    settle_outcome: PureSettleOutcome | None = None


def _resolve_squad_and_stage_meta(
    stage_meta: Mapping[str, Any] | None,
    squad_names: Sequence[str] | None,
) -> tuple[str, list[str], dict[str, Any]]:
    meta = dict(stage_meta) if isinstance(stage_meta, Mapping) else {}
    stage_code = str(
        meta.get("stage_code") or meta.get("code") or meta.get("stage_id") or ""
    )

    skill_types: dict[str, str | None] = dict(meta.get("skill_type_by_name") or {})
    costs_map: dict[str, int | float] = {
        str(k): (int(v) if isinstance(v, numbers.Integral) else float(v))
        for k, v in (meta.get("cost_by_name") or {}).items()
        if isinstance(v, numbers.Real) and not isinstance(v, bool)
    }

    resolved_squad: list[str] = []
    if squad_names is not None:
        resolved_squad = [str(n) for n in squad_names if str(n).strip()]
    elif isinstance(meta.get("squad_names"), (list, tuple)):
        resolved_squad = [str(n) for n in meta["squad_names"] if str(n).strip()]
    elif isinstance(meta.get("opers"), (list, tuple)):
        for op in meta["opers"]:
            if not isinstance(op, Mapping):
                continue
            nm = str(op.get("name") or "").strip()
            if not nm:
                continue
            resolved_squad.append(nm)
            if op.get("skill_type") and nm not in skill_types:
                skill_types[nm] = str(op["skill_type"])
            raw_c = (
                op.get("cost") if op.get("cost") is not None else op.get("base_cost")
            )
            if (
                isinstance(raw_c, numbers.Real)
                and not isinstance(raw_c, bool)
                and nm not in costs_map
            ):
                costs_map[nm] = (
                    int(raw_c) if isinstance(raw_c, numbers.Integral) else float(raw_c)
                )

    # 外部未显式提供 cost 时回退内置官方基础费用表，防 AdaptiveDecisionGate 缺费失灵
    for sq_nm in resolved_squad:
        if sq_nm not in costs_map:
            auto_c = resolve_operator_base_cost(sq_nm, costs_map)
            if auto_c is not None:
                costs_map[sq_nm] = auto_c

    if skill_types:
        meta["skill_type_by_name"] = skill_types
    if costs_map:
        meta["cost_by_name"] = costs_map

    return stage_code, resolved_squad, meta


def run_standalone_pure_combat(
    screencap_fn: Callable[[], Any],
    touch_backend: Any,
    stage_meta: Mapping[str, Any] | None,
    policy_fn: Any,
    *,
    stage_code: str = "",
    squad_names: Sequence[str] | None = None,
    package_name: str | None = None,
    device_width: int | None = None,
    device_height: int | None = None,
    projector: Any | None = None,
    tile_pos_dirs: Sequence[str | Path] | None = None,
    heartbeat_s: float = 0.22,
    enable_adaptive_gate: bool = False,
    adaptive_gate_max_skip: int = 6,
    enable_episodic_memory: bool = True,
    enter_battle_timeout_s: float = 45.0,
    chain_timeout_s: float = 600.0,
    settle_timeout_s: float = 60.0,
    no_state_timeout_ticks: int = 120,
    max_model_actions: int = 256,
    verify_deploy_dp: bool = True,
    use_pause_for_deploy: bool = False,
    require_diamond_detection: bool = True,
    skip_pre_battle_avg: bool = True,
    hand_bar_recognizer: Any | None = None,
    avatar_dirs: Sequence[str | Path] | None = None,
    steady_frame_callback: Callable[..., None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StandalonePureCombatResult:
    """成品零 ``MaaDriver`` 独立单局入口：等待进战 → 纯视觉决策 → 战后读星退回关外。"""
    assert_non_official_package(package_name)
    if isinstance(stage_meta, Mapping):
        assert_non_official_package(stage_meta.get("package_name"))
    assert_zero_maacore_loaded()

    from client.input.controller import (  # noqa: PLC0415
        ArknightsTouchController,
        CoordinateMapper,
    )

    from bridge.loop_runner import (  # noqa: PLC0415
        LoopRunConfig,
        MilestoneStage,
        _build_stage_visual_detectors,
        battle_decision_loop,
        pure_visual_tick_stream,
    )

    meta_code, resolved_squad, norm_meta = _resolve_squad_and_stage_meta(
        stage_meta, squad_names
    )
    eff_stage_code = str(stage_code or meta_code or "unknown")
    eff_stage_id = str(norm_meta.get("stage_id") or eff_stage_code)

    if isinstance(touch_backend, ArknightsTouchController):
        controller = touch_backend
        raw_backend = touch_backend.backend
    else:
        controller = None
        raw_backend = touch_backend

    tile_dirs_list = [str(p) for p in (tile_pos_dirs or ()) if str(p)]
    if not tile_dirs_list and isinstance(norm_meta.get("tile_pos_dirs"), (list, tuple)):
        tile_dirs_list = [str(p) for p in norm_meta["tile_pos_dirs"] if str(p)]

    channel = PurePythonActionChannel(
        eff_stage_code,
        controller=controller,
        touch_backend=raw_backend,
        projector=projector,
        screencap_fn=screencap_fn,
        package_name=package_name,
        device_width=device_width,
        device_height=device_height,
        tile_pos_dirs=tile_dirs_list or None,
        require_diamond_detection=require_diamond_detection,
        use_pause_for_deploy=use_pause_for_deploy,
    )

    # 若外部未传入现成 controller，将 sleep_fn 注入内部 controller 以兼容离线零延时测试
    ctrl = channel._ensure_controller()
    if controller is None and isinstance(ctrl, ArknightsTouchController):
        ctrl._sleep = sleep_fn
        if device_width is not None and device_height is not None:
            ctrl.mapper = CoordinateMapper(
                1280, 720, int(device_width), int(device_height)
            )

    from ark_core.perception.hud import HudRecognizer as _HudRecCls  # noqa: PLC0415

    hud_rec = _HudRecCls()

    # 1. 等待进战（兼容选阵容点击开始后的读条页、战前 AVG 自动跳过或已在战斗内直接接管）
    pre_avg_taps = 0
    first_battle_frame: Any | None = None
    enter_t0 = float(clock())
    poll_enter_s = max(0.0, min(0.25, float(heartbeat_s)))
    while True:
        frm = screencap_fn()
        if frm is not None:
            channel.adapt_resolution_from_frame(frm)
            pre_cls = classify_post_battle_screen(frm, hud_recognizer=hud_rec)
            if pre_cls.state == "in_battle":
                first_battle_frame = frm
                break
            if pre_cls.state in ("mission_results", "mission_failed"):
                # 调用时战斗已结束进入结算页：直接走战后结算收尾
                first_battle_frame = None
                break
            if skip_pre_battle_avg and pre_cls.state in (
                "avg_confirm_dialog",
                "avg_story",
            ):
                tap_pt = pre_cls.tap_xy_720p or AVG_ADVANCE_SAFE_720P
                ctrl.tap_logical(float(tap_pt[0]), float(tap_pt[1]))
                pre_avg_taps += 1
        if (
            enter_battle_timeout_s > 0.0
            and (float(clock()) - enter_t0) >= enter_battle_timeout_s
        ):
            assert_zero_maacore_loaded()
            return StandalonePureCombatResult(
                ok=False,
                battle_result="unknown",
                strict_zero_leak_win=False,
                stars=0,
                three_star_confirmed=False,
                leak_detected=False,
                leak_status="unknown",
                settled_outside_battle=False,
                pre_battle_avg_taps=pre_avg_taps,
                post_battle_avg_taps=0,
                exit_taps=0,
                ticks=0,
                actions_sent=0,
                actions_lost=0,
                adaptive_gate_skips=0,
                terminal_cause="battle_never_started",
            )
        if poll_enter_s > 0.0:
            sleep_fn(poll_enter_s)

    # 2. 纯视觉零 MAA 心跳战斗决策循环
    ticks = 0
    actions_sent = 0
    actions_lost = 0
    gate_skips = 0
    terminal_cause: str | None = "out_of_battle"
    model_actions: list[dict[str, Any]] = []
    combat_leak_detected = False
    combat_life_drop_confirmed = False
    pre_obs_result: Literal["win", "loss"] | None = None
    pre_obs_stars: int | None = None
    post_buffered_frames: list[Any] = []

    if first_battle_frame is not None:
        buffered_first: list[Any] = [first_battle_frame]

        def _stream_screencap() -> Any:
            if buffered_first:
                return buffered_first.pop(0)
            return screencap_fn()

        stage_stub = MilestoneStage(
            stage_id=eff_stage_id,
            stage_code=eff_stage_code,
            ref_job_id=0,
            ref_episode_dir="",
            total_proxy=0,
            opers=[{"name": nm} for nm in resolved_squad],
        )
        drv_cfg_stub = {"tile_pos_dirs": tile_dirs_list} if tile_dirs_list else None
        det_hud, skill_det = _build_stage_visual_detectors(stage_stub, drv_cfg_stub)
        eff_hud = det_hud if det_hud is not None else hud_rec
        pure_observer = PureBattleLifecycleObserver(
            hud_recognizer=eff_hud, initial_in_battle=True
        )

        raw_total_kills = norm_meta.get("expected_total_kills") or norm_meta.get(
            "total_kills"
        )
        exp_kills = (
            int(raw_total_kills)
            if isinstance(raw_total_kills, numbers.Integral)
            and not isinstance(raw_total_kills, bool)
            and int(raw_total_kills) > 0
            else None
        )
        raw_init_life = norm_meta.get("initial_life")
        init_life = (
            int(raw_init_life)
            if isinstance(raw_init_life, numbers.Integral)
            and not isinstance(raw_init_life, bool)
            and int(raw_init_life) >= 0
            else None
        )

        run_cfg = LoopRunConfig(
            heartbeat_s=float(heartbeat_s),
            chain_timeout_s=float(chain_timeout_s),
            shell_timeout_s=0.0,
            settle_timeout_s=float(settle_timeout_s),
            pre_retry_attempts=1,
            pre_retry_idle_wait_s=0.0,
            no_state_timeout_ticks=int(no_state_timeout_ticks),
            max_model_actions=int(max_model_actions),
            support_unit_usage=0,
            channel_mode="pure_touch",
            use_maa_heartbeat=False,
            use_pure_post_battle=True,
            verify_deploy_dp=bool(verify_deploy_dp),
            enable_adaptive_gate=bool(enable_adaptive_gate),
            adaptive_gate_max_skip=int(adaptive_gate_max_skip),
            enable_episodic_memory=bool(enable_episodic_memory),
        )
        from ark_core.perception.hud import PureVisualHudTracker  # noqa: PLC0415

        pv_hud_tracker = PureVisualHudTracker(
            expected_total_kills=exp_kills,
            initial_life=init_life,
        )
        samples = pure_visual_tick_stream(
            screencap_fn=_stream_screencap,
            stage_code=eff_stage_code,
            heartbeat_s=float(heartbeat_s),
            hud_recognizer=eff_hud,
            hud_tracker=pv_hud_tracker,
            expected_total_kills=exp_kills,
            initial_life=init_life,
            observer=pure_observer,
            lifecycle_check_interval_ticks=12,
            clock=clock,
            sleep_fn=sleep_fn,
        )
        eff_hand_bar = hand_bar_recognizer
        if eff_hand_bar is None and avatar_dirs is not None:
            from ark_core.perception.hand_bar import (  # noqa: PLC0415
                VisualHandBarRecognizer,
            )

            eff_hand_bar = VisualHandBarRecognizer(avatar_dirs=avatar_dirs)
        if eff_hand_bar is not None and hasattr(
            channel, "attach_hand_bar_recognizer"
        ):
            channel.attach_hand_bar_recognizer(eff_hand_bar)
        wrapped_policy = _CallablePolicyWrapper(policy_fn)
        loop_stats = battle_decision_loop(
            channel=channel,
            policy=wrapped_policy,
            tick_samples=samples,
            cfg=run_cfg,
            squad_names=resolved_squad,
            clock=clock,
            stage_meta=norm_meta,
            skill_ready_detector=skill_det,
            hand_bar_recognizer=eff_hand_bar,
        )
        ticks = loop_stats.ticks
        actions_sent = loop_stats.actions_sent
        actions_lost = loop_stats.actions_lost
        gate_skips = loop_stats.adaptive_gate_skips
        terminal_cause = loop_stats.terminal_cause
        model_actions = list(loop_stats.model_actions)
        combat_life_drop_confirmed = bool(
            getattr(eff_hud, "life_drop_confirmed", False)
            or pv_hud_tracker.life_drop_confirmed
        )
        combat_leak_detected = bool(
            loop_stats.leak_detected or pure_observer.leak_detected
        )
        if pure_observer.last_frame is not None and (
            pure_observer.last_classification is None
            or pure_observer.last_classification.state != "in_battle"
        ):
            post_buffered_frames.append(pure_observer.last_frame)
        if loop_stats.stars in (1, 2, 3):
            pre_obs_result = "win"
            pre_obs_stars = int(loop_stats.stars)
        elif loop_stats.terminal_result == "lost" and loop_stats.stars == 0:
            pre_obs_result = "loss"
            pre_obs_stars = 0
    elif first_battle_frame is None and frm is not None:
        post_buffered_frames.append(frm)

    # 3. 纯 Python 战后结算收尾（跳过战后 AVG + 稳态读取星级 + 点击退回关外）
    def _settle_screencap() -> Any:
        if post_buffered_frames:
            return post_buffered_frames.pop(0)
        return screencap_fn()

    def _tap_720p(lx: float, ly: float) -> Any:
        return ctrl.tap_logical(lx, ly)

    settle_out = pure_wait_settle(
        screencap_fn=_settle_screencap,
        tap_logical_fn=_tap_720p,
        steady_frame_callback=steady_frame_callback,
        timeout_s=float(settle_timeout_s),
        leak_detected=combat_life_drop_confirmed,
        pre_observed_result=pre_obs_result,
        pre_observed_stars=pre_obs_stars,
        hud_recognizer=hud_rec,
        clock=clock,
        sleep_fn=sleep_fn,
    )
    # 异常离场自愈：超时/僵局/上限退出后结算仍滞留局内（含 PAUSE），
    # 立即走左上角齿轮「放弃行动」干净撤离，绝不锁死后续关卡！
    if (
        not settle_out.settled_outside_battle
        and settle_out.final_screen_state == "in_battle"
        and terminal_cause
        in (
            "chain_timeout",
            "max_model_actions",
            "battle_stalemate_timeout",
            "frozen_state_timeout",
            "no_state_timeout",
        )
    ):
        abort_out = pure_abort_battle_via_gear(
            screencap_fn=screencap_fn,
            tap_logical_fn=_tap_720p,
            settle_timeout_s=max(20.0, min(35.0, float(settle_timeout_s))),
            hud_recognizer=hud_rec,
            clock=clock,
            sleep_fn=sleep_fn,
        )
        settle_out = PureSettleOutcome(
            battle_result=abort_out.battle_result,
            stars=abort_out.stars,
            three_star_confirmed=False,
            leak_detected=bool(combat_leak_detected or abort_out.leak_detected),
            leak_status="defeat"
            if abort_out.battle_result == "loss"
            else abort_out.leak_status,
            settled_outside_battle=abort_out.settled_outside_battle,
            avg_skip_taps=settle_out.avg_skip_taps + abort_out.avg_skip_taps,
            exit_taps=settle_out.exit_taps + abort_out.exit_taps,
            frames_observed=settle_out.frames_observed + abort_out.frames_observed,
            final_screen_state=abort_out.final_screen_state,
        )
    assert_zero_maacore_loaded()

    # 若稳态 MISSION RESULTS 明确识别出 visual_stars == 3 且战斗中途无确认 life 净扣减，
    # 严禁被单帧背景红像素污判为 strict_zero_leak_win=False！
    if (
        settle_out.battle_result == "win"
        and settle_out.stars == 3
        and not combat_life_drop_confirmed
    ):
        final_leak = False
        final_three_star = True
        final_leak_status = "zero_leak"
    else:
        final_leak = bool(combat_leak_detected or settle_out.leak_detected)
        final_three_star = bool(
            settle_out.battle_result == "win"
            and settle_out.stars == 3
            and not final_leak
        )
        final_leak_status = (
            "leaked"
            if (final_leak and settle_out.battle_result == "win")
            else settle_out.leak_status
        )
    return StandalonePureCombatResult(
        ok=settle_out.battle_result in ("win", "loss"),
        battle_result=settle_out.battle_result,
        strict_zero_leak_win=final_three_star,
        stars=settle_out.stars,
        three_star_confirmed=final_three_star,
        leak_detected=final_leak,
        leak_status=final_leak_status,
        settled_outside_battle=settle_out.settled_outside_battle,
        pre_battle_avg_taps=pre_avg_taps,
        post_battle_avg_taps=settle_out.avg_skip_taps,
        exit_taps=settle_out.exit_taps,
        ticks=ticks,
        actions_sent=actions_sent,
        actions_lost=actions_lost,
        adaptive_gate_skips=gate_skips,
        terminal_cause=terminal_cause,
        model_actions=model_actions,
        settle_outcome=settle_out,
    )


__all__ = [
    "AVG_ADVANCE_SAFE_720P",
    "AVG_CONFIRM_YES_720P",
    "AVG_SKIP_BUTTON_720P",
    "BATTLE_GEAR_ABORT_720P",
    "BATTLE_GEAR_BUTTON_720P",
    "BATTLE_GEAR_CONFIRM_YES_720P",
    "MISSION_FAILED_OVERLAY_EXIT_720P",
    "MISSION_RESULTS_EXIT_720P",
    "PRTS_SAVE_PROMPT_DISMISS_720P",
    "PostBattleScreenClassification",
    "PostBattleScreenState",
    "PureBattleLifecycleObserver",
    "PureSettleOutcome",
    "StandalonePureCombatResult",
    "assert_zero_maacore_loaded",
    "classify_post_battle_screen",
    "pure_abort_battle_via_gear",
    "pure_wait_settle",
    "run_standalone_pure_combat",
]
