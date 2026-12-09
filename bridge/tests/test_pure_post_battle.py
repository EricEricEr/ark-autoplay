"""纯 Python 零 MaaCore.dll 战后结算分类器、收尾状态机与独立单局闭环单元测试。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ark_core.perception import BattleCameraModel, HudRoiConfig
from client.input import ArknightsTouchController, CoordinateMapper
from PIL import Image, ImageDraw, ImageFont

from bridge.loop_runner import (
    LoopRunConfig,
    load_loop_config,
    run_standalone_pure_combat,
)
from bridge.pure_post_battle import (
    AVG_ADVANCE_SAFE_720P,
    AVG_CONFIRM_YES_720P,
    AVG_SKIP_BUTTON_720P,
    MISSION_FAILED_OVERLAY_EXIT_720P,
    MISSION_RESULTS_EXIT_720P,
    PureBattleLifecycleObserver,
    PureSettleOutcome,
    assert_zero_maacore_loaded,
    classify_post_battle_screen,
    pure_wait_settle,
)


class _SpyTouchBackend:
    def __init__(self) -> None:
        self.events: list[tuple[str, tuple[int, ...]]] = []

    @property
    def name(self) -> str:
        return "spy_pure_post_battle"

    def is_available(self) -> bool:
        return True

    def touch_down(self, contact: int, x: int, y: int) -> None:
        self.events.append(("down", (contact, x, y)))

    def touch_move(self, contact: int, x: int, y: int) -> None:
        self.events.append(("move", (contact, x, y)))

    def touch_up(self, contact: int) -> None:
        self.events.append(("up", (contact,)))

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        del hold_ms
        self.events.append(("tap", (int(x), int(y))))

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        steps: int = 12,
        hold_end_ms: int = 30,
    ) -> None:
        del duration_ms, steps, hold_end_ms
        self.events.append(("swipe", (int(x1), int(y1), int(x2), int(y2))))

    def key_press(self, android_keycode: int) -> None:
        self.events.append(("key", (int(android_keycode),)))


def _load_font(size: int = 26) -> Any:
    for name in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _make_battle_frame(
    *,
    cost: int = 15,
    life: int = 3,
    desert_bullet_time: bool = False,
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    cfg = HudRoiConfig()
    bg_color = (145, 118, 72) if desert_bullet_time else (42, 46, 54)
    canvas = np.full((720, 1280, 3), bg_color, dtype=np.uint8)

    px, py, pw, ph = cfg.pause_roi
    p_val = 205 if desert_bullet_time else 250
    canvas[py + 6 : py + ph - 6, px + 10 : px + 18] = (p_val, p_val, p_val)
    canvas[py + 6 : py + ph - 6, px + 28 : px + 36] = (p_val, p_val, p_val)

    sx, sy, sw, sh = cfg.speed_roi
    canvas[sy + 6 : sy + sh - 6, sx + 10 : sx + sw - 10] = (220, 130, 20)

    font = _load_font(28)
    for roi, txt in ((cfg.life_roi, str(life)), (cfg.cost_digit_roi, str(cost))):
        rx, ry, rw, rh = roi
        canvas[ry : ry + rh, rx : rx + rw] = (24, 28, 36)
        patch = Image.fromarray(canvas[ry : ry + rh, rx : rx + rw], mode="RGB")
        ImageDraw.Draw(patch).text((8, 6), txt, fill=(248, 250, 255), font=font)
        canvas[ry : ry + rh, rx : rx + rw] = np.asarray(patch, dtype=np.uint8)

    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _make_accomplished_banner_frame(
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    canvas = _make_battle_frame(resolution=(1280, 720)).copy()
    # 720p 下横幅在 y=[240..420] 存在深暗水平带 + 大面积高亮金白文字
    canvas[230:435, :] = (16, 18, 22)
    canvas[295:355, 220:1060] = (245, 245, 248)
    canvas[368:390, 460:820] = (230, 185, 55)
    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _make_avg_story_frame(
    *,
    with_skip_button: bool = True,
    bright_cg: bool = False,
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    canvas = np.full(
        (720, 1280, 3),
        (172, 176, 182) if bright_cg else (10, 12, 16),
        dtype=np.uint8,
    )
    if with_skip_button:
        # 顶栏暗渐变衬底 + 自动 (1023..1075) + 跳过 (1146..1200) + 暗缝 + ▶ (1209..1222)
        canvas[24:80, 990:1245] = (34, 36, 40)
        canvas[44:62, 1030:1068] = (232, 232, 235)
        canvas[44:62, 1152:1192] = (238, 238, 242)
        img = Image.fromarray(canvas, mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.polygon([(1210, 46), (1210, 60), (1221, 53)], fill=(240, 240, 242))
        canvas = np.asarray(img, dtype=np.uint8).copy()
    else:
        # 上下纯黑电影黑边 + 中部剧情画面 + 底部居中台词白字（绝非失败遮罩）
        canvas[0:52, :] = (4, 4, 6)
        canvas[668:720, :] = (4, 4, 6)
        canvas[160:520, 240:1040] = (54, 62, 76)
        canvas[605:635, 420:820] = (235, 235, 238)

    # 底部常见台词行（黑底 AVG 如 2-6）
    canvas[610:628, 360:780] = (232, 232, 236)
    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _make_avg_confirm_dialog_frame(
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), 14, dtype=np.uint8)
    # 顶部保留少量被压暗的背景高光使 p99.5 >= 45（非全黑过场帧）
    canvas[20:60, 40:160] = (58, 60, 64)
    yy, xx = np.mgrid[0:720, 0:1280]
    for cx in (482.0, 797.0):
        dist = np.sqrt((xx - cx) ** 2 + (yy - 461.5) ** 2)
        ring = (dist >= 15.2) & (dist <= 22.3)
        canvas[ring] = (178, 180, 184)
    # 中央白字块「是否跳过剧情？」占 [562..724, 448..476] 约 20%，抗双线性缩放
    canvas[456:468, 592:692] = (236, 236, 240)
    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _make_mission_results_frame(
    *,
    stars: int = 3,
    fade_alpha: float = 1.0,
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), 26, dtype=np.uint8)
    # 左侧大白字「行动结束」x=[55..355], y=[165..265]（宽笔画块抗双线性缩放）
    for bx in range(72, 328, 32):
        canvas[182:248, bx : bx + 18] = (244, 246, 248)
    # 副标题「MISSION RESULTS」x=[65..245], y=[262..288]
    canvas[268:280, 74:224] = (234, 236, 238)
    # 左下 LV 青蓝字 + EXP 灰条 + 底栏白色结算带
    canvas[458:488, 65:112] = (45, 175, 235)
    canvas[465:489, 132:398] = (145, 148, 150)
    canvas[555:705, 0:1280] = (232, 234, 238)

    for idx, sx in enumerate((75, 145, 215)):
        if idx < stars:
            canvas[305:345, sx + 8 : sx + 52] = (42, 198, 235)
        else:
            canvas[305:345, sx + 8 : sx + 52] = (68, 70, 74)

    if stars >= 1:
        # 橙黄信赖图标
        canvas[410:438, 64:96] = (238, 152, 32)

    if fade_alpha < 1.0:
        canvas = np.clip(canvas.astype(np.float32) * fade_alpha, 0, 255).astype(
            np.uint8
        )

    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _make_mission_failed_overlay_frame(
    *,
    cold_ice_theme: bool = False,
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    bg = (28, 46, 68) if cold_ice_theme else (48, 36, 30)
    canvas = np.full((720, 1280, 3), bg, dtype=np.uint8)
    # 左上暗角
    canvas[0:95, 0:300] = (14, 18, 24)
    # 左中「任务失败」白字 + 右中提示白字 + 底中「点击画面以继续」灰白字（抗缩放块）
    for bx in range(135, 425, 36):
        canvas[320:390, bx : bx + 20] = (238, 240, 244)
    for bx in range(760, 1050, 36):
        canvas[285:355, bx : bx + 16] = (230, 232, 236)
    canvas[646:664, 575:705] = (186, 188, 192)
    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _make_outside_battle_frame(
    *,
    formation_page: bool = False,
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    canvas = np.full((720, 1280, 3), (128, 134, 142), dtype=np.uint8)
    # 左上角深灰返回+主页导航条 + 竖黑缝 x=162 + 白色 `<` 箭头
    canvas[14:60, 14:370] = (46, 48, 52)
    canvas[14:60, 160:165] = (12, 12, 14)
    canvas[26:50, 38:50] = (242, 242, 245)
    if formation_page:
        canvas[355:575, 1015:1145] = (218, 86, 22)
    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def test_classify_post_battle_screen_all_seven_states_and_edge_cases() -> None:
    """7 态纯视觉战后分类器在 720p/1080p 及黑底 AVG / 冷色战败 / 淡入结算上零误判。"""
    # 1. 战斗中（常规 + 沙漠暖黄地形子弹时间）
    for res in ((1280, 720), (1920, 1080)):
        c_bat = classify_post_battle_screen(_make_battle_frame(resolution=res))
        assert c_bat.state == "in_battle" and c_bat.tap_xy_720p is None

    c_desert = classify_post_battle_screen(
        _make_battle_frame(desert_bullet_time=True, resolution=(1920, 1080))
    )
    assert c_desert.state == "in_battle"

    # 2. 过关横幅（即使底图仍带 HUD 数字，也优先判 accomplished_banner 不点击）
    c_ban = classify_post_battle_screen(_make_accomplished_banner_frame())
    assert c_ban.state == "accomplished_banner"
    assert c_ban.tap_xy_720p is None

    # 3. AVG 跳过确认模态框
    c_cfm = classify_post_battle_screen(_make_avg_confirm_dialog_frame())
    assert c_cfm.state == "avg_confirm_dialog"
    assert c_cfm.tap_xy_720p == AVG_CONFIRM_YES_720P

    # 4. AVG 剧情（黑底对话、白底 CG、无跳过按钮电影黑边；绝不误判为 mission_failed）
    c_avg_dark = classify_post_battle_screen(
        _make_avg_story_frame(with_skip_button=True, bright_cg=False)
    )
    assert c_avg_dark.state == "avg_story"
    assert c_avg_dark.tap_xy_720p == AVG_SKIP_BUTTON_720P

    c_avg_cg = classify_post_battle_screen(
        _make_avg_story_frame(with_skip_button=True, bright_cg=True)
    )
    assert c_avg_cg.state == "avg_story"
    assert c_avg_cg.tap_xy_720p == AVG_SKIP_BUTTON_720P

    c_avg_noskip = classify_post_battle_screen(
        _make_avg_story_frame(with_skip_button=False)
    )
    assert c_avg_noskip.state == "avg_story"
    assert c_avg_noskip.tap_xy_720p == AVG_ADVANCE_SAFE_720P

    # 5. MISSION RESULTS 3★ / 2★ / 1★ / 20% 淡入帧 / 局内漏怪锁定
    c_win3 = classify_post_battle_screen(_make_mission_results_frame(stars=3))
    assert c_win3.state == "mission_results"
    assert c_win3.stars == 3 and c_win3.three_star_confirmed is True
    assert c_win3.tap_xy_720p == MISSION_RESULTS_EXIT_720P

    c_win3_leaked = classify_post_battle_screen(
        _make_mission_results_frame(stars=3), leak_detected=True
    )
    assert c_win3_leaked.state == "mission_results"
    assert c_win3_leaked.stars == 3 and c_win3_leaked.three_star_confirmed is False

    c_win2 = classify_post_battle_screen(_make_mission_results_frame(stars=2))
    assert c_win2.state == "mission_results"
    assert c_win2.stars == 2 and c_win2.three_star_confirmed is False

    c_fade = classify_post_battle_screen(
        _make_mission_results_frame(stars=3, fade_alpha=0.22)
    )
    assert c_fade.state == "mission_results" and c_fade.stars == 3

    # 6. MISSION FAILED（暖色废墟遮罩 + 冷蓝色冰原遮罩 + 0 星《行动结束》结算页）
    for cold in (False, True):
        c_fail = classify_post_battle_screen(
            _make_mission_failed_overlay_frame(cold_ice_theme=cold)
        )
        assert c_fail.state == "mission_failed"
        assert c_fail.stars == 0 and c_fail.three_star_confirmed is False
        assert c_fail.tap_xy_720p == MISSION_FAILED_OVERLAY_EXIT_720P

    c_fail_zero_star = classify_post_battle_screen(_make_mission_results_frame(stars=0))
    assert c_fail_zero_star.state == "mission_failed"
    assert c_fail_zero_star.stars == 0

    # 7. 关外选关/编队界面 + 全黑过场帧标记
    c_out = classify_post_battle_screen(_make_outside_battle_frame(formation_page=True))
    assert c_out.state == "outside_battle" and c_out.is_transition_black is False

    c_black = classify_post_battle_screen(np.zeros((1080, 1920, 3), dtype=np.uint8))
    assert c_black.state == "outside_battle" and c_black.is_transition_black is True


def test_pure_wait_settle_win_with_avg_star_animation_and_loss_flow() -> None:
    """pure_wait_settle 自动跨过横幅、AVG 跳过确认、星级动画、黑屏过场并停在关外。"""
    black = np.zeros((1080, 1920, 3), dtype=np.uint8)
    win_seq = [
        _make_accomplished_banner_frame(),
        _make_avg_story_frame(with_skip_button=True),
        _make_avg_confirm_dialog_frame(),
        black,
        # 模拟星级逐颗点亮动画：1★ -> 2★ -> 3★ -> 3★（稳态采样必须拿到 3★ 后才点退！）
        _make_mission_results_frame(stars=1),
        _make_mission_results_frame(stars=2),
        _make_mission_results_frame(stars=3),
        _make_mission_results_frame(stars=3),
        black,  # 退场过场黑屏绝不能提前当作关外停手
        _make_outside_battle_frame(),
        _make_outside_battle_frame(),
        _make_outside_battle_frame(),  # 停手后不应再被读取
    ]
    idx_box = {"i": 0}
    taps: list[tuple[float, float]] = []
    steady_cb_stars: list[int | None] = []

    def _cap_win() -> np.ndarray:
        i = min(idx_box["i"], len(win_seq) - 1)
        idx_box["i"] += 1
        return win_seq[i]

    outcome_win = pure_wait_settle(
        _cap_win,
        lambda x, y: taps.append((x, y)),
        steady_frame_callback=lambda _frm, cls: steady_cb_stars.append(cls.stars),
        steady_settle_frames=2,
        outside_confirm_frames=2,
        poll_interval_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert isinstance(outcome_win, PureSettleOutcome)
    assert outcome_win.battle_result == "win"
    assert outcome_win.stars == 3
    assert outcome_win.three_star_confirmed is True
    assert outcome_win.settled_outside_battle is True
    assert outcome_win.avg_skip_taps == 2
    assert outcome_win.exit_taps == 1
    assert steady_cb_stars == [3]
    assert taps == [
        (float(AVG_SKIP_BUTTON_720P[0]), float(AVG_SKIP_BUTTON_720P[1])),
        (float(AVG_CONFIRM_YES_720P[0]), float(AVG_CONFIRM_YES_720P[1])),
        (float(MISSION_RESULTS_EXIT_720P[0]), float(MISSION_RESULTS_EXIT_720P[1])),
    ]
    # 确认到达第 2 帧 outside_battle 后立即停手，未继续消费最后冗余帧
    assert idx_box["i"] == 11

    # 战败路径：冷色冰原失败遮罩 -> 黑屏 -> 战败 AVG + 确认 -> 0 星行动结束 -> 关外
    loss_seq = [
        _make_mission_failed_overlay_frame(cold_ice_theme=True),
        black,
        _make_avg_story_frame(with_skip_button=True),
        _make_avg_confirm_dialog_frame(),
        _make_mission_results_frame(stars=0),
        _make_outside_battle_frame(),
        _make_outside_battle_frame(),
    ]
    loss_i = {"i": 0}
    loss_taps: list[tuple[float, float]] = []
    outcome_loss = pure_wait_settle(
        lambda: loss_seq[
            min(
                loss_i.__setitem__("i", loss_i["i"] + 1) or loss_i["i"] - 1,
                len(loss_seq) - 1,
            )
        ],
        lambda x, y: loss_taps.append((x, y)),
        steady_settle_frames=2,
        outside_confirm_frames=2,
        poll_interval_s=0.0,
        sleep_fn=lambda _s: None,
    )
    assert outcome_loss.battle_result == "loss"
    assert outcome_loss.stars == 0
    assert outcome_loss.three_star_confirmed is False
    assert outcome_loss.settled_outside_battle is True
    assert outcome_loss.avg_skip_taps == 2
    assert outcome_loss.exit_taps == 2


def test_standalone_pure_combat_and_loop_config_and_zero_maacore_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """成品独立单局入口全程零 MaaDriver 闭环，支持纯战后配置与零 MaaCore 断言。"""
    # 1. LoopRunConfig.use_pure_post_battle 配置加载与默认值向后兼容
    cfg_file = tmp_path / "loop_pure_post.json"
    cfg_file.write_text(
        """
        {
          "run": {
            "heartbeat_s": 0.22,
            "chain_timeout_s": 120,
            "shell_timeout_s": 30,
            "settle_timeout_s": 45,
            "pre_retry_attempts": 1,
            "pre_retry_idle_wait_s": 1,
            "no_state_timeout_ticks": 20,
            "max_model_actions": 64,
            "channel_mode": "pure_touch",
            "use_maa_heartbeat": false,
            "use_pure_post_battle": true,
            "enable_adaptive_gate": true
          },
          "stages": [
            {
              "stage_id": "main_02-02",
              "stage_code": "2-2",
              "ref_job_id": 202,
              "total_proxy": 5,
              "opers": [{"name": "芬", "cost": 11}]
            }
          ]
        }
        """,
        encoding="utf-8",
    )
    parsed_cfg = load_loop_config(cfg_file)
    assert isinstance(parsed_cfg.run, LoopRunConfig)
    assert parsed_cfg.run.use_pure_post_battle is True
    assert parsed_cfg.run.use_maa_heartbeat is False
    assert parsed_cfg.run.enable_adaptive_gate is True

    # 2. 官方包名安全拦截
    spy = _SpyTouchBackend()
    with pytest.raises(ValueError, match="com.hypergryph.arknights"):
        run_standalone_pure_combat(
            screencap_fn=lambda: None,
            touch_backend=spy,
            stage_meta={"stage_code": "0-1"},
            policy_fn=lambda _st, _h: None,
            package_name="com.hypergryph.arknights",
        )

    # 3. 战前 AVG -> 战斗内决策（道具部署 + 自适应门控）-> 战后 AVG -> 3★ 结算 -> 关外
    # 用状态驱动模拟器：仅当收到对应点击坐标时才推进到下一状态，贴合真实交互！
    state_stage = {"phase": "pre_avg"}

    def _next_frame() -> np.ndarray:
        ph = state_stage["phase"]
        if ph == "pre_avg":
            return _make_avg_story_frame(with_skip_button=True)
        if ph == "pre_confirm":
            return _make_avg_confirm_dialog_frame()
        if ph == "battle_1":
            state_stage["phase"] = "battle_2"
            return _make_battle_frame(cost=14, life=3)
        if ph == "battle_2":
            state_stage["phase"] = "post_avg_1"
            return _make_battle_frame(cost=15, life=3)
        if ph == "post_avg_1":
            state_stage["phase"] = "post_avg_2"
            return _make_avg_story_frame(with_skip_button=True)
        if ph == "post_avg_2":
            return _make_avg_story_frame(with_skip_button=True)
        if ph == "post_confirm":
            return _make_avg_confirm_dialog_frame()
        if ph == "results":
            return _make_mission_results_frame(stars=3)
        return _make_outside_battle_frame()

    orig_tap = spy.tap

    def _interactive_tap(x: int, y: int, *, hold_ms: int = 40) -> None:
        orig_tap(x, y, hold_ms=hold_ms)
        lx, ly = x / 1.5, y / 1.5
        ph = state_stage["phase"]
        if ph == "pre_avg" and abs(lx - AVG_SKIP_BUTTON_720P[0]) < 20:
            state_stage["phase"] = "pre_confirm"
        elif ph == "pre_confirm" and abs(lx - AVG_CONFIRM_YES_720P[0]) < 20:
            state_stage["phase"] = "battle_1"
        elif (
            ph in ("post_avg_1", "post_avg_2")
            and abs(lx - AVG_SKIP_BUTTON_720P[0]) < 20
        ):
            state_stage["phase"] = "post_confirm"
        elif ph == "post_confirm" and abs(lx - AVG_CONFIRM_YES_720P[0]) < 20:
            state_stage["phase"] = "results"
        elif (
            ph == "results"
            and abs(lx - MISSION_RESULTS_EXIT_720P[0]) < 20
            and abs(ly - MISSION_RESULTS_EXIT_720P[1]) < 20
        ):
            state_stage["phase"] = "outside"

    spy.tap = _interactive_tap  # type: ignore[method-assign]

    seen_memories: list[dict[str, Any]] = []

    def _policy_fn(
        battle_state: dict[str, Any], history: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        if "dual_timescale_memory" in battle_state:
            seen_memories.append(battle_state["dual_timescale_memory"])
        if not history:
            return {
                "type": "DeployToken",
                "id": "trap_001_crate",
                "name": "障碍物",
                "location": [4, 3],
                "direction": "None",
            }
        return None

    ctrl = ArknightsTouchController(
        spy,
        mapper=CoordinateMapper(1280, 720, 1920, 1080),
        sleep_fn=lambda _s: None,
    )
    res = run_standalone_pure_combat(
        screencap_fn=_next_frame,
        touch_backend=ctrl,
        stage_meta={
            "stage_id": "main_04-04",
            "stage_code": "4-4",
            "initial_life": 3,
            "expected_total_kills": 30,
            "opers": [{"name": "银灰", "cost": 25}],
            "stage_tokens": [
                {
                    "id": "trap_001_crate",
                    "name": "障碍物",
                    "cost": 5,
                    "count": 2,
                    "available": True,
                    "choose_facing": False,
                }
            ],
        },
        policy_fn=_policy_fn,
        package_name="com.example.isolated",
        projector=BattleCameraModel.default_720p(rows=8, cols=12),
        heartbeat_s=0.0,
        enable_adaptive_gate=True,
        adaptive_gate_max_skip=4,
        enable_episodic_memory=True,
        verify_deploy_dp=False,
        use_pause_for_deploy=False,
        sleep_fn=lambda _s: None,
    )
    assert res.ok is True
    assert res.battle_result == "win"
    assert res.strict_zero_leak_win is True
    assert res.stars == 3
    assert res.three_star_confirmed is True
    assert res.settled_outside_battle is True
    assert res.pre_battle_avg_taps == 2
    assert res.post_battle_avg_taps == 2
    assert res.actions_sent == 1
    assert seen_memories and seen_memories[0]["schema"] == "dual_timescale_v1"

    # 4. PureBattleLifecycleObserver 单独校验 + 伪造 asst 导入拦截校验
    obs = PureBattleLifecycleObserver(post_battle_confirm_frames=1)
    assert obs.observe(_make_battle_frame()).active is True
    win_obs = obs.observe(_make_mission_results_frame(stars=2))
    assert win_obs.result == "lost" and win_obs.stars == 2

    assert_zero_maacore_loaded()
    monkeypatch.setitem(sys.modules, "asst", object())
    with pytest.raises(RuntimeError, match="asst"):
        assert_zero_maacore_loaded()


def test_fresh_subprocess_standalone_pure_combat_loads_zero_maacore() -> None:
    """在全新子进程中导入并运行 run_standalone_pure_combat，断言零 MaaCore.dll 加载。"""
    repo_root = Path(__file__).resolve().parents[2]
    code = """
import os, sys
import numpy as np
from bridge.loop_runner import run_standalone_pure_combat, assert_zero_maacore_loaded
from bridge.pure_post_battle import (
    AVG_SKIP_BUTTON_720P,
    MISSION_RESULTS_EXIT_720P,
)
from ark_core.perception import HudRoiConfig

assert_zero_maacore_loaded()

cfg = HudRoiConfig()
battle = np.full((720, 1280, 3), 42, dtype=np.uint8)
px, py, pw, ph = cfg.pause_roi
battle[py+5:py+ph-5, px+10:px+18] = 250
battle[py+5:py+ph-5, px+28:px+36] = 250
sx, sy, sw, sh = cfg.speed_roi
battle[sy+6:sy+sh-6, sx+10:sx+sw-10] = (220, 130, 20)
# 绘制简单结算页与关外导航页
results = np.full((720, 1280, 3), 26, dtype=np.uint8)
results[182:248, 72:332:2] = 244
results[268:282, 72:232:2] = 234
results[465:489, 132:398] = 148
for ox in (75, 145, 215):
    results[305:345, ox+8:ox+52] = (42, 198, 235)
outside = np.full((720, 1280, 3), 130, dtype=np.uint8)
outside[14:60, 14:370] = 48
outside[14:60, 160:165] = 12
outside[26:50, 38:50] = 244

seq = [battle, results, results, results, outside, outside]
idx = [0]
def cap():
    i = min(idx[0], len(seq) - 1)
    idx[0] += 1
    return seq[i]

class DummyTouch:
    name = "dummy"
    def is_available(self): return True
    def touch_down(self, c, x, y): pass
    def touch_move(self, c, x, y): pass
    def touch_up(self, c): pass
    def tap(self, x, y, *, hold_ms=40): pass
    def swipe(self, x1, y1, x2, y2, *, duration_ms=240, steps=12, hold_end_ms=30): pass
    def key_press(self, k): pass

out = run_standalone_pure_combat(
    screencap_fn=cap,
    touch_backend=DummyTouch(),
    stage_meta={"stage_code": "0-1", "opers": [{"name": "芬", "cost": 11}]},
    policy_fn=lambda st, h: None,
    device_width=1280,
    device_height=720,
    heartbeat_s=0.0,
    sleep_fn=lambda _s: None,
)
assert out.ok and out.battle_result == "win" and out.stars == 3
assert "asst" not in sys.modules
assert_zero_maacore_loaded()
print("SUBPROCESS_ZERO_MAACORE_OK")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(repo_root / "core" / "src"),
            str(repo_root / "bridge" / "src"),
            str(repo_root / "client" / "src"),
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "SUBPROCESS_ZERO_MAACORE_OK" in proc.stdout
