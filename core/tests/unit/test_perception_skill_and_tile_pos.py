"""手动技能头顶黄标视觉识别与 `Arknights-Tile-Pos` 投影/朝向菱形定位离线单测。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ark_core.perception import (
    DEFAULT_SIDE_HIGHLAND_Y_OFFSET_720P,
    SKILL_READY_RECT_MOVE_720P,
    SkillReadyResult,
    SkillReadyTracker,
    TilePosLevel,
    TilePosProjector,
    detect_deploy_diamond_center,
    detect_skill_ready_from_frame,
    load_tile_pos_level,
)


def _make_720p_with_yellow_badge(anchor_x: int, anchor_y: int) -> np.ndarray:
    canvas = np.full((720, 1280, 3), 42, dtype=np.uint8)
    rx, ry, rw, rh = SKILL_READY_RECT_MOVE_720P
    cx = anchor_x + rx + rw // 2
    cy = anchor_y + ry + rh // 2
    canvas[cy - 12 : cy + 12, cx - 12 : cx + 12] = (255, 212, 0)
    return canvas


def test_skill_ready_manual_only_and_720p_1080p_scaling() -> None:
    frame_720 = _make_720p_with_yellow_badge(640, 400)
    res_720 = detect_skill_ready_from_frame(
        frame_720,
        (640.0, 400.0),
        skill_type="MANUAL",
        coord_space="frame",
    )
    assert res_720.ready is True
    assert res_720.eligible is True
    assert res_720.reason == "ok"
    assert res_720.yellow_ratio >= 0.04

    frame_1080 = Image.fromarray(frame_720, mode="RGB").resize(
        (1920, 1080), Image.Resampling.BILINEAR
    )
    res_1080_frame = detect_skill_ready_from_frame(
        frame_1080,
        (960.0, 600.0),
        skill_type="manual",
        coord_space="frame",
    )
    res_1080_from_720 = detect_skill_ready_from_frame(
        frame_1080,
        (640.0, 400.0),
        skill_type="MANUAL",
        coord_space="720p",
    )
    assert res_1080_frame.ready is True and res_1080_frame.yellow_ratio >= 0.04
    assert res_1080_from_720.ready is True and res_1080_from_720.roi == res_1080_frame.roi

    # 非 MANUAL 技能即便头顶存在亮黄像素也严禁判就绪
    for non_manual in ("AUTO", "PASSIVE", None, ""):
        blocked = detect_skill_ready_from_frame(
            frame_720,
            (640.0, 400.0),
            skill_type=non_manual,
        )
        assert blocked.ready is False
        assert blocked.eligible is False
        assert blocked.reason == "non_manual_skill"

    # 非战斗帧与左侧面板遮挡屏蔽
    non_battle = detect_skill_ready_from_frame(
        frame_720, (640.0, 400.0), skill_type="MANUAL", in_battle=False
    )
    assert non_battle.ready is False and non_battle.reason == "non_battle_frame"

    left_occ = detect_skill_ready_from_frame(
        _make_720p_with_yellow_badge(280, 400),
        (280.0, 400.0),
        skill_type="MANUAL",
        left_panel_occluded=True,
    )
    assert left_occ.ready is False and left_occ.reason == "occluded_left_panel"

    # 暗淡 / 绿色 / 白色干扰区域误检率为 0
    for color in ((30, 30, 35), (40, 220, 60), (245, 245, 245)):
        noise = np.full((720, 1280, 3), 40, dtype=np.uint8)
        noise[270:320, 620:670] = color
        res_noise = detect_skill_ready_from_frame(noise, (640.0, 400.0), skill_type="MANUAL")
        assert res_noise.ready is False


def test_skill_ready_tracker_debounce_and_cooldown() -> None:
    tracker = SkillReadyTracker(
        confirm_frames=2,
        post_trigger_cooldown_s=1.2,
        stale_reset_s=3.0,
    )
    ok_res = SkillReadyResult(
        ready=True,
        eligible=True,
        reason="ok",
        yellow_pixels=150,
        yellow_ratio=0.05,
        roi=(10, 10, 64, 64),
        confidence=0.9,
    )
    not_res = SkillReadyResult(
        ready=False,
        eligible=True,
        reason="not_ready",
        yellow_pixels=0,
        yellow_ratio=0.0,
        roi=(10, 10, 64, 64),
        confidence=0.0,
    )

    # 第 1 帧闪烁不足以触发，第 2 帧连续命中触发
    assert tracker.update("桃金娘", ok_res, now_s=10.0) is False
    assert tracker.update("桃金娘", ok_res, now_s=10.5) is True

    # 单帧掉出后重新需要 2 帧
    assert tracker.update("桃金娘", not_res, now_s=11.0) is False
    assert tracker.update("桃金娘", ok_res, now_s=11.5) is False

    # 触发后进入冷却期
    tracker.mark_triggered("桃金娘", now_s=12.0)
    assert tracker.update("桃金娘", ok_res, now_s=12.5) is False
    assert tracker.update("桃金娘", ok_res, now_s=13.0) is False
    # 过冷却期重新连中 2 帧
    assert tracker.update("桃金娘", ok_res, now_s=13.5) is False
    assert tracker.update("桃金娘", ok_res, now_s=14.0) is True

    # 超过 stale_reset_s 重置计数
    assert tracker.update("桃金娘", ok_res, now_s=20.0) is False


def _embedded_1_12_dict() -> dict:
    tiles = [
        [{"heightType": 0, "buildableType": 1, "tileKey": "tile_road"} for _ in range(11)]
        for _ in range(8)
    ]
    tiles[5][2] = {"heightType": 1, "buildableType": 2, "tileKey": "tile_wall"}
    tiles[5][7] = {"heightType": 1, "buildableType": 2, "tileKey": "tile_wall"}
    return {
        "stageId": "main_01-12",
        "code": "1-12",
        "levelId": "obt/main/level_main_01-12",
        "name": "1-12",
        "height": 8,
        "width": 11,
        "view": [
            [0.0, -5.6, -8.92],
            [0.7989417447890186, -6.1, -9.784485156868895],
        ],
        "tiles": tiles,
    }


def _embedded_4_3_dict() -> dict:
    tiles = [
        [{"heightType": 0, "buildableType": 1, "tileKey": "tile_road"} for _ in range(11)]
        for _ in range(7)
    ]
    return {
        "stageId": "main_04-03",
        "code": "4-3",
        "levelId": "obt/main/level_main_04-03",
        "name": "4-3",
        "height": 7,
        "width": 11,
        "view": [
            [0.0, -4.81, -7.76],
            [0.5975098586953793, -5.31, -8.642108163374733],
        ],
        "tiles": tiles,
    }


def test_tile_pos_projector_matches_tilecalc2_and_highland_calibration(
    tmp_path: Path,
) -> None:
    lvl_1_12 = TilePosLevel.from_dict(_embedded_1_12_dict())
    lvl_4_3 = TilePosLevel.from_dict(_embedded_4_3_dict())

    proj_1_12_720 = TilePosProjector(lvl_1_12, width=1280, height=720)
    proj_1_12_1080 = proj_1_12_720.scale_to_resolution(1920, 1080)
    proj_4_3_1080 = TilePosProjector(lvl_4_3).scale_to_resolution(1920, 1080)

    # 1. TileCalc2 精确数值验证（< 1.0px）
    x_25, y_25 = proj_1_12_1080.tile_to_pixel(5, 2, side=True, calibrate_highland_drop=False)
    assert x_25 == pytest.approx(671.9, abs=1.0)
    assert y_25 == pytest.approx(671.9, abs=1.0)

    x_75, y_75 = proj_1_12_1080.tile_to_pixel(5, 7, side=True, calibrate_highland_drop=False)
    assert x_75 == pytest.approx(1372.2, abs=1.0)
    assert y_75 == pytest.approx(618.1, abs=1.0)

    x_43, y_43 = proj_4_3_1080.tile_to_pixel(2, 1, side=False)
    assert x_43 == pytest.approx(343.4, abs=1.0)
    assert y_43 == pytest.approx(362.5, abs=1.0)

    # 2. 高台顶面下偏校准（仅 side=True 且高台生效，地面格不偏移）
    _, y_75_cal_720 = proj_1_12_720.tile_to_pixel(5, 7, side=True, calibrate_highland_drop=True)
    _, y_75_raw_720 = proj_1_12_720.tile_to_pixel(5, 7, side=True, calibrate_highland_drop=False)
    assert (y_75_cal_720 - y_75_raw_720) == pytest.approx(
        DEFAULT_SIDE_HIGHLAND_Y_OFFSET_720P, abs=1e-6
    )

    _, y_75_cal_1080 = proj_1_12_1080.tile_to_pixel(5, 7, side=True, calibrate_highland_drop=True)
    assert (y_75_cal_1080 - y_75) == pytest.approx(
        DEFAULT_SIDE_HIGHLAND_Y_OFFSET_720P * 1.5, abs=1e-6
    )

    # 地面格 heightType=0 不偏移
    _, y_g_cal = proj_1_12_1080.tile_to_pixel(4, 5, side=True, calibrate_highland_drop=True)
    _, y_g_raw = proj_1_12_1080.tile_to_pixel(4, 5, side=True, calibrate_highland_drop=False)
    assert y_g_cal == pytest.approx(y_g_raw, abs=1e-6)

    # 3. 严格 1.5x 分辨率缩放关系
    assert x_75 == pytest.approx(
        proj_1_12_720.tile_to_pixel(5, 7, side=True, calibrate_highland_drop=False)[0] * 1.5,
        abs=1e-6,
    )
    assert y_75_cal_1080 == pytest.approx(y_75_cal_720 * 1.5, abs=1e-6)

    # 4. load_tile_pos_level 缺失目录不抛异常，存在文件正常加载
    assert load_tile_pos_level("main_01-12", None) is None
    assert load_tile_pos_level("main_01-12", [tmp_path / "missing_dir"]) is None

    pos_dir = tmp_path / "tile_pos"
    pos_dir.mkdir()
    (pos_dir / "main_01-12-obt-main-level_main_01-12.json").write_text(
        json.dumps(_embedded_1_12_dict()),
        encoding="utf-8",
    )
    loaded = load_tile_pos_level("1-12", [pos_dir])
    assert loaded is not None and loaded.stage_id == "main_01-12"


def test_detect_deploy_diamond_center_wheel_and_orange_cluster() -> None:
    # 1. 合成四向白箭头 + 暗圆环 + 故意向右偏 2 格的橙黑攻击范围（模拟狙击手）
    frame_wheel = np.full((1080, 1920, 3), 48, dtype=np.uint8)
    cx, cy = 860, 500
    # 故意向右拉偏的橙黑攻击范围区域（x=940..1360）
    frame_wheel[410:590, 940:1360] = (235, 115, 25)
    # 暗圆环核心
    yy, xx = np.mgrid[cy - 65 : cy + 65, cx - 65 : cx + 65]
    ring = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 58**2
    frame_wheel[cy - 65 : cy + 65, cx - 65 : cx + 65][ring] = (25, 25, 30)
    # 上下左右四向白色方向箭头簇（间距 d=108@1080p -> 72@720p）
    d = 108
    for ax, ay in ((cx, cy - d), (cx, cy + d), (cx - d, cy), (cx + d, cy)):
        frame_wheel[ay - 18 : ay + 18, ax - 18 : ax + 18] = (245, 245, 245)

    res_wheel = detect_deploy_diamond_center(
        frame_wheel, expected_xy=(800.0, 500.0), coord_space="frame"
    )
    assert res_wheel is not None
    assert res_wheel.mode == "direction_wheel"
    err = math.hypot(res_wheel.center_xy[0] - cx, res_wheel.center_xy[1] - cy)
    assert err < 6.0

    # 2. 合成无白箭头的“左面板干扰 + 底牌干扰 + 右移橙黑菱形块”720p 与 1080p 帧
    frame_720 = np.full((720, 1280, 3), 40, dtype=np.uint8)
    # 左侧遮挡面板橙块与底部手牌橙块（必须被掩码屏蔽）
    frame_720[200:400, 60:260] = (240, 120, 20)
    frame_720[620:700, 500:900] = (240, 120, 20)
    # 真实右移橙黑块：中心 (620, 440)
    frame_720[380:500, 560:680] = (245, 115, 25)
    res_720 = detect_deploy_diamond_center(
        frame_720, expected_xy=(450.0, 440.0), coord_space="720p"
    )
    assert res_720 is not None
    assert res_720.mode == "orange_cluster"
    assert res_720.center_xy[0] == pytest.approx(620.0, abs=4.0)
    assert res_720.center_xy[1] == pytest.approx(440.0, abs=4.0)

    # 1080p 验证
    frame_1080 = Image.fromarray(frame_720, mode="RGB").resize(
        (1920, 1080), Image.Resampling.BILINEAR
    )
    res_1080 = detect_deploy_diamond_center(
        frame_1080, expected_xy=(450.0, 440.0), coord_space="720p"
    )
    assert res_1080 is not None
    assert res_1080.mode == "orange_cluster"
    assert res_1080.center_xy[0] == pytest.approx(930.0, abs=6.0)
    assert res_1080.center_xy[1] == pytest.approx(660.0, abs=6.0)

    # 3. 合成大面积 3×4 远距攻击范围：Stage B 锁定 expected_xy 附近核心区
    # 3a. 向右延伸 3×4 范围（720p: 期望中心 (480, 360)，范围 x=420..900, y=180..540）
    wide_right = np.full((720, 1280, 3), 38, dtype=np.uint8)
    wide_right[180:540, 420:900] = (242, 115, 25)
    # 模拟干员立绘局部遮挡格子正中
    wide_right[330:390, 455:515] = (45, 45, 55)
    res_wide_right = detect_deploy_diamond_center(
        wide_right, expected_xy=(480.0, 360.0), coord_space="720p"
    )
    assert res_wide_right is not None
    assert res_wide_right.mode == "orange_cluster"
    assert abs(res_wide_right.center_xy[0] - 480.0) < 60.0
    assert abs(res_wide_right.center_xy[1] - 360.0) < 40.0

    # 3b. 向左延伸 3×4 范围（1080p: 期望中心 (1420, 540)，范围 x=880..1500, y=270..810）
    wide_left = np.full((1080, 1920, 3), 38, dtype=np.uint8)
    wide_left[270:810, 880:1500] = (242, 115, 25)
    res_wide_left = detect_deploy_diamond_center(
        wide_left, expected_xy=(1420.0, 540.0), coord_space="frame"
    )
    assert res_wide_left is not None
    assert res_wide_left.mode == "orange_cluster"
    assert abs(res_wide_left.center_xy[0] - 1420.0) < 90.0
    assert abs(res_wide_left.center_xy[1] - 540.0) < 60.0

    # 4. 纯暗背景诚实返回 None
    dark_bg = np.full((720, 1280, 3), 30, dtype=np.uint8)
    assert detect_deploy_diamond_center(dark_bg) is None

    # 5. Stage C：暂停半透明遮罩下纯白 45° 大菱形外框兜底（中心站立绘无暗核、无橙色主簇）
    from PIL import ImageDraw

    pause_1080 = np.full((1080, 1920, 3), 68, dtype=np.uint8)
    pil_p = Image.fromarray(pause_1080, mode="RGB")
    draw_p = ImageDraw.Draw(pil_p)
    dcx, dcy = 1120, 560
    # 模拟暂停拖放态格子中心半透明干员立绘遮挡（无 <60 暗圆盘核）与外围纯白 45° 大菱形线框
    draw_p.ellipse([dcx - 52, dcy - 52, dcx + 52, dcy + 52], fill=(108, 114, 126))
    pts = [(dcx, dcy - 110), (dcx + 140, dcy), (dcx, dcy + 110), (dcx - 140, dcy)]
    draw_p.line([*pts, pts[0]], fill=(248, 248, 250), width=8)
    pause_arr = np.asarray(pil_p, dtype=np.uint8)

    # 未提供 expected_xy 时不盲启用 Stage C；提供 expected_xy 时精准返回 pause_white_diamond
    assert detect_deploy_diamond_center(pause_arr) is None
    res_pause = detect_deploy_diamond_center(
        pause_arr,
        expected_xy=(dcx / 1.5 - 40.0, dcy / 1.5 + 15.0),
        coord_space="720p",
    )
    assert res_pause is not None
    assert res_pause.mode == "pause_white_diamond"
    assert abs(res_pause.center_xy[0] - dcx) < 12.0
    assert abs(res_pause.center_xy[1] - dcy) < 12.0


def test_detect_deploy_diamond_center_left_column_wheel_and_pause_diamond() -> None:
    """回归单测：左列格点（x < 0.34*W，720p=(316.5,363.1)）轮盘与白菱形定位。"""
    from PIL import ImageDraw

    # 1. Stage A (1080p): 左列 (475, 545) 四向白箭头 + 暗圆盘核
    wheel_1080 = np.full((1080, 1920, 3), 46, dtype=np.uint8)
    cx, cy = 475, 545
    yy, xx = np.mgrid[cy - 65 : cy + 65, cx - 65 : cx + 65]
    ring = ((xx - cx) ** 2 + (yy - cy) ** 2) <= 56**2
    wheel_1080[cy - 65 : cy + 65, cx - 65 : cx + 65][ring] = (24, 24, 28)
    d = 108
    for ax, ay in ((cx, cy - d), (cx, cy + d), (cx - d, cy), (cx + d, cy)):
        wheel_1080[ay - 18 : ay + 18, ax - 18 : ax + 18] = (246, 246, 246)

    # 无 expected_xy 时维持 left_cut=0.34*W 保护，不误检左面板区域
    assert detect_deploy_diamond_center(wheel_1080) is None

    res_w_frame = detect_deploy_diamond_center(
        wheel_1080, expected_xy=(474.8, 544.7), coord_space="frame"
    )
    assert res_w_frame is not None and res_w_frame.mode == "direction_wheel"
    assert math.hypot(res_w_frame.center_xy[0] - cx, res_w_frame.center_xy[1] - cy) < 6.0

    res_w_720 = detect_deploy_diamond_center(
        wheel_1080, expected_xy=(316.5, 363.1), coord_space="720p"
    )
    assert res_w_720 is not None and res_w_720.mode == "direction_wheel"
    assert math.hypot(res_w_720.center_xy[0] - cx, res_w_720.center_xy[1] - cy) < 6.0

    # 2. Stage B (720p): 左列 (316, 363) 橙黑高亮主簇（局部 local_valid_mask 生效）
    orange_720 = np.full((720, 1280, 3), 40, dtype=np.uint8)
    orange_720[318:408, 272:362] = (242, 116, 24)
    assert detect_deploy_diamond_center(orange_720) is None
    res_o_720 = detect_deploy_diamond_center(
        orange_720, expected_xy=(316.5, 363.1), coord_space="720p"
    )
    assert res_o_720 is not None and res_o_720.mode == "orange_cluster"
    assert abs(res_o_720.center_xy[0] - 317.0) < 6.0
    assert abs(res_o_720.center_xy[1] - 363.0) < 6.0

    # 3. Stage C (1080p & 720p): 左列暂停纯白 45° 大菱形外框
    pause_1080 = np.full((1080, 1920, 3), 68, dtype=np.uint8)
    pil_p = Image.fromarray(pause_1080, mode="RGB")
    draw_p = ImageDraw.Draw(pil_p)
    draw_p.ellipse([cx - 52, cy - 52, cx + 52, cy + 52], fill=(108, 114, 126))
    pts = [(cx, cy - 110), (cx + 140, cy), (cx, cy + 110), (cx - 140, cy)]
    draw_p.line([*pts, pts[0]], fill=(248, 248, 250), width=8)
    pause_left_arr = np.asarray(pil_p, dtype=np.uint8)

    assert detect_deploy_diamond_center(pause_left_arr) is None
    res_p_1080 = detect_deploy_diamond_center(
        pause_left_arr, expected_xy=(474.8, 544.7), coord_space="frame"
    )
    assert res_p_1080 is not None and res_p_1080.mode == "pause_white_diamond"
    assert abs(res_p_1080.center_xy[0] - cx) < 12.0
    assert abs(res_p_1080.center_xy[1] - cy) < 12.0

    pause_left_720 = np.asarray(
        pil_p.resize((1280, 720), Image.Resampling.BILINEAR), dtype=np.uint8
    )
    res_p_720 = detect_deploy_diamond_center(
        pause_left_720, expected_xy=(316.5, 363.1), coord_space="720p"
    )
    assert res_p_720 is not None and res_p_720.mode == "pause_white_diamond"
    assert abs(res_p_720.center_xy[0] - 316.5) < 10.0
    assert abs(res_p_720.center_xy[1] - 363.1) < 10.0


def test_hud_warm_terrain_in_settlement_roi_suppressed_by_dual_battle_hud() -> None:
    """回归单测：左侧暖黄地形落入结算星区时，暂停按钮 + DP 数字保持 in_battle=True。"""
    from PIL import ImageDraw, ImageFont

    from ark_core.perception import HudRecognizer, HudRoiConfig

    cfg = HudRoiConfig()
    canvas = np.full((720, 1280, 3), 42, dtype=np.uint8)

    # 模拟第 3 章左侧暖黄沙地落入 settlement_stars_roi (r>180, g>140, b<130)
    sx, sy, sw, sh = cfg.settlement_stars_roi
    canvas[sy : sy + sh, sx : sx + sw] = (218, 168, 76)

    # 右上角战斗暂停双竖线 ||
    px, py, pw, ph = cfg.pause_roi
    canvas[py + 5 : py + ph - 5, px + 13 : px + 24] = (250, 250, 250)
    canvas[py + 5 : py + ph - 5, px + 33 : px + 44] = (250, 250, 250)

    font_k = ImageFont.load_default(size=20)
    font_c = ImageFont.load_default(size=28)
    for name in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            font_k = ImageFont.truetype(name, 22)
            font_c = ImageFont.truetype(name, 30)
            break
        except OSError:
            continue

    pil_img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(pil_img)
    # 顶栏击杀 12/45 与生命 3
    draw.rectangle([526, 14, 646, 43], fill=(28, 30, 36))
    draw.text((536, 17), "12/45", fill=(248, 250, 255), font=font_k)
    draw.rectangle([730, 15, 796, 44], fill=(28, 30, 36))
    draw.text((738, 17), "3", fill=(248, 250, 255), font=font_k)
    # 右下角 DP 费用 24
    cx_roi, cy_roi, cw_roi, ch_roi = cfg.cost_digit_roi
    draw.rectangle([cx_roi, cy_roi, cx_roi + cw_roi, cy_roi + ch_roi], fill=(24, 28, 36))
    draw.text((cx_roi + 10, cy_roi + 6), "24", fill=(250, 252, 255), font=font_c)

    obs = HudRecognizer().recognize(pil_img)
    assert obs.in_battle is True
    assert obs.settlement_detected is False
    assert obs.stars is None
    assert obs.cost == 24
    assert obs.kills == 12
    assert obs.total_kills == 45


def test_detect_deploy_diamond_ignores_top_hud_enemy_badge_and_distant_orange() -> None:
    """回归单测：顶栏中央橙色 ENEMY 准星徽标与远处角色橙圈不得抢断目标格暂停纯白菱形。"""
    from PIL import ImageDraw

    frame_1080 = np.full((1080, 1920, 3), 62, dtype=np.uint8)
    # 1. 顶栏中央 ENEMY 橙色准星图标 @(x=740..784, y=26..66) (>300 橙色像素)
    frame_1080[26:66, 740:784] = (238, 122, 22)
    # 2. 远处无关角色脚下橙色高亮圈 @(x=940..990, y=450..495)
    frame_1080[450:495, 940:990] = (235, 118, 25)

    # 目标格在右侧 (1640, 500) 尚未弹出任何菱形时，必须诚实返回 None（不误指顶栏 (761, 46)）
    assert (
        detect_deploy_diamond_center(frame_1080, expected_xy=(1640.0, 500.0), coord_space="frame")
        is None
    )

    # 目标格在右侧 (1640, 500) 弹出暂停态纯白 45° 大菱形线框时，精准命中 pause_white_diamond
    pil_img = Image.fromarray(frame_1080, mode="RGB")
    draw = ImageDraw.Draw(pil_img)
    dcx, dcy = 1640, 500
    pts = [(dcx, dcy - 110), (dcx + 140, dcy), (dcx, dcy + 110), (dcx - 140, dcy)]
    draw.line([*pts, pts[0]], fill=(248, 248, 250), width=8)
    arr_with_diamond = np.asarray(pil_img, dtype=np.uint8)

    det = detect_deploy_diamond_center(
        arr_with_diamond, expected_xy=(1640.0, 500.0), coord_space="frame"
    )
    assert det is not None
    assert det.mode == "pause_white_diamond"
    assert abs(det.center_xy[0] - dcx) < 12.0
    assert abs(det.center_xy[1] - dcy) < 12.0


def test_detect_deploy_diamond_rejects_skill_bar_arrow_and_scattered_white() -> None:
    """回归单测：干员橙色技力横条、脚下小橙箭头与常规散落白点不得误报为朝向菱形。"""
    frame_1080 = np.full((1080, 1920, 3), 55, dtype=np.uint8)
    # 1. 橙色技力横条（1080p: 宽 125px × 高 8px，约 1000 px）
    frame_1080[876:884, 818:943] = (242, 128, 18)
    # 2. 在场干员脚下小橙色朝向箭头（1080p: 宽 35px × 高 54px）
    frame_1080[508:562, 1375:1410] = (240, 120, 20)
    # 3. 常规战斗中三名干员散落的白色特效块（非空心 45° 菱形外框）
    frame_1080[300:355, 860:920] = (250, 250, 250)
    frame_1080[490:545, 960:1030] = (250, 250, 250)
    frame_1080[620:670, 910:980] = (250, 250, 250)

    assert (
        detect_deploy_diamond_center(frame_1080, expected_xy=(584.0, 379.0), coord_space="720p")
        is None
    )
    assert (
        detect_deploy_diamond_center(frame_1080, expected_xy=(640.0, 360.0), coord_space="720p")
        is None
    )


def test_detect_deploy_diamond_four_side_clipped_and_cancel_button_noise() -> None:
    """回归单测：覆盖 1-8 / 2-5 真机顶排、中左底排与右上角大白菱形截断及红取消框白字干扰。"""
    from PIL import ImageDraw

    def _draw_large_diamond(
        dcx: int, dcy: int, a: int = 360, b: int = 330, *, with_red_cancel: bool = True
    ) -> np.ndarray:
        bg = np.full((1080, 1920, 3), 42, dtype=np.uint8)
        # 模拟底部手牌白框干扰 (y >= 885, x >= 760)
        bg[885:1075, 760:1890] = (70, 72, 78)
        bg[885:892, 1460:1640] = (248, 248, 250)
        pil = Image.fromarray(bg, mode="RGB")
        dr = ImageDraw.Draw(pil)
        pts = [(dcx, dcy - b), (dcx + a, dcy), (dcx, dcy + b), (dcx - a, dcy)]
        dr.line([*pts, pts[0]], fill=(248, 248, 250), width=6)
        if with_red_cancel:
            rx1 = max(120, dcx - 250)
            ry1 = max(10, dcy - 240)
            dr.rectangle([rx1, ry1, rx1 + 150, ry1 + 100], fill=(195, 22, 22))
            dr.line([(rx1 + 45, ry1 + 22), (rx1 + 105, ry1 + 72)], fill=(250, 250, 250), width=6)
            dr.line([(rx1 + 105, ry1 + 22), (rx1 + 45, ry1 + 72)], fill=(250, 250, 250), width=6)
        return np.asarray(pil, dtype=np.uint8)

    # 1. 1-8 顶排左列 (2,1)@(698, 314): 上尖冲入顶栏 y<119 且左尖低于 0.33*W
    arr_top_left = _draw_large_diamond(698, 314)
    det_tl = detect_deploy_diamond_center(
        arr_top_left, expected_xy=(698.0, 314.0), coord_space="frame"
    )
    assert det_tl is not None and det_tl.mode == "pause_white_diamond"
    assert abs(det_tl.center_xy[0] - 698.0) < 35.0
    assert abs(det_tl.center_xy[1] - 314.0) < 35.0

    # 2. 1-8 中左下排 (3,4)@(785, 658): x 刚过 0.40*W 且下尖落入底部手牌遮挡区
    arr_mid_bot = _draw_large_diamond(785, 658)
    det_mb = detect_deploy_diamond_center(
        arr_mid_bot, expected_xy=(785.0, 658.0), coord_space="frame"
    )
    assert det_mb is not None and det_mb.mode == "pause_white_diamond"
    assert abs(det_mb.center_xy[0] - 785.0) < 35.0
    assert abs(det_mb.center_xy[1] - 658.0) < 35.0

    # 3. 2-5 极右上角顶排 (1510, 145): 上尖冲出屏幕顶边 y=0
    arr_top_right = _draw_large_diamond(1510, 145, a=320, b=290)
    det_tr = detect_deploy_diamond_center(
        arr_top_right, expected_xy=(1510.0, 145.0), coord_space="frame"
    )
    assert det_tr is not None and det_tr.mode == "pause_white_diamond"
    assert abs(det_tr.center_xy[0] - 1510.0) < 35.0
    assert abs(det_tr.center_xy[1] - 145.0) < 40.0

    # 4. 普通未压暗战斗帧（右上角高亮 2X/暂停白块），无大白菱形时必须返回 None
    normal_battle = np.full((1080, 1920, 3), 105, dtype=np.uint8)
    normal_battle[30:115, 1600:1895] = (248, 248, 250)
    assert (
        detect_deploy_diamond_center(
            normal_battle, expected_xy=(1510.0, 145.0), coord_space="frame"
        )
        is None
    )
