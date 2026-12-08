"""720p 战斗相机透视几何网格投影与 HUD 轻量识别离线单元测试。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from ark_core.perception import (
    BattleCameraModel,
    DigitSegmentOCR,
    HomographyTileMapper,
    HudRecognizer,
    HudRoiConfig,
    PerceptionStateBuilder,
    core_row_to_gamedata_row,
    detect_top_leak_badge,
    gamedata_row_to_core_row,
)
from PIL import Image, ImageDraw, ImageFont


def test_camera_perspective_geometry_and_exact_inverse() -> None:
    cam = BattleCameraModel.default_720p(rows=8, cols=12, pitch_deg=58.0)

    # 1. 所有格点应落入 1280x720 合理战斗可视区内
    for r in range(8):
        for c in range(12):
            px, py = cam.tile_to_pixel(r, c)
            assert 40.0 <= px <= 1240.0
            assert 50.0 <= py <= 620.0

            # 2. 正逆投影精确互逆（地面 z=0）
            hit = cam.pixel_to_tile(px, py, is_highland=False)
            assert hit.in_bounds is True
            assert hit.row == r
            assert hit.col == c
            assert abs(hit.row_float - r) < 1e-6
            assert abs(hit.col_float - c) < 1e-6

            # 3. 高台高程正逆投影精确互逆，且高台投影比地面更靠上（y 更小）
            hx, hy = cam.tile_to_pixel(r, c, is_highland=True)
            assert hy < py
            hit_h = cam.pixel_to_tile(hx, hy, is_highland=True)
            assert hit_h.row == r and hit_h.col == c
            assert abs(hit_h.row_float - r) < 1e-6
            assert abs(hit_h.col_float - c) < 1e-6

    # 4. 透视近大远小：底部行水平格距必须严格大于顶部行水平格距
    x_top_l, _ = cam.tile_to_pixel(0, 0)
    x_top_r, _ = cam.tile_to_pixel(0, 11)
    x_bot_l, _ = cam.tile_to_pixel(7, 0)
    x_bot_r, _ = cam.tile_to_pixel(7, 11)
    assert (x_bot_r - x_bot_l) > (x_top_r - x_top_l)

    # 5. 分辨率等比缩放（720p -> 1080p 为严格 1.5 倍）
    cam_1080 = cam.scale_to_resolution(1920, 1080)
    u720, v720 = cam.tile_to_pixel(3, 5)
    u1080, v1080 = cam_1080.tile_to_pixel(3, 5)
    assert u1080 == pytest.approx(u720 * 1.5, rel=1e-6)
    assert v1080 == pytest.approx(v720 * 1.5, rel=1e-6)

    # 6. 格子四角与外接框合法性
    quad = cam.tile_quad_pixels(4, 6)
    assert quad.shape == (4, 2)
    x1, y1, x2, y2 = cam.tile_bounding_box(4, 6)
    assert 0 <= x1 < x2 <= 1280 and 0 <= y1 < y2 <= 720

    # 7. 子弹时间镜头偏移
    shifted = cam.with_camera_shift(dx_tiles=0.5, delta_pitch_deg=-3.0)
    sx, _ = shifted.tile_to_pixel(4, 6)
    ox, _ = cam.tile_to_pixel(4, 6)
    assert sx < ox  # 相机向右偏移，棋盘格在画面中向左移动

    # 8. GameData <-> core 行坐标互转
    assert gamedata_row_to_core_row(0, rows=8) == 7.0
    assert core_row_to_gamedata_row(7, rows=8) == 0.0


def test_homography_dlt_calibration_from_correspondences() -> None:
    cam = BattleCameraModel.default_720p(rows=6, cols=9)
    sample_rc = [(0, 0), (0, 8), (5, 0), (5, 8), (2, 4), (4, 2)]
    sample_xy = [cam.tile_to_pixel(r, c) for r, c in sample_rc]

    mapper = HomographyTileMapper.from_correspondences(sample_rc, sample_xy, rows=6, cols=9)
    for r in range(6):
        for c in range(9):
            ex, ey = cam.tile_to_pixel(r, c)
            mx, my = mapper.tile_to_pixel(r, c)
            assert mx == pytest.approx(ex, abs=1e-4)
            assert my == pytest.approx(ey, abs=1e-4)
            hit = mapper.pixel_to_tile(mx, my)
            assert hit.in_bounds and hit.row == r and hit.col == c


def _draw_hud_digits(canvas: np.ndarray, roi: tuple[int, int, int, int], text: str) -> None:
    """在指定 ROI 上绘制接近游戏风格的白色无衬线 HUD 数字。"""
    x, y, w, h = roi
    # 深色半透明底板
    canvas[y : y + h, x : x + w] = (24, 28, 36)
    patch = Image.fromarray(canvas[y : y + h, x : x + w], mode="RGB")
    draw = ImageDraw.Draw(patch)
    font = None
    for name in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            font = ImageFont.truetype(name, 28)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=24)
    draw.text((8, 6), text, fill=(248, 250, 255), font=font)
    canvas[y : y + h, x : x + w] = np.asarray(patch, dtype=np.uint8)


def _make_synthetic_battle_frame(
    *,
    life: int = 3,
    cost: int = 18,
    cost_progress: float = 0.5,
    speed_2x: bool = True,
    leak_badge: bool = False,
    resolution: tuple[int, int] = (1280, 720),
) -> Image.Image:
    cfg = HudRoiConfig()
    canvas = np.full((720, 1280, 3), 42, dtype=np.uint8)
    # 右上暂停按钮 ||
    px, py, pw, ph = cfg.pause_roi
    canvas[py + 4 : py + ph - 4, px + 8 : px + 18] = (250, 250, 250)
    canvas[py + 4 : py + ph - 4, px + 28 : px + 38] = (250, 250, 250)
    # 倍速按钮
    sx, sy, sw, sh = cfg.speed_roi
    if speed_2x:
        canvas[sy + 6 : sy + sh - 6, sx + 10 : sx + sw - 10] = (220, 130, 20)
    else:
        canvas[sy + 6 : sy + sh - 6, sx + 10 : sx + sw - 10] = (45, 45, 50)
        canvas[sy + 14 : sy + sh - 14, sx + 22 : sx + sw - 22] = (230, 230, 230)

    _draw_hud_digits(canvas, cfg.life_roi, str(life))
    _draw_hud_digits(canvas, cfg.cost_digit_roi, str(cost))

    # 费用进度条
    bx, by, bw, bh = cfg.cost_bar_roi
    canvas[by : by + bh, bx : bx + bw] = (30, 35, 42)
    fill_w = int(round(bw * cost_progress))
    if fill_w > 0:
        canvas[by + 2 : by + bh - 2, bx : bx + fill_w] = (230, 245, 255)

    # 顶栏漏怪红底白字 `-1` 胶囊
    if leak_badge:
        lx, ly, lw, lh = cfg.leak_badge_roi
        canvas[ly + 8 : ly + 28, lx + 80 : lx + 130] = (210, 15, 15)
        canvas[ly + 14 : ly + 22, lx + 95 : lx + 115] = (245, 245, 245)

    img = Image.fromarray(canvas, mode="RGB")
    if resolution != (1280, 720):
        img = img.resize(resolution, Image.Resampling.BILINEAR)
    return img


def _make_synthetic_settlement_frame(*, stars: int) -> Image.Image:
    cfg = HudRoiConfig()
    canvas = np.full((720, 1280, 3), 26, dtype=np.uint8)
    sx, sy, _, _ = cfg.settlement_stars_roi
    for idx, (rx, ry, bw, bh) in enumerate(cfg.star_boxes_rel):
        color = (35, 195, 225) if idx < stars else (55, 55, 58)
        canvas[sy + ry + 6 : sy + ry + bh - 6, sx + rx + 6 : sx + rx + bw - 6] = color
    return Image.fromarray(canvas, mode="RGB")


@pytest.mark.parametrize("cost_val", [0, 7, 15, 28, 64, 99])
@pytest.mark.parametrize("life_val", [1, 3, 10, 20])
def test_hud_digit_ocr_and_battle_fields(cost_val: int, life_val: int) -> None:
    rec = HudRecognizer()
    frame = _make_synthetic_battle_frame(
        life=life_val, cost=cost_val, cost_progress=0.6, speed_2x=True
    )
    obs = rec.recognize(frame)
    assert obs.in_battle is True
    assert obs.speed_2x is True
    assert obs.cost == cost_val
    assert obs.life == life_val
    assert obs.cost_confidence >= 0.55
    assert obs.life_confidence >= 0.55
    assert obs.cost_progress == pytest.approx(0.6, abs=0.05)
    assert obs.leak_detected is False
    assert obs.latency_ms < 50.0


def test_hud_1080p_normalization_and_blank_no_guess() -> None:
    rec = HudRecognizer()
    frame_1080 = _make_synthetic_battle_frame(
        life=12, cost=34, speed_2x=False, resolution=(1920, 1080)
    )
    obs = rec.recognize(frame_1080)
    assert obs.in_battle is True
    assert obs.speed_2x is False
    assert obs.life == 12
    assert obs.cost == 34

    # 空白低对比度帧绝不猜填数字
    blank = np.full((720, 1280, 3), 50, dtype=np.uint8)
    blank_obs = rec.recognize(blank)
    assert blank_obs.in_battle is False
    assert blank_obs.cost is None
    assert blank_obs.life is None


def test_hud_strict_three_star_and_leak_latching_and_state_builder() -> None:
    rec = HudRecognizer()
    # 1. 无漏局内 -> 3 星结算 -> three_star_confirmed=True
    _ = rec.recognize(_make_synthetic_battle_frame(life=3, cost=20, leak_badge=False))
    win3 = rec.recognize(_make_synthetic_settlement_frame(stars=3))
    assert win3.settlement_detected is True
    assert win3.stars == 3
    assert win3.three_star_confirmed is True

    # 2. 2 星结算 -> 严格拒绝 3 星确认
    rec.reset()
    win2 = rec.recognize(_make_synthetic_settlement_frame(stars=2))
    assert win2.settlement_detected is True
    assert win2.stars == 2
    assert win2.three_star_confirmed is False

    # 3. 局内触发顶栏红色扣血胶囊 `-1`，之后即便结算显示 3 星也必须锁定 leak_detected=True
    rec.reset()
    leak_obs = rec.recognize(_make_synthetic_battle_frame(life=2, cost=25, leak_badge=True))
    assert leak_obs.frame_leak_detected is True
    assert leak_obs.leak_detected is True
    end_after_leak = rec.recognize(_make_synthetic_settlement_frame(stars=3))
    assert end_after_leak.leak_detected is True
    assert end_after_leak.three_star_confirmed is False

    # 4. StateBuilder 组装协议级 State 与策略动态字典
    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    builder = PerceptionStateBuilder(stage_code="0-1", stage_family="main_00", camera=cam)
    proto_state = builder.build_protocol_state(leak_obs, t_ms=12500, kill_count=7)
    assert proto_state.cost == 25
    assert proto_state.life == 2
    assert proto_state.stage["leak_detected"] is True
    dyn_raw = builder.build_dynamic_raw(leak_obs, battle_seconds=12.5)
    assert dyn_raw["life"] == 2.0
    assert dyn_raw["costs"] >= 25.0
    assert dyn_raw["leak_detected"] is True

    # 5. 单独校验 detect_top_leak_badge 边界
    hit, px_cnt = detect_top_leak_badge(
        np.zeros((720, 1280, 3), dtype=np.uint8), HudRoiConfig().leak_badge_roi
    )
    assert hit is False and px_cnt == 0

    # 6. DigitSegmentOCR 零均值全黑区域不报错
    ocr = DigitSegmentOCR()
    assert ocr.recognize_int(np.zeros((40, 80, 3), dtype=np.uint8)) == (None, 0.0)


def test_perception_exports_and_backward_compatibility() -> None:
    import ark_core.perception as perc

    for sym in (
        "BattleCameraModel",
        "HudRecognizer",
        "PureVisualHudTracker",
        "PerceptionStateBuilder",
        "SkillReadyResult",
        "SkillReadyTracker",
        "SKILL_READY_RECT_MOVE_720P",
        "detect_skill_ready_from_frame",
        "TilePosLevel",
        "TilePosProjector",
        "load_tile_pos_level",
        "DeployDiamondResult",
        "detect_deploy_diamond_center",
        "DEFAULT_SIDE_HIGHLAND_Y_OFFSET_720P",
    ):
        assert sym in perc.__all__
        assert hasattr(perc, sym)

    cam = BattleCameraModel.default_720p(rows=6, cols=9)
    px, py = cam.tile_to_pixel(2, 4, is_highland=False)
    hit = cam.pixel_to_tile(px, py, is_highland=False)
    assert hit.in_bounds and hit.row == 2 and hit.col == 4


def _make_live_style_battle_frame(
    *,
    kills: int = 6,
    total_kills: int = 83,
    life: int = 15,
    cost: int = 14,
    paused_triangle: bool = False,
    coral_life_color: bool = True,
    resolution: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    """构造带真机左侧骷髅/蓝盾/DP 图标干扰与暂停三角/双竖线的战斗测试帧。"""
    cfg = HudRoiConfig()
    canvas = np.full((720, 1280, 3), 42, dtype=np.uint8)

    # 右上角暂停区：实心向右三角 ▶（已暂停） vs 双竖线 ||（进行中）
    px, py, pw, ph = cfg.pause_roi
    if paused_triangle:
        img_p = Image.fromarray(canvas[py : py + ph, px : px + pw], mode="RGB")
        draw_p = ImageDraw.Draw(img_p)
        draw_p.polygon([(12, 5), (12, ph - 6), (pw - 10, ph // 2)], fill=(250, 250, 250))
        canvas[py : py + ph, px : px + pw] = np.asarray(img_p, dtype=np.uint8)
    else:
        canvas[py + 5 : py + ph - 5, px + 13 : px + 24] = (250, 250, 250)
        canvas[py + 5 : py + ph - 5, px + 33 : px + 44] = (250, 250, 250)

    font = None
    for name in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            font = ImageFont.truetype(name, 22)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=20)

    font_cost = None
    for name in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            font_cost = ImageFont.truetype(name, 30)
            break
        except OSError:
            continue
    if font_cost is None:
        font_cost = ImageFont.load_default(size=26)

    # 1. 顶栏骷髅图标 x=[499..522], y=[16..40] + 右侧 `<kills>/<total_kills>` x=[528..645]
    canvas[16:40, 499:522] = (210, 210, 215)
    canvas[14:43, 526:646] = (28, 30, 36)
    pil_full = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(pil_full)
    draw.text((536, 17), f"{kills}/{total_kills}", fill=(248, 250, 255), font=font)

    # 2. 顶栏蓝盾图标 x=[686..724], y=[15..41]（故意跨入旧 life_roi x=715 左边界）
    draw.rectangle([688, 16, 723, 40], fill=(45, 175, 235))
    draw.rectangle([730, 15, 796, 44], fill=(28, 30, 36))
    life_rgb = (253, 119, 119) if coral_life_color else (235, 248, 255)
    draw.text((738, 17), str(life), fill=life_rgb, font=font)

    # 3. 右下角 DP 图标 x=[1162..1196] + 顶白框线 y=[489..492] + 真实费用数字 (1199, 494, 78, 44)
    draw.rectangle([1180, 488, 1276, 539], fill=(24, 28, 34))
    draw.rectangle([1165, 489, 1218, 492], fill=(240, 242, 245))
    draw.ellipse([1166, 498, 1195, 532], outline=(242, 242, 245), width=3)
    draw.text((1206, 498), str(cost), fill=(250, 252, 255), font=font_cost)

    if resolution != (1280, 720):
        pil_full = pil_full.resize(resolution, Image.Resampling.BILINEAR)
    return np.asarray(pil_full, dtype=np.uint8)


@pytest.mark.parametrize(
    ("kills_v", "tk_v"),
    [(0, 30), (6, 83), (11, 44), (17, 27), (105, 120)],
)
def test_hud_slash_pair_kills_and_live_icon_immunity_and_pause_triangle(
    kills_v: int, tk_v: int
) -> None:
    rec = HudRecognizer()
    frame_1080 = _make_live_style_battle_frame(
        kills=kills_v,
        total_kills=tk_v,
        life=15,
        cost=14,
        paused_triangle=False,
        coral_life_color=True,
        resolution=(1920, 1080),
    )
    obs = rec.recognize(frame_1080)
    assert obs.in_battle is True
    assert obs.paused is False
    assert obs.kills == kills_v
    assert obs.total_kills == tk_v
    assert obs.kills_confidence >= 0.55
    assert obs.cost == 14
    assert obs.life == 15
    assert obs.latency_ms < 40.0

    # 暂停态实心向右三角 ▶ 必须检出 in_battle=True 且 paused=True
    paused_frame = _make_live_style_battle_frame(
        kills=kills_v,
        total_kills=tk_v,
        life=3,
        cost=9,
        paused_triangle=True,
        coral_life_color=False,
        resolution=(1920, 1080),
    )
    obs_paused = rec.recognize(paused_frame)
    assert obs_paused.in_battle is True
    assert obs_paused.paused is True
    assert obs_paused.cost == 9
    assert obs_paused.life == 3

    # 非法 kills > total_kills（如 45/30）必须被校验拦截返回 None
    bad_patch = np.full((32, 120, 3), 24, dtype=np.uint8)
    pil_bad = Image.fromarray(bad_patch, mode="RGB")
    font_b = ImageFont.load_default(size=20)
    ImageDraw.Draw(pil_bad).text((10, 5), "45/30", fill=(250, 250, 250), font=font_b)
    bad_k, bad_tk, _ = rec.recognize_slash_pair(np.asarray(pil_bad, dtype=np.uint8))
    assert bad_k is None and bad_tk is None


def test_pure_visual_hud_tracker_monotonic_kills_and_dp_spike_filter() -> None:
    from ark_core.perception import PureVisualHudTracker

    rec = HudRecognizer()
    trk = PureVisualHudTracker()

    # 第 1~2 帧：众数锁定 total_kills=40，正常起步 kills=2, cost=12, life=3
    f1 = rec.recognize(
        _make_live_style_battle_frame(kills=2, total_kills=40, life=3, cost=12)
    )
    o1 = trk.update(f1, now_s=1.0)
    assert (o1.kills, o1.total_kills, o1.cost, o1.life) == (2, 40, 12, 3)

    f2 = rec.recognize(
        _make_live_style_battle_frame(kills=3, total_kills=40, life=3, cost=14)
    )
    o2 = trk.update(f2, now_s=1.5)
    assert (o2.kills, o2.total_kills, o2.cost) == (3, 40, 14)

    # 单帧倒退误读 kills=1 与越界 kills=45 必须被拒绝，保持 kills=3
    o_back = trk.update(
        dataclasses_replace_hud(o2, kills=1, total_kills=40, kills_confidence=0.9),
        now_s=1.7,
    )
    assert o_back.kills == 3
    o_over = trk.update(
        dataclasses_replace_hud(o2, kills=45, total_kills=40, kills_confidence=0.9),
        now_s=1.9,
    )
    assert o_over.kills == 3

    # 单帧大幅跳变 kills=18（+15 >= 8）：首帧挂起保持 3，连续第 2 帧确认后更新为 18
    o_jmp1 = trk.update(
        dataclasses_replace_hud(o2, kills=18, total_kills=40, kills_confidence=0.85),
        now_s=2.1,
    )
    assert o_jmp1.kills == 3
    o_jmp2 = trk.update(
        dataclasses_replace_hud(o2, kills=19, total_kills=40, kills_confidence=0.85),
        now_s=2.3,
    )
    assert o_jmp2.kills == 19

    # dt=0.2s (<1.5s) 内无撤退却低置信度突增 +45 DP (14 -> 59)：首帧过滤毛刺保持 14
    o_spike = trk.update(
        dataclasses_replace_hud(o_jmp2, cost=59, cost_confidence=0.62),
        now_s=2.5,
    )
    assert o_spike.cost == 14

    # 通知撤退后（notify_retreat），合理返费大跳变立即放行
    trk.notify_retreat(now_s=2.6)
    o_ret = trk.update(
        dataclasses_replace_hud(o_jmp2, cost=46, cost_confidence=0.65),
        now_s=2.7,
    )
    assert o_ret.cost == 46


def test_hud_warm_terrain_false_settlement_suppressed_in_battle() -> None:
    """回归单测：局内左侧暖黄沙地落入结算星区时，双重 HUD 铁证保持 in_battle=True。"""
    cfg = HudRoiConfig()
    frame_1080 = _make_live_style_battle_frame(
        kills=15,
        total_kills=52,
        life=3,
        cost=27,
        paused_triangle=False,
        resolution=(1920, 1080),
    ).copy()
    sx, sy, sw, sh = cfg.settlement_stars_roi
    frame_1080[
        int(sy * 1.5) : int((sy + sh) * 1.5),
        int(sx * 1.5) : int((sx + sw) * 1.5),
    ] = (220, 168, 78)

    obs = HudRecognizer().recognize(frame_1080)
    assert obs.in_battle is True
    assert obs.settlement_detected is False
    assert obs.stars is None
    assert obs.cost == 27
    assert obs.kills == 15
    assert obs.total_kills == 52


def dataclasses_replace_hud(obs: Any, **changes: Any) -> Any:
    from dataclasses import replace

    return replace(obs, **changes)
