"""720p 战斗相机透视几何网格投影与 HUD 轻量识别离线单元测试。"""

from __future__ import annotations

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
