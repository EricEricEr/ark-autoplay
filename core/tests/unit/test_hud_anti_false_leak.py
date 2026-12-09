"""HUD 顶栏生命值通用比例裁盾与零假漏怪（废除静态 hp_red_px>=90 锁死）离线单测。"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ark_core.perception.hud import (
    HudRecognizer,
    HudRoiConfig,
    PureVisualHudTracker,
    detect_top_leak_badge,
)


def _load_font(size: int = 26) -> Any:
    for name in ("arialbd.ttf", "arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_text_in_roi(
    canvas: np.ndarray,
    roi: tuple[int, int, int, int],
    text: str,
    *,
    bg: tuple[int, int, int] = (24, 28, 36),
    fg: tuple[int, int, int] = (246, 248, 252),
    font_size: int = 26,
    x_offset: int = 8,
    y_offset: int = 4,
) -> None:
    rx, ry, rw, rh = roi
    canvas[ry : ry + rh, rx : rx + rw] = bg
    patch = Image.fromarray(canvas[ry : ry + rh, rx : rx + rw], mode="RGB")
    draw = ImageDraw.Draw(patch)
    draw.text((x_offset, y_offset), text, fill=fg, font=_load_font(font_size))
    canvas[ry : ry + rh, rx : rx + rw] = np.asarray(patch, dtype=np.uint8)


def _make_720p_battle_hud(
    *,
    cost: int = 18,
    life: int = 3,
    cfg: HudRoiConfig | None = None,
    paused: bool = False,
    red_terrain_top_bar: bool = False,
    transient_leak_capsule: bool = False,
) -> np.ndarray:
    roi_cfg = cfg or HudRoiConfig()
    canvas = np.full((720, 1280, 3), (42, 46, 54), dtype=np.uint8)

    if red_terrain_top_bar:
        # 模拟 0-6 / 2-7 / 3-7 等顶栏穿透红色屋顶/红地板地形（hp_bar_red_pixels >> 90）
        hx, hy, hw, hh = roi_cfg.hp_bar_roi
        canvas[hy : hy + hh, hx + hw // 2 : hx + hw] = (210, 22, 24)
        bx, by, bw, bh = roi_cfg.leak_badge_roi
        canvas[by : by + bh, bx + int(bw * 0.62) : bx + bw] = (205, 25, 25)

    px, py, pw, ph = roi_cfg.pause_roi
    if paused:
        # 绘制实心右向三角 ▶（中央无竖缝且左翼厚于右尖端）
        tri_patch = Image.fromarray(canvas[py : py + ph, px : px + pw], mode="RGB")
        draw = ImageDraw.Draw(tri_patch)
        draw.polygon([(10, 6), (10, ph - 6), (pw - 10, ph // 2)], fill=(248, 248, 248))
        canvas[py : py + ph, px : px + pw] = np.asarray(tri_patch, dtype=np.uint8)
    else:
        canvas[py + 6 : py + ph - 6, px + 10 : px + 18] = (248, 248, 248)
        canvas[py + 6 : py + ph - 6, px + 28 : px + 36] = (248, 248, 248)

    _draw_text_in_roi(canvas, roi_cfg.cost_digit_roi, str(cost))
    _draw_text_in_roi(canvas, roi_cfg.life_roi, str(life), x_offset=26, y_offset=8)

    if transient_leak_capsule:
        # 真实漏怪警示胶囊：紧凑红底胶囊（宽 36、高 22）四面完整包裹内嵌白字 `-1`
        bx, by, _bw, _bh = roi_cfg.leak_badge_roi
        cx1, cy1 = bx + 92, by + 10
        cx2, cy2 = cx1 + 36, cy1 + 22
        canvas[cy1:cy2, cx1:cx2] = (218, 24, 28)
        canvas[cy1 + 7 : cy2 - 7, cx1 + 11 : cx2 - 11] = (250, 250, 252)

    return canvas


def _make_720p_three_star_settlement(cfg: HudRoiConfig | None = None) -> np.ndarray:
    roi_cfg = cfg or HudRoiConfig()
    canvas = np.full((720, 1280, 3), (28, 32, 38), dtype=np.uint8)
    px, py, _pw, _ph = roi_cfg.settlement_stars_roi
    for rel_x, rel_y, bw, bh in roi_cfg.star_boxes_rel:
        sx, sy = px + rel_x, py + rel_y
        canvas[sy + 6 : sy + bh - 6, sx + 6 : sx + bw - 6] = (45, 205, 242)
    return canvas


def test_life_roi_proportional_shield_trim_without_hardcoded_literal() -> None:
    """[Medium-2] 验证取消 `(715, 6, 85, 40)` 字面量硬编码，按比例通用裁除左侧盾标。"""
    src = inspect.getsource(HudRecognizer._recognize_life_adaptive)
    assert "(715, 6, 85, 40)" not in src

    custom_roi = (620, 12, 100, 44)
    custom_cfg = HudRoiConfig(
        life_roi=custom_roi,
        life_live_roi=custom_roi,
    )
    frame = _make_720p_battle_hud(cost=20, life=5, cfg=custom_cfg)
    lx, ly, lw, lh = custom_roi
    # 在自定义 life_roi 左侧跨界区绘制高亮蓝盾图标，污染未裁切的全框 OCR
    frame[ly + 8 : ly + lh - 6, lx - 16 : lx + int(0.18 * lw)] = (85, 195, 250)

    rec = HudRecognizer(config=custom_cfg)
    obs = rec.recognize(frame)
    assert obs.in_battle is True
    assert obs.life == 5
    assert obs.life_confidence >= custom_cfg.ocr_min_confidence


def test_static_red_terrain_hp_red_px_above_90_never_latches_false_leak() -> None:
    """[Critical-10] 顶栏常驻红地形（`hp_bar_red_pixels >> 90`）绝不锁死假漏怪。"""
    cfg = HudRoiConfig()
    frame_red_terrain = _make_720p_battle_hud(
        cost=16,
        life=3,
        cfg=cfg,
        red_terrain_top_bar=True,
    )

    # 独立校验红底白字胶囊检测器：右红屋顶 + 左白生命数字（分离不包裹）不得误报
    badge_hit, _ = detect_top_leak_badge(frame_red_terrain, cfg.leak_badge_roi)
    assert badge_hit is False

    rec = HudRecognizer(config=cfg)
    trk = PureVisualHudTracker()
    for step_idx in range(8):
        obs = trk.observe(
            frame_red_terrain,
            rec,
            now_s=float(step_idx) * 0.5,
        )
        assert int(obs.details["hp_bar_red_pixels"]) >= 200
        assert obs.frame_leak_detected is False
        assert obs.leak_detected is False
        assert rec.leak_detected is False
        assert trk.leak_detected is False
        assert trk.life_drop_confirmed is False

    settle_obs = trk.observe(
        _make_720p_three_star_settlement(cfg),
        rec,
        now_s=5.0,
    )
    assert settle_obs.in_battle is False
    assert settle_obs.settlement_detected is True
    assert settle_obs.stars == 3
    assert settle_obs.leak_detected is False
    assert settle_obs.three_star_confirmed is True


def test_transient_enclosed_red_white_banner_pulse_and_3frame_life_drop() -> None:
    """[Critical-10] 验证瞬态内嵌白字红胶囊脉冲与连续 >=3 帧非暂停稳态扣血确认真漏怪。"""
    cfg = HudRoiConfig()

    # 路径 A：建立顶栏静态基线后出现瞬态红底包裹白字警示横幅脉冲并回落 -> 检出漏怪
    rec_pulse = HudRecognizer(config=cfg)
    base_frame = _make_720p_battle_hud(cost=15, life=3, cfg=cfg, red_terrain_top_bar=True)
    pulse_frame = _make_720p_battle_hud(
        cost=16,
        life=3,
        cfg=cfg,
        red_terrain_top_bar=True,
        transient_leak_capsule=True,
    )
    assert rec_pulse.recognize(base_frame).leak_detected is False
    assert rec_pulse.recognize(base_frame).leak_detected is False
    obs_pulse = rec_pulse.recognize(pulse_frame)
    assert obs_pulse.frame_leak_detected is True
    assert obs_pulse.leak_detected is True
    obs_after = rec_pulse.recognize(base_frame)
    assert obs_after.leak_detected is True

    # 路径 B：单帧 OCR 抖动或暂停遮挡帧掉血不误触；连续 >=3 帧非暂停稳态扣血才确认
    rec_drop = HudRecognizer(config=cfg)
    trk_drop = PureVisualHudTracker()
    f_life3 = _make_720p_battle_hud(cost=12, life=3, cfg=cfg)
    f_life2 = _make_720p_battle_hud(cost=13, life=2, cfg=cfg)
    f_paused_life1 = _make_720p_battle_hud(cost=13, life=1, cfg=cfg, paused=True)

    # 先稳定建立 initial_steady_life == 3
    for idx in range(3):
        o = trk_drop.observe(f_life3, rec_drop, now_s=float(idx) * 0.4)
        assert o.life == 3
        assert trk_drop.life_drop_confirmed is False

    # 单帧毛刺掉到 2 随后立刻回到 3 + 暂停遮挡帧读成 1：绝不误判漏怪
    trk_drop.observe(f_life2, rec_drop, now_s=1.6)
    assert trk_drop.life_drop_confirmed is False
    assert trk_drop.leak_detected is False
    trk_drop.observe(f_life3, rec_drop, now_s=2.0)
    for p_idx in range(4):
        p_obs = trk_drop.observe(f_paused_life1, rec_drop, now_s=2.4 + 0.3 * p_idx)
        assert p_obs.paused is True
        assert trk_drop.life_drop_confirmed is False
        assert trk_drop.leak_detected is False

    # 连续 3 帧非暂停稳态 life=2 (< 3) -> 第 3 帧正式确认真实漏怪扣血
    trk_drop.observe(f_life2, rec_drop, now_s=4.0)
    assert trk_drop.life_drop_confirmed is False
    trk_drop.observe(f_life2, rec_drop, now_s=4.4)
    assert trk_drop.life_drop_confirmed is False
    confirmed_obs = trk_drop.observe(f_life2, rec_drop, now_s=4.8)
    assert trk_drop.life_drop_confirmed is True
    assert rec_drop.life_drop_confirmed is True
    assert confirmed_obs.leak_detected is True
    assert confirmed_obs.life == 2
