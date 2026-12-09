"""纯视觉截图名册识别器（零 MAA / 零 bridge / 零 pyarrow）离线单测。"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ark_core.perception import (
    DetailLayoutConfig,
    GridLayoutConfig,
    parse_operator_detail_screenshot,
    parse_roster_grid_screenshot,
    recognize_roster_from_screenshots,
    strip_lv_prefix_for_digit_roi,
)


def _load_font(size: int) -> Any:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_elite_badge(
    canvas: np.ndarray,
    card_bbox: tuple[int, int, int, int],
    elite: int,
    layout: GridLayoutConfig,
) -> None:
    cx, cy, cw, ch = card_bbox
    rx0, ry0, rx1, ry1 = layout.elite_rel
    x1 = cx + int(round(rx0 * cw))
    y1 = cy + int(round(ry0 * ch))
    x2 = cx + int(round(rx1 * cw))
    y2 = cy + int(round(ry1 * ch))
    canvas[y1:y2, x1:x2] = (28, 32, 38)
    bw, bh = max(6, x2 - x1), max(6, y2 - y1)
    if elite == 1:
        # 精一：单层亮白折线图标（无金色中心）
        cy_mid = (y1 + y2) // 2
        canvas[cy_mid - 2 : cy_mid + 3, x1 + 4 : x2 - 4] = (235, 240, 246)
    elif elite >= 2:
        # 精二：双层亮白羽翼 + 金色中心
        canvas[y1 + 4 : y1 + bh // 3, x1 + 3 : x2 - 3] = (242, 246, 250)
        canvas[y1 + (2 * bh) // 3 : y2 - 4, x1 + 3 : x2 - 3] = (242, 246, 250)
        canvas[y1 + bh // 3 : y1 + (2 * bh) // 3, x1 + bw // 3 : x2 - bw // 3] = (240, 195, 65)


def _draw_level_badge(
    canvas: np.ndarray,
    bbox: tuple[int, int, int, int],
    level: int,
    *,
    vertical_lv_prefix: bool = True,
) -> None:
    bx, by, bw, bh = bbox
    canvas[by : by + bh, bx : bx + bw] = (24, 26, 32)
    patch = Image.fromarray(canvas[by : by + bh, bx : bx + bw], mode="RGB")
    draw = ImageDraw.Draw(patch)
    if vertical_lv_prefix:
        # 上方小字 LV，下方大字数字
        draw.text(
            (max(4, bw // 3), 2),
            "LV",
            fill=(210, 210, 215),
            font=_load_font(max(9, bh // 5)),
        )
        draw.text(
            (max(4, bw // 5), max(10, int(bh * 0.36))),
            str(level),
            fill=(250, 252, 255),
            font=_load_font(max(16, int(bh * 0.48))),
        )
    else:
        # 左侧小字 Lv.，右侧大字数字
        draw.text(
            (2, max(6, bh // 2)),
            "Lv.",
            fill=(210, 210, 215),
            font=_load_font(max(9, bh // 5)),
        )
        draw.text(
            (max(18, int(bw * 0.42)), max(4, bh // 6)),
            str(level),
            fill=(250, 252, 255),
            font=_load_font(max(16, int(bh * 0.56))),
        )
    canvas[by : by + bh, bx : bx + bw] = np.asarray(patch, dtype=np.uint8)


def _make_720p_grid_screenshot(
    cards_spec: list[tuple[str, int, int]],
    *,
    layout: GridLayoutConfig | None = None,
) -> np.ndarray:
    cfg = layout or GridLayoutConfig()
    canvas = np.full((720, 1280, 3), (32, 36, 44), dtype=np.uint8)
    gx, gy, gw, gh = cfg.grid_roi_720p
    card_w = (gw - cfg.gap_x_720p * (cfg.cols - 1)) // cfg.cols
    card_h = (gh - cfg.gap_y_720p * (cfg.rows - 1)) // cfg.rows

    for idx, (name, elite, level) in enumerate(cards_spec):
        r_idx = idx // cfg.cols
        c_idx = idx % cfg.cols
        cx = gx + c_idx * (card_w + cfg.gap_x_720p)
        cy = gy + r_idx * (card_h + cfg.gap_y_720p)
        # 卡片背景与立绘色块区分空槽
        canvas[cy : cy + card_h, cx : cx + card_w] = (58, 66, 82)
        canvas[cy + 12 : cy + card_h // 2, cx + 16 : cx + card_w - 16] = (
            80 + (idx * 25) % 120,
            110,
            150,
        )
        _draw_elite_badge(canvas, (cx, cy, card_w, card_h), elite, cfg)
        lx1 = cx + int(round(cfg.level_box_rel[0] * card_w))
        ly1 = cy + int(round(cfg.level_box_rel[1] * card_h))
        lx2 = cx + int(round(cfg.level_box_rel[2] * card_w))
        ly2 = cy + int(round(cfg.level_box_rel[3] * card_h))
        _draw_level_badge(canvas, (lx1, ly1, lx2 - lx1, ly2 - ly1), level, vertical_lv_prefix=True)

        # 底部名牌打入卡片编号特征色点，便于 stub ocr_fn 映射名字
        nx1 = cx + int(round(cfg.name_rel[0] * card_w))
        ny1 = cy + int(round(cfg.name_rel[1] * card_h))
        nx2 = cx + int(round(cfg.name_rel[2] * card_w))
        ny2 = cy + int(round(cfg.name_rel[3] * card_h))
        canvas[ny1:ny2, nx1:nx2] = (20, 22, 26)
        canvas[ny1 + 4 : ny2 - 4, nx1 + 6 : nx1 + 24] = (idx + 1, 200, 220)
    return canvas


def _make_720p_detail_screenshot(
    *,
    tag_id: int,
    elite: int,
    level: int,
    skill_rank: int,
    potential: int,
) -> np.ndarray:
    cfg = DetailLayoutConfig()
    canvas = np.full((720, 1280, 3), (36, 40, 48), dtype=np.uint8)
    # 名称区写入编码色点供 stub ocr_fn 识别
    nx, ny, nw, nh = cfg.name_roi_720p
    canvas[ny : ny + nh, nx : nx + nw] = (20, 22, 26)
    canvas[ny + 10 : ny + 40, nx + 10 : nx + 40] = (tag_id, 210, 230)

    # 精英阶
    ex, ey, ew, eh = cfg.elite_roi_720p
    canvas[ey : ey + eh, ex : ex + ew] = (28, 32, 38)
    if elite >= 2:
        canvas[ey + 8 : ey + eh // 3, ex + 10 : ex + ew - 10] = (242, 246, 250)
        canvas[ey + (2 * eh) // 3 : ey + eh - 8, ex + 10 : ex + ew - 10] = (242, 246, 250)
        canvas[
            ey + eh // 3 : ey + (2 * eh) // 3, ex + ew // 3 : ex + (2 * ew) // 3
        ] = (240, 195, 65)
    elif elite == 1:
        canvas[ey + eh // 2 - 4 : ey + eh // 2 + 4, ex + 10 : ex + ew - 10] = (240, 242, 246)

    # 等级（含 LV 前缀）
    _draw_level_badge(canvas, cfg.level_roi_720p, level, vertical_lv_prefix=True)

    # 技能区写入文本编码色点 + RANK 数字
    sx, sy, sw, sh = cfg.skill_roi_720p
    canvas[sy : sy + sh, sx : sx + sw] = (22, 26, 32)
    canvas[sy + 10 : sy + 30, sx + 10 : sx + 30] = (skill_rank, 180, 240)

    # 潜能高亮点数
    px, py, pw, ph = cfg.potential_roi_720p
    canvas[py : py + ph, px : px + pw] = (26, 30, 36)
    for k in range(potential):
        kx = px + 14 + k * 26
        canvas[py + 35 : py + 55, kx : kx + 10] = (245, 248, 252)
    return canvas


def test_roster_visual_zero_forbidden_imports() -> None:
    """确认 ark_core.perception.roster_visual 不导入禁用重型/隔离依赖。"""
    code = (
        "import sys, ark_core.perception.roster_visual\n"
        "forbidden = ('pyarrow', 'polars', 'torch', 'bridge', 'asst', "
        "'MaaCore', 'ark_core.datapipe')\n"
        "hits = [m for m in forbidden if any(k == m or k.startswith(m + '.') "
        "for k in sys.modules)]\n"
        "assert not hits, f'forbidden imports loaded: {hits}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_strip_lv_prefix_removes_lv_before_digit_ocr() -> None:
    """验证几何剥离函数确能切掉上方 LV / 左侧 Lv. 前缀区域，只把纯数字 ROI 送入 OCR。"""
    patch = np.full((64, 64, 3), (24, 26, 32), dtype=np.uint8)
    _draw_level_badge(patch, (0, 0, 64, 64), 80, vertical_lv_prefix=True)
    digit_roi, rel_box, stripped = strip_lv_prefix_for_digit_roi(patch)
    assert stripped is True
    assert rel_box[1] >= 12  # 上方 LV 区域已被剥离
    assert digit_roi.shape[0] < patch.shape[0]

    patch_h = np.full((56, 96, 3), (24, 26, 32), dtype=np.uint8)
    _draw_level_badge(patch_h, (0, 0, 96, 56), 45, vertical_lv_prefix=False)
    digit_roi_h, rel_box_h, stripped_h = strip_lv_prefix_for_digit_roi(patch_h)
    assert stripped_h is True
    assert rel_box_h[0] > 0 or rel_box_h[1] > 0
    assert digit_roi_h.size > 0


def test_grid_screenshot_without_ocr_populates_unresolved_no_empty_name() -> None:
    """无 ocr_fn 时必须提取精英阶与等级，且严禁生成 name='' 条目，全部记入 unresolved。"""
    specs = [
        ("棘刺", 2, 60),
        ("桃金娘", 1, 55),
        ("黑角", 0, 30),
    ]
    img_720 = _make_720p_grid_screenshot(specs)
    res = parse_roster_grid_screenshot(img_720, ocr_fn=None, ocr_model_dir=None)
    assert res["schema"] == "roster_state/1.0"
    assert res["own_opers"] == []
    assert len(res["unresolved"]) == 3
    for idx, (_name, exp_elite, exp_level) in enumerate(specs):
        u = res["unresolved"][idx]
        assert u["reason"] == "name_ocr_unavailable"
        assert u["elite"] == exp_elite
        assert u["level"] == exp_level

    # 1080p 自适应缩放校验
    img_1080 = Image.fromarray(img_720, mode="RGB").resize((1920, 1080), Image.Resampling.BILINEAR)
    res_1080 = parse_roster_grid_screenshot(img_1080, ocr_fn=None)
    assert res_1080["own_opers"] == []
    assert len(res_1080["unresolved"]) == 3
    assert [u["elite"] for u in res_1080["unresolved"]] == [2, 1, 0]


def test_grid_and_detail_fusion_with_ocr_fn() -> None:
    """验证多图融合：列表图保持 skill_level=None，详情页精确覆盖为 skill_verified=True。"""
    specs = [
        ("棘刺", 2, 60),
        ("桃金娘", 1, 55),
        ("阿米娅", 2, 1),
    ]
    grid_img = _make_720p_grid_screenshot(specs)
    detail_img = _make_720p_detail_screenshot(
        tag_id=1, elite=2, level=60, skill_rank=10, potential=3
    )

    id_to_name = {1: "棘刺", 2: "桃金娘", 3: "阿米娅"}
    sk_to_text = {10: "专精III", 7: "Lv.7"}

    def stub_ocr(crop: np.ndarray) -> tuple[str, float]:
        # 检查是否是技能区（g==180, b==240）还是名称区（g>=200, b>=220）
        mask_sk = (crop[..., 1] == 180) & (crop[..., 2] == 240)
        if mask_sk.any():
            code = int(crop[..., 0][mask_sk][0])
            return sk_to_text.get(code, ""), 0.95
        mask_nm = (crop[..., 1] >= 195) & (crop[..., 2] >= 215)
        if mask_nm.any():
            code = int(crop[..., 0][mask_nm][0])
            return id_to_name.get(code, ""), 0.94
        return "", 0.0

    merged = recognize_roster_from_screenshots(
        [(grid_img, "grid"), (detail_img, "detail")],
        ocr_fn=stub_ocr,
        known_names=list(id_to_name.values()),
    )
    assert merged["schema"] == "roster_state/1.0"
    assert merged["n_own"] == 3
    assert merged["n_unresolved"] == 0
    by_name = {op["name"]: op for op in merged["own_opers"]}

    # 棘刺经过详情页融合，skill_level=10, skill_verified=True, potential=3
    assert by_name["棘刺"]["elite"] == 2
    assert by_name["棘刺"]["level"] == 60
    assert by_name["棘刺"]["skill_level"] == 10
    assert by_name["棘刺"]["skill_verified"] is True
    assert by_name["棘刺"]["potential"] == 3

    # 桃金娘、阿米娅仅来自列表图，skill_level 保持 None 且 skill_verified=False
    assert by_name["桃金娘"]["elite"] == 1
    assert by_name["桃金娘"]["level"] == 55
    assert by_name["桃金娘"]["skill_level"] is None
    assert by_name["桃金娘"]["skill_verified"] is False
    assert by_name["阿米娅"]["elite"] == 2
    assert by_name["阿米娅"]["skill_level"] is None
    assert by_name["阿米娅"]["skill_verified"] is False

    # 单独测详情页入口
    det = parse_operator_detail_screenshot(detail_img, ocr_fn=stub_ocr)
    assert det["n_own"] == 1
    assert det["own_opers"][0]["skill_level"] == 10
    assert det["own_opers"][0]["skill_verified"] is True


def test_cross_elite_fusion_preserves_higher_elite_level() -> None:
    """验证跨精英阶多图融合（E1 Lv.55 与 E2 Lv.1 正反顺序）不混出虚假 E2 Lv.55。"""
    grid_e1 = _make_720p_grid_screenshot([("阿米娅", 1, 55)])
    detail_e2 = _make_720p_detail_screenshot(
        tag_id=1, elite=2, level=1, skill_rank=7, potential=6
    )
    grid_e2 = _make_720p_grid_screenshot([("阿米娅", 2, 1)])
    detail_e1 = _make_720p_detail_screenshot(
        tag_id=1, elite=1, level=55, skill_rank=7, potential=6
    )

    def stub_ocr(crop: np.ndarray) -> tuple[str, float]:
        mask_sk = (crop[..., 1] == 180) & (crop[..., 2] == 240)
        if mask_sk.any():
            return "Lv.7", 0.95
        mask_nm = (crop[..., 1] >= 195) & (crop[..., 2] >= 215)
        if mask_nm.any():
            return "阿米娅", 0.95
        return "", 0.0

    # 顺序 1: 先 E1 Lv.55 后 E2 Lv.1 -> E2 Lv.1
    res_forward = recognize_roster_from_screenshots(
        [(grid_e1, "grid"), (detail_e2, "detail")],
        ocr_fn=stub_ocr,
        known_names=["阿米娅"],
    )
    op_f = res_forward["own_opers"][0]
    assert op_f["elite"] == 2
    assert op_f["level"] == 1
    assert op_f["skill_verified"] is True

    # 顺序 2: 先 E2 Lv.1 后 E1 Lv.55 -> 仍应保留 E2 Lv.1
    res_reverse = recognize_roster_from_screenshots(
        [(grid_e2, "grid"), (detail_e1, "detail")],
        ocr_fn=stub_ocr,
        known_names=["阿米娅"],
    )
    op_r = res_reverse["own_opers"][0]
    assert op_r["elite"] == 2
    assert op_r["level"] == 1
