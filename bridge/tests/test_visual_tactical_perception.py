"""零内存粗粒度视觉态势感知模块单元测试（100% 零 maacore / asst 运行时依赖）。

覆盖验证项：
1. 结合 ``TilePosProjector`` / ``tile_rects`` 的红血条检测、蓝门敌距与 4 通道张量；
2. 首拍干净底图 EMA 建模 + 帧间运动差分（捕捉满血行进敌人，抑制友军微动）；
3. 在场友方干员蓝/青/绿生命条四档粗量化（1.0/0.75/0.50/0.25）及 SP 条抗干扰；
4. 顶部红心 HUD、右上 2X、底牌栏、左详情面板及 ``camera_shift`` 闪光抗干扰；
5. ``battle_state`` 与 ``loop_runner`` 向后兼容可选挂载（无帧零侵入、有帧精确注入）；
6. 历史真机截图文件冒烟与零 ``maacore`` / ``asst`` 模块依赖断言。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ark_core.perception.tile_map import (
    BattleCameraModel,
    TilePosLevel,
    TilePosProjector,
)
from client.input import ArknightsTouchController, CoordinateMapper
from PIL import Image

from bridge.battle_state import battle_state_to_record
from bridge.loop_runner import (
    LoopRunConfig,
    MilestoneStage,
    TickSample,
    _build_stage_visual_detectors,
    battle_decision_loop,
    synthesize_battle_state,
)
from bridge.pure_action_channel import PurePythonActionChannel
from bridge.visual_tactical_perception import (
    ALLY_HP_COARSE_LEVELS,
    ENEMY_PRESENCE_LEVELS,
    VisualTacticalPerceptionTracker,
    build_tile_screen_rects,
    coarse_visual_grid_to_v10_tensor,
    detect_ally_hp_bar,
)


def _make_stage_projector() -> TilePosProjector:
    """构造带蓝门终点、高台不可行走格与地面通道的标准 8×11 关卡投影器。"""
    tiles = [
        [
            {"heightType": 0, "buildableType": 1, "tileKey": "tile_road"}
            for _ in range(11)
        ]
        for _ in range(8)
    ]
    # 设 (3, 1) 为蓝门终点，(2, 5) 与 (5, 7) 为高台不可行走格
    tiles[3][1] = {"heightType": 0, "buildableType": 0, "tileKey": "tile_end"}
    tiles[2][5] = {"heightType": 1, "buildableType": 2, "tileKey": "tile_wall"}
    tiles[5][7] = {"heightType": 1, "buildableType": 2, "tileKey": "tile_wall"}
    lvl = TilePosLevel.from_dict(
        {
            "stageId": "main_01-07",
            "code": "1-7",
            "levelId": "obt/main/level_main_01-07",
            "name": "1-7",
            "height": 8,
            "width": 11,
            "view": [
                [0.0, -5.6, -8.92],
                [0.7989417447890186, -6.1, -9.784485156868895],
            ],
            "tiles": tiles,
        }
    )
    return TilePosProjector(lvl)


def _make_clean_battle_canvas(width: int = 1280, height: int = 720) -> np.ndarray:
    """生成带自然地面纹理梯度的干净开战底图（无怪帧）。"""
    yy, xx = np.mgrid[0:height, 0:width]
    base_r = np.clip(52 + ((xx // 24 + yy // 24) % 3) * 4, 0, 255)
    base_g = np.clip(56 + ((xx // 32) % 3) * 3, 0, 255)
    base_b = np.clip(62 + ((yy // 32) % 3) * 3, 0, 255)
    return np.stack([base_r, base_g, base_b], axis=-1).astype(np.uint8)


def _draw_enemy_hp_bar(
    canvas: np.ndarray,
    tile_rect: np.ndarray | tuple[int, int, int, int],
    *,
    fill_ratio: float = 0.7,
    y_rel: float = 0.12,
) -> None:
    """在指定格投影框上方绘制带黑底槽的敌方红橙色生命条。"""
    tx, ty, tw, th = (int(v) for v in tile_rect)
    bar_w = max(14, int(round(tw * 0.54)))
    bar_h = max(3, int(round(th * 0.06)))
    bx = tx + (tw - bar_w) // 2
    by = max(2, ty + int(round(th * y_rel)))
    # 黑色底槽与描边
    canvas[
        max(0, by - 1) : min(canvas.shape[0], by + bar_h + 1),
        max(0, bx - 1) : min(canvas.shape[1], bx + bar_w + 1),
    ] = (22, 22, 26)
    lit_w = max(6, int(round(bar_w * fill_ratio)))
    canvas[
        by : min(canvas.shape[0], by + bar_h),
        bx : min(canvas.shape[1], bx + lit_w),
    ] = (232, 58, 36)


def _draw_ally_hp_and_sp_bars(
    canvas: np.ndarray,
    tile_rect: np.ndarray | tuple[int, int, int, int],
    *,
    hp_fill_ratio: float,
    color: tuple[int, int, int] = (46, 198, 245),
    with_orange_sp_bar: bool = True,
) -> None:
    """在友方干员格底部绘制蓝/青/绿血条（含右侧黑空槽）及正下方紧邻的橙黄 SP 技力条。"""
    tx, ty, tw, th = (int(v) for v in tile_rect)
    bar_w = min(max(20, int(round(tw * 0.56))), 46)
    bar_h = max(3, int(round(th * 0.055)))
    bx = tx + (tw - bar_w) // 2
    by = min(canvas.shape[0] - 8, ty + int(round(th * 0.78)))
    # 整条黑底空槽
    canvas[by - 1 : by + bar_h + 1, bx - 1 : bx + bar_w + 1] = (24, 26, 30)
    lit_w = max(2, int(round(bar_w * hp_fill_ratio)))
    canvas[by : by + bar_h, bx : bx + lit_w] = color
    if with_orange_sp_bar:
        sp_y = min(canvas.shape[0] - 3, by + bar_h + 2)
        canvas[sp_y : sp_y + 2, bx : bx + bar_w] = (242, 188, 42)


def test_enemy_red_hp_bar_tile_projection_and_v10_tensor() -> None:
    """验证地面可行走格红血条检出、高台过滤、最近蓝门敌距与 4 通道 v10 张量同构输出。"""
    proj = _make_stage_projector()
    tracker = VisualTacticalPerceptionTracker(projector=proj)
    rects = build_tile_screen_rects((1280, 720), projector=proj)

    clean = _make_clean_battle_canvas(1280, 720)
    init_obs = tracker.observe(clean)
    init_grid = init_obs["coarse_visual_grid"]
    assert init_grid["active_enemy_tiles_count"] == 0
    assert init_grid["nearest_goal_enemy_dist"] is None

    frame = clean.copy()
    # 1. 在距蓝门 (3,1) 仅 2 步的地面格 (3,3) 画单个受伤敌人红血条 -> >= 0.67
    _draw_enemy_hp_bar(frame, rects[3, 3], fill_ratio=0.65, y_rel=0.10)
    # 2. 在地面格 (4,6) 画两条错位聚怪红血条 + 身体色块 -> 1.0 重度聚怪
    _draw_enemy_hp_bar(frame, rects[4, 6], fill_ratio=0.80, y_rel=-0.12)
    _draw_enemy_hp_bar(frame, rects[4, 6], fill_ratio=0.55, y_rel=0.20)
    tx, ty, tw, th = (int(v) for v in rects[4, 6])
    frame[ty + th // 3 : ty + (2 * th) // 3, tx + tw // 3 : tx + (2 * tw) // 3] = (
        165,
        150,
        140,
    )
    # 3. 在高台不可行走格 (2,5) 画红条 -> 因非地面可行走格必须被过滤为 0.0
    _draw_enemy_hp_bar(frame, rects[2, 5], fill_ratio=0.85, y_rel=0.10)

    obs = tracker.observe(frame)
    grid = obs["coarse_visual_grid"]
    cells = grid["cells"]

    assert cells[3][3][1] == 1
    assert cells[3][3][0] in ENEMY_PRESENCE_LEVELS and cells[3][3][0] >= 0.67
    assert cells[4][6][1] == 1
    assert cells[4][6][0] == 1.0
    assert cells[2][5] == [0.0, 0, 0.0]

    assert grid["active_enemy_tiles_count"] >= 2
    assert grid["nearest_goal_enemy_dist"] == pytest.approx(2.0)

    v10_tensor = coarse_visual_grid_to_v10_tensor(grid)
    assert v10_tensor.shape == (4, 8, 11)
    assert v10_tensor.dtype == np.float32
    assert v10_tensor[0, 4, 6] == pytest.approx(1.0)
    assert v10_tensor[1, 3, 3] == pytest.approx(1.0)
    assert v10_tensor[3, 3, 3] > 0.0  # 靠近蓝门告警通道激活

    # 1080p 自动等比缩放一致性验证
    frame_1080 = Image.fromarray(frame, mode="RGB").resize(
        (1920, 1080), Image.Resampling.BILINEAR
    )
    tracker_1080 = VisualTacticalPerceptionTracker(projector=proj)
    tracker_1080.observe(
        Image.fromarray(clean, mode="RGB").resize(
            (1920, 1080), Image.Resampling.BILINEAR
        )
    )
    obs_1080 = tracker_1080.observe(frame_1080)
    assert obs_1080["coarse_visual_grid"]["cells"][3][3][1] == 1


def test_clean_background_ema_and_unlit_full_hp_enemy_motion() -> None:
    """验证满血未亮血条的行进敌人通过 EMA 底图前景运动检出，且友军微动被抑制。"""
    tile_rects = build_tile_screen_rects((1280, 720), rows=6, cols=9)
    tracker = VisualTacticalPerceptionTracker(
        tile_rects=tile_rects,
        goal_positions=[(2, 0)],
    )
    deployed = [{"name": "星熊", "row": 2, "col": 2}]

    clean_bg = _make_clean_battle_canvas(1280, 720)
    # 放入站场干员立绘底图并建立干净开战参考帧
    ax, ay, aw, ah = (int(v) for v in tile_rects[2, 2])
    clean_bg[ay + 8 : ay + ah - 8, ax + 12 : ax + aw - 12] = (90, 96, 110)
    tracker.observe(clean_bg, deployed=deployed)

    # 第 2 拍：满血敌人在 (2, 6) 行进（无红血条），同时友军 (2, 2) 轻微呼吸晃动
    f1 = clean_bg.copy()
    ex, ey, ew, eh = (int(v) for v in tile_rects[2, 6])
    f1[ey + eh // 4 : ey + (3 * eh) // 4, ex + ew // 4 : ex + (3 * ew) // 4] = (
        185,
        180,
        172,
    )
    f1[ay + 10 : ay + 18, ax + 16 : ax + 28] = (118, 122, 136)
    obs1 = tracker.observe(f1, deployed=deployed)
    c_enemy = obs1["coarse_visual_grid"]["cells"][2][6]
    c_ally = obs1["coarse_visual_grid"]["cells"][2][2]

    assert c_enemy[1] == 0, "满血敌人未亮血条，hp_bar_detected 应为 0"
    assert c_enemy[0] >= 0.33, "帧间前景运动应捕获满血行进敌人"
    assert c_enemy[2] > 0.25
    assert c_ally[0] == 0.0, "已知友军轻微待机呼吸不得误报为敌情"

    # 第 3 拍：敌人离开 (2, 6) 进入 (2, 5)，原格归零、新格激活
    f2 = clean_bg.copy()
    nx, ny, nw, nh = (int(v) for v in tile_rects[2, 5])
    f2[ny + nh // 4 : ny + (3 * nh) // 4, nx + nw // 4 : nx + (3 * nw) // 4] = (
        185,
        180,
        172,
    )
    obs2 = tracker.observe(f2, deployed=deployed)
    assert obs2["coarse_visual_grid"]["cells"][2][6][0] == 0.0
    assert obs2["coarse_visual_grid"]["cells"][2][5][0] >= 0.33


def test_ally_coarse_hp_bar_tiers_and_sp_bar_immunity() -> None:
    """验证友方干员未亮条满血与蓝/绿血条 4 档粗量化及橙黄 SP 技力条抗干扰。"""
    rects = build_tile_screen_rects((1280, 720), rows=6, cols=9)
    target_rect = rects[3, 4]

    # 1. 满血未亮血条（仅画橙色 SP 满条）：不得将橙黄 SP 条误识为血条，应返回 1.0 / 0
    unlit_canvas = _make_clean_battle_canvas(1280, 720)
    tx, ty, tw, th = (int(v) for v in target_rect)
    unlit_canvas[ty + int(0.84 * th) : ty + int(0.84 * th) + 3, tx + 20 : tx + 60] = (
        245,
        192,
        38,
    )
    det_unlit = detect_ally_hp_bar(unlit_canvas, target_rect)
    assert det_unlit.bar_visible is False
    assert det_unlit.hp_ratio_coarse == 1.0
    assert det_unlit.under_pressure == 0

    # 2. 依次验证四档血量（满格亮蓝条 1.0、轻伤 0.75、半血 0.50、残血翠绿治疗态 0.25）
    cases = [
        (0.95, (46, 198, 245), 1.0, 0),
        (0.74, (46, 198, 245), 0.75, 1),
        (0.50, (46, 198, 245), 0.50, 1),
        (0.22, (52, 224, 112), 0.25, 1),
    ]
    for fill_r, bar_rgb, expected_tier, expected_pressure in cases:
        canvas = _make_clean_battle_canvas(1280, 720)
        _draw_ally_hp_and_sp_bars(
            canvas,
            target_rect,
            hp_fill_ratio=fill_r,
            color=bar_rgb,
            with_orange_sp_bar=True,
        )
        det = detect_ally_hp_bar(canvas, target_rect)
        assert det.bar_visible is True
        assert det.hp_ratio_coarse in ALLY_HP_COARSE_LEVELS
        assert det.hp_ratio_coarse == expected_tier
        assert det.under_pressure == expected_pressure


def test_ui_occlusion_and_camera_shift_anti_interference() -> None:
    """验证 HUD 遮挡区（红心/右上 2X/底牌栏/左详情面板）与镜头平移/全屏闪光零误报。"""
    # 构造覆盖到边缘 HUD 的宽幅网格以严格压测 UI 屏蔽掩码
    wide_rects = np.zeros((4, 4, 4), dtype=np.int32)
    for r in range(4):
        for c in range(4):
            wide_rects[r, c] = (c * 320, r * 180, 320, 180)

    tracker = VisualTacticalPerceptionTracker(tile_rects=wide_rects)
    clean = _make_clean_battle_canvas(1280, 720)
    tracker.observe(clean)

    hud_noisy = clean.copy()
    # 顶部中央生命红心（y=20..48, x=560..610）
    hud_noisy[20:26, 560:605] = (235, 42, 42)
    hud_noisy[27:30, 560:605] = (20, 20, 24)
    # 右上角 2X 倍速橙红高亮（y=24..60, x=1120..1210）
    hud_noisy[28:34, 1120:1190] = (238, 65, 35)
    # 底部手牌栏干员红色立绘（y=630..700, x=700..900）
    hud_noisy[640:646, 720:790] = (240, 48, 38)
    hud_noisy[647:651, 720:790] = (18, 18, 22)
    # 左侧干员详情面板展开时遮挡区（x=80..220, y=260..280）
    hud_noisy[265:270, 95:155] = (235, 50, 38)
    hud_noisy[271:274, 95:155] = (20, 20, 24)

    obs_hud = tracker.observe(hud_noisy, left_panel_open=True)
    assert obs_hud["coarse_visual_grid"]["active_enemy_tiles_count"] == 0

    # 全屏大招闪白 / 慢动作变暗抗干扰：不得将全屏亮度阶跃判成满屏运动敌情
    flash_frame = np.clip(clean.astype(np.int16) + 65, 0, 255).astype(np.uint8)
    obs_flash = tracker.observe(flash_frame)
    assert obs_flash["coarse_visual_grid"]["camera_shift_suppressed"] is True
    assert obs_flash["coarse_visual_grid"]["active_enemy_tiles_count"] == 0

    # camera_shift 变化时自动抑制运动差分并重置底图
    shifted_frame = np.roll(clean, shift=18, axis=1)
    tracker.observe(clean, camera_shift=[0.0, 0.0])
    obs_shift = tracker.observe(shifted_frame, camera_shift=[0.5, -0.25])
    assert obs_shift["coarse_visual_grid"]["camera_shift_suppressed"] is True
    assert obs_shift["coarse_visual_grid"]["active_enemy_tiles_count"] == 0


def test_battle_state_and_loop_runner_backward_compatible_mounting() -> None:
    """验证 battle_state 与 loop_runner 无帧保持旧契约，有帧自动挂载粗视觉字段。"""
    # 1. 无粗视觉字段时：绝不伪造 coarse_visual_grid 或 hp_ratio_coarse
    legacy_rec = battle_state_to_record(
        {
            "in_battle": True,
            "costs": 15,
            "deployed": [{"name": "芬", "row": 3, "col": 4}],
        },
        t_ms=1000,
    )
    assert "coarse_visual_grid" not in legacy_rec
    assert "hp_ratio_coarse" not in legacy_rec["deployed"][0]
    assert "under_pressure" not in legacy_rec["deployed"][0]

    legacy_synth = synthesize_battle_state(
        {"costs": 15},
        ["芬"],
        [{"type": "Deploy", "name": "芬", "location": [4, 3], "direction": "Right"}],
    )
    assert "coarse_visual_grid" not in legacy_synth
    assert "hp_ratio_coarse" not in legacy_synth["deployed"][0]

    # 2. 有截图与视觉检测器时：自动在 battle_decision_loop 中注入粗敌情与友军残血档位
    stage = MilestoneStage(
        stage_id="main_01-07",
        stage_code="1-7",
        ref_job_id=107,
        ref_episode_dir="",
        total_proxy=4,
        opers=[{"name": "芬", "skill": 1}],
    )
    _, det = _build_stage_visual_detectors(stage, driver_cfg={})
    assert det is not None

    cam = BattleCameraModel.default_720p(rows=8, cols=12)
    rects = build_tile_screen_rects((1280, 720), projector=cam)
    clean_f = _make_clean_battle_canvas(1280, 720)
    combat_f = clean_f.copy()
    # 在 (3, 6) 画敌方红血条，在已部署 "芬" 的 (3, 4) 画 25% 危急残血蓝条
    _draw_enemy_hp_bar(combat_f, rects[3, 6], fill_ratio=0.6)
    _draw_ally_hp_and_sp_bars(combat_f, rects[3, 4], hp_fill_ratio=0.22)

    captured_states: list[dict[str, Any]] = []

    class _InspectPolicy:
        def decide(
            self,
            battle_state: dict[str, Any],
            history: list[dict[str, Any]],
            *,
            t: int,
        ) -> dict[str, Any] | None:
            del t
            captured_states.append(battle_state)
            if not history:
                return {
                    "type": "Deploy",
                    "name": "芬",
                    "location": [4, 3],
                    "direction": "Right",
                }
            return None

    class _NoopBackend:
        @property
        def name(self) -> str:
            return "noop"

        def is_available(self) -> bool:
            return True

        def touch_down(self, contact: int, x: int, y: int) -> None:
            del contact, x, y

        def touch_move(self, contact: int, x: int, y: int) -> None:
            del contact, x, y

        def touch_up(self, contact: int) -> None:
            del contact

        def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
            del x, y, hold_ms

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
            del x1, y1, x2, y2, duration_ms, steps, hold_end_ms

        def key_press(self, android_keycode: int) -> None:
            del android_keycode

    ctrl = ArknightsTouchController(
        _NoopBackend(),
        mapper=CoordinateMapper(1280, 720, 1280, 720),
        sleep_fn=lambda _s: None,
    )
    ch = PurePythonActionChannel(
        "1-7",
        controller=ctrl,
        projector=cam,
        device_width=1280,
        device_height=720,
    )
    cfg = LoopRunConfig(
        heartbeat_s=1.0,
        chain_timeout_s=60.0,
        shell_timeout_s=30.0,
        settle_timeout_s=30.0,
        pre_retry_attempts=1,
        pre_retry_idle_wait_s=1.0,
        no_state_timeout_ticks=5,
        max_model_actions=16,
        support_unit_usage=0,
        channel_mode="pure_touch",
        verify_deploy_dp=False,
    )
    samples = [
        TickSample(
            {"in_battle": True, "costs": 20, "kills": 0, "t_ms": 0},
            frame=clean_f,
        ),
        TickSample(
            {"in_battle": True, "costs": 12, "kills": 1, "t_ms": 2000},
            frame=combat_f,
        ),
    ]
    battle_decision_loop(
        channel=ch,
        policy=_InspectPolicy(),
        tick_samples=samples,
        cfg=cfg,
        squad_names=["芬"],
        skill_ready_detector=det,
    )

    assert len(captured_states) == 2
    second_st = captured_states[1]
    assert "coarse_visual_grid" in second_st
    assert second_st["coarse_visual_grid"]["cells"][3][6][1] == 1
    dep_fen = second_st["deployed"][0]
    assert dep_fen["name"] == "芬"
    assert dep_fen["hp_ratio_coarse"] == 0.25
    assert dep_fen["under_pressure"] == 1

    # 落盘记录规范化后同样保留粗视觉网格与粗血量档位
    disk_rec = battle_state_to_record(second_st, t_ms=2000, stage_code="1-7")
    assert disk_rec["coarse_visual_grid"]["active_enemy_tiles_count"] >= 1
    assert disk_rec["deployed"][0]["hp_ratio_coarse"] == 0.25
    assert disk_rec["deployed"][0]["under_pressure"] == 1


def test_screenshot_file_smoke_and_zero_maa_runtime_dependency(tmp_path: Path) -> None:
    """历史/真实 PNG 截图文件读写冒烟 + 100% 零 maacore / asst 运行时导入断言。"""
    proj = _make_stage_projector()
    tracker = VisualTacticalPerceptionTracker(projector=proj)

    # 1. PNG 文件解码全链路冒烟
    png_path = tmp_path / "battle_smoke_720p.png"
    smoke_canvas = _make_clean_battle_canvas(1280, 720)
    rects = build_tile_screen_rects((1280, 720), projector=proj)
    _draw_enemy_hp_bar(smoke_canvas, rects[3, 5], fill_ratio=0.75)
    Image.fromarray(smoke_canvas, mode="RGB").save(png_path)

    with Image.open(png_path) as pil_img:
        res = tracker.observe(
            pil_img, deployed=[{"name": "桃金娘", "row": 4, "col": 3}]
        )
    assert res["coarse_visual_grid"]["rows"] == 8
    assert res["coarse_visual_grid"]["cols"] == 11

    # 2. 若环境变量提供外部历史真机截图路径，同步执行真机帧冒烟
    ext_png = os.environ.get("ARK_VISUAL_SMOKE_PNG", "").strip()
    if ext_png and Path(ext_png).is_file():
        tracker.reset()
        with Image.open(ext_png) as real_img:
            real_obs = tracker.observe(real_img)
        cvg = real_obs["coarse_visual_grid"]
        assert cvg["rows"] > 0 and cvg["cols"] > 0
        tensor_4c = coarse_visual_grid_to_v10_tensor(cvg)
        assert tensor_4c.shape[0] == 4
        assert np.isfinite(tensor_4c).all()

    # 3. 断言进程内未加载任何 maacore / asst 模块
    forbidden = [
        mod_name
        for mod_name in sys.modules
        if mod_name == "asst"
        or mod_name.startswith("asst.")
        or "maacore" in mod_name.lower()
    ]
    assert forbidden == [], f"检测到违规 MAA 运行时依赖: {forbidden}"


def test_1080p_fast_stride_under_50ms_and_uint8_underflow_immunity() -> None:
    """验证 1080p 零拷贝 ::2 极速路径 <50ms、显式框缩放对齐及 uint8 减法零下溢。"""
    import statistics
    import time

    from bridge.visual_tactical_perception import (
        build_battle_ui_valid_mask,
        detect_enemy_hp_bar_in_roi,
    )

    proj = _make_stage_projector()
    clean_1080 = _make_clean_battle_canvas(1920, 1080)
    rects_1080 = build_tile_screen_rects((1920, 1080), projector=proj)

    combat_1080 = clean_1080.copy()
    _draw_enemy_hp_bar(combat_1080, rects_1080[3, 4], fill_ratio=0.75)
    _draw_ally_hp_and_sp_bars(combat_1080, rects_1080[4, 2], hp_fill_ratio=0.48)
    # 满血行进敌人色块 (3, 7)
    ex, ey, ew, eh = (int(v) for v in rects_1080[3, 7])
    combat_1080[
        ey + eh // 4 : ey + (3 * eh) // 4,
        ex + ew // 4 : ex + (3 * ew) // 4,
    ] = (
        188,
        182,
        175,
    )

    tracker_fast = VisualTacticalPerceptionTracker(projector=proj, max_work_width=1280)
    tracker_full = VisualTacticalPerceptionTracker(projector=proj, max_work_width=2560)
    deployed = [{"name": "塞雷娅", "row": 4, "col": 2}]
    hand_rects = [[1710, 910, 140, 155]]

    tracker_fast.observe(clean_1080, deployed=deployed, hand_rects=hand_rects)
    tracker_full.observe(clean_1080, deployed=deployed, hand_rects=hand_rects)

    lats_ms: list[float] = []
    obs_fast: dict[str, Any] = {}
    for _ in range(15):
        t0 = time.perf_counter()
        obs_fast = tracker_fast.observe(
            combat_1080, deployed=deployed, hand_rects=hand_rects
        )
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
    obs_full = tracker_full.observe(
        combat_1080, deployed=deployed, hand_rects=hand_rects
    )

    assert statistics.median(lats_ms) < 50.0
    cvg_f = obs_fast["coarse_visual_grid"]
    cvg_u = obs_full["coarse_visual_grid"]
    assert cvg_f["cells"][3][4][1] == 1 and cvg_u["cells"][3][4][1] == 1
    assert cvg_f["cells"][3][7][0] >= 0.33 and cvg_u["cells"][3][7][0] >= 0.33
    assert obs_fast["ally_status_by_name"]["塞雷娅"]["hp_ratio_coarse"] == 0.50

    # 显式传入 1080p frame 空间 tile_rects 时，::2 工作分辨率同样精确缩放对齐
    tr_explicit = VisualTacticalPerceptionTracker(
        tile_rects=rects_1080, coord_space="frame", max_work_width=1280
    )
    tr_explicit.observe(clean_1080)
    obs_exp = tr_explicit.observe(combat_1080)
    assert obs_exp["coarse_visual_grid"]["cells"][3][4][1] == 1

    # uint8 无符号下溢边界压测：构造 R < G / R < B / B < R / G < R 的极端对比像素块
    tricky = np.full((240, 320, 3), 40, dtype=np.uint8)
    # B=10 < R=120 但 G=200 >= 170（翠绿治疗条）：不应因 uint8(B - R) 下溢破坏其它分支
    # 反之 R=120, G=10, B=10（R<=145 非友军条，且 R<175 非敌军条）：两项均严格为 False
    tricky[80:86, 90:150] = (120, 10, 10)
    tricky[100:106, 90:150] = (40, 160, 150)  # max_gb=160 < 170
    vm = build_battle_ui_valid_mask((240, 320))
    assert detect_enemy_hp_bar_in_roi(tricky, vm, (70, 70, 100, 70)).detected is False
    assert (
        detect_ally_hp_bar(tricky, (70, 70, 100, 70), valid_mask=vm).bar_visible
        is False
    )
