"""纯视觉手牌栏识别器、2X 双三角倍速检测及 loop_runner 手牌闭环防错位单测。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ark_core.perception import (
    HudRecognizer,
    VisualHandBarRecognizer,
    detect_card_cooling,
    detect_card_token_badge,
)


def _draw_synthetic_card(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    base_rgb: tuple[int, int, int],
    *,
    pattern_seed: int = 0,
    cooling: bool = False,
    token: bool = False,
) -> None:
    """在 720p 合成底栏上绘制带有唯一纹理、顶边框、可选冷却红罩或 token 角标的卡片。"""
    rng = np.random.default_rng(pattern_seed)
    h = y2 - y1
    w = x2 - x1
    # 清晰顶框边（y1-2..y1 暗、y1..y1+2 亮）
    if y1 >= 3:
        canvas[y1 - 3 : y1, x1:x2] = (20, 20, 25)
    canvas[y1 : y1 + 2, x1:x2] = (225, 225, 230)
    # 竖向分割线
    if x1 >= 2:
        canvas[y1:y2, x1 - 2 : x1] = (15, 15, 18)

    patch = np.zeros((h, w, 3), dtype=np.float32)
    patch[:, :, 0] = base_rgb[0]
    patch[:, :, 1] = base_rgb[1]
    patch[:, :, 2] = base_rgb[2]
    # 空间特征块（确保每名干员在 RGB NCC 与色度分布上可唯一区分）
    gx = np.linspace(-1.0, 1.0, w)[None, :]
    gy = np.linspace(-1.0, 1.0, h)[:, None]
    patch[:, :, 0] += 45.0 * np.sin((pattern_seed + 1) * 1.7 * gx + gy)
    patch[:, :, 1] += 45.0 * np.cos((pattern_seed + 2) * 1.3 * gy - gx)
    patch[:, :, 2] += 35.0 * np.sin((pattern_seed + 3) * (gx + gy))
    patch += rng.normal(0.0, 6.0, size=(h, w, 3))
    patch = np.clip(patch, 15, 240)

    # 左上角职业图标（正常卡黑白灰，无红偏）
    patch[2:24, 3:25] = 40.0
    patch[6:18, 7:19] = 210.0

    if cooling:
        # 明日方舟冷却红罩覆盖整卡（含左上角与底部）
        patch[:, :, 0] = np.clip(patch[:, :, 0] * 0.5 + 115.0, 100, 240)
        patch[:, :, 1] = np.clip(patch[:, :, 1] * 0.25 + 18.0, 10, 65)
        patch[:, :, 2] = np.clip(patch[:, :, 2] * 0.25 + 18.0, 10, 65)
        # 居中白色倒计时数字块
        patch[46:72, int(w * 0.30) : int(w * 0.70)] = 248.0

    if token:
        # 右下角醒目白色 X3 计数角标（白像素比例 >= 0.15）
        patch[h - 18 : h - 4, w - 26 : w - 6] = 245.0

    canvas[y1:y2, x1:x2] = patch.astype(np.uint8)


def _save_avatar(path: Path, base_rgb: tuple[int, int, int], pattern_seed: int) -> None:
    arr = np.zeros((120, 120, 3), dtype=np.uint8)
    _draw_synthetic_card(arr, 0, 0, 120, 120, base_rgb, pattern_seed=pattern_seed)
    Image.fromarray(arr).save(path)


def test_detect_cooling_and_token_badge() -> None:
    red_hair_op = np.zeros((118, 118, 3), dtype=np.uint8)
    # 红发干员中部偏红，但左上职业图标仍为黑白灰，不得误判为冷却卡
    _draw_synthetic_card(red_hair_op, 0, 0, 118, 118, (205, 65, 55), pattern_seed=7)
    is_cool_op, _ = detect_card_cooling(red_hair_op)
    is_tok_op, _ = detect_card_token_badge(red_hair_op)
    assert is_cool_op is False
    assert is_tok_op is False

    cooling_card = np.zeros((118, 118, 3), dtype=np.uint8)
    _draw_synthetic_card(
        cooling_card, 0, 0, 118, 118, (120, 130, 140), pattern_seed=2, cooling=True
    )
    is_cool, metrics = detect_card_cooling(cooling_card)
    assert is_cool is True
    assert metrics[0] >= 0.60 and metrics[1] >= 0.65 and metrics[2] >= 0.55

    crate_card = np.zeros((118, 118, 3), dtype=np.uint8)
    _draw_synthetic_card(
        crate_card, 0, 0, 118, 118, (100, 105, 110), pattern_seed=9, token=True
    )
    is_tok, br_w = detect_card_token_badge(crate_card)
    assert is_tok is True
    assert br_w >= 0.058


def test_visual_hand_bar_same_cost_tie_and_cross_frame_tracking(tmp_path: Path) -> None:
    # 构造 4 名干员（其中 opB 与 opC 同费 11，且按与字母顺序相反的方式排在手牌中）+ 1 个障碍物 token
    roster = [
        {"name": "高费盾", "id": "char_t1", "cost": 20},
        {"name": "同费甲", "id": "char_t2", "cost": 11},
        {"name": "同费乙", "id": "char_t3", "cost": 11},
        {"name": "低费先锋", "id": "char_t4", "cost": 9},
    ]
    colors = {
        "char_t1": ((60, 140, 190), 1),
        "char_t2": ((195, 70, 65), 2),
        "char_t3": ((75, 185, 110), 3),
        "char_t4": ((170, 130, 210), 4),
    }
    for cid, (rgb, seed) in colors.items():
        _save_avatar(tmp_path / f"{cid}.png", rgb, seed)

    # 帧 1：从右往左 [障碍物(token), 高费盾(20), 同费乙(11), 同费甲(11), 低费先锋(9)]（共 5 张卡）
    f1 = np.full((720, 1280, 3), 25, dtype=np.uint8)
    step = 118.67
    order_f1 = [
        ("token", (95, 95, 100), 99, False, True),
        ("高费盾", *colors["char_t1"], False, False),
        ("同费乙", *colors["char_t3"], False, False),
        ("同费甲", *colors["char_t2"], False, False),
        ("低费先锋", *colors["char_t4"], False, False),
    ]
    for s, (_nm, rgb, seed, cool, tok) in enumerate(order_f1):
        x2 = int(round(1280.0 - s * step))
        x1 = int(round(1280.0 - (s + 1) * step))
        _draw_synthetic_card(f1, x1, 600, x2, 718, rgb, pattern_seed=seed, cooling=cool, token=tok)

    rec = VisualHandBarRecognizer(avatar_dirs=[tmp_path])
    snap1 = rec.recognize_hand(f1, roster, deployed_names=set())
    assert snap1.total_visible_cards == 5
    assert snap1.token_slot_indices == (0,)
    # 精准区分同费 11 的「同费乙」与「同费甲」
    assert snap1.operator_names_r2l == ("高费盾", "同费乙", "同费甲", "低费先锋")
    assert snap1.by_name["同费乙"].slot_index == 2
    assert snap1.by_name["同费甲"].slot_index == 3

    # 帧 2：假设「高费盾」部署离手，「低费先锋」撤退进入冷却，最左侧新增一个召唤物 token（共 5 卡）
    f2 = np.full((720, 1280, 3), 25, dtype=np.uint8)
    order_f2 = [
        ("token_r", (95, 95, 100), 99, False, True),
        ("同费乙", *colors["char_t3"], False, False),
        ("同费甲", *colors["char_t2"], False, False),
        ("低费先锋", *colors["char_t4"], True, False),
        ("token_l", (140, 145, 150), 88, False, True),
    ]
    for s, (_nm, rgb, seed, cool, tok) in enumerate(order_f2):
        x2 = int(round(1280.0 - s * step))
        x1 = int(round(1280.0 - (s + 1) * step))
        _draw_synthetic_card(f2, x1, 600, x2, 718, rgb, pattern_seed=seed, cooling=cool, token=tok)

    snap2 = rec.recognize_hand(f2, roster, deployed_names={"高费盾"})
    assert snap2.total_visible_cards == 5
    assert snap2.token_slot_indices == (0, 4)
    assert snap2.operator_names_r2l == ("同费乙", "同费甲", "低费先锋")
    assert snap2.cooling_names == ("低费先锋",)
    assert snap2.by_name["同费乙"].slot_index == 1
    assert snap2.by_name["同费甲"].slot_index == 2

    # 离手核验：高费盾应确认离手 True；同费乙仍在手牌应返回 False
    left_shield, _ = rec.verify_operator_left_hand(
        f2, "高费盾", roster, pre_snapshot=snap1, deployed_names={"高费盾"}
    )
    left_b, _ = rec.verify_operator_left_hand(
        f2, "同费乙", roster, pre_snapshot=snap1, deployed_names={"高费盾", "同费乙"}
    )
    assert left_shield is True
    assert left_b is False
    assert "MaaCore" not in sys.modules


def test_hud_detect_speed_2x_white_double_triangle() -> None:
    hud = HudRecognizer()
    sx, sy, sw, sh = hud.config.speed_roi

    # 构造 1X 白字深灰按钮（下方仅 1 个窄三角：列跨度 16px）
    f1x = np.full((720, 1280, 3), 25, dtype=np.uint8)
    f1x[sy : sy + sh, sx : sx + sw] = (55, 58, 62)
    f1x[sy + 8 : sy + 26, sx + 22 : sx + 28] = 245
    f1x[sy + 37 : sy + 49, sx + 32 : sx + 48] = 245
    assert hud._detect_speed_2x(f1x) is False

    # 构造 2X 白字深灰按钮（下方双三角 ▶▶：列跨度 30px、白像素 >= 240）
    f2x = np.full((720, 1280, 3), 25, dtype=np.uint8)
    f2x[sy : sy + sh, sx : sx + sw] = (55, 58, 62)
    f2x[sy + 37 : sy + 49, sx + 22 : sx + 37] = 245
    f2x[sy + 37 : sy + 49, sx + 38 : sx + 53] = 245
    assert hud._detect_speed_2x(f2x) is True

    # 覆盖边界分支（tri_col_span=22, tri_white_px=176 -> 触发 self.ocr.recognize_int）
    f_edge = np.full((720, 1280, 3), 25, dtype=np.uint8)
    f_edge[sy : sy + sh, sx : sx + sw] = (55, 58, 62)
    f_edge[sy + 38 : sy + 46, sx + 24 : sx + 46] = 245
    assert hud._detect_speed_2x(f_edge) is False


def test_loop_runner_visual_hand_bypass_ghost_revert_and_backoff() -> None:
    from bridge.loop_runner import LoopRunConfig, TickSample, battle_decision_loop

    class _FakeHandRec:
        def __init__(self) -> None:
            self.left_calls = 0

        def reset(self) -> None:
            pass

        def recognize_hand(self, frame: Any, roster: Any, *, deployed_names: Any = None) -> Any:
            from ark_core.perception.hand_bar import HandCardVisualSlot, VisualHandBarSnapshot

            dep = set(deployed_names or ())
            slots = []
            by_name = {}
            ops = []
            idx = 0
            for op in roster:
                nm = op["name"]
                if nm in dep:
                    continue
                sl = HandCardVisualSlot(
                    slot_index=idx,
                    x1=1160 - idx * 118,
                    y1=600,
                    x2=1278 - idx * 118,
                    y2=718,
                    center_xy_720p=(1219.0 - idx * 118, 659.0),
                    total_visible_cards=2 - len(dep),
                    is_cooling=(nm == "冷却先锋"),
                    is_token=False,
                    matched_name=nm,
                    matched_id=op.get("id"),
                    match_confidence=0.95,
                )
                slots.append(sl)
                by_name[nm] = sl
                ops.append(nm)
                idx += 1
            return VisualHandBarSnapshot(
                total_visible_cards=len(slots),
                step_px=118.67,
                slots=tuple(slots),
                by_name=by_name,
                operator_names_r2l=tuple(ops),
            )

        def verify_operator_left_hand(
            self, frame: Any, op_name: str, roster: Any, **kw: Any
        ) -> tuple[bool, dict[str, Any]]:
            self.left_calls += 1
            # 确认干员已真实离开手牌（即使 DP OCR 读数噪声未扣减，也不得误撤回）
            return True, {"left_hand": True}

    class _FakeChannel:
        opens = 1
        _use_pause_for_deploy = False

        def __init__(self) -> None:
            self.pushed: list[list[dict[str, Any]]] = []
            self.last_ctx: dict[str, Any] = {}

        def update_context(
            self, synth_state: dict[str, Any], history: list[dict[str, Any]]
        ) -> None:
            self.last_ctx = synth_state

        def push_actions(self, actions: list[dict[str, Any]]) -> bool:
            self.pushed.append(actions)
            return True

    class _OneShotPolicy:
        def __init__(self) -> None:
            self.seen_hands: list[list[dict[str, Any]]] = []
            self.done = False

        def decide(
            self, synth_state: dict[str, Any], history: list[dict[str, Any]], *, t: int
        ) -> dict[str, Any] | None:
            self.seen_hands.append(list(synth_state.get("hand") or []))
            if not self.done:
                self.done = True
                return {
                    "type": "Deploy",
                    "name": "主输出",
                    "location": [2, 5],
                    "direction": "Right",
                }
            return None

    frame_dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 故意在部署后让 DP OCR 保持 25（噪声不降），验证视觉离手核验能阻止幽灵撤回
    samples = [
        TickSample(
            state={"costs": 22, "kills": 0, "life": 3, "t_ms": 1000, "in_battle": True},
            frame=frame_dummy,
        ),
        TickSample(
            state={"costs": 24, "kills": 0, "life": 3, "t_ms": 2000, "in_battle": True},
            frame=frame_dummy,
        ),
        TickSample(
            state={"costs": 25, "kills": 0, "life": 3, "t_ms": 3000, "in_battle": True},
            frame=frame_dummy,
        ),
        TickSample(
            state={"costs": 25, "kills": 1, "life": 3, "t_ms": 4000, "in_battle": True},
            frame=frame_dummy,
        ),
        TickSample(
            state={"costs": 26, "kills": 2, "life": 3, "t_ms": 5000, "in_battle": True},
            frame=frame_dummy,
        ),
    ]
    ch = _FakeChannel()
    pol = _OneShotPolicy()
    hrec = _FakeHandRec()
    stats = battle_decision_loop(
        channel=ch,
        policy=pol,
        tick_samples=samples,
        cfg=LoopRunConfig(
            heartbeat_s=0.1,
            chain_timeout_s=60.0,
            shell_timeout_s=30.0,
            settle_timeout_s=30.0,
            pre_retry_attempts=1,
            pre_retry_idle_wait_s=1.0,
            no_state_timeout_ticks=10,
            max_model_actions=32,
            support_unit_usage=0,
            gate_change_ticks=2,
            freeze_ticks=10,
            verify_deploy_dp=True,
        ),
        squad_names=["主输出", "冷却先锋"],
        stage_meta={"cost_by_name": {"主输出": 22, "冷却先锋": 11}},
        hand_bar_recognizer=hrec,
    )
    assert hrec.left_calls == 1
    assert stats.unverified_deploys_reverted == 0
    assert stats.actions_sent == 1
    # 验证视觉冷却先锋被置 cooling=True/available=False，主输出注入真实 rect
    first_hand = {h["name"]: h for h in pol.seen_hands[0]}
    assert first_hand["冷却先锋"]["cooling"] is True
    assert first_hand["冷却先锋"]["available"] is False
    assert first_hand["主输出"]["rect"] == [1160, 600, 118, 118]


def test_visual_hand_bar_13_card_overflow_locks_right_side_and_splits_low_cost_tie(
    tmp_path: Path,
) -> None:
    """12 干员 + 1 障碍物 = 13 卡（仅露出右侧 12 槽）时，高费卡必须严格锁定且低费截断组不错位。"""
    roster = [
        {"name": "op21a", "id": "char_o1", "cost": 21},
        {"name": "op21b", "id": "char_o2", "cost": 21},
        {"name": "op19a", "id": "char_o3", "cost": 19},
        {"name": "op19b", "id": "char_o4", "cost": 19},
        {"name": "op19c", "id": "char_o5", "cost": 19},
        {"name": "op16", "id": "char_o6", "cost": 16},
        {"name": "op12", "id": "char_o7", "cost": 12},
        {"name": "op11", "id": "char_o8", "cost": 11},
        {"name": "op10", "id": "char_o9", "cost": 10},
        {"name": "op9a", "id": "char_o10", "cost": 9},
        {"name": "op9b", "id": "char_o11", "cost": 9},
        {"name": "op9c_offscreen", "id": "char_o12", "cost": 9},
    ]
    palette = [
        (60, 140, 190),
        (190, 140, 60),
        (100, 80, 180),
        (200, 95, 115),
        (210, 65, 55),
        (165, 195, 220),
        (185, 70, 90),
        (215, 110, 60),
        (210, 190, 100),
        (70, 65, 85),
        (215, 220, 225),
        (45, 130, 85),
    ]
    for idx, op in enumerate(roster):
        _save_avatar(tmp_path / f"{op['id']}.png", palette[idx], idx + 1)

    # 屏上 12 槽：slot 0 = 障碍物 token，slot 1..11 = 前 11 名干员（op9c_offscreen 被挤出最左屏外）
    f = np.full((720, 1280, 3), 25, dtype=np.uint8)
    step = 1280.0 / 12.0
    vis_order = [
        ("crate", (95, 95, 100), 99, True),
        *[(roster[i]["name"], palette[i], i + 1, False) for i in range(11)],
    ]
    for s, (_nm, rgb, seed, is_tok) in enumerate(vis_order):
        x2 = int(round(1280.0 - s * step))
        x1 = max(0, int(round(1280.0 - (s + 1) * step)))
        _draw_synthetic_card(f, x1, 608, x2, 718, rgb, pattern_seed=seed, token=is_tok)

    rec = VisualHandBarRecognizer(avatar_dirs=[tmp_path])
    snap = rec.recognize_hand(f, roster, deployed_names=set())
    assert snap.total_visible_cards == 12
    assert snap.token_slot_indices == (0,)
    # 关键断言：唯一费用 op10（slot 9）、op11（slot 8）等绝不被左移错配；
    # 3 选 2 的 9 费截断组精准识别出在屏内的 op9a / op9b，并将屏外 op9c_offscreen 排除！
    assert snap.by_name["op10"].slot_index == 9
    assert snap.by_name["op11"].slot_index == 8
    assert snap.by_name["op12"].slot_index == 7
    assert snap.by_name["op16"].slot_index == 6
    assert "op9a" in snap.by_name and "op9b" in snap.by_name
    assert "op9c_offscreen" not in snap.by_name

