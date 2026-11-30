"""阻断画面看门狗单测（2026-10-20 卡死自愈层）。

全部用 numpy 程序化合成假图（配色/几何仿真实特征，素材红线：真实截图
一个像素都不进 git）。覆盖三类阻断器命中、负样本不误报、消解点映射、
哨兵双确认/点屏预算/截图失败容错，以及 battle_result 三支推导。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bridge.blocker_watchdog import (
    BLOCKER_KINDS,
    BLOCKER_PRTS_LEVEL_LOW,
    BLOCKER_SETTLE_LOST,
    BLOCKER_STORY_FREEZE,
    BLOCKER_SYNC_UPDATED,
    DISMISS_TAPS,
    FREEZE_TAP_TIMES,
    FREEZE_TAP_XY,
    BlockerSentry,
    detect_blocker,
    resolve_battle_result,
    resolve_settlement_metadata,
)

# ---------------------------------------------------------------------------
# 合成假图（1920x1080 基线）
# ---------------------------------------------------------------------------


def _canvas(color: tuple[int, int, int]) -> np.ndarray:
    """纯色底画布。"""
    a = np.empty((1080, 1920, 3), dtype=np.uint8)
    a[:] = color
    return a


def prts_img() -> np.ndarray:
    """仿「PRTS提示：干员等级过低」：暗底 + 暗红通栏横幅 + 黄字块 + 警示图标。"""
    a = _canvas((45, 42, 40))
    a[355:690, :] = (135, 18, 12)  # 暗红横幅带（实测 y355-690）
    a[400:600, 470:560] = (255, 170, 30)  # 橙黄圆环（警示图标）
    a[480:620, 560:610] = (240, 240, 240)  # 白三角（警示图标）
    a[545:635, 660:1220] = (255, 205, 0)  # 黄字黑底（"干员等级过低"）
    return a


def lost_img() -> np.ndarray:
    """仿判负结算屏：暖色暗底 + 左中大白字块 + 右侧提示白字块。"""
    a = _canvas((68, 52, 44))  # 暖暗模糊底（实测场景色）
    a[455:545, 190:660] = (235, 235, 235)  # "任务失败" 大白字
    a[560:595, 100:460] = (225, 225, 225)  # "MISSION FAILED" 次行
    a[400:560, 1150:1620] = (230, 230, 230)  # 右侧提示框白字
    return a


def sync_img() -> np.ndarray:
    """仿「数据已更新」：暗底 + 中央灰底白字框 + (960,980) 圆形 ✓ 按钮。"""
    a = _canvas((55, 52, 58))
    a[380:560, 640:1280] = (95, 95, 100)  # 灰底对话框
    a[415:425, 740:1180] = (245, 245, 245)  # 白字行 1
    a[445:455, 740:1180] = (245, 245, 245)  # 白字行 2
    yy, xx = np.mgrid[940:1020, 920:1000]
    d2 = (yy - 980) ** 2 + (xx - 960) ** 2
    patch = a[940:1020, 920:1000]
    patch[(d2 >= 26**2) & (d2 <= 44**2)] = (205, 205, 210)  # 圆环
    patch[d2 < 20**2] = (70, 70, 75)  # 按钮内底
    a[975:985, 952:970] = (245, 245, 245)  # 勾（少量白像素）
    return a


def win_img() -> np.ndarray:
    """仿胜利结算亮屏（负样本）：高亮度 + 暖色 + 大块白/金面板。"""
    a = _canvas((175, 160, 140))
    a[300:500, 200:900] = (240, 240, 240)  # 亮面板
    a[500:700, 1000:1700] = (255, 215, 90)  # 金色饰带
    return a


def home_img() -> np.ndarray:
    """仿游戏主页（负样本）：亮、冷色倾向、左上有小块红色新闻条。"""
    a = _canvas((150, 145, 155))
    a[850:950, 20:320] = (190, 40, 40)  # 小块红新闻条（非通栏）
    a[200:700, 560:960] = (45, 45, 60)  # 看板立绘暗块
    return a


def night_warm_img() -> np.ndarray:
    """仿暖色夜战帧（负样本）：暖且暗但没有任何白字块。"""
    a = _canvas((70, 55, 50))
    a[600:800, 300:900] = (95, 60, 40)  # 火光/岩浆色斑
    return a


# ---------------------------------------------------------------------------
# detect_blocker：命中与误报
# ---------------------------------------------------------------------------


def test_detect_prts_level_low() -> None:
    """红横幅假图命中 prts_level_low（PIL 与 numpy 输入都支持）。"""
    assert detect_blocker(prts_img()) == BLOCKER_PRTS_LEVEL_LOW
    assert detect_blocker(Image.fromarray(prts_img())) == BLOCKER_PRTS_LEVEL_LOW


def test_detect_settle_lost() -> None:
    """判负结算假图（含 ap=0 灰紫微暖暗底）命中 settle_lost，带暂停钮不误报。"""
    assert detect_blocker(lost_img()) == BLOCKER_SETTLE_LOST
    # 仿 ap=0 教学失败页：微暖暗底 (69, 57, 63) + 左白字 + 右两行白字（约 0.06）
    ap0 = _canvas((69, 57, 63))
    ap0[455:545, 190:660] = (235, 235, 235)
    ap0[420:448, 1160:1540] = (230, 230, 230)
    ap0[500:528, 1160:1510] = (230, 230, 230)
    assert detect_blocker(ap0) == BLOCKER_SETTLE_LOST
    # 叠加右上角局内暂停双竖线亮图标时必须排除，确保正常局内画面零误报
    hud = ap0.copy()
    hud[60:98, 1785:1830] = (245, 245, 245)
    assert detect_blocker(hud) is None


def test_detect_ap0_real_failure_screenshot_offline_regression() -> None:
    """若通过环境变量提供本地 0 理智失败页原图，离线回归校验命中且正常帧零误报。"""
    import os

    raw_path = os.environ.get("ARK_OFFLINE_AP0_FAIL_SHOT", "").strip()
    if not raw_path:
        pytest.skip("未设置 ARK_OFFLINE_AP0_FAIL_SHOT，跳过本地原图离线回归")
    ap0_shot = Path(raw_path)
    if not ap0_shot.is_file():
        pytest.skip("指定的离线回归样本不存在")
    with Image.open(ap0_shot) as fail_im:
        assert detect_blocker(fail_im) == BLOCKER_SETTLE_LOST
    normal_shot = ap0_shot.parent / "005_tick.png"
    if normal_shot.is_file():
        with Image.open(normal_shot) as battle_im:
            assert detect_blocker(battle_im) is None


def test_detect_sync_updated() -> None:
    """同步弹窗假图命中 sync_updated。"""
    assert detect_blocker(sync_img()) == BLOCKER_SYNC_UPDATED


def test_detect_negatives() -> None:
    """胜利亮屏 / 主页 / 暖色夜战帧：全部不误报。"""
    assert detect_blocker(win_img()) is None
    assert detect_blocker(home_img()) is None
    assert detect_blocker(night_warm_img()) is None


def test_detect_partial_features_not_enough() -> None:
    """缺一两个特征时不命中（多条件组合的防误报语义）。"""
    # 只有红横幅，没有黄字块与图标 → 不算 prts 弹窗
    a = _canvas((45, 42, 40))
    a[355:690, :] = (135, 18, 12)
    assert detect_blocker(a) is None
    # 暖暗底 + 只有左白块 → 不算判负屏
    a2 = _canvas((68, 52, 44))
    a2[455:545, 190:660] = (235, 235, 235)
    assert detect_blocker(a2) is None
    # 只有圆环，没有对话框 → 不算同步弹窗
    a3 = _canvas((55, 52, 58))
    yy, xx = np.mgrid[940:1020, 920:1000]
    d2 = (yy - 980) ** 2 + (xx - 960) ** 2
    a3[940:1020, 920:1000][(d2 >= 26**2) & (d2 <= 44**2)] = (205, 205, 210)
    a3[940:1020, 920:1000][d2 < 20**2] = (70, 70, 75)
    assert detect_blocker(a3) is None


def test_detect_wrong_size_returns_none() -> None:
    """非 1920x1080 基线一律不检出（宁可漏检不可误检）。"""
    small = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert detect_blocker(small) is None
    gray = np.zeros((1080, 1920), dtype=np.uint8)
    assert detect_blocker(gray) is None


def test_dismiss_tap_mapping() -> None:
    """每个阻断器都有消解点；同步弹窗必须点 ✓ 按钮位，其余点右下空旷区。"""
    assert set(DISMISS_TAPS) == set(BLOCKER_KINDS)
    assert DISMISS_TAPS[BLOCKER_SYNC_UPDATED] == (960, 980)
    assert DISMISS_TAPS[BLOCKER_PRTS_LEVEL_LOW] == (1660, 1000)
    assert DISMISS_TAPS[BLOCKER_SETTLE_LOST] == (1660, 1000)


# ---------------------------------------------------------------------------
# BlockerSentry：双确认 / 预算 / 容错 / 记账
# ---------------------------------------------------------------------------


class _FakeDriver:
    """按脚本依次返回帧（脚本耗尽后重复最后一帧）；记录所有点屏。"""

    def __init__(self, frames: list) -> None:
        self._frames = list(frames)
        self._calls = 0
        self.taps: list[tuple[int, int]] = []

    def screencap(self):
        frame = self._frames[min(self._calls, len(self._frames) - 1)]
        self._calls += 1
        if isinstance(frame, Exception):
            raise frame
        return frame

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))


def _sentry(frames: list, **kw) -> tuple[BlockerSentry, _FakeDriver]:
    drv = _FakeDriver(frames)
    kw.setdefault("min_interval_s", 0.0)
    return BlockerSentry(drv, 1_000_000, **kw), drv


def test_sentry_double_confirm_before_tap() -> None:
    """同一阻断器须连续两轮命中才点屏；事件记账 {kind,t_ms,n}；n 递增。"""
    frames = [lost_img(), lost_img(), lost_img(), lost_img(), home_img()]
    sentry, drv = _sentry(frames)
    assert sentry.poll() is None  # 第 1 轮：只是候选
    assert drv.taps == []
    assert sentry.poll() == BLOCKER_SETTLE_LOST  # 第 2 轮：确认并消解
    assert drv.taps == [(1660, 1000)]
    assert sentry.poll() is None  # 消解后再见同屏：重新走双确认
    assert sentry.poll() == BLOCKER_SETTLE_LOST
    assert drv.taps == [(1660, 1000), (1660, 1000)]
    assert sentry.poll() is None  # 主页帧清掉候选
    events = sentry.events()
    assert [e["kind"] for e in events] == [BLOCKER_SETTLE_LOST, BLOCKER_SETTLE_LOST]
    assert [e["n"] for e in events] == [1, 2]
    assert all(isinstance(e["t_ms"], int) for e in events)


def test_sentry_tap_budget_per_kind() -> None:
    """同类阻断器点屏次数有预算，超预算后只 pending 不再点。"""
    frames = [lost_img()] * 8
    sentry, drv = _sentry(frames, max_taps_per_kind=1)
    for _ in range(8):
        sentry.poll()
    assert drv.taps == [(1660, 1000)]
    assert sentry.count() == 1
    assert sentry.hits_since(0, BLOCKER_SETTLE_LOST) == sentry.events()
    assert sentry.hits_since(1) == []
    assert sentry.hits_since(0, BLOCKER_SYNC_UPDATED) == []


def test_sentry_screencap_failure_tolerated() -> None:
    """截图异常只计数不抛出（不打断作战主流程）。"""
    sentry, _ = _sentry([RuntimeError("adb 挂了"), home_img()])
    assert sentry.poll() is None
    assert sentry.cap_failures == 1
    assert sentry.poll() is None
    assert sentry.events() == []


def test_sentry_throttle_skips_poll() -> None:
    """节流：距上次截图不足间隔时直接跳过（不增截图次数）。"""
    sentry, drv = _sentry([lost_img(), lost_img(), lost_img()], min_interval_s=999)
    assert sentry.poll() is None  # 第 1 次实际截图（上线即查一次）
    assert drv._calls == 1
    assert sentry.poll() is None  # 被节流，不再截图
    assert drv._calls == 1


def test_sentry_kinds_independent_pending() -> None:
    """不同阻断器交替出现时不构成"连续两轮"，不会误点。"""
    frames = [prts_img(), lost_img(), prts_img(), lost_img()]
    sentry, drv = _sentry(frames)
    for _ in frames:
        assert sentry.poll() is None
    assert drv.taps == []


# ---------------------------------------------------------------------------
# battle_result 三支
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "lost",
        "chain_ok",
        "settled",
        "three_star",
        "leaked",
        "stars",
        "complete_state",
        "gold_scale",
        "expect",
    ),
    [
        # 判负屏优先判 lost
        (True, True, True, True, False, 3, 3, 1.2, "lost"),
        (True, False, False, False, False, None, None, None, "lost"),
        # 废除旧盲标：仅链完成+settled 但无 3 星正向证据 → unknown（绝不盲判 win！）
        (False, True, True, False, False, None, None, None, "unknown"),
        # 严格 3 星无漏正向确认 → win
        (False, True, True, True, False, 3, None, None, "win"),
        (False, False, True, True, False, 3, 3, 1.2, "win"),
        # 局内漏怪或 2 星/1 星有漏过关 → lost
        (False, True, True, True, True, 3, None, None, "lost"),
        (False, True, True, False, False, 2, None, None, "lost"),
        (False, True, True, False, False, 1, None, None, "lost"),
        # 本地服后端回执 complete_state!=3 或 gold_scale!=1.2 → lost
        (False, True, True, True, False, 3, 2, 1.2, "lost"),
        (False, True, True, True, False, 3, 3, 1.0, "lost"),
        # 全无证据 → unknown
        (False, False, False, False, False, None, None, None, "unknown"),
    ],
)
def test_resolve_battle_result(
    lost: bool,
    chain_ok: bool,
    settled: bool,
    three_star: bool,
    leaked: bool,
    stars: int | None,
    complete_state: int | None,
    gold_scale: float | None,
    expect: str,
) -> None:
    """严格 3 星零漏怪唯一胜利标准：无正向 3 星不盲判 win，2 星有漏一律判 lost。"""
    got = resolve_battle_result(
        lost_confirmed=lost,
        chain_completed=chain_ok,
        settled=settled,
        three_star_confirmed=three_star,
        leak_detected=leaked,
        stars=stars,
        complete_state=complete_state,
        gold_scale=gold_scale,
    )
    assert got == expect


def test_resolve_settlement_metadata_distinguishes_zero_leak_and_defeat() -> None:
    zero = resolve_settlement_metadata(three_star_confirmed=True, stars=3)
    assert zero["battle_result"] == "win"
    assert zero["stars"] == 3
    assert zero["leak_status"] == "zero_leak"

    two_star = resolve_settlement_metadata(three_star_confirmed=False, stars=2)
    assert two_star["battle_result"] == "lost"
    assert two_star["stars"] == 2
    assert two_star["leak_status"] == "leaked"
    assert two_star["leak_detected"] is True

    defeat = resolve_settlement_metadata(lost_confirmed=True)
    assert defeat["battle_result"] == "lost"
    assert defeat["stars"] == 0
    assert defeat["leak_status"] == "defeat"

    blind = resolve_settlement_metadata()
    assert blind["battle_result"] == "unknown"
    assert blind["stars"] is None
    assert blind["leak_status"] == "unknown"


# ---------------------------------------------------------------------------
# story_freeze 停滞检测（剧情冻结连点消解）
# ---------------------------------------------------------------------------


class _Clock:
    """手动推进的假单调钟。"""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def _still_frame() -> np.ndarray:
    """静止帧（每次构造内容完全一致 → 帧差恒 0）。"""
    return _canvas((40, 48, 58))


def _moving_frame(i: int) -> np.ndarray:
    """运动帧：顶部一条 200x200 亮块随 i 平移（帧差 >> 阈值 1.0）。

    亮块固定在 y100-300 顶部条带，刻意避开所有画面型检测区
    （判负左右白字区/同步对话框/✓ 圆环区），保证 detect_blocker 必为 None。
    """
    a = _canvas((40, 48, 58))
    x = 100 + (i * 60) % 1500
    a[100:300, x : x + 200] = (235, 235, 235)
    return a


def _freeze_sentry(
    frames: list, clk: _Clock, **kw
) -> tuple[BlockerSentry, _FakeDriver]:
    drv = _FakeDriver(frames)
    kw.setdefault("min_interval_s", 0.0)
    kw.setdefault("freeze_tap_interval_s", 0.01)
    kw.setdefault("clock", clk)
    return BlockerSentry(drv, 1_000_000, **kw), drv


def test_freeze_triggers_after_window_with_burst_taps() -> None:
    """战斗中帧持续静滞满窗口 → 触发 story_freeze：连点 3 下文本区，事件含停滞秒数。"""
    clk = _Clock()
    sentry, drv = _freeze_sentry([_still_frame()], clk)
    sentry.set_battle_active(True)
    sentry.poll()  # t=0：建立签名/计时
    clk.advance(12)
    assert sentry.poll() is None  # t=12 < 20：未触发
    clk.advance(9)
    assert sentry.poll() == BLOCKER_STORY_FREEZE  # t=21 ≥ 20：触发
    assert drv.taps == [FREEZE_TAP_XY] * FREEZE_TAP_TIMES
    (event,) = sentry.events()
    assert event["kind"] == BLOCKER_STORY_FREEZE
    assert event["n"] == 1
    assert event["frozen_s"] >= 20.0


def test_freeze_not_triggered_when_frames_move() -> None:
    """战斗中帧一直在动 → 永不触发（真战斗勿扰）。"""
    clk = _Clock()
    frames = [_moving_frame(i) for i in range(8)]
    sentry, drv = _freeze_sentry(frames, clk)
    sentry.set_battle_active(True)
    for _ in frames:
        assert sentry.poll() is None
        clk.advance(10)  # 累计 70s 运动也不触发
    assert drv.taps == []
    assert sentry.events() == []


def test_freeze_gated_by_battle_active() -> None:
    """非战斗阶段（主页/地图合法静滞）同样序列绝不触发；
    激活后窗口重新起算，积满才触发。"""
    clk = _Clock()
    sentry, drv = _freeze_sentry([_still_frame()], clk)
    # 未激活：静滞 100s 也无事
    for _ in range(10):
        assert sentry.poll() is None
        clk.advance(10)
    assert drv.taps == []
    # 激活后重新计窗口：+19s 不够，+2s 后满窗触发
    sentry.set_battle_active(True)
    sentry.poll()  # 激活后首帧重建签名/计时
    clk.advance(19)
    assert sentry.poll() is None
    clk.advance(2)
    assert sentry.poll() == BLOCKER_STORY_FREEZE
    # 离开战斗：再次静滞 100s 也无事
    sentry.set_battle_active(False)
    for _ in range(10):
        assert sentry.poll() is None
        clk.advance(10)
    assert len(sentry.events()) == 1


def test_freeze_tap_budget_and_reset_after_dismiss() -> None:
    """消解后停滞状态清零（下一个窗口重新积）；预算耗尽只记不点。"""
    clk = _Clock()
    sentry, drv = _freeze_sentry([_still_frame()], clk, max_taps_per_kind=1)
    sentry.set_battle_active(True)
    sentry.poll()
    clk.advance(25)
    assert sentry.poll() == BLOCKER_STORY_FREEZE
    assert len(drv.taps) == FREEZE_TAP_TIMES
    # 消解后立刻再来 10s：窗口被重置，不触发
    clk.advance(10)
    assert sentry.poll() is None
    # 重新积满窗口：预算已用完 → 不点、不记新事件
    clk.advance(25)
    assert sentry.poll() is None
    assert len(drv.taps) == FREEZE_TAP_TIMES
    assert len(sentry.events()) == 1


def test_freeze_screen_blocker_takes_precedence() -> None:
    """静滞帧同时是画面型阻断屏（判负屏）→ 走画面型通道，不开冻结连点。"""
    clk = _Clock()
    sentry, drv = _freeze_sentry([lost_img()], clk)
    sentry.set_battle_active(True)
    assert sentry.poll() is None  # t=0：settle_lost 候选
    clk.advance(25)  # 静滞已超窗口
    assert sentry.poll() == BLOCKER_SETTLE_LOST  # 画面型双确认消解
    assert [e["kind"] for e in sentry.events()] == [BLOCKER_SETTLE_LOST]
    assert drv.taps == [DISMISS_TAPS[BLOCKER_SETTLE_LOST]]


def _mission_accomplished_banner_img(phase: str = "center") -> np.ndarray:
    """程序化合成「任务完成 MISSION ACCOMPLISHED」横幅（1920x1080）。"""
    a = _canvas((72, 54, 46))  # 模拟结算转场时略偏暖暗的场景底
    # 左右侧误导白字块以触发标准 settle_lost 底色条件，验证横幅过滤器必须兜住
    a[455:545, 190:660] = (230, 230, 230)
    a[400:560, 1150:1620] = (230, 230, 230)
    # 中央黑底横幅带（y=365..665，band_dark >= 0.50）
    a[365:665, :] = (16, 16, 18)
    if phase == "center":
        a[430:590, 740:1060] = (242, 242, 242)
    elif phase == "right":
        a[420:600, 1120:1580] = (242, 242, 242)
    else:  # enter
        a[420:590, 730:920] = (242, 242, 242)
        a[430:590, 1120:1550] = (242, 242, 242)
    return a


def test_detect_blocker_ignores_mission_accomplished_banner() -> None:
    """过关横幅在滑入/居中/滑出三种形态下均不得误判为 BLOCKER_SETTLE_LOST。"""
    from bridge.blocker_watchdog import (
        _is_mission_accomplished_banner,
        is_mission_accomplished_banner,
    )

    assert _is_mission_accomplished_banner is is_mission_accomplished_banner
    for phase in ("enter", "center", "right"):
        banner = _mission_accomplished_banner_img(phase)
        assert is_mission_accomplished_banner(banner) is True
        assert detect_blocker(banner) is None
        assert is_mission_accomplished_banner(Image.fromarray(banner)) is True
        assert detect_blocker(Image.fromarray(banner)) is None

    # 720p 下横幅判定仍有效（PIL 等比缩放），但 detect_blocker 保持仅认 1080p 基线
    banner_720 = Image.fromarray(_mission_accomplished_banner_img("center")).resize(
        (1280, 720), Image.Resampling.BILINEAR
    )
    assert is_mission_accomplished_banner(banner_720) is True
    assert detect_blocker(banner_720) is None

    # 负样本不误判为横幅
    assert is_mission_accomplished_banner(lost_img()) is False
    assert is_mission_accomplished_banner(win_img()) is False
