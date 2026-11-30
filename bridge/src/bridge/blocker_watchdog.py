"""阻断画面看门狗：无 OCR 像素特征检测 + 自动点屏消解（2026-10-20 卡死自愈层）。

背景（三次实测卡死）
--------------------
工厂在以下三类画面会静止等待（任务链/收尾都认不得这些屏），必须有人点屏：

1. ``prts_level_low``：进战斗前的「PRTS提示：干员等级过低」全屏红横幅
   （暗红横幅带 + 黄字黑底 + 左侧等级警示图标，底部"点击画面以继续"）。
   实测样本：2026-10-20 main_04-07 job-55778 局，Copilot 链在弹窗上挂死
   直至链超时。消解 = 点屏任意处。
2. ``settle_lost``：判负结算屏（"任务失败 MISSION FAILED"，暖色暗底 +
   左中大白字块 + 右侧提示框）。实测样本：2026-10-20 main_04-07 job-22241
   局 settle 帧。消解 = 点屏任意处推进。
3. ``sync_updated``：「数据已更新，即将进行同步」弹窗（中央灰底白字 +
   底部圆形 ✓ 按钮，圆心约 (960,980)，日更后首启常见）。
   **规格驱动**：暂无落盘样本，特征按形态描述设计并经全库零误报验证；
   消解 = 点 ✓ 按钮（点任意处可能不生效，故必须点按钮位）。
4. ``story_freeze``：剧情节拍冻结（2026-10-21 新增，实测于 11 章 BOSS
   战类剧情节拍关）——剧情把战斗**冻结**（击杀停跳、画面静滞、无按钮），
   MAA 侧 StartUp@PRTS3 死循环重试 137+ 次无法识别；**不是**固定画面，
   不能用像素特征直接认，改用**帧停滞检测**（战斗中帧差持续为 0）。
   实测有效的人工处置 = 文本区 (600,500) 连点多下逐句顶掉剧情；
   「跳过▶」确认弹窗的 ✓ 按钮在 150% DPI 下点不准，已放弃该路径。

设计要点
--------
- **纯像素特征**（numpy）：横幅色带占比 / 固定区域白字密度 / 圆形按钮
  签名；不用 OCR、不引入模板图片素材（素材红线，阈值均为模块常量并注明来源）。
- **二次命中才点屏**（双确认）：连续两轮（间隔 ≥1s）检出同一阻断器才执行
  消解动作，防止转场瞬间的单一帧误判把屏幕点到别处。
- **story_freeze 走停滞检测而非画面特征**：滚动帧签名（灰度降采样网格）
  相邻差 < 阈值且持续 ≥ ``FREEZE_MIN_S`` 秒才触发；20 秒的持续性本身就是
  确认（比双确认更强的证据），触发后清空停滞计时。
- **每类阻断器有点屏预算**：同一 episode 内同类最多点
  ``MAX_TAPS_PER_KIND`` 次，超出后只记不再点（防止检测误报时的无限点屏）。
- **截图/点屏失败不打断主流程**：poll 内吞掉异常（与 state_logger.snap 同戒律）。

接入方式（replay_controller / nav_maa）：所有"等屏幕变化"的循环里每次迭代
调用 ``sentry.poll()``（内部节流），事件经 ``sentry.events()`` 汇总进
episode.json 的 ``blockers_dismissed``；结算段检出 ``settle_lost`` 供
``battle_result`` 判定（见 :func:`resolve_battle_result`）。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np


class _Screencapper(Protocol):
    """哨兵所需的最小驱动接口（便于单测用假 driver）。"""

    def screencap(self) -> Any: ...
    def tap(self, x: int, y: int) -> None: ...


# ---------------------------------------------------------------------------
# 阻断器 id 与消解点
# ---------------------------------------------------------------------------

BLOCKER_PRTS_LEVEL_LOW = "prts_level_low"
BLOCKER_SETTLE_LOST = "settle_lost"
BLOCKER_SYNC_UPDATED = "sync_updated"

BLOCKER_KINDS: tuple[str, str, str] = (
    BLOCKER_PRTS_LEVEL_LOW,
    BLOCKER_SETTLE_LOST,
    BLOCKER_SYNC_UPDATED,
)
"""首批支持的三类**画面型**阻断器 id（有固定像素特征，走 detect_blocker）。"""

BLOCKER_STORY_FREEZE = "story_freeze"
"""剧情冻结 id：非画面型阻断（无固定特征可认），走哨兵停滞检测，
不在 BLOCKER_KINDS/DISMISS_TAPS（消解动作是连点而非单点）。"""

DISMISS_TAPS: dict[str, tuple[int, int]] = {
    # 红横幅弹窗：任意点可消解；点右下空旷区，远离中部可能叠出的二级弹窗。
    BLOCKER_PRTS_LEVEL_LOW: (1660, 1000),
    # 判负结算屏：任意点推进；同上取右下空旷区（右上为倍速/暂停区，避开）。
    BLOCKER_SETTLE_LOST: (1660, 1000),
    # 同步弹窗：只有 ✓ 圆形按钮可消解；按钮圆心 (960,980) 来自 2026-10-20 实测形态描述。
    BLOCKER_SYNC_UPDATED: (960, 980),
}
"""阻断器 id → 消解点触坐标（1920x1080 基线）。"""

MAX_TAPS_PER_KIND = 5
"""同一 episode 内同类阻断器最多点屏次数（兜底防误报死循环）。"""

BASELINE: tuple[int, int] = (1920, 1080)
"""特征标定基线分辨率（MuMu 1920x1080/DPI 320）；非基线帧一律不检出。"""

# ---------------------------------------------------------------------------
# 像素特征阈值（来源：2026-10-20 对 ark-data 真实截图的实测标定 + 全库零误报验证）
#   prts 样本 = episodes/main_04-07/job-55778-20261020-072643/shots/064_settle.png
#   lost 样本 = episodes/main_04-07/job-22241-20261020-072148/shots/073_settle.png
#   同步弹窗 = 规格驱动（无落盘样本，见模块 docstring）
# ---------------------------------------------------------------------------

# prts_level_low：暗红横幅带（实测 y355-690）暗红像素占比
_PRTS_BAND_Y = (350, 660)
_PRTS_BAND_RED_MIN = 0.45
"""横幅带暗红占比阈值（实测命中 0.687，判负屏 0.069，噪声帧 <0.1）。"""

# prts_level_low：黄字黑底块（"干员等级过低"黄字区）
_PRTS_YELLOW_BOX = (530, 650, 630, 1320)  # y1,y2,x1,x2
_PRTS_YELLOW_MIN = 0.12
"""黄字占比阈值（实测 0.279）。"""

# prts_level_low：左侧等级警示图标区（橙黄圆环 + 白三角）
_PRTS_ICON_ZONE = (370, 650, 460, 670)  # y1,y2,x1,x2
_PRTS_ICON_MIN = 0.12
"""图标区亮色占比阈值（实测约 0.26）。"""

# settle_lost：昏暗暖调底（常规关 R-B≈20.5，ap=0 教学关 R-B≈5.5/R-G≈11.1）
_LOST_SCENE_Y = (200, 900)
_LOST_SCENE_LUM_MAX = 110.0
"""场景亮度上限（实测常规判负 66、ap=0 判负 61.1，主页 115+，编队屏 145+）。"""
_LOST_SCENE_WARM_MIN = 8.0
"""常规判负暖色下限 R-B 均值差（实测常规判负屏 20.5，主页约 -12）。"""
_LOST_AP0_WARM_RB_MIN = 3.0
_LOST_AP0_WARM_RG_MIN = 4.0
"""ap=0 教学关判负屏微暖暗底阈值（实测 01-02 失败页 R-B=5.45, R-G=11.10）。"""

# settle_lost：左中大白字块（"任务失败 MISSION FAILED"）
_LOST_LEFT_ZONE = (430, 640, 160, 700)  # y1,y2,x1,x2
_LOST_LEFT_WHITE_MIN = 0.06
"""左区白色占比阈值（常规与 ap=0 判负均约 0.174；同屏暖色战场帧 ≤0.03）。"""

# settle_lost：右侧提示白字（常规 3 行约 0.237；ap=0 教学仅 2 行约 0.061）
_LOST_RIGHT_ZONE = (360, 580, 1100, 1650)  # y1,y2,x1,x2
_LOST_RIGHT_WHITE_MIN = 0.08
_LOST_AP0_RIGHT_WHITE_MIN = 0.045
"""右区白色占比阈值（红横幅弹窗同区仅 0.025，正常局内帧 <0.01）。"""

# settle_lost 的排除条件：排除红横幅特征与右上角局内暂停亮白图标
_LOST_BAND_RED_MAX = 0.40
_LOST_HUD_PAUSE_ZONE = (50, 108, 1768, 1848)  # 1920x1080 局内右上角 || 暂停钮
_LOST_HUD_PAUSE_BRIGHT_MAX = 0.10

# sync_updated：底部圆形 ✓ 按钮签名（规格驱动）
_SYNC_CENTER = (980, 960)  # (cy, cx)
_SYNC_RING_R = (26, 44)
_SYNC_RING_GRAYBRIGHT_MIN = 0.50
"""按钮圆环上亮灰像素占比下限。"""
_SYNC_INNER_LUM_MAX = 130.0
"""按钮内部亮度上限（深色底 + 少量白勾）。"""

# sync_updated：中央灰底白字对话框
_SYNC_DLG_ZONE = (390, 500, 640, 1280)  # y1,y2,x1,x2
_SYNC_DLG_LUM_RANGE = (40.0, 150.0)
"""对话框区域亮度范围（灰底）。"""
_SYNC_DLG_TEXT_ZONE = (400, 480, 700, 1220)  # y1,y2,x1,x2
_SYNC_DLG_WHITE_MIN = 0.02
"""对话框文字白色占比下限。"""

# ---------------------------------------------------------------------------
# story_freeze 停滞检测参数（来源：2026-10-21 对 ark-data 真实帧序列的差分统计）
#   战斗帧相邻差分（1.5s tick，96x54 灰度网格）：τ=1.0 时最长静滞连跑仅 1~2 帧
#   （main_01-05 / main_06-05 / camp_02 共 300+ 帧验证）；
#   真冻结（弹窗/主页静滞）差分 ≈0 可持续整段。→ τ=1.0 + 20s 窗口安全。
# ---------------------------------------------------------------------------

FREEZE_DIFF_TAU = 1.0
"""停滞判定的相邻帧签名差阈值（灰度 0-255 的均值绝对差）。"""

FREEZE_MIN_S = 20.0
"""持续静滞多少秒判 story_freeze（20s 持续性即确认，不需要画面特征）。"""

FREEZE_TAP_XY = (600, 500)
"""剧情文本区连点坐标（实测人工处置有效点位）。"""

FREEZE_TAP_TIMES = 3
"""单次消解连点次数（逐句顶掉剧情）。"""

FREEZE_TAP_INTERVAL_S = 1.2
"""连点间隔秒（给游戏两句剧情之间的切页时间）。"""

_FREEZE_SIG_STEP = 20
"""帧签名降采样步长（1920x1080 → 96x54 灰度网格，差分统计在此网格上标定）。"""


def _zone(arr: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> np.ndarray:
    return arr[y1:y2, x1:x2]


_SYNC_MASK_CACHE: dict[str, np.ndarray] = {}
"""✓ 按钮环/内圆布尔掩码惰性缓存（全分辨率 mgrid 每次现算太浪费）。"""


def _sync_masks() -> tuple[np.ndarray, np.ndarray]:
    if "ring" not in _SYNC_MASK_CACHE:
        cy, cx = _SYNC_CENTER
        r1, r2 = _SYNC_RING_R
        ys, xs = np.mgrid[0 : BASELINE[1], 0 : BASELINE[0]]
        dist2 = (ys - cy) ** 2 + (xs - cx) ** 2
        _SYNC_MASK_CACHE["ring"] = (dist2 >= r1 * r1) & (dist2 <= r2 * r2)
        _SYNC_MASK_CACHE["inner"] = dist2 < 20 * 20
    return _SYNC_MASK_CACHE["ring"], _SYNC_MASK_CACHE["inner"]


def _frame_signature(img: Any) -> np.ndarray:
    """帧签名：灰度降采样网格（停滞检测用，PIL/numpy 输入均可）。"""
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    return a[::_FREEZE_SIG_STEP, ::_FREEZE_SIG_STEP].astype(np.float32)


def is_mission_accomplished_banner(img: Any) -> bool:
    """判断截屏是否处于过关「任务完成 MISSION ACCOMPLISHED」横幅叠层阶段。

    纯 numpy（非 1080p 时惰性用 PIL）实现，不依赖 cv2。用于防止结算横幅刚滑入、
    背景尚偏暗时被 `detect_blocker` 误判为 `BLOCKER_SETTLE_LOST`。
    """
    if isinstance(img, np.ndarray):
        a = img
        if a.ndim != 3 or a.shape[2] < 3 or a.shape[0] <= 0 or a.shape[1] <= 0:
            return False
        if (a.shape[1], a.shape[0]) != BASELINE:
            from PIL import Image  # noqa: PLC0415

            rgb_u8 = np.clip(a[..., :3], 0, 255).astype(np.uint8)
            resized = Image.fromarray(rgb_u8, mode="RGB").resize(
                BASELINE, Image.Resampling.BILINEAR
            )
            a = np.asarray(resized, dtype=np.int32)
    else:
        from PIL import Image  # noqa: PLC0415

        if isinstance(img, Image.Image):
            pil_img = img
            if pil_img.size != BASELINE or pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB").resize(
                    BASELINE, Image.Resampling.BILINEAR
                )
            a = np.asarray(pil_img, dtype=np.int32)
        else:
            a = np.asarray(img, dtype=np.int32)
            if a.ndim != 3 or a.shape[2] < 3 or (a.shape[1], a.shape[0]) != BASELINE:
                return False

    rr, gg, bb = a[..., 0], a[..., 1], a[..., 2]
    white = (rr > 200) & (gg > 200) & (bb > 200)
    band_dark = float(
        ((rr[365:665] < 60) & (gg[365:665] < 60) & (bb[365:665] < 60)).mean()
    )
    cw_center = float(white[340:670, 720:1080].mean())
    cw_right = float(white[340:670, 1080:1650].mean())
    return bool(band_dark >= 0.50 and (cw_center >= 0.12 or cw_right >= 0.18))


_is_mission_accomplished_banner = is_mission_accomplished_banner


def detect_blocker(img: Any) -> str | None:
    """检测一帧截图命中的阻断器 id，无命中返回 None。

    输入为 PIL Image 或 numpy 数组（RGB）。非 1920x1080 基线的帧一律返回
    None（阈值按基线标定，宁可漏检不可误检——误点屏比漏点屏代价高）。
    """
    a = np.asarray(img, dtype=np.int32)
    if a.ndim != 3 or a.shape[2] < 3:
        return None
    if (a.shape[1], a.shape[0]) != BASELINE:
        return None
    rr, gg, bb = a[..., 0], a[..., 1], a[..., 2]
    lum = (rr + gg + bb) / 3.0
    white = (rr > 200) & (gg > 200) & (bb > 200)
    yellow = (rr > 200) & (gg > 150) & (bb < 70)
    darkred = (rr > 70) & (rr < 200) & (rr - gg > 25) & (rr - bb > 25)

    band_red = float(_zone(darkred, *_PRTS_BAND_Y, 0, BASELINE[0]).mean())

    # --- prts_level_low：红横幅 + 黄字黑底 + 警示图标，三条件缺一不可 ---
    if band_red >= _PRTS_BAND_RED_MIN:
        yellow_box = float(_zone(yellow, *_PRTS_YELLOW_BOX).mean())
        icon_zone = _zone(a, *_PRTS_ICON_ZONE)
        ir, ig, ib = icon_zone[..., 0], icon_zone[..., 1], icon_zone[..., 2]
        icon_bright = (
            ((ir > 200) & (ig > 200) & (ib > 200))  # 白三角
            | ((ir > 180) & (ig > 120) & (ig < 200) & (ib < 80))  # 橙黄圆环
            | ((ir > 200) & (ig > 150) & (ib < 70))  # 黄数字
        )
        icon_frac = float(icon_bright.mean())
        if yellow_box >= _PRTS_YELLOW_MIN and icon_frac >= _PRTS_ICON_MIN:
            return BLOCKER_PRTS_LEVEL_LOW
        # 大面积暗红带但缺黄字/图标 → 不明变体，按未知屏处理（不误判其他类）

    # --- settle_lost：暖暗底（含 ap=0 微暖暗底）+ 左右白字；排除红横幅与局内 HUD ---
    if band_red < _LOST_BAND_RED_MAX:
        pause_patch = _zone(a, *_LOST_HUD_PAUSE_ZONE)
        pause_bright = float(
            (
                (pause_patch[..., 0] > 220)
                & (pause_patch[..., 1] > 220)
                & (pause_patch[..., 2] > 220)
            ).mean()
        )
        if pause_bright < _LOST_HUD_PAUSE_BRIGHT_MAX:
            scene = _zone(a, *_LOST_SCENE_Y, 0, BASELINE[0])
            scene_lum = float(
                (scene[..., 0] + scene[..., 1] + scene[..., 2]).mean() / 3.0
            )
            warm_rb = float(scene[..., 0].mean() - scene[..., 2].mean())
            warm_rg = float(scene[..., 0].mean() - scene[..., 1].mean())
            if scene_lum < _LOST_SCENE_LUM_MAX:
                left_white = float(_zone(white, *_LOST_LEFT_ZONE).mean())
                right_white = float(_zone(white, *_LOST_RIGHT_ZONE).mean())
                left_ok = left_white >= _LOST_LEFT_WHITE_MIN
                standard_lost = (
                    warm_rb > _LOST_SCENE_WARM_MIN
                    and left_ok
                    and right_white >= _LOST_RIGHT_WHITE_MIN
                )
                ap0_lost = (
                    warm_rb > _LOST_AP0_WARM_RB_MIN
                    and warm_rg > _LOST_AP0_WARM_RG_MIN
                    and left_ok
                    and right_white >= _LOST_AP0_RIGHT_WHITE_MIN
                )
                if (
                    standard_lost or ap0_lost
                ) and not is_mission_accomplished_banner(a):
                    return BLOCKER_SETTLE_LOST

    # --- sync_updated：✓ 圆形按钮签名 + 中央灰底白字框（规格驱动）---
    ring_mask, inner_mask = _sync_masks()
    spread = np.maximum.reduce([rr, gg, bb]) - np.minimum.reduce([rr, gg, bb])
    graybright = (lum > 150) & (spread < 40)
    ring_hit = float(graybright[ring_mask].mean())
    inner_lum = float(lum[inner_mask].mean())
    if ring_hit >= _SYNC_RING_GRAYBRIGHT_MIN and inner_lum < _SYNC_INNER_LUM_MAX:
        dlg = _zone(lum, *_SYNC_DLG_ZONE)
        dlg_lum = float(dlg.mean())
        dlg_white = float(_zone(white, *_SYNC_DLG_TEXT_ZONE).mean())
        if (
            _SYNC_DLG_LUM_RANGE[0] <= dlg_lum <= _SYNC_DLG_LUM_RANGE[1]
            and dlg_white >= _SYNC_DLG_WHITE_MIN
        ):
            return BLOCKER_SYNC_UPDATED
    return None


class BlockerSentry:
    """阻断器哨兵：节流轮询截图、双确认后点屏消解、记账阻断事件。

    用法::

        sentry = BlockerSentry(driver, t0_wall_ms)
        ... 每个等待循环迭代里: sentry.poll()
        ... 进入/离开战斗时: sentry.set_battle_active(True/False)
        episode["blockers_dismissed"] = sentry.events()

    ``t0_wall_ms`` 为 episode 起点墙钟毫秒，事件 ``t_ms`` 与之对齐
    （与 action_events.jsonl 同基准）。

    停滞检测（story_freeze）只在 ``set_battle_active(True)`` 期间启用：
    主页/关卡地图/编队界面的合法静滞（等人操作）绝不许触发连点。
    """

    def __init__(
        self,
        driver: _Screencapper,
        t0_wall_ms: int,
        *,
        min_interval_s: float = 1.0,
        max_taps_per_kind: int = MAX_TAPS_PER_KIND,
        freeze_min_s: float = FREEZE_MIN_S,
        freeze_tap_interval_s: float = FREEZE_TAP_INTERVAL_S,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """``driver`` 仅需 screencap/tap 两方法；轮询间隔默认 1s。

        ``freeze_min_s``/``freeze_tap_interval_s`` 暴露给测试调小；
        ``clock`` 为单调时钟注入点（默认 time.monotonic，测试用假钟）。
        """
        self._drv = driver
        self._t0 = t0_wall_ms
        self._min_interval = min_interval_s
        self._max_taps = max_taps_per_kind
        self._freeze_min_s = freeze_min_s
        self._freeze_tap_interval_s = freeze_tap_interval_s
        self._clock = clock or time.monotonic
        self._events: list[dict[str, Any]] = []
        self._pending: str | None = None
        # -inf：保证实例化后的第一次 poll 总能真实截图（上线即查一次）
        self._last_poll = float("-inf")
        self._tap_count: dict[str, int] = {}
        # 停滞滚动状态：上一帧签名 + 最近一次"有运动"的时刻
        self._battle_active = False
        self._last_sig: np.ndarray | None = None
        self._still_since: float | None = None
        self.cap_failures = 0
        """截图异常次数（诊断用，只计数不抛出）。"""

    def set_battle_active(self, active: bool) -> None:
        """进入/离开战斗阶段（停滞检测开关）；切换时清空停滞滚动状态。"""
        self._battle_active = active
        self._last_sig = None
        self._still_since = None

    def _update_freeze(self, img: Any, now: float) -> None:
        """更新停滞滚动状态（签名差 < 阈值视为"仍静滞"，否则重置计时）。"""
        try:
            sig = _frame_signature(img)
        except Exception:  # noqa: BLE001  # 坏帧不更新也不中断
            return
        if self._last_sig is None or self._still_since is None:
            self._last_sig = sig
            self._still_since = now
            return
        diff = float(np.abs(sig - self._last_sig).mean())
        self._last_sig = sig
        if diff >= FREEZE_DIFF_TAU:
            self._still_since = now

    def _still_seconds(self, now: float) -> float:
        return 0.0 if self._still_since is None else now - self._still_since

    def _dismiss_freeze(self) -> str | None:
        """story_freeze 消解：文本区连点 N 下逐句顶掉剧情，记账含停滞秒数。"""
        used = self._tap_count.get(BLOCKER_STORY_FREEZE, 0)
        if used >= self._max_taps:
            return None
        frozen_s = self._still_seconds(self._clock())
        try:
            for i in range(FREEZE_TAP_TIMES):
                if i:
                    time.sleep(self._freeze_tap_interval_s)
                self._drv.tap(*FREEZE_TAP_XY)
        except Exception:  # noqa: BLE001  # 点屏失败只跳过
            return None
        self._tap_count[BLOCKER_STORY_FREEZE] = used + 1
        self._events.append(
            {
                "kind": BLOCKER_STORY_FREEZE,
                "t_ms": int(time.time() * 1000) - self._t0,
                "n": used + 1,
                "frozen_s": round(frozen_s, 1),
            }
        )
        # 消解后停滞状态清零：剧情文本翻动会产生帧差；若连点没顶动，
        # 也需重新积满一个窗口再试（给消解动作留出起效时间）。
        self._last_sig = None
        self._still_since = None
        return BLOCKER_STORY_FREEZE

    def poll(self) -> str | None:
        """过一遍看门狗；返回本轮执行了消解动作的阻断器 id（无则 None）。

        节流：距上次实际截图不足 ``min_interval_s`` 直接返回 None。
        双确认：画面型阻断器须**连续两轮**检出才点屏（防转场单帧误判）。
        story_freeze 以持续静滞秒数为证据（持续性即确认），一轮即可消解。
        """
        now = self._clock()
        if now - self._last_poll < self._min_interval:
            return None
        self._last_poll = now
        try:
            img = self._drv.screencap()
        except Exception:  # noqa: BLE001  # 截图失败不打断主流程，只计数
            self.cap_failures += 1
            return None
        self._update_freeze(img, now)
        kind = self.detect(img)
        if kind is None:
            self._pending = None
            # 画面型未命中 → 停滞检测（仅战斗中；主页/地图合法静滞不可触发）
            if self._battle_active and self._still_seconds(now) >= self._freeze_min_s:
                return self._dismiss_freeze()
            return None
        if self._pending != kind:
            self._pending = kind
            return None
        # 连续两轮命中：执行消解（预算内）
        used = self._tap_count.get(kind, 0)
        if used >= self._max_taps:
            return None
        try:
            tx, ty = DISMISS_TAPS[kind]
            self._drv.tap(tx, ty)
        except Exception:  # noqa: BLE001  # 点屏失败同样只跳过
            return None
        self._tap_count[kind] = used + 1
        self._events.append(
            {
                "kind": kind,
                "t_ms": int(time.time() * 1000) - self._t0,
                "n": used + 1,
            }
        )
        self._pending = None
        return kind

    def detect(self, image: Any) -> str | None:
        """允许采集器在本实例内排除需要人工确认的弹窗，不改动全局检测器。"""
        return detect_blocker(image)

    def events(self) -> list[dict[str, Any]]:
        """阻断事件列表（``[{kind, t_ms, n}]``，按发生序），返回副本。"""
        return list(self._events)

    def count(self) -> int:
        """已记录的阻断事件总数（配合 :meth:`hits_since` 做结算段切片）。"""
        return len(self._events)

    def hits_since(self, mark: int, kind: str | None = None) -> list[dict[str, Any]]:
        """返回第 ``mark`` 条之后的事件（可按 kind 过滤）。"""
        tail = self._events[mark:]
        if kind is None:
            return list(tail)
        return [e for e in tail if e["kind"] == kind]


def resolve_battle_result(
    *,
    lost_confirmed: bool = False,
    chain_completed: bool = False,
    settled: bool = False,
    three_star_confirmed: bool = False,
    leak_detected: bool = False,
    stars: int | None = None,
    complete_state: int | None = None,
    gold_scale: float | None = None,
) -> str:
    """推导 episode 的 ``battle_result`` 字段（"win" | "lost" | "unknown"）。

    严格 3 星无漏唯一胜利标准（2026-11-27 锁死）：

    - 任一失败或漏怪证据成立 → ``"lost"``：
      * ``lost_confirmed``（检出任务失败屏 ``settle_lost``）；
      * ``leak_detected``（局内检出防卫点漏怪变红或扣血气泡）；
      * ``stars in (0, 1, 2)``（结算页为 2 星 / 1 星有漏过关或 0 星）；
      * 本地服后端回执 ``complete_state != 3`` 或 ``gold_scale != 1.2``（若提供）。
    - 必须具备 **正向 3 星无漏证据**（``three_star_confirmed=True`` 且无任何漏怪，
      若提供后端回执须同时满足 ``complete_state == 3`` 与 ``gold_scale == 1.2``）
      才返回 ``"win"``；仅 ``chain_completed and settled`` 绝不再盲判 ``"win"``！
    - 其余（无正向 3 星证据也无判负/漏怪证据）→ ``"unknown"``。
    """
    del chain_completed, settled
    if lost_confirmed or leak_detected or stars in (0, 1, 2):
        return "lost"
    if complete_state is not None and int(complete_state) != 3:
        return "lost"
    if gold_scale is not None and abs(float(gold_scale) - 1.2) > 1e-6:
        return "lost"
    if three_star_confirmed and (stars is None or stars == 3):
        return "win"
    return "unknown"


def resolve_settlement_metadata(
    *,
    lost_confirmed: bool = False,
    three_star_confirmed: bool = False,
    leak_detected: bool = False,
    stars: int | None = None,
    complete_state: int | None = None,
    gold_scale: float | None = None,
) -> dict[str, Any]:
    """统一生成严格无漏口径下的 ``(battle_result, stars, leak_status)`` 元数据。"""
    result = resolve_battle_result(
        lost_confirmed=lost_confirmed,
        three_star_confirmed=three_star_confirmed,
        leak_detected=leak_detected,
        stars=stars,
        complete_state=complete_state,
        gold_scale=gold_scale,
    )
    resolved_stars = stars
    if lost_confirmed and resolved_stars is None:
        resolved_stars = 0
    elif result == "win" and resolved_stars is None:
        resolved_stars = 3
    elif complete_state in (2, 3) and resolved_stars is None:
        resolved_stars = int(complete_state)

    if lost_confirmed or resolved_stars == 0 or complete_state == 1:
        leak_status = "defeat"
    elif result == "win":
        leak_status = "zero_leak"
    elif (
        leak_detected
        or resolved_stars in (1, 2)
        or (complete_state is not None and int(complete_state) == 2)
        or (gold_scale is not None and abs(float(gold_scale) - 1.0) <= 1e-6)
    ):
        leak_status = "leaked"
    else:
        leak_status = "unknown"
    return {
        "battle_result": result,
        "stars": resolved_stars,
        "leak_status": leak_status,
        "leak_detected": bool(leak_detected or leak_status == "leaked"),
        "three_star_confirmed": bool(result == "win"),
    }
