"""Copilot 直达：用 MAA 的 ``Copilot`` 任务一次完成"导航 + 执行作业"。

为什么不再用 ``Fight`` 导航（2026-10-09 纠错，重要）
-----------------------------------------------------
此前用 ``Fight(stage=...)`` 做导航，理由是"它自带关卡导航"。**但实测发现
``Fight`` 会走进游戏内的代理作战（PRTS）**，而自抽号的代理记录是号商机械刷出的
非正常数值、对训练毫无价值甚至有害。

证据（真机日志，``Fight`` 逐章测试期间）：

- ``Fight@PRTS1`` 出现 **13 次** —— 确实进入了代理作战；
- ``Fight@PrtsErrorConfirm`` 4 次、``Fight@FightMissionFailed`` 73 次
  —— 号商代理记录连自己都跑不通，直接失败；
- ``tasks.json`` 中 ``UsePrts`` 的 ``next`` 含 ``StartButton1``，即"有代理就点代理
  直接开打、没有才走正常流程"；``FightTask`` 只把 ``PRTS1/2/3`` 次数限 0，
  **并未禁掉 ``UsePrts``**。

对比 ``Copilot`` 路径（``CopilotTask`` / ``MultiCopilotTaskPlugin``）：

- 起手是 ``BattleStartPre`` → ``BattleQuickFormation`` → ``BattleStartAll``，
  **全程不碰 PRTS**；
- 显式执行 ``ProcessTask(*this, {"NotUsePrts"})`` —— **主动关闭代理**；
- **自带导航**：``navigate_to_stage()`` 先试模板匹配、无模板则走图像 OCR 读关名，
  因此不需要"先导航到 briefing 再抢停"的两段式。

结论：``Copilot`` 一步到位（导航 + 按玩家作业执行），且天然避开代理，
**是数据工厂唯一正确的路径**；``Fight`` 的 ``UsePrts`` 分支不适合采数据。

关于数据来源的定位（用户 2026-10-09 澄清，勿再误解）
---------------------------------------------------
prts.plus 作业是**玩家先手动打通、再转成作业分享**的，有真实价值，部分质量很高。
本项目用 MAA 只是**忠实回放这些作业**；MAA 自身不产出策略数据。
（主线关卡 MAA 也不会用自有策略去打。）
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from bridge.navigator import briefing_button_ok
from bridge.resource_policy import protect_task_params

if TYPE_CHECKING:
    from pathlib import Path

    from bridge.blocker_watchdog import BlockerSentry
    from bridge.maa_driver import MaaDriver

# Copilot 任务链里代表"已进入作战"的任务名（用于诊断，不用于截停）
BATTLE_TASKS: tuple[str, ...] = (
    "BattleStartPre",
    "BattleQuickFormation",
    "BattleStartAll",
    "BattleProcessTask",
)

# 一旦出现这些任务名，说明走了代理作战（应该永远不会出现；出现即报警）
PRTS_TASKS: tuple[str, ...] = (
    "UsePrts",
    "PRTS1",
    "PRTS2",
    "PRTS3",
    "PrtsErrorConfirm",
    "ClickCornerAfterPRTS",
)
"""代理相关任务名。**正常 Copilot 路径下不应出现任何一项**。

本模块把它作为**运行时护栏**：一旦观察到即判定该局数据被污染，
在 episode 中标记并可选择中止——自抽号的代理记录无训练价值（用户明确）。
"""


class NavigationError(RuntimeError):
    """作业链失败（未能在超时内正常完成）。"""


@dataclass
class CopilotResult:
    """一次 Copilot 作业的执行结果。"""

    ok: bool
    terminal: str | None
    """终态事件名（``TaskChainCompleted`` 等）。"""
    elapsed_s: float
    tasks_seen: list[str] = field(default_factory=list)
    """观察到的任务名序列（诊断用）。"""
    prts_detected: list[str] = field(default_factory=list)
    """命中的代理相关任务名（**非空即代表本局可能被代理污染**）。"""


class CopilotRunner:
    """下发 Copilot 作业并等待其完成（导航由 MAA 内部完成）。

    与旧 ``MaaNativeNavigator`` 的区别：不再有"导航到 briefing 再抢停"的两段式，
    也不需要 ``StartButton1`` 之类的到位判定——Copilot 自己会导航并执行作业。
    """

    def __init__(self, driver: MaaDriver, timeout_s: float = 600.0) -> None:
        """``driver`` 须已 connect。"""
        self._drv = driver
        self._timeout = timeout_s

    def run_job(
        self, job_path: str, formation: bool = True, support_unit_usage: int = 0
    ) -> CopilotResult:
        """下发并执行一个 Copilot 作业文件，阻塞至终态或超时。"""
        tid = self._drv.append_copilot(
            job_path, formation=formation, support_unit_usage=support_unit_usage
        )
        if not tid:
            raise NavigationError(f"append_copilot 返回 0（参数被拒）: {job_path}")

        mark = self._drv.mark()
        t0 = time.monotonic()
        self._drv.start()

        seen: list[str] = []
        seen_set: set[str] = set()
        prts: list[str] = []
        terminal: str | None = None
        deadline = t0 + self._timeout

        while time.monotonic() < deadline:
            evts, mark = self._drv.events_since(mark)
            for evt in evts:
                d = evt.details if isinstance(evt.details, dict) else {}
                det = d.get("details") if isinstance(d.get("details"), dict) else {}
                task = str(d.get("task") or det.get("task") or d.get("cur_task") or "")
                if task:
                    # cur_task 形如 "Fight@UsePrts"，取末段比对
                    tail = task.rsplit("@", 1)[-1]
                    if task not in seen_set:
                        seen_set.add(task)
                        seen.append(task)
                    if tail in PRTS_TASKS and tail not in prts:
                        prts.append(tail)
                if evt.msg in (
                    "TaskChainCompleted",
                    "TaskChainError",
                    "AllTasksCompleted",
                ):
                    terminal = evt.msg
                    break
            if terminal:
                break
            time.sleep(0.15)

        return CopilotResult(
            ok=terminal in ("TaskChainCompleted", "AllTasksCompleted"),
            terminal=terminal,
            elapsed_s=round(time.monotonic() - t0, 1),
            tasks_seen=seen,
            prts_detected=prts,
        )


def safe_copilot_params(
    extra: dict[str, Any] | None = None, *, allow_medicine: bool = False
) -> dict[str, Any]:
    """默认关闭自动补给，且 extra 不能绕过采集者的源石禁用策略。

    ``use_sanity_potion`` 默认跟随本账号理智药权限；无上下文时默认不吃。
    Copilot 不提供石头补给次数接口；stone 不能当作给它开启碎石的参数。
    此辅助函数没有账号授权上下文，始终拒绝非零 stone。
    """
    p: dict[str, Any] = {}
    if extra:
        p.update(extra)
    return protect_task_params("Copilot", p, allow_medicine=allow_medicine)


# 剿灭列表条目在 1920x1080 下的点击 y 坐标（2026-10-13 截图 OCR 实测；
# 名字来自游戏内「剿灭委托 / 剿灭战模拟」列表）。x 固定 1466（条目卡片中部）。
_CAMP_ENTRY_Y: dict[str, int] = {
    "camp_01": 657,  # 乌萨斯 - 切尔诺伯格
    "camp_02": 357,  # 炎国 - 龙门外环
    "camp_03": 507,  # 炎国 - 龙门市区
    "camp_r_03": 1023,  # 乌萨斯 - 废弃矿区（剿灭战模拟）
    "camp_r_15": 873,  # 炎国 - 龙门商业街（剿灭战模拟）
    "camp_r_33": 134,  # 拉特兰 - 默祷圣祠（剿灭委托）
}


def _tap_camp_entry(driver: MaaDriver, stage_code: str) -> None:
    """把剿灭列表滚回顶部后点选目标关卡。

    两层保险：先把列表连续下拉回顶部（游戏会记住上次的滚动位置），
    再按 _CAMP_ENTRY_Y 的固定 y 点击；y 坐标只在列表处于顶部时才确定。
    """
    try:
        for _ in range(3):
            driver.swipe(1466, 380, 1466, 1000, 260)
            time.sleep(0.6)
        time.sleep(1.0)
        print("[nav] 剿灭列表已滚回顶部", flush=True)
    except Exception as _ex:
        print(f"[nav] 列表滚顶失败：{_ex!r}", flush=True)
    y = _CAMP_ENTRY_Y.get(str(stage_code))
    if y:
        driver.tap(1466, y)
        time.sleep(2.5)
        print(f"[nav] 剿灭列表点选 {stage_code} @(1466,{y})", flush=True)


def _endpoint_briefing_ok(
    driver: MaaDriver,
    endpoint_cfg: dict[str, Any],
    stage_code: str,
    *,
    requested_mode: str = "",
) -> bool:
    """终点屏校验：按请求难度验开始按钮；截图异常按不通过处理。

    针对 1-11 假成功 RCA（2026-10-21 取证，证据：asst.log 58183 行链启动 →
    58478 行起 30+ 次滑动全 ExceededLimit → 58871 行 Home(action=Stop)
    →  58881 行 TaskChainCompleted）：MAA 任务图把"找不到关卡"的
    exceededNext 设计为回主页并**正常结束**，链完成 ≠ 已到 briefing，
    必须补一次像素级终点屏判定。
    """
    try:
        img = driver.screencap()
    except Exception as exc:  # noqa: BLE001  # 截图失败同样按假成功处理
        print(
            f"[nav] endpoint_check_failed: {stage_code} 截图异常 {exc!r}",
            flush=True,
        )
        return False
    hard_mode = stage_code.endswith("-Hard") or requested_mode == "challenge"
    ok = briefing_button_ok(
        img,
        endpoint_cfg["region"],
        float(endpoint_cfg["threshold"]),
        hard_mode=hard_mode,
        hard_rgb=endpoint_cfg.get("hard_rgb"),
    )
    if not ok:
        print(
            f"[nav] endpoint_check_failed: 链已完成但终点屏不是 briefing"
            f"（{stage_code}，难度对应按钮校验未过，疑似 Home 兜底假成功）",
            flush=True,
        )
    return ok


def _completed_task(evt: Any) -> str:
    """只采信完成回执；开始过某一步不代表已选中该模式。"""
    if evt.msg != "SubTaskCompleted":
        return ""
    details = evt.details if isinstance(evt.details, dict) else {}
    nested = details.get("details")
    nested = nested if isinstance(nested, dict) else {}
    return str(
        nested.get("task")
        or details.get("task")
        or nested.get("cur_task")
        or details.get("cur_task")
        or ""
    ).rsplit("@", 1)[-1]


def _select_stage_mode(
    driver: MaaDriver,
    plan: dict,
    timeout_s: float,
    watchdog: BlockerSentry | None,
) -> bool:
    """复用MAA既有模板切换突袭，确认回执缺失或异常时拒绝开打。"""
    if not wait_idle(driver, timeout_s=timeout_s):
        return False
    if not driver.append_task("Custom", {"task_names": plan["select_tasks"]}):
        return False
    mark = driver.mark()
    if not driver.start():
        return False
    confirmed = False
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if watchdog is not None:
            watchdog.poll()
        events, mark = driver.events_since(mark)
        for evt in events:
            confirmed |= _completed_task(evt) == plan["selection_confirm"]
            if evt.msg in ("TaskChainError", "TaskChainStopped"):
                return False
            if evt.msg in ("TaskChainCompleted", "AllTasksCompleted"):
                return confirmed and wait_idle(driver, timeout_s=timeout_s)
        time.sleep(0.15)
    driver.stop()
    wait_idle(driver, timeout_s=timeout_s)
    return False


def navigate_only(
    driver: MaaDriver,
    stage_code: str,
    timeout_s: float = 180.0,
    watchdog: BlockerSentry | None = None,
    endpoint_cfg: dict[str, Any] | None = None,
    mode_plan: dict | None = None,
    *,
    ensure_home_before: bool = False,
    max_retries: int = 0,
) -> bool:
    """把游戏从主页导航到 ``stage_code`` 的准备界面，**不开打、不碰代理**。

    依赖 **patch 0002**（``patches/0002-fight-nav-only.patch``）：给 ``Fight``
    任务增加 ``nav_only`` 参数，只保留启动与关卡导航子任务、禁用作战
    （``m_fight_task_ptr``），从而绕开 ``UsePrts``（游戏内代理作战）。

    战败后选关导航加固（2026-11-27）：
    - ``ensure_home_before=True`` 时，进导航前先调用 :func:`wait_settle` 可靠回退至
      罗德岛主页（消除上一关战败或触发战后剧情后停在章节地图边缘原地开划的问题）；
    - ``max_retries > 0`` 时，若首次导航因章节地图滚动位置在边缘导致滑动超限
      （``endpoint_check_failed``），先强制回退至罗德岛主页再从终端重进章节重试。
    """
    import os as _os

    if mode_plan is not None and (mode_plan["reason"] or endpoint_cfg is None):
        raise NavigationError("作战模式缺少可核验的入口或准备页校验配置")
    if _os.environ.get("ARK_NAV_SKIP") == "1":
        if mode_plan is not None:
            raise NavigationError("跳过导航无法提供作战模式回执，拒绝自动采集")
        print(
            f"[nav] ARK_NAV_SKIP=1，跳过导航，假定已停在 {stage_code} 准备界面",
            flush=True,
        )
        return True

    if ensure_home_before and not wait_settle(
        driver, timeout_s=min(max(timeout_s, 30.0), 180.0), watchdog=watchdog
    ):
        print(
            f"[nav] 进导航前回退罗德岛主页未完成（{stage_code}），放弃本次导航",
            flush=True,
        )
        return False

    total_attempts = 1 + max(0, int(max_retries))
    for attempt in range(total_attempts):
        if attempt > 0:
            print(
                f"[nav] {stage_code} 导航未到位，先回退罗德岛主页后从终端重进"
                f"（重试 {attempt}/{total_attempts - 1}）",
                flush=True,
            )
            wait_idle(driver, timeout_s=20.0)
            if not wait_settle(
                driver, timeout_s=min(max(timeout_s, 30.0), 180.0), watchdog=watchdog
            ):
                print(
                    f"[nav] {stage_code} 重试前回退罗德岛主页失败",
                    flush=True,
                )
                return False
        if _navigate_once(
            driver,
            stage_code,
            timeout_s=timeout_s,
            watchdog=watchdog,
            endpoint_cfg=endpoint_cfg,
            mode_plan=mode_plan,
        ):
            return True
    return False


def _navigate_once(
    driver: MaaDriver,
    stage_code: str,
    timeout_s: float = 180.0,
    watchdog: BlockerSentry | None = None,
    endpoint_cfg: dict[str, Any] | None = None,
    mode_plan: dict | None = None,
) -> bool:
    """执行单轮 ``Fight(nav_only=True)`` 导航与终点屏校验。"""
    camp_fallback = False
    # 2026-10-14 修根因(2)：剿灭关卡一律直接走 Annihilation 兜底。
    # 实测 append_task(Fight, {"stage": "camp_XX"}) 偶尔返回非 0 并"完成"，
    # 于是既没进兜底分支、也从未点选列表 → 游戏留在上一场的图（默祷圣祠），
    # 而调用方仍收到"导航成功"（静默假成功）。强制走兜底可保证一定点选。
    if str(stage_code).startswith("camp_"):
        tid = 0
    else:
        tid = driver.append_task(
            "Fight",
            protect_task_params("Fight", {"stage": stage_code, "nav_only": True}),
        )
    if not tid and str(stage_code).startswith("camp_"):
        # 剿灭兜底（2026-10-13 实测）：StageNavigationTask::set_stage_name 只认
        # 「同名 task」或主线正则（字母0-3位 + 数字-数字），camp_01/02/03 两者都
        # 不满足 → append 返回 0、整局被判「导航失败」。但剿灭的内部标识
        # Annihilation 是被接受的（MaaCore 源码注释：内部标识与显示代号不一致的
        # 关卡，如剿灭 Annihilation），nav_only 下 MAA 会把游戏导航到剿灭作战
        # 地图；之后由 Copilot 自带的 navigate_to_stage 在地图内滑到具体剿灭关卡。
        tid = driver.append_task(
            "Fight",
            protect_task_params("Fight", {"stage": "Annihilation", "nav_only": True}),
        )
        camp_fallback = bool(tid)
    if not tid:
        raise NavigationError(
            f"append_task(Fight, nav_only=True) 返回 0: {stage_code}"
            "（关卡名不被 MAA 接受，或 MaaCore 未打 patch 0002）"
        )
    mark = driver.mark()
    if not driver.start():
        # 上一个任务链尚未完全空闲时 start() 会直接返回 False。
        # 实测：连续「StartUp → Fight」时若不等 AllTasksCompleted，
        # Fight 会被 append 成功但 start 立即失败（日志 `Start | block` +
        # `leave, 0 ms`），表现为导航"秒失败"。
        # 这里再等一次空闲后重试一次，仍失败才认输。
        if not wait_idle(driver, timeout_s=30.0):
            return False
        if not driver.start():
            return False

    t_start = time.monotonic()
    deadline = t_start + timeout_s
    home_fallback_warned = False
    completed_tasks: set[str] = set()
    while time.monotonic() < deadline:
        if watchdog is not None:
            watchdog.poll()
        evts, mark = driver.events_since(mark)
        for evt in evts:
            completed_tasks.add(_completed_task(evt))
            # Home 兜底分支告警（统计用途，warn 级；出现即高度疑似假成功，
            # 与终点屏校验联动——见 _endpoint_briefing_ok 的 RCA 引用）。
            if not home_fallback_warned:
                d = evt.details if isinstance(evt.details, dict) else {}
                det = d.get("details") if isinstance(d.get("details"), dict) else {}
                t = str(d.get("task") or det.get("task") or d.get("cur_task") or "")
                if "@Home@QuickSwitch" in t:
                    home_fallback_warned = True
                    print(
                        f"[nav] ⚠ {stage_code} 导航走到 MAA Home 兜底分支"
                        "（找不到关卡，疑假成功前兆）",
                        flush=True,
                    )
            if evt.msg in ("TaskChainCompleted", "AllTasksCompleted"):
                if mode_plan is not None:
                    required = mode_plan["navigation_confirm"]
                    if required and required not in completed_tasks:
                        # 已选中的环境可能由 MAA 的 Return 分支退出选择器；
                        # 此时必须另外识别当前环境文字，并继续核对准备页按钮。
                        verification = {
                            "EnterChapterDifficultyHard": (
                                "ArkMode@VerifyTough",
                                "VerifyTough",
                            ),
                            "EnterChapterDifficultyNormal": (
                                "ArkMode@VerifyStandard",
                                "VerifyStandard",
                            ),
                        }.get(required)
                        if verification is None or not _select_stage_mode(
                            driver,
                            {
                                "select_tasks": [verification[0]],
                                "selection_confirm": verification[1],
                            },
                            min(timeout_s, 12.0),
                            watchdog,
                        ):
                            print(
                                f"[nav] mode_confirmation_missing: {required}",
                                flush=True,
                            )
                            return False
                        print(
                            f"[nav] 当前作战环境已通过文字识别复验：{verification[1]}",
                            flush=True,
                        )
                    if mode_plan["select_tasks"] and not _select_stage_mode(
                        driver, mode_plan, timeout_s, watchdog
                    ):
                        return False
                # 2026-10-14：剿灭兜底即使"完成"也必须点选，否则会静默留在旧图。
                if camp_fallback and stage_code in _CAMP_ENTRY_Y:
                    _tap_camp_entry(driver, stage_code)
                # 终点屏校验（方案 A）：链完成≠到 briefing，见 docstring 说明
                elif endpoint_cfg is not None and not _endpoint_briefing_ok(
                    driver,
                    endpoint_cfg,
                    stage_code,
                    requested_mode=mode_plan["mode"] if mode_plan else "",
                ):
                    return False
                wait_idle(driver, timeout_s=20.0)
                return True
            if evt.msg in ("TaskChainError", "TaskChainStopped"):
                if camp_fallback:
                    # 剿灭兜底：MAA 的 Annihilation 任务链必然以
                    # Annihilation@UnableToAgent2 → StageNavigationTask error 收尾
                    # （账号没有 PRTS 代理指挥卡），但报错前它已经点开了剿灭地图。
                    # 故把「点到地图」视为导航成功，剩余滑找交给 Copilot。
                    grace = 18.0 - (time.monotonic() - t_start)
                    if grace > 0:
                        time.sleep(grace)
                    # 关键一步（2026-10-13 实测踩坑）：剿灭列表默认停在第一个
                    # 条目（默祷圣祠）。若不点选，Copilot 会拿「这张图」的点位去
                    # 打「另一张图」→ 干员放下却零击杀、约 100 秒被冲爆，且不报错。
                    _tap_camp_entry(driver, stage_code)
                    wait_idle(driver, timeout_s=20.0)
                    return True
                return False
        time.sleep(0.2)
    return False


def wait_idle(driver: MaaDriver, timeout_s: float = 30.0) -> bool:
    """等待 MAA 完全空闲（可安全下发并 start 下一个任务）。

    为什么需要它（实测教训）：``TaskChainCompleted`` 只表示**该链的任务跑完**，
    之后还会依次发出 ``AllTasksCompleted`` 与 ``TaskChainStopped``；
    在这两个事件落地前 assistant 仍处于忙碌态，此时 ``start()`` 会**直接返回
    False**（日志表现为 ``Start | block`` 紧跟 ``leave, 0 ms``），
    导致同一 driver 连续跑多任务时"秒失败"。

    故凡是"一个 driver 连续下发多个任务"的流程，切换任务前都要等到空闲。
    返回是否在超时内观察到空闲信号。
    """
    mark = driver.mark()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        evts, mark = driver.events_since(mark)
        for evt in evts:
            if evt.msg in ("AllTasksCompleted", "TaskChainStopped"):
                # 再排空一拍，确保没有紧随其后的事件
                time.sleep(0.08)
                driver.events_since(driver.mark())
                return True
        if not driver.running():
            time.sleep(0.08)
            return True
        time.sleep(0.05)
    return False


def wait_settle(
    driver: MaaDriver,
    timeout_s: float = 300.0,
    watchdog: BlockerSentry | None = None,
) -> bool:
    """跳过战后剧情、推进结算，再验证已稳定返回主界面。

    ``StartUp`` 不包含通用战后剧情跳过，失败后也会发队列清空事件。
    因此先运行限定的剧情/结算任务图，再用 StartUp 返回，最后重新验主页；
    只有本链完成且两次主页模板识别都成功才返回 True。未知画面不点击。
    剧情确认必须先识别明确的跳过剧情文字；任务图不包含开始作战或补给。
    """
    deadline = time.monotonic() + timeout_s if timeout_s > 0 else float("inf")
    recovery = {"task_names": ["ArkPostBattle@Entry"]}
    for task_type, params in (
        ("Custom", recovery),
        ("StartUp", {"client_type": "Official"}),
        ("Custom", recovery),
    ):
        if time.monotonic() >= deadline:
            return False
        ok, stable_home = _run_settle_chain(
            driver, task_type, params, deadline, watchdog
        )
        if ok and stable_home:
            return True
    return False


def _run_settle_chain(
    driver: MaaDriver,
    task_type: str,
    params: dict[str, Any],
    deadline: float,
    watchdog: BlockerSentry | None,
) -> tuple[bool, bool]:
    """运行一段收尾任务；队列清空不能覆盖本链错误或代替主页证据。"""
    remaining = deadline - time.monotonic()
    if remaining <= 0 or not wait_idle(driver, timeout_s=remaining):
        return False, False
    tid = driver.append_task(task_type, params)
    if not tid:
        return False, False
    mark = driver.mark()
    if not driver.start():
        return False, False
    home_matches: set[str] = set()
    idle_seen = False
    while time.monotonic() < deadline:
        if watchdog is not None:
            watchdog.poll()
        evts, mark = driver.events_since(mark)
        completed = False
        halted = False
        for evt in evts:
            data = evt.details if isinstance(evt.details, dict) else {}
            event_tid = data.get("taskid")
            if event_tid is not None and str(event_tid) != str(tid):
                continue
            if data.get("taskchain") not in (None, task_type):
                continue
            if evt.msg == "SubTaskCompleted":
                nested = data.get("details")
                nested = nested if isinstance(nested, dict) else {}
                task = str(data.get("task") or nested.get("task") or "")
                first = data.get("first")
                if (
                    "@" not in task
                    and isinstance(first, list)
                    and any(str(name).startswith("ArkPostBattle@") for name in first)
                ):
                    # 原生 ProcessTask 回调会省略任务前缀，first 保留完整入口。
                    task = f"ArkPostBattle@{task}"
                if task in ("ArkPostBattle@Home", "ArkPostBattle@HomeStable"):
                    home_matches.add(task)
                elif task in (
                    "ArkPostBattle@SkipStory",
                    "ArkPostBattle@StoryConfirmButton",
                    "ArkPostBattle@ResultContinue",
                ):
                    print(f"[settle] {task}", flush=True)
            elif evt.msg == "TaskChainCompleted":
                completed = True
            elif evt.msg in ("TaskChainError", "TaskChainStopped"):
                halted = True
            # AllTasksCompleted 只说明空闲，绝不据此判成功。
        if completed or halted:
            idle = wait_idle(driver, timeout_s=max(0.0, deadline - time.monotonic()))
            return completed and idle, len(home_matches) == 2
        if not driver.running():
            if idle_seen:
                return False, False
            # running() 会先于末批回调变 False；留一拍排空，仍无本链完成则失败。
            idle_seen = True
        else:
            idle_seen = False
        time.sleep(0.2)
    driver.stop()
    wait_idle(driver, timeout_s=20.0)
    return False, False


def assert_patched_runtime(inst: dict[str, Any], cfg_path: str | Path) -> None:
    """校验开发期实验实例配置指向配套隔离运行时，防止触发游戏内代理指挥。"""
    maa_dir = str(inst.get("maa_dir", "")).replace("\\", "/")
    if "maa_runtime_patched" not in maa_dir:
        raise RuntimeError(
            f"instance={cfg_path} 的 maa_dir={maa_dir!r} 不是预期开发期隔离运行时，"
            "拒绝启动；请使用 --instance 指定有效本地配置。"
        )


def ensure_home(
    driver: MaaDriver,
    sentry: BlockerSentry,
    *,
    log_prefix: str = "[loop]",
    attempts: int = 2,
    settle_timeout_s: float = 300.0,
    idle_wait_s: float = 20.0,
) -> bool:
    """将游戏带回主界面（StartUp），失败做有界重试；供开发期实机闭环使用。"""
    if wait_settle(driver, timeout_s=settle_timeout_s, watchdog=sentry):
        return True
    for attempt in range(1, attempts + 1):
        if wait_idle(driver, timeout_s=idle_wait_s) and wait_settle(
            driver, timeout_s=settle_timeout_s, watchdog=sentry
        ):
            print(f"{log_prefix} 前置回主页第 {attempt} 次重试成功", flush=True)
            return True
        print(f"{log_prefix} 前置回主页重试 {attempt} 仍失败", flush=True)
    print(f"{log_prefix} 前置回主页失败（StartUp）", flush=True)
    return False
