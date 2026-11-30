"""模型闭环运行器：模型实时看状态、实时下动作、自行打关（v1 冒烟演示链路）。

定位与诚实口径（**不是能力证据**）
----------------------------------
本模块是「模型闭环打关」里程碑的第三环：core 侧 ``track_a_v1.pt`` 是约 1k
状态-动作对上的链路冒烟模型（训练侧已声明不作能力证据），本模块同样只证明
「battle_state → greedy_step → SingleStep 动态下发 → 战斗自然结束」这条
**在线闭环链路可走通**。任何对外表述不得夸大为自主作战能力。

跑法（必读）
------------
bridge 与 core 分属不同 uv 环境：推理依赖 torch，bridge venv **无** torch
（约定不往 bridge pyproject 加 torch）。故从 **core 的 uv 环境**运行本模块，
用 PYTHONPATH 注入 ``bridge/src``::

    cd <repo>/core
    PYTHONPATH="<repo>/bridge/src" ARK_ML_ROOT="<local-data>" \
        uv run python -m bridge.loop_runner \
        --work "<local-loop-data>" \
        --config "../bridge/configs/loop_milestone_v1.json"

ark_core 与模型/torch 的 import 全部惰性（``load_core_policy`` 首次调用时发生），
bridge venv 无 torch 也能 import 本模块、跑单测；``--bridge-src`` 方案不可行
（``-m`` 的包解析早于 main 的参数注入），已如实放弃。bridge 侧的 PIL 依赖
同样已全部惰性化：core venv 无 Pillow 可完成 import 与离线决策冒烟；**真机运行
截图/像素校验仍需 Pillow**，在 core venv 机器本地补装 ``uv pip install Pillow``
即可（不改 core pyproject；长期入依赖请走 core 仓自己的流程）。

技术链路（依据 pin 版 MaaCore 源码与 patches 0001/0002/0005）
-------------------------------------------------------------
1. **进图编队**（原样复用 replay_controller 链路）：``ensure_home`` 回主页 →
   ``nav_maa.navigate_only``（``Fight nav_only``，patch 0002）到 briefing →
   空作业 Copilot 壳（opers 保留、actions 空数组）完成自动编队+开打，链秒收尾，
   之后战斗**自由运行**（不由 MAA 托管）。
2. **心跳取状态**：动作 ``{"type": "Output"}`` 是真 no-op，patch 0001 的
   BattleState 回调在每个动作执行前无条件触发（patch 0005 会先取帧刷新
   costs/kills）。**字段现实（2026-10-24 实测澄清）**：Output 心跳链上只有
   ``costs``/``kills``/``total_kills`` 被刷新，``in_battle``/``hand``/
   ``deployed``/``stage_name`` 全是开链时的陈旧值——上游
   ``SingleStepBattleProcessTask._run`` 不做 ``update_deployment``（正常
   Copilot 的 ``BattleProcessTask._run`` 开头才做）。不改 MaaCore 的前提下，
   本模块以**数值签名 (costs,kills,total_kills) 的鲜活度**做战斗开闸/结束
   判据（``_vitals_sig``），并向模型喂台账合成的完整状态
   （``synthesize_battle_state``，hand/deployed 按已下发动作推导）。
3. **动态下动作**：``SingleStep`` 任务（接口源码
   ``maacore/_src/src/MaaCore/Task/Interface/SingleStepTask.cpp``）——append 时
   用 ``{"type":"copilot","subtype":"stage","details":{"stage_name": ...}}``
   声明关卡，再以 ``set_task_params(tid, {"type":"copilot","subtype":
   "action","details":{"actions": [...]}})`` 挂动作子任务。
   **pin 版 ``CopilotConfig::parse_actions`` 读 ``details.at("actions")``，
   details 必须是 ``{"actions": […]}`` 包裹形态**（裸数组会被拒）。
   通道实现有 A/B 两路（``channel_mode`` 配置），**默认 B（append_per_action，
   一推一链）**：A 路（set_params 原地续喂）2026-10-24 真机实测会丢心跳——
   stage-only 链同毫秒完成、set_params 落到已完成任务上被静默拒收
   （asst.log 10:45:45.565 TaskChainStart→Completed 全毫秒并排、全程零
   SubTaskStart/BattleState），两连拒 → channel_dead；B 路「先参后启」
   无此竞态（细节见两通道类的 docstring）。
4. **空闲恢复**：单链跑完 assistant 自动停；下一推重新 append + start，
   语义沿用 ``nav_maa.wait_idle``（A 路通道内部处理，B 路天然一推一链）。
5. **判终/结算**：默认按真实HUD、结果页及判负证据识别战斗生命周期，
   使用 ``blocker_watchdog`` 与 ``nav_maa.wait_settle`` 推进战后剧情和结算。
   数值冻结、缺状态、动作数量和总时限默认0表示不限；原正数门槛仅供
   显式指定的实验复现。动作下发失败留痕后继续采集。
6. **落盘**：沿用 ``episode_writer`` 写 bundle；``source.type`` 用新值
   ``"model_loop"``；episode 额外带 ``model_actions``（模型实际下发的作业
   形态动作序列）与 ``model_loop`` 统计段（动作数/节拍数/拦截次数等）。
   （episode_writer 的动作落盘接口 = ``write_events`` 的 action_events.jsonl，
   **无需改动**：沿用事件流落盘整局，模型动作另以独立字段进 episode.json。）

测试边界：本模块单测为纯逻辑（假 driver / 假 policy / 假状态流），不连 MAA；
core 侧 import 全部惰性，bridge venv 可无 torch import 本模块。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import numbers
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from bridge.battle_lifecycle import BattleLifecycleObserver, LifecycleObservation
from bridge.battle_state import battle_state_to_record, summarize_states
from bridge.blocker_watchdog import (
    BLOCKER_SETTLE_LOST,
    BlockerSentry,
    resolve_settlement_metadata,
)
from bridge.episode_writer import EpisodeWriter
from bridge.live_trace import LiveTrace
from bridge.maa_driver import MaaDriver, load_instance_config
from bridge.nav_maa import (
    PRTS_TASKS,
    NavigationError,
    navigate_only,
    wait_idle,
    wait_settle,
)
from bridge.replay_controller import assert_patched_runtime, ensure_home
from bridge.state_logger import StateLogger, is_dropped_shot

if TYPE_CHECKING:
    from bridge.maa_driver import MaaEvent

HEARTBEAT_ACTION: dict[str, Any] = {"type": "Output"}
"""心跳动作：上游真 no-op，触发一次 BattleState 回调即取到新鲜快照。"""

_EVENT_DRAIN_S = 0.03
"""真机节拍流内事件排空的睡眠粒度（秒）。"""

_IDLE_RESTART_WAIT_S = 30.0
"""空闲恢复时 start() 失败后等待 idle 再重试的上限（秒），与 navigate_only 同款。"""

DEFAULT_ACTION_TIMEOUT_S: float = 10.0
"""单步动作链默认有限超时（秒），严禁回落为 0 或无限死等。"""


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass
class LoopRunConfig:
    """节拍/超时/重试上限（全部来自 configs/loop_milestone_v1.json）。"""

    heartbeat_s: float
    chain_timeout_s: float
    shell_timeout_s: float
    settle_timeout_s: float
    pre_retry_attempts: int
    pre_retry_idle_wait_s: float
    no_state_timeout_ticks: int
    max_model_actions: int
    support_unit_usage: int
    channel_mode: str = "append_per_action"
    gate_change_ticks: int = 0
    """战斗开幕闸门：连续 N 个状态帧数值签名发生变化即判定战斗已打响。"""
    freeze_ticks: int = 0
    """战斗结束判据：战斗打响后连续 N 个状态帧数值签名冻结即自然结束。"""
    verify_deploy_dp: bool = True
    """是否启用待核验部署机制（下一帧核验 DP 真实扣减，回滚未落位幽灵部署）。"""
    deploy_dp_margin: float = 1.5
    """DP 核验容差：new_costs >= min(99, prev_costs + regen) - margin 判未扣费。"""
    action_timeout_s: float = DEFAULT_ACTION_TIMEOUT_S
    """SingleStep 动作链默认回收上限（秒，非正数时将由运行时收敛至默认有限值）。"""


@dataclass
class MilestoneStage:
    """一个里程碑关卡定义（参考 bundle 溯源 + 编队 + 动作数代理）。"""

    stage_id: str
    stage_code: str
    ref_job_id: int
    ref_episode_dir: str
    total_proxy: int
    opers: list[dict[str, Any]]
    note: str = ""


@dataclass
class LoopConfig:
    """里程碑配置整体：运行参数 + 路径 + 关卡列表。"""

    run: LoopRunConfig
    stages: list[MilestoneStage]
    ckpt_path: str | None = None
    npz_path: str | None = None
    infer_cfg_path: str | None = None
    infer_overrides: dict[str, Any] | None = None
    """core ``InferConfig`` 字段覆盖（``dataclasses.replace`` 粒度）——里程碑
    关卡专属调参留在 bridge 侧，不污染 core 的 infer_v1.yaml（连带其单测）。"""


def load_loop_config(path: str | Path) -> LoopConfig:
    """读取里程碑配置（``configs/loop_milestone_v1.json``）。"""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"loop 配置不是 mapping: {path}")
    r = raw.get("run") or {}
    if not r:
        raise ValueError("loop 配置缺 run 段")
    run = LoopRunConfig(
        heartbeat_s=float(r["heartbeat_s"]),
        chain_timeout_s=float(r["chain_timeout_s"]),
        shell_timeout_s=float(r["shell_timeout_s"]),
        settle_timeout_s=float(r["settle_timeout_s"]),
        pre_retry_attempts=int(r["pre_retry_attempts"]),
        pre_retry_idle_wait_s=float(r["pre_retry_idle_wait_s"]),
        no_state_timeout_ticks=int(r["no_state_timeout_ticks"]),
        max_model_actions=int(r["max_model_actions"]),
        support_unit_usage=int(r.get("support_unit_usage", 0)),
        channel_mode=str(r.get("channel_mode", "append_per_action")),
        gate_change_ticks=int(r.get("gate_change_ticks", 0)),
        freeze_ticks=int(r.get("freeze_ticks", 0)),
        verify_deploy_dp=bool(r.get("verify_deploy_dp", True)),
        deploy_dp_margin=float(r.get("deploy_dp_margin", 1.5)),
        action_timeout_s=float(r.get("action_timeout_s", DEFAULT_ACTION_TIMEOUT_S)),
    )
    stages = []
    for s in raw.get("stages") or []:
        stages.append(
            MilestoneStage(
                stage_id=str(s["stage_id"]),
                stage_code=str(s["stage_code"]),
                ref_job_id=int(s["ref_job_id"]),
                ref_episode_dir=str(s.get("ref_episode_dir", "")),
                total_proxy=int(s["total_proxy"]),
                opers=[dict(o) for o in s.get("opers") or []],
                note=str(s.get("note", "")),
            )
        )
    if not stages:
        raise ValueError("loop 配置缺 stages 段")
    paths = raw.get("paths") or {}

    # 相对路径以配置文件所在目录为根；环境变量在此展开，避免发布开发机绝对路径。
    def config_path(key: str) -> str | None:
        value = paths.get(key)
        if not value:
            return None
        expanded = os.path.expandvars(str(value))
        if Path(expanded).is_absolute() or expanded.startswith("/"):
            return expanded
        return str((Path(path).resolve().parent / expanded).resolve())

    overrides = raw.get("infer_overrides")
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("infer_overrides 必须是 mapping")
    if overrides:
        overrides = {k: v for k, v in overrides.items() if not k.startswith("_")}
    return LoopConfig(
        run=run,
        stages=stages,
        ckpt_path=config_path("ckpt"),
        npz_path=config_path("npz"),
        infer_cfg_path=config_path("infer_cfg"),
        infer_overrides=overrides,
    )


# ---------------------------------------------------------------------------
# 决策与下发通道的抽象（纯逻辑测试的注入点）
# ---------------------------------------------------------------------------


class LoopPolicy(Protocol):
    """模型侧决策接口（core track_a_v1 的适配签名；单测用假 policy）。"""

    def decide(
        self,
        battle_state: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        t: int,
    ) -> dict[str, Any] | None:
        """看一帧状态 + 动作历史，给一个作业形态动作；无动作返回 None。"""
        ...


class RecordingPolicy:
    """LoopPolicy 透传适配器：把模型动作在决策当下回调出去（真时间戳记账用）。"""

    def __init__(
        self, inner: LoopPolicy, on_action: Callable[[dict[str, Any], int], None]
    ) -> None:
        """``on_action(action, tick)`` 在每次 inner 决策出动作时同步调用。"""
        self._inner = inner
        self._on_action = on_action

    def decide(
        self,
        battle_state: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        t: int,
    ) -> dict[str, Any] | None:
        act = self._inner.decide(battle_state, history, t=t)
        if act:
            self._on_action(act, t)
        return act


class SingleStepChannel(Protocol):
    """动作下发通道接口（路径 A 原喂 / 路径 B 骨架 / 单测假实现共用）。"""

    opens: int
    """累计开张次数（链路 idle 后重开的计数，闭环统计用）。"""

    def open_stage(self) -> int:
        """确保下发链路存活（idle 则重开），返回 task id（0=失败）。"""
        ...

    def push_actions(self, actions: list[dict[str, Any]]) -> bool:
        """把一批作业形态动作喂给运行中的链路，返回是否被接受。"""
        ...


@dataclass
class TickSample:
    """一个心跳节拍的采样：本拍心跳是否受理 + 采到的最新状态（None=未采到）。"""

    state: dict[str, Any] | None
    heartbeat_ok: bool = True
    battle_active: bool | None = None
    terminal_result: str | None = None
    stars: int | None = None
    leak_status: str = "unknown"
    leak_detected: bool = False
    three_star_confirmed: bool = False
    frame: Any | None = None
    hud_life: int | None = None
    hud_cost: int | None = None


@dataclass
class LoopStats:
    """战斗段闭环统计（结果 JSON 与 episode.model_loop 段共用口径）。"""

    ticks: int = 0
    """采到状态的节拍数（含战斗开幕前的等待拍）。"""
    heartbeats: int = 0
    """心跳（Output）下发次数。"""
    actions_sent: int = 0
    """模型动作下发成功（且未被幽灵部署核验撤销）次数。"""
    actions_lost: int = 0
    """模型动作下发被拒/无坐标盲发拦截/幽灵部署撤销次数（不计入 history）。"""
    unverified_deploys_reverted: int = 0
    """下发 Deploy 返回 True 但下一帧确认未扣费落位而从台账撤销的次数。"""
    idle_restarts: int = 0
    """链路 idle 后重开次数（= 累计开张数 - 1；append 模式约为链数-1）。"""
    no_state_max_streak: int = 0
    """最长连续未采到状态的节拍数。"""
    battle_started: bool = False
    """战斗开幕闸门是否已开（见 battle_decision_loop 的闸门说明）。"""
    terminal_cause: str | None = None
    terminal_result: str | None = None
    """收尾原因：out_of_battle / battle_never_started / no_state_timeout /
    timeout / channel_dead / action_cap / stream_end。"""
    stars: int | None = None
    leak_status: str = "unknown"
    leak_detected: bool = False
    three_star_confirmed: bool = False
    model_actions: list[dict[str, Any]] = field(default_factory=list)
    """模型实际生效下发的作业形态动作序列（episode.model_actions 原样落盘）。"""


def _vitals_sig(state: dict[str, Any]) -> tuple[Any, Any, Any]:
    """状态帧的「鲜活度签名」：(costs, kills, total_kills)。

    注意：Patch 版 BattleState 在 Output 心跳链上**只有这三项会被刷新**
    （patch 0005 每拍取帧更新 costs/kills），``in_battle``/``hand``/
    ``deployed``/``stage_name`` 一律是开链时的陈旧值（上游
    ``SingleStepBattleProcessTask._run`` 不调 ``update_deployment``，
    与正常 Copilot 的 ``BattleProcessTask._run`` 不同——这是 pin 版源码事实，
    不允许改 MaaCore，只能桥侧绕过）。签名的"变化/冻结"因此成为战斗
    进程的唯一可靠探针：战斗打响后 costs 随时间自增（kills 随击杀步进）；
    战斗结束后计数 UI 消失、数值冻结。
    """
    return (
        state.get("costs"),
        state.get("kills"),
        state.get("total_kills"),
    )


def _parse_deploy_location(location: Any) -> tuple[int, int] | None:
    """解析 MAA ``Deploy`` 动作的 ``location = [col, row]`` → ``(row, col)``。

    口径与 ``ark_core.datapipe.stagefeat.normalize_deploy_location`` 一致：
    仅接受长度为 2 的整数列表或元组（显式排除 ``bool``）；缺失或格式不合法时
    返回 ``None``，保持向后兼容。
    """
    if not isinstance(location, (list, tuple)) or len(location) != 2:
        return None
    col, row = location[0], location[1]
    if isinstance(col, bool) or isinstance(row, bool):
        return None
    if not isinstance(col, numbers.Integral) or not isinstance(row, numbers.Integral):
        return None
    return int(row), int(col)


def synthesize_battle_state(
    emit: dict[str, Any],
    squad_names: list[str],
    history: list[dict[str, Any]],
    *,
    cost_by_name: dict[str, int | float] | None = None,
    skill_ready_by_name: dict[str, bool | None] | None = None,
    skill_type_by_name: dict[str, str | None] | None = None,
    unit_limit: int | None = None,
    max_dp: int | float | None = None,
    battle_seconds: float | None = None,
    life: int | None = None,
) -> dict[str, Any]:
    """原始心跳快照 + 编队名册 + 已下发动作台账 → 喂给模型的完整状态。

    保持前 3 个位置参数完全向后兼容，并支持通过 keyword-only 参数或从 ``emit``
    透传 ``skill_ready``/``skill_type``/``hand[].cost``/``unit_limit``/
    ``remaining_slots``/``max_dp``/``battle_seconds``/``life``（缺失或 ``None`` 时
    绝不伪造写入键）。
    """
    emit_dep_meta: dict[str, dict[str, Any]] = {}
    for item in emit.get("deployed") or ():
        if isinstance(item, dict) and item.get("name"):
            emit_dep_meta[str(item["name"])] = item

    emit_hand_cost: dict[str, int | float] = {}
    for item in emit.get("hand") or ():
        if isinstance(item, dict) and item.get("name"):
            raw_c = item.get("cost")
            if isinstance(raw_c, numbers.Real) and not isinstance(raw_c, bool):
                emit_hand_cost[str(item["name"])] = (
                    int(raw_c) if isinstance(raw_c, numbers.Integral) else float(raw_c)
                )

    deployed_by_name: dict[str, dict[str, Any]] = {}
    speedup_toggles = 0
    for act in history:
        atype = str(act.get("type") or "")
        if atype == "SpeedUp":
            speedup_toggles += 1
            continue
        name = str(act.get("name") or "")
        if not name or name not in squad_names:
            continue
        if atype == "Deploy":
            entry: dict[str, Any] = {"name": name}
            parsed_loc = _parse_deploy_location(act.get("location"))
            if parsed_loc is not None:
                row, col = parsed_loc
                entry["row"] = row
                entry["col"] = col
            direction = act.get("direction")
            if isinstance(direction, str) and direction:
                entry["direction"] = str(direction)

            sk_type: Any = (
                skill_type_by_name[name]
                if skill_type_by_name is not None and name in skill_type_by_name
                else emit_dep_meta.get(name, {}).get("skill_type")
            )
            if isinstance(sk_type, str) and sk_type.strip():
                entry["skill_type"] = sk_type.strip()

            sk_ready: Any = (
                skill_ready_by_name[name]
                if skill_ready_by_name is not None and name in skill_ready_by_name
                else emit_dep_meta.get(name, {}).get("skill_ready")
            )
            if isinstance(sk_ready, bool):
                entry["skill_ready"] = sk_ready

            deployed_by_name[name] = entry
        elif atype == "Retreat":
            deployed_by_name.pop(name, None)

    hand: list[dict[str, Any]] = []
    for n in squad_names:
        if n in deployed_by_name:
            continue
        card: dict[str, Any] = {
            "name": n,
            "available": True,
            "cooling": _was_retreated(n, history),
        }
        c_val: Any = (
            cost_by_name[n]
            if cost_by_name is not None and n in cost_by_name
            else emit_hand_cost.get(n)
        )
        if isinstance(c_val, numbers.Real) and not isinstance(c_val, bool):
            card["cost"] = (
                int(c_val) if isinstance(c_val, numbers.Integral) else float(c_val)
            )
        hand.append(card)

    deployed = list(deployed_by_name.values())
    out: dict[str, Any] = {
        **emit,
        "in_battle": True,
        "hand": hand,
        "deployed": deployed,
        "synthesized": True,
    }
    if "in_speedup" in emit or speedup_toggles > 0:
        out["in_speedup"] = bool(emit.get("in_speedup", False)) ^ (
            speedup_toggles % 2 == 1
        )

    ul_val = unit_limit if unit_limit is not None else emit.get("unit_limit")
    if (
        isinstance(ul_val, numbers.Integral)
        and not isinstance(ul_val, bool)
        and int(ul_val) > 0
    ):
        out["unit_limit"] = int(ul_val)
        out["remaining_slots"] = max(0, int(ul_val) - len(deployed))
    else:
        raw_rem = emit.get("remaining_slots")
        if (
            isinstance(raw_rem, numbers.Integral)
            and not isinstance(raw_rem, bool)
            and int(raw_rem) >= 0
        ):
            out["remaining_slots"] = int(raw_rem)

    mdp_val = max_dp if max_dp is not None else emit.get("max_dp")
    if (
        isinstance(mdp_val, numbers.Real)
        and not isinstance(mdp_val, bool)
        and math.isfinite(float(mdp_val))
        and float(mdp_val) > 0.0
    ):
        out["max_dp"] = (
            int(mdp_val) if isinstance(mdp_val, numbers.Integral) else float(mdp_val)
        )

    bsec_val = (
        battle_seconds if battle_seconds is not None else emit.get("battle_seconds")
    )
    if (
        isinstance(bsec_val, numbers.Real)
        and not isinstance(bsec_val, bool)
        and math.isfinite(float(bsec_val))
        and float(bsec_val) >= 0.0
    ):
        out["battle_seconds"] = float(bsec_val)

    life_val = life if life is not None else emit.get("life")
    if (
        isinstance(life_val, numbers.Integral)
        and not isinstance(life_val, bool)
        and int(life_val) >= 0
    ):
        out["life"] = int(life_val)

    return out


def attach_deployed_location(
    action: dict[str, Any], synth_state: dict[str, Any]
) -> dict[str, Any] | None:
    """为 ``Skill`` / ``Retreat`` 动作强制校验并补齐在场干员坐标 ``[col, row]``。

    根因修复（2026-11-27）：补丁 MAA ``SingleStepTask.cpp:56`` 每拍新建瞬态实例导致
    ``m_battlefield_opers`` 恒空，无 ``location`` 按名下发 ``Skill``/``Retreat`` 在
    ``BattleHelper.cpp`` 中 100% 报 ``No oper`` 不点击却返回 ``true`` 假成功。

    规则：
    - 非 ``Skill``/``Retreat`` 动作原样返回浅拷贝；
    - ``Skill``/``Retreat`` 必须在 ``synth_state["deployed"]`` 台账中找到同名在场干员：
      * 若台账条目含合法整数 ``(row, col)``，强制写入 ``"location": [col, row]``；
      * 若台账条目无坐标但动作自身已携带合法 ``[col, row]``，归一化后放行；
      * 若干员根本不在场或无任何合法坐标，返回 ``None`` 拒绝盲发。
    """
    atype = str(action.get("type") or "")
    if atype not in ("Skill", "Retreat"):
        return dict(action)
    name = str(action.get("name") or "")
    if not name:
        return None
    deployed_entry: dict[str, Any] | None = None
    for item in synth_state.get("deployed") or []:
        if isinstance(item, dict) and str(item.get("name") or "") == name:
            deployed_entry = item
            break
    if deployed_entry is None:
        return None
    row = deployed_entry.get("row")
    col = deployed_entry.get("col")
    if (
        not isinstance(row, bool)
        and not isinstance(col, bool)
        and isinstance(row, numbers.Integral)
        and isinstance(col, numbers.Integral)
    ):
        out = dict(action)
        out["location"] = [int(col), int(row)]
        return out
    fallback = _parse_deploy_location(action.get("location"))
    if fallback is not None:
        r_fb, c_fb = fallback
        out = dict(action)
        out["location"] = [c_fb, r_fb]
        return out
    return None


def _is_unspent_ghost_deploy(
    pending: dict[str, Any],
    state: dict[str, Any],
    margin: float,
    *,
    cost_overrides: dict[str, int | float] | None = None,
    vanguard_dp_gain: float = 0.0,
    potential_cost_tolerance: float = 2.0,
    max_dp: float = 99.0,
) -> bool:
    """核验上一拍已下发的 ``Deploy`` 在紧接下一帧是否完全未扣部署费（幽灵部署）。

    已考虑：
    1. 部署前已在场先锋自动回费脉冲（``vanguard_dp_gain``）；
    2. 潜能减费容差（``potential_cost_tolerance``）与低费机器人容差。
    """
    # 若上游提供了非合成的鲜活在场列表，优先以真实在场名册为准
    if not state.get("synthesized"):
        raw_deployed = state.get("deployed")
        if isinstance(raw_deployed, list) and raw_deployed:
            names = {
                str(d.get("name") or "") for d in raw_deployed if isinstance(d, dict)
            }
            return str(pending["action"].get("name") or "") not in names

    prev_costs = pending.get("prev_costs")
    new_costs = state.get("costs")
    prev_t_ms = pending.get("prev_t_ms")
    new_t_ms = state.get("t_ms")
    if (
        isinstance(prev_costs, bool)
        or isinstance(new_costs, bool)
        or not isinstance(prev_costs, numbers.Real)
        or not isinstance(new_costs, numbers.Real)
        or isinstance(prev_t_ms, bool)
        or isinstance(new_t_ms, bool)
        or not isinstance(prev_t_ms, numbers.Integral)
        or not isinstance(new_t_ms, numbers.Integral)
    ):
        return False
    if int(new_t_ms) < int(prev_t_ms):
        return False

    op_name = str((pending.get("action") or {}).get("name") or "")
    exp_cost_raw: Any = (
        cost_overrides.get(op_name)
        if cost_overrides is not None and op_name in cost_overrides
        else pending.get("expected_cost")
    )
    exp_cost: float | None = (
        float(exp_cost_raw)
        if isinstance(exp_cost_raw, numbers.Real) and not isinstance(exp_cost_raw, bool)
        else None
    )

    extra_dp = max(
        0.0,
        float(vanguard_dp_gain),
        float(pending.get("vanguard_dp_gain") or 0.0),
        float(state.get("vanguard_dp_gain") or 0.0),
    )

    cap_raw = (
        state.get("max_dp")
        if state.get("max_dp") is not None
        else pending.get("max_dp")
    )
    cap_dp = (
        float(cap_raw)
        if (
            isinstance(cap_raw, numbers.Real)
            and not isinstance(cap_raw, bool)
            and float(cap_raw) > 0.0
        )
        else float(max_dp)
    )

    dt_s = (int(new_t_ms) - int(prev_t_ms)) / 1000.0
    dp_rate = 2.0 if pending.get("in_2x") else 1.0
    expected_unspent = min(cap_dp, float(prev_costs) + dt_s * dp_rate)

    if float(new_costs) < expected_unspent - float(margin):
        return False

    if exp_cost is not None:
        pot_tol = float(
            pending.get("potential_cost_tolerance", potential_cost_tolerance)
        )
        min_actual_cost = max(0.0, exp_cost - max(0.0, pot_tol))
        if min_actual_cost <= 0.0:
            return False
        eff_margin = (
            min(float(margin), 0.5 * min_actual_cost)
            if min_actual_cost <= float(margin)
            else float(margin)
        )
        max_possible_landed = (
            min(cap_dp, float(prev_costs) + dt_s * dp_rate + extra_dp - min_actual_cost)
            + eff_margin
        )
        return float(new_costs) > max_possible_landed

    if extra_dp > 0.0:
        max_possible_landed = (
            min(cap_dp, float(prev_costs) + dt_s * dp_rate + extra_dp - 4.0)
            + float(margin)
        )
        return float(new_costs) > max_possible_landed

    return True


def _remove_last_identity(
    items: list[dict[str, Any]], target: dict[str, Any]
) -> bool:
    for idx in range(len(items) - 1, -1, -1):
        if items[idx] is target:
            items.pop(idx)
            return True
    return False


def _was_retreated(name: str, history: list[dict[str, Any]]) -> bool:
    """台账里最近一个针对该干员的动作是否 Retreat（once CD 不可知，保守记冷却）。"""
    outcome = False
    for act in history:
        if str(act.get("name") or "") != name:
            continue
        t = str(act.get("type") or "")
        if t == "Retreat":
            outcome = True
        elif t == "Deploy":
            outcome = False
    return outcome


def battle_decision_loop(
    *,
    channel: SingleStepChannel,
    policy: LoopPolicy,
    tick_samples: Iterable[TickSample],
    cfg: LoopRunConfig,
    squad_names: list[str],
    clock: Callable[[], float] = time.monotonic,
    on_tick: Callable[[], None] | None = None,
    stage_meta: dict[str, Any] | None = None,
    skill_ready_detector: Callable[[Any, list[dict[str, Any]]], dict[str, bool | None]]
    | None = None,
) -> LoopStats:
    """战斗段决策循环状态机（**纯逻辑**，假 policy + 假状态流可全程驱动）。

    每拍固定顺序：

    1. ``on_tick`` 钩（真机侧挂哨兵 ``poll``）与整链超时检查
       （闸门未开就超时 → ``battle_never_started``）；
    2. 读本拍 ``TickSample``（心跳被拒 → ``channel_dead``）；
    3. 无状态计数与超时判终（``no_state_timeout``）；
    4. **战斗开幕闸门（数值鲜活度，不依赖 patch 的 in_battle）**：
       连续 ``cfg.gate_change_ticks`` 拍签名变化 → 开闸；一直是同一组
       陈旧数值 = 还在编队/加载屏。开闸前不决策、不发动作；
    5. **自然结束判据（签名冻结）**：开闸后连续 ``cfg.freeze_ticks`` 拍
       签名不变 → 战斗结束（``out_of_battle``），去走结算；
    6. ``policy.decide`` 吃的是 :func:`synthesize_battle_state` 合成的完整
       状态（台账 hand/deployed + ``in_battle=True``）；出动作则下发并入
       台账，**下发被拒/回收超时不中止循环**（``actions_lost`` 计数）；
       动作上限兜底（``action_cap``）。

    判终分支为正交枚举，便于下游按原因记账；``states`` 不由本函数持有，
    调用方在生成 ``tick_samples`` 时就地落盘。
    """
    meta = stage_meta or {}
    cost_by_name: dict[str, int | float] | None = (
        dict(meta["cost_by_name"])
        if isinstance(meta.get("cost_by_name"), dict)
        else None
    )
    skill_type_by_name: dict[str, str | None] | None = (
        dict(meta["skill_type_by_name"])
        if isinstance(meta.get("skill_type_by_name"), dict)
        else None
    )
    vanguard_dp_gain_by_name: dict[str, float] = (
        {
            str(k): float(v)
            for k, v in meta["vanguard_dp_gain_by_name"].items()
            if isinstance(v, numbers.Real) and not isinstance(v, bool)
        }
        if isinstance(meta.get("vanguard_dp_gain_by_name"), dict)
        else {}
    )
    raw_ul = meta.get("unit_limit")
    meta_unit_limit = (
        int(raw_ul)
        if isinstance(raw_ul, numbers.Integral)
        and not isinstance(raw_ul, bool)
        and int(raw_ul) > 0
        else None
    )
    raw_mdp = meta.get("max_dp")
    meta_max_dp: int | float | None = (
        (int(raw_mdp) if isinstance(raw_mdp, numbers.Integral) else float(raw_mdp))
        if isinstance(raw_mdp, numbers.Real)
        and not isinstance(raw_mdp, bool)
        and float(raw_mdp) > 0.0
        else None
    )
    raw_life = meta.get("initial_life")
    meta_initial_life = (
        int(raw_life)
        if isinstance(raw_life, numbers.Integral)
        and not isinstance(raw_life, bool)
        and int(raw_life) >= 0
        else None
    )
    raw_pot_tol = meta.get("potential_cost_tolerance", 2.0)
    pot_tol = (
        float(raw_pot_tol)
        if isinstance(raw_pot_tol, numbers.Real) and not isinstance(raw_pot_tol, bool)
        else 2.0
    )

    stats = LoopStats()
    t0 = clock()
    history: list[dict[str, Any]] = []
    no_state = 0
    prev_sig: tuple[Any, Any, Any] | None = None
    change_streak = 0
    frozen_streak = 0
    pending_deploy: dict[str, Any] | None = None

    battle_elapsed_s = 0.0
    prev_battle_t_ms: int | None = None
    prev_clock_s: float | None = None
    prev_in_2x = False

    def _compute_life(st: dict[str, Any], smp: TickSample) -> int | None:
        if (
            smp.hud_life is not None
            and not isinstance(smp.hud_life, bool)
            and isinstance(smp.hud_life, numbers.Integral)
            and int(smp.hud_life) >= 0
        ):
            return int(smp.hud_life)
        st_life = st.get("life")
        if (
            st_life is not None
            and not isinstance(st_life, bool)
            and isinstance(st_life, numbers.Integral)
            and int(st_life) >= 0
        ):
            return int(st_life)
        if meta_initial_life is not None and not stats.leak_detected:
            return meta_initial_life
        return None

    def _advance_battle_clock(st: dict[str, Any]) -> float | None:
        nonlocal battle_elapsed_s, prev_battle_t_ms, prev_clock_s
        has_t_ms = (
            isinstance(st.get("t_ms"), numbers.Integral)
            and not isinstance(st.get("t_ms"), bool)
        )
        if has_t_ms:
            cur_t_ms = int(st["t_ms"])
            if prev_battle_t_ms is not None and cur_t_ms >= prev_battle_t_ms:
                dt_wall_s = (cur_t_ms - prev_battle_t_ms) / 1000.0
                battle_elapsed_s += dt_wall_s * (2.0 if prev_in_2x else 1.0)
            prev_battle_t_ms = cur_t_ms
            return round(battle_elapsed_s, 3)
        if stage_meta is not None:
            now_clk = clock()
            if prev_clock_s is not None and now_clk >= prev_clock_s:
                dt_wall_s = now_clk - prev_clock_s
                battle_elapsed_s += dt_wall_s * (2.0 if prev_in_2x else 1.0)
            prev_clock_s = now_clk
            return round(battle_elapsed_s, 3)
        return None

    def _build_synth(
        st: dict[str, Any],
        hist: list[dict[str, Any]],
        *,
        bsec: float | None,
        life_v: int | None,
        sk_ready: dict[str, bool | None] | None,
    ) -> dict[str, Any]:
        return synthesize_battle_state(
            st,
            squad_names,
            hist,
            cost_by_name=cost_by_name,
            skill_ready_by_name=sk_ready,
            skill_type_by_name=skill_type_by_name,
            unit_limit=meta_unit_limit,
            max_dp=meta_max_dp,
            battle_seconds=bsec,
            life=life_v,
        )

    for sample in tick_samples:
        if on_tick is not None:
            on_tick()
        stats.leak_detected = stats.leak_detected or bool(sample.leak_detected)
        if cfg.chain_timeout_s > 0 and clock() - t0 > cfg.chain_timeout_s:
            stats.terminal_cause = (
                "timeout" if stats.battle_started else ("battle_never_started")
            )
            break
        if sample.terminal_result is not None:
            if sample.terminal_result in ("win", "lost"):
                stats.battle_started = True
            stats.stars = sample.stars
            stats.leak_status = sample.leak_status
            stats.three_star_confirmed = bool(
                sample.three_star_confirmed
                or (
                    sample.terminal_result == "win"
                    and sample.stars is None
                    and not stats.leak_detected
                )
            )
            if sample.terminal_result == "win" and stats.leak_detected:
                stats.terminal_result = "lost"
                stats.leak_status = "leaked"
                stats.three_star_confirmed = False
            else:
                stats.terminal_result = sample.terminal_result
            stats.terminal_cause = (
                "out_of_battle"
                if stats.terminal_result in ("win", "lost")
                else "left_battle_no_result"
            )
            break
        if not sample.heartbeat_ok:
            continue
        stats.heartbeats += 1
        if sample.frame is not None:
            adapt_fn = getattr(channel, "adapt_resolution_from_frame", None)
            if callable(adapt_fn):
                adapt_fn(sample.frame)
        state = sample.state
        if state is None:
            no_state += 1
            stats.no_state_max_streak = max(stats.no_state_max_streak, no_state)
            if (
                cfg.no_state_timeout_ticks > 0
                and no_state >= cfg.no_state_timeout_ticks
            ):
                stats.terminal_cause = "no_state_timeout"
                break
            continue
        no_state = 0
        stats.ticks += 1
        if sample.battle_active is not None:
            if sample.battle_active:
                stats.battle_started = True
            else:
                continue
        sig = _vitals_sig(state)
        if not stats.battle_started:
            # 上游明确报 in_battle=true（理论上 Output 链不会发生，防御性放行）
            # 或签名连续 N 拍变化 → 判定战斗已打响
            if state.get("in_battle"):
                stats.battle_started = True
            elif prev_sig is not None and sig != prev_sig:
                change_streak += 1
                if cfg.gate_change_ticks > 0 and change_streak >= cfg.gate_change_ticks:
                    stats.battle_started = True
            else:
                change_streak = 0
            prev_sig = sig
            if not stats.battle_started:
                continue
        else:
            if sig == prev_sig:
                frozen_streak += 1
                if cfg.freeze_ticks > 0 and frozen_streak >= cfg.freeze_ticks:
                    stats.terminal_cause = "out_of_battle"
                    break
            else:
                frozen_streak = 0
            prev_sig = sig

        cur_bsec = _advance_battle_clock(state)
        cur_life = _compute_life(state, sample)

        # 待核验部署机制（Pending Deploy Verification）：若上一拍 Deploy 未扣费落位，
        # 从 history 与 model_actions 撤销幽灵记录，释放格子并允许后续重部署。
        if pending_deploy is not None:
            if cfg.verify_deploy_dp and _is_unspent_ghost_deploy(
                pending_deploy,
                state,
                cfg.deploy_dp_margin,
                cost_overrides=cost_by_name,
                max_dp=float(meta_max_dp) if meta_max_dp is not None else 99.0,
            ):
                ghost_act = pending_deploy["action"]
                _remove_last_identity(history, ghost_act)
                _remove_last_identity(stats.model_actions, ghost_act)
                stats.actions_sent = max(0, stats.actions_sent - 1)
                stats.actions_lost += 1
                stats.unverified_deploys_reverted += 1
            pending_deploy = None

        if (
            cfg.max_model_actions > 0
            and stats.actions_sent + stats.actions_lost >= cfg.max_model_actions
        ):
            stats.terminal_cause = "action_cap"
            break

        base_synth = _build_synth(
            state, history, bsec=cur_bsec, life_v=cur_life, sk_ready=None
        )
        skill_ready_map: dict[str, bool | None] | None = None
        if (
            sample.frame is not None
            and skill_ready_detector is not None
            and base_synth["deployed"]
        ):
            target_deployed = [
                d
                for d in base_synth["deployed"]
                if str(d.get("skill_type") or "MANUAL").strip().upper() == "MANUAL"
                and "row" in d
                and "col" in d
            ]
            if target_deployed:
                skill_ready_map = skill_ready_detector(sample.frame, target_deployed)

        synth_state = (
            _build_synth(
                state,
                history,
                bsec=cur_bsec,
                life_v=cur_life,
                sk_ready=skill_ready_map,
            )
            if skill_ready_map is not None
            else base_synth
        )
        prev_in_2x = bool(synth_state.get("in_speedup", False))

        raw_action = policy.decide(
            synth_state,
            list(history),
            t=stats.ticks,
        )
        if not raw_action:
            continue

        # 消除开局 SpeedUp 抢拍空窗 + Skill/Retreat 在场坐标强制对齐
        if str(raw_action.get("type") or "") == "SpeedUp":
            speed_act = dict(raw_action)
            batch: list[dict[str, Any]] = [speed_act]
            can_chain_follow = (
                cfg.max_model_actions <= 0
                or stats.actions_sent + stats.actions_lost + 1 < cfg.max_model_actions
            )
            if can_chain_follow:
                temp_history = [*history, speed_act]
                next_synth = _build_synth(
                    state,
                    temp_history,
                    bsec=cur_bsec,
                    life_v=cur_life,
                    sk_ready=skill_ready_map,
                )
                follow_raw = policy.decide(
                    next_synth,
                    list(temp_history),
                    t=stats.ticks,
                )
                if follow_raw and str(follow_raw.get("type") or "") != "SpeedUp":
                    follow_act = attach_deployed_location(follow_raw, next_synth)
                    if follow_act is None:
                        stats.actions_lost += 1
                    elif (
                        not bool(synth_state.get("in_speedup", False))
                        and not synth_state["deployed"]
                        and str(follow_act.get("type") or "") == "Deploy"
                    ):
                        # 开局首名干员尚未下场且当前 1X：先部署再同链开 2X，零抢拍空窗
                        batch = [follow_act, speed_act]
                    else:
                        batch = [speed_act, follow_act]
        else:
            prepared = attach_deployed_location(raw_action, synth_state)
            if prepared is None:
                stats.actions_lost += 1
                continue
            batch = [prepared]

        update_ctx = getattr(channel, "update_context", None)
        if callable(update_ctx):
            update_ctx(synth_state, list(history))

        if not channel.push_actions(batch):
            # 动作链被拒/回收超时（如 Deploy 等费自等待超窗口）：
            # 计入丢失、不入台账，循环继续等下一拍
            stats.actions_lost += len(batch)
            continue

        # 仅统计本次 Deploy 前已在场的先锋自动回费窗口，禁止计入新下场干员自身首拍
        pre_deployed_names = [
            str(d.get("name") or "")
            for d in synth_state["deployed"]
            if isinstance(d, dict) and d.get("name")
        ]
        pre_vanguard_gain = sum(
            vanguard_dp_gain_by_name.get(n, 0.0) for n in pre_deployed_names
        )

        for act in batch:
            stats.actions_sent += 1
            stats.model_actions.append(act)
            history.append(act)
            atype = str(act.get("type") or "")
            if atype == "SpeedUp":
                prev_in_2x = not prev_in_2x
            elif atype == "Skill" and skill_ready_detector is not None:
                mark_fn = getattr(skill_ready_detector, "mark_triggered", None)
                if callable(mark_fn):
                    mark_fn(str(act.get("name") or ""))
            elif atype == "Deploy":
                post_synth = _build_synth(
                    state,
                    history,
                    bsec=cur_bsec,
                    life_v=cur_life,
                    sk_ready=skill_ready_map,
                )
                prev_in_2x = bool(post_synth.get("in_speedup", False))
                dep_name = str(act.get("name") or "")
                pend: dict[str, Any] = {
                    "action": act,
                    "prev_costs": state.get("costs"),
                    "prev_t_ms": state.get("t_ms"),
                    "in_2x": bool(post_synth.get("in_speedup", False)),
                    "vanguard_dp_gain": pre_vanguard_gain,
                    "potential_cost_tolerance": pot_tol,
                }
                if cost_by_name is not None and dep_name in cost_by_name:
                    pend["expected_cost"] = cost_by_name[dep_name]
                if meta_max_dp is not None:
                    pend["max_dp"] = meta_max_dp
                pending_deploy = pend
    else:
        stats.terminal_cause = "stream_end"
    stats.idle_restarts = max(0, channel.opens - 1)
    return stats


# ---------------------------------------------------------------------------
# SingleStep 通道实现（运行侧）
# ---------------------------------------------------------------------------

_TERMINAL_MSGS = ("TaskChainCompleted", "TaskChainError", "TaskChainStopped")
"""链路终态事件（``AllTasksCompleted`` 另行单独处理——队列全空语义）。"""


class SingleStepParams:
    """SingleStep 参数形态的纯函数集（两路通道共用，与 pin 版源码对齐）。

    事实依据（``_src/…/Interface/SingleStepTask.cpp`` 与
    ``CopilotConfig.cpp``，勿凭记忆改）：

    - append 参数 ``{"type":"copilot","subtype":"stage",
      "details":{"stage_name": ...}}``——``Tile.find(stage_name)`` 查不到关卡时
      **append 直接返回 0**（早期 fail-fast 点）；
    - 追加动作 ``set_task_params(tid, {"type":"copilot","subtype":"action",
      "details":{"actions": [...]}})``；``CopilotConfig::parse_actions`` 读
      ``details.at("actions")``，**只能是包裹形态**，裸数组会被拒。
    """

    @staticmethod
    def stage_params(stage_code: str) -> dict[str, Any]:
        """SingleStep 开链参数（subtype=stage 包裹形态）。"""
        return {
            "type": "copilot",
            "subtype": "stage",
            "details": {"stage_name": stage_code},
        }

    @staticmethod
    def action_params(actions: list[dict[str, Any]]) -> dict[str, Any]:
        """追加动作参数（**details 必须 {"actions":[…]} 包裹**）。"""
        return {
            "type": "copilot",
            "subtype": "action",
            "details": {"actions": list(actions)},
        }


class MaaAppendPerActionChannel:
    """路径 B（**默认**）：一推一链——先参后启，TaskChainCompleted 天然回执。

    为什么默认它（2026-10-24 真机首跑 0/3 的铁证）：

    - 路径 A 的 stage-only 链（``append stage`` 后立即 ``start``）零 subtask、
      **同毫秒完成**（asst.log 10:45:45.565 TaskChainStart→Completed→
      AllTasksCompleted，其间无任何 SubTaskStart）；随后
      ``set_task_params(tid, Output)`` 落在已从 Assistant 工作集移除的已完成
      任务上被静默拒收——心跳动作从未执行、零 BattleState，两连拒 →
      ``channel_dead``（0-1/0-2 实跑全程 0 心跳 0 状态）。
    - 本路径把顺序焊死为 ``append(stage) → set_task_params(action) →
      start``：链起跑时动作子任务已在 ``m_subtasks`` 里，无竞态；链收尾的
      ``TaskChainCompleted`` 就是动作执行完成的天然回执（``wait_chain`` 收取，
      游标从 append 前起算，杜绝"快链在 wait 前完成被漏读"）。

    动作链自等待语义（上游 ``wait_condition`` 的既有能力）：

    - Deploy 动作的 ``wait_condition`` 会在自有循环里反复
      ``update_deployment`` 并等待目标干员 available+费用足够——所以模型下单
      不必精确等费；代价是动作链可能阻塞数十秒，故**动作链的回收上限
      （``action_timeout_s``）大于心跳链**，回收超时时链继续在后台执行，
      本通道如实返回 False 让循环记 actions_lost。
    - 心跳链（Output）不经过任何等待分支，秒级收尾。
    """

    def __init__(
        self,
        driver: MaaDriver,
        stage_code: str,
        heartbeat_timeout_s: float,
        action_timeout_s: float,
    ) -> None:
        """两条回收上限：心跳链秒级，动作链允许 Deploy 自等待有限超时。"""
        self._drv = driver
        self._stage = stage_code
        self._hb_timeout = (
            float(heartbeat_timeout_s)
            if (math.isfinite(heartbeat_timeout_s) and float(heartbeat_timeout_s) > 0.0)
            else 15.0
        )
        self._act_timeout = (
            float(action_timeout_s)
            if (math.isfinite(action_timeout_s) and float(action_timeout_s) > 0.0)
            else DEFAULT_ACTION_TIMEOUT_S
        )
        self._tid = 0
        self.opens = 0

    def open_stage(self) -> int:
        """本通道下 open_stage 是幂等空操作（真正的开链发生在 push）。"""
        return 1

    def push_actions(self, actions: list[dict[str, Any]]) -> bool:
        is_heartbeat = actions == [HEARTBEAT_ACTION]
        timeout = self._hb_timeout if is_heartbeat else self._act_timeout
        mark = self._drv.mark()
        tid = self._drv.append_task(
            "SingleStep", SingleStepParams.stage_params(self._stage)
        )
        if tid <= 0:
            return False
        self._tid = tid
        self.opens += 1
        # 先参后启：链起跑时动作子任务已就位，不存在"零 subtask 速收"竞态
        if not self._drv.set_task_params(tid, SingleStepParams.action_params(actions)):
            return False
        if not self._drv.start():
            # 上一条链可能未完全 idle（沿用 wait_idle 恢复语义）
            if not wait_idle(self._drv, timeout_s=_IDLE_RESTART_WAIT_S):
                return False
            if not self._drv.start():
                return False
        res = self._drv.wait_chain(timeout, mark=mark)
        if res.terminal_msg is None:
            stop_fn = getattr(self._drv, "stop", None)
            if callable(stop_fn):
                with contextlib.suppress(Exception):
                    stop_fn()
        return res.terminal_msg == "TaskChainCompleted"


class MaaSingleStepChannel:
    """路径 A（备用）：对同一个 ``SingleStep`` 任务原地 ``set_task_params`` 续喂。

    ⚠️ 2026-10-24 真机实测**会丢心跳**（stage-only 链同毫秒完成、set_params
    落空，证据见 :class:`MaaAppendPerActionChannel` docstring），仅留作与
    上游 SingleStep 原设计对照的调试路径——要让它真的工作，需要额外的
    保活子任务（如常驻 SkillDaemon）撑住 PackageTask，未经验证，勿默认使用。
    """

    def __init__(self, driver: MaaDriver, stage_code: str) -> None:
        """``driver`` 须已 connect 且战斗已经在打。"""
        self._drv = driver
        self._stage = stage_code
        self._tid = 0
        self._alive = False
        self._mark = driver.mark()
        self.opens = 0

    stage_params = SingleStepParams.stage_params
    action_params = SingleStepParams.action_params

    def _observe(self) -> None:
        """消费自有事件游标：观察到本链/全队列终态即标记链路死亡。"""
        fresh, self._mark = self._drv.events_since(self._mark)
        for evt in fresh:
            if evt.msg == "AllTasksCompleted":
                self._alive = False
                continue
            if evt.msg not in _TERMINAL_MSGS:
                continue
            d = evt.details if isinstance(evt.details, dict) else {}
            tid = d.get("taskid")
            if tid is None or str(tid) == str(self._tid):
                self._alive = False

    def open_stage(self) -> int:
        """链路活着就直接复用；死了（或不曾开）重新 append + start。"""
        self._observe()
        if self._alive and self._tid:
            return self._tid
        tid = self._drv.append_task(
            "SingleStep", SingleStepParams.stage_params(self._stage)
        )
        if tid <= 0:
            return 0
        self._tid = tid
        self._alive = True
        self.opens += 1
        if not self._drv.start():
            # 助手未空闲时 start 直接 False（沿用 wait_idle 的同款恢复）
            idle = wait_idle(self._drv, timeout_s=_IDLE_RESTART_WAIT_S)
            if not idle or not self._drv.start():
                self._alive = False
        return tid if self._alive else 0

    def push_actions(self, actions: list[dict[str, Any]]) -> bool:
        """喂一批动作；链死则先重开。``set_task_params`` 被拒再重开重试一次。"""
        if not self.open_stage():
            return False
        if self._drv.set_task_params(
            self._tid, SingleStepParams.action_params(actions)
        ):
            return True
        # 竞态：链在我们 observe 后刚收尾，task id 已失效 → 重开一次再试
        self._alive = False
        if not self.open_stage():
            return False
        return self._drv.set_task_params(
            self._tid, SingleStepParams.action_params(actions)
        )


def make_channel(
    mode: str,
    driver: MaaDriver,
    stage_code: str,
    heartbeat_timeout_s: float,
    action_timeout_s: float,
    **kwargs: Any,
) -> SingleStepChannel:
    """按 ``channel_mode`` 造下发通道（默认 append_per_action）；未知模式 fail fast。"""
    if mode == "append_per_action":
        return MaaAppendPerActionChannel(
            driver, stage_code, heartbeat_timeout_s, action_timeout_s
        )
    if mode == "single_step_inplace":
        return MaaSingleStepChannel(driver, stage_code)
    if mode == "pure_touch":
        from bridge.pure_action_channel import PurePythonActionChannel  # noqa: PLC0415

        return PurePythonActionChannel(stage_code, driver=driver, **kwargs)
    raise ValueError(f"未知 channel_mode: {mode!r}")


# ---------------------------------------------------------------------------
# 真机节拍流与 core 策略装载（惰性 import，bridge venv 无 torch 也能测）
# ---------------------------------------------------------------------------


def maa_tick_stream(
    *,
    channel: SingleStepChannel,
    driver: MaaDriver,
    sentry: BlockerSentry,
    t0_wall_ms: int,
    job_tag: str,
    stage_code: str,
    heartbeat_s: float,
    on_event: Callable[[MaaEvent], None],
    on_state: Callable[[dict[str, Any]], None] | None = None,
    observer: BattleLifecycleObserver | None = None,
    on_lifecycle: Callable[[LifecycleObservation], None] | None = None,
    loss_event_mark: int = 0,
    capture_frames: bool = False,
    hud_recognizer: Any | None = None,
    hud_min_conf: float = 0.45,
) -> Iterator[TickSample]:
    """真机节拍流生成器：每拍 = 一次 Output 心跳 + 该拍窗口内最新 BattleState。

    - 先喂心跳动作，再在 ``heartbeat_s`` 窗口内轮询事件流：全部事件交给
      ``on_event`` 落盘/护栏，``what="BattleState"`` 的转成协议记录；
    - 窗口内的多帧状态只保最新一帧喂模型（旧帧仍会经 ``on_state`` 全部落盘）；
    - 哨兵 ``poll`` 在窗口循环里每轮过一遍（内部 1s 节流，不加 adb 压力）；
    - **无限生成**：收尾判据全在 :func:`battle_decision_loop` 一侧。
    """
    cursor = driver.mark()
    was_active = False
    home_frames = 0
    leak_detected_any = False
    next_beat_at = 0.0

    def _drain_state() -> dict[str, Any] | None:
        nonlocal cursor
        found: dict[str, Any] | None = None
        fresh, cursor = driver.events_since(cursor)
        for evt in fresh:
            on_event(evt)
            if evt.msg != "SubTaskExtraInfo":
                continue
            d = evt.details if isinstance(evt.details, dict) else {}
            if d.get("what") != "BattleState":
                continue
            details = d.get("details") if isinstance(d.get("details"), dict) else {}
            rec = battle_state_to_record(
                details or {},
                int(time.time() * 1000) - t0_wall_ms,
                job_id=job_tag,
                stage_code=stage_code,
            )
            found = rec
            rec["raw_state"] = details
            if on_state is not None:
                on_state(rec)
        return found

    while True:
        # 在发 Output 心跳前补齐与上一拍的剩余节拍间隔（首拍与刚下完长动作后零等待），
        # 确保采到的 BattleState 0ms 零陈旧立即交给模型决策！
        while next_beat_at > 0.0 and time.monotonic() < next_beat_at:
            sentry.poll()
            _drain_state()
            remain = next_beat_at - time.monotonic()
            if remain <= 0:
                break
            time.sleep(min(_EVENT_DRAIN_S, remain))

        beat_started_at = time.monotonic()
        next_beat_at = beat_started_at + max(0.0, heartbeat_s)
        try:
            hb_ok = channel.push_actions([dict(HEARTBEAT_ACTION)])
        except Exception as error:
            hb_ok = False
            on_event(
                MaaEvent(
                    int(time.time() * 1000),
                    0,
                    "HeartbeatUnavailable",
                    {"error": f"{type(error).__name__}: {error}"},
                )
            )
        sentry.poll()
        latest = _drain_state()
        if latest is None and hb_ok:
            # 备用异步通道（single_step_inplace）回调可能稍后到达，做有界排空等待
            wait_deadline = time.monotonic() + max(_EVENT_DRAIN_S, heartbeat_s)
            while latest is None and time.monotonic() < wait_deadline:
                time.sleep(_EVENT_DRAIN_S)
                sentry.poll()
                latest = _drain_state()

        active = None
        result = None
        stars = None
        leak_status = "leaked" if leak_detected_any else "unknown"
        three_star_confirmed = False
        frame: Any | None = None
        hud_life: int | None = None
        hud_cost: int | None = None

        need_frame = (
            observer is not None or capture_frames or hud_recognizer is not None
        )
        if need_frame:
            try:
                frame = driver.screencap()
            except Exception as error:
                if observer is not None:
                    on_event(
                        MaaEvent(
                            int(time.time() * 1000),
                            0,
                            "LifecycleCaptureUnavailable",
                            {"error": f"{type(error).__name__}: {error}"},
                        )
                    )
                    yield TickSample(
                        state=latest,
                        heartbeat_ok=hb_ok,
                        leak_status=leak_status,
                        leak_detected=leak_detected_any,
                    )
                    continue
                frame = None

        if frame is not None and hud_recognizer is not None:
            with contextlib.suppress(Exception):
                hud_obs = hud_recognizer.recognize(frame)
                if hud_obs.life is not None and float(hud_obs.life_confidence) >= float(
                    hud_min_conf
                ):
                    hud_life = int(hud_obs.life)
                if hud_obs.cost is not None and float(hud_obs.cost_confidence) >= float(
                    hud_min_conf
                ):
                    hud_cost = int(hud_obs.cost)
                    if latest is not None and latest.get("costs") is None:
                        latest["costs"] = hud_cost

        if observer is not None and frame is not None:
            try:
                observation = observer.observe(frame)
            except Exception as error:
                on_event(
                    MaaEvent(
                        int(time.time() * 1000),
                        0,
                        "LifecycleCaptureUnavailable",
                        {"error": f"{type(error).__name__}: {error}"},
                    )
                )
                yield TickSample(
                    state=latest,
                    heartbeat_ok=hb_ok,
                    leak_status=leak_status,
                    leak_detected=leak_detected_any,
                    frame=frame,
                    hud_life=hud_life,
                    hud_cost=hud_cost,
                )
                continue
            active = observation.active
            result = observation.result
            stars = observation.stars
            leak_detected_any = leak_detected_any or observation.leak_detected
            leak_status = observation.leak_status
            three_star_confirmed = observation.three_star_confirmed
            was_active = was_active or observation.active
            home_frames = home_frames + 1 if observation.home and was_active else 0
            if result is None and home_frames >= 2:
                result = "unknown"
            if sentry.hits_since(loss_event_mark, BLOCKER_SETTLE_LOST):
                result = "lost"
                stars = 0
                leak_status = "defeat"
                three_star_confirmed = False
            elif result == "win" and leak_detected_any:
                result = "lost"
                stars = 2 if stars is None or stars == 3 else stars
                leak_status = "leaked"
                three_star_confirmed = False
            if on_lifecycle is not None:
                on_lifecycle(observation)
            if (
                was_active
                and not active
                and result is None
                and not observation.home
                and wait_idle(driver, timeout_s=_IDLE_RESTART_WAIT_S)
            ):
                mark = driver.mark()
                tid = driver.append_task(
                    "Custom", {"task_names": ["ArkBattle@StoryEntry"]}
                )
                if tid and driver.start():
                    driver.wait_chain(15.0, mark=mark)
                    fresh, cursor = driver.events_since(cursor)
                    for event in fresh:
                        on_event(event)
        yield TickSample(
            state=latest,
            heartbeat_ok=hb_ok,
            battle_active=active,
            terminal_result=result,
            stars=stars,
            leak_status=leak_status,
            leak_detected=leak_detected_any,
            three_star_confirmed=three_star_confirmed,
            frame=frame,
            hud_life=hud_life,
            hud_cost=hud_cost,
        )


def observe_battle(
    samples: Iterable[TickSample],
    *,
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """持续观测真实战斗直至结算页（或判负/超时），输出严格 3 星无漏证据。"""
    summary: dict[str, Any] = {
        "entered_battle": False,
        "observed_terminal_result": None,
        "stars": None,
        "leak_status": "unknown",
        "leak_detected": False,
        "three_star_confirmed": False,
        "measurement_actions": 0,
        "measurement_failures": 0,
        "observation_cause": "stream_end",
    }
    for sample in samples:
        summary["measurement_actions"] += 1
        summary["measurement_failures"] += not sample.heartbeat_ok
        summary["entered_battle"] |= sample.battle_active is True
        summary["leak_detected"] |= bool(sample.leak_detected)
        if summary["leak_detected"] and summary["leak_status"] == "unknown":
            summary["leak_status"] = "leaked"
        if sample.terminal_result is not None:
            three_star_ok = bool(
                sample.three_star_confirmed
                or (
                    sample.terminal_result == "win"
                    and sample.stars is None
                    and not summary["leak_detected"]
                )
            )
            term = sample.terminal_result
            stars = sample.stars
            leak_st = sample.leak_status
            if term == "win" and (summary["leak_detected"] or not three_star_ok):
                term = "lost" if summary["leak_detected"] else "unknown"
                leak_st = "leaked" if summary["leak_detected"] else leak_st
                three_star_ok = False
            elif term == "win" and stars is None:
                stars = 3
                leak_st = "zero_leak"
            summary["observed_terminal_result"] = term
            summary["stars"] = stars
            summary["leak_status"] = leak_st
            summary["three_star_confirmed"] = three_star_ok
            summary["entered_battle"] |= term in ("win", "lost")
            summary["observation_cause"] = "result_observed"
            break
        if deadline > 0 and clock() >= deadline:
            summary["observation_cause"] = "expert_chain_timeout"
            break
    return summary


def load_core_policy(
    *,
    ckpt_path: str,
    npz_path: str | None,
    infer_cfg_path: str,
    stage: MilestoneStage,
    infer_overrides: dict[str, Any] | None = None,
) -> LoopPolicy:
    """装载 core track_a_v1 冒烟模型并包成 :class:`LoopPolicy`。

    **惰性 import**：torch/ark_core 只在本函数首次调用时加载——bridge venv
    （无 torch）import 本模块不受影响，单测保持纯逻辑。checkpoint/featvec 冻结
    矩阵/推理配置路径全部来自调用参数（配置或 CLI 覆盖），函数内不留默认值；
    ``infer_overrides`` 以 ``dataclasses.replace`` 粒度覆盖 InferConfig 字段
    （未知字段 fail fast）。
    """
    try:
        from ark_core.infer.track_a_v1 import (  # noqa: PLC0415
            InferConfig,
            StageContext,
            greedy_step,
            load_track_a_v1,
        )
    except ImportError as exc:
        raise RuntimeError(
            "无法导入 ark_core（本模块需从 core 的 uv 环境运行，并用 "
            "PYTHONPATH 注入 bridge/src；跑法见模块 docstring）"
        ) from exc

    cfg = InferConfig.from_yaml(infer_cfg_path)
    if infer_overrides:
        import dataclasses  # noqa: PLC0415  # 仅覆盖路径用

        known = {f.name for f in dataclasses.fields(cfg)}
        unknown = set(infer_overrides) - known
        if unknown:
            raise ValueError(f"infer_overrides 含 InferConfig 未知字段: {unknown}")
        cfg = dataclasses.replace(cfg, **infer_overrides)
    loaded = load_track_a_v1(ckpt_path, device=cfg.device)
    npz = Path(npz_path) if npz_path else None
    squad_names = [str(o["name"]) for o in stage.opers]
    ctx = StageContext.from_stage_id(stage.stage_id, squad_names, npz_path=npz)

    core_cfg = cfg
    total_proxy = stage.total_proxy

    def decide(
        battle_state: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        t: int,
    ) -> dict[str, Any] | None:
        return greedy_step(
            loaded.model,
            ctx,
            battle_state,
            history,
            t=t,
            config=core_cfg,
            total_proxy=total_proxy,
        )

    class _Policy:
        """把包好的 decide 适配到 LoopPolicy 协议（闭包持有模型/ctx）。"""

        def __init__(self) -> None:
            self.decide = decide

    return _Policy()


# ---------------------------------------------------------------------------
# 闭环运行器（运行侧，结构与 replay_controller 同风格）
# ---------------------------------------------------------------------------


def _extract_tile_pos_dirs(driver_cfg: dict[str, Any] | None) -> list[str | Path]:
    """从驱动配置中同源提取 `Arknights-Tile-Pos` 搜索目录列表。"""
    search_dirs: list[str | Path] = []
    if not isinstance(driver_cfg, dict):
        return search_dirs
    raw_dirs = driver_cfg.get("tile_pos_dirs")
    if isinstance(raw_dirs, (list, tuple)):
        search_dirs.extend(d for d in raw_dirs if d)
    elif isinstance(raw_dirs, (str, Path)) and str(raw_dirs):
        search_dirs.append(raw_dirs)
    maa_dir = driver_cfg.get("maa_dir")
    if maa_dir:
        cand = Path(str(maa_dir)) / "resource" / "Arknights-Tile-Pos"
        if cand.is_dir():
            search_dirs.append(cand)
    return search_dirs


def _build_stage_visual_detectors(
    stage: MilestoneStage,
    driver_cfg: dict[str, Any] | None = None,
) -> tuple[
    Any | None,
    Callable[[Any, list[dict[str, Any]]], dict[str, bool | None]] | None,
]:
    """惰性构造阶段视觉识别器（`HudRecognizer` + `skill_ready_detector`）。

    若 `ark_core.perception` 不可用，安全降级为 `(None, None)` 而不影响纯逻辑路径。
    """
    try:
        from ark_core.perception.hud import (  # noqa: PLC0415
            HudRecognizer,
            SkillReadyTracker,
            detect_skill_ready_from_frame,
        )
        from ark_core.perception.tile_map import (  # noqa: PLC0415
            BattleCameraModel,
            TilePosProjector,
            load_tile_pos_level,
        )
    except Exception:  # noqa: BLE001
        return None, None

    hud_recognizer = HudRecognizer()
    search_dirs = _extract_tile_pos_dirs(driver_cfg)

    lvl = (
        load_tile_pos_level(stage.stage_id, search_dirs)
        or load_tile_pos_level(stage.stage_code, search_dirs)
        if search_dirs
        else None
    )
    projector: Any = (
        TilePosProjector(lvl)
        if lvl is not None
        else BattleCameraModel.default_720p(rows=8, cols=12)
    )
    tracker = SkillReadyTracker(confirm_frames=2, post_trigger_cooldown_s=1.2)

    class _StageSkillReadyDetector:
        def __call__(
            self, frame: Any, deployed_entries: list[dict[str, Any]]
        ) -> dict[str, bool | None]:
            out: dict[str, bool | None] = {}
            if hasattr(frame, "shape"):
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
            else:
                fw, fh = int(frame.size[0]), int(frame.size[1])
            if fw <= 0 or fh <= 0:
                return out
            proj = projector.scale_to_resolution(fw, fh)
            for dep in deployed_entries:
                name = str(dep.get("name") or "")
                row = dep.get("row")
                col = dep.get("col")
                if (
                    not name
                    or isinstance(row, bool)
                    or isinstance(col, bool)
                    or not isinstance(row, numbers.Integral)
                    or not isinstance(col, numbers.Integral)
                ):
                    continue
                sk_type = str(dep.get("skill_type") or "MANUAL").strip().upper()
                if sk_type != "MANUAL":
                    out[name] = False
                    continue
                if isinstance(proj, TilePosProjector):
                    tx, ty = proj.tile_to_pixel(int(row), int(col), side=False)
                else:
                    tx, ty = proj.tile_to_pixel(int(row), int(col))
                res = detect_skill_ready_from_frame(
                    frame,
                    (tx, ty),
                    skill_type=sk_type,
                    in_battle=True,
                    coord_space="frame",
                )
                out[name] = tracker.update(name, res)
            return out

        def mark_triggered(self, operator_name: str) -> None:
            if operator_name:
                tracker.mark_triggered(str(operator_name))

    return hud_recognizer, _StageSkillReadyDetector()


class LoopRunner:
    """模型闭环打关运行器：进图编队 → 心跳取状态 → 贪心推理 → SingleStep 下发。"""

    act_timeout_s: float = DEFAULT_ACTION_TIMEOUT_S

    def __init__(
        self,
        instance_cfg_path: str | Path,
        nav_cfg_path: str | Path,
        work_root: str | Path,
        loop_config: LoopConfig,
    ) -> None:
        """装配驱动/导航/写出/看门狗线；防线与 replay_controller 完全同款。"""
        from bridge.data_paths import data_path

        self._work = data_path(work_root)
        (self._work / "tmp" / "maa_jobs").mkdir(parents=True, exist_ok=True)
        maa_user = self._work / "debug" / "maa_user"
        maa_user.mkdir(parents=True, exist_ok=True)
        inst = load_instance_config(instance_cfg_path)
        assert_patched_runtime(inst, instance_cfg_path)
        self._driver = MaaDriver(inst, maa_user)
        self._brief_check: dict | None = None
        try:
            from bridge.navigator import Navigator  # noqa: PLC0415  # 装配期才用

            nav_cfg = Navigator.load_nav_config(nav_cfg_path)
            self._brief_check = dict(nav_cfg["brief_blue_check"])
        except Exception as exc:  # noqa: BLE001
            print(
                f"[loop] ⚠ 终点屏校验配置不可用（{exc!r}），导航不做终点屏校验",
                flush=True,
            )
        self._writer = EpisodeWriter(self._work)
        self._cfg = loop_config

    # -- 小队壳：空动作 Copilot 作业（opers 保留，only 自动编队+开打） --

    def _write_shell_job(self, stage: MilestoneStage) -> Path:
        path = self._work / "tmp" / "maa_jobs" / f"loop_shell_{stage.stage_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "stage_name": stage.stage_code,
                    "opers": stage.opers,
                    "actions": [],
                    "doc": {
                        "title": f"model_loop 壳 {stage.stage_id}",
                        "details": (
                            "闭环运行器编队壳：actions 为空，仅自动编队+开打；"
                            f"参考作业 prts.plus #{stage.ref_job_id}"
                        ),
                    },
                    "minimum_required": "v4.0.0",
                },
                f,
                ensure_ascii=False,
                indent=1,
            )
        return path

    def _wait_shell(
        self, sentry: BlockerSentry, mark: int, rec: Callable[..., None]
    ) -> tuple[str | None, list[str]]:
        """等编队壳链收尾（期间哨兵轮询+事件落盘），返回 (终态, 失败摘要)。"""
        cursor = mark
        terminal: str | None = None
        failures: list[str] = []
        deadline = (
            time.monotonic() + self._cfg.run.shell_timeout_s
            if self._cfg.run.shell_timeout_s > 0
            else float("inf")
        )
        while self._driver.running() and terminal is None:
            sentry.poll()
            fresh, cursor = self._driver.events_since(cursor)
            for evt in fresh:
                rec(evt.msg, details=evt.details)
                if evt.msg == "SubTaskError":
                    d = evt.details if isinstance(evt.details, dict) else {}
                    raw_inner = d.get("details")
                    inner = raw_inner if isinstance(raw_inner, dict) else {}
                    cls = str(d.get("class", "")).rsplit("::", 1)[-1]
                    why = inner.get("why") or d.get("why") or ""
                    failures.append(f"{cls} why={why}" if why else cls)
                elif evt.msg in ("TaskChainCompleted", "TaskChainError"):
                    terminal = evt.msg
            if time.monotonic() > deadline:
                print("[loop] 编队壳链超时，stop", flush=True)
                self._driver.stop()
                time.sleep(2.0)
                terminal = terminal or "Timeout"
                break
            time.sleep(0.2)
        fresh, _ = self._driver.events_since(cursor)
        for evt in fresh:
            rec(evt.msg, details=evt.details)
            if evt.msg in ("TaskChainCompleted", "TaskChainError"):
                terminal = terminal or evt.msg
        return terminal, failures

    # -- 一关的完整闭环 --

    def _run_stage(self, stage: MilestoneStage, policy: LoopPolicy) -> dict[str, Any]:
        """跑一关闭环；返回结果 JSON 摘要（battle_result/动作数/节拍数/拦截次数）。"""
        cfg = self._cfg.run
        tag = f"[loop {stage.stage_id}]"
        print(
            f"{tag} 开始（参考作业 #{stage.ref_job_id}，预期动作≈{stage.total_proxy}）",
            flush=True,
        )
        summary: dict[str, Any] = {
            "stage_id": stage.stage_id,
            "stage_code": stage.stage_code,
            "ref_job_id": stage.ref_job_id,
        }
        lifecycle_observer = BattleLifecycleObserver(self._driver._cfg["maa_dir"])
        t0 = time.time()
        t0_wall = int(t0 * 1000)
        records: list[dict[str, Any]] = []
        states: list[dict[str, Any]] = []
        trace: LiveTrace | None = None
        sentry = BlockerSentry(self._driver, t0_wall)

        def rec(msg: str, **kw: Any) -> None:
            t_ms = int(time.time() * 1000) - t0_wall
            item = {"t_ms": t_ms, "msg": msg, **kw}
            records.append(item)
            if trace is not None:
                trace.event(item)

        # 进图：回主页 → nav_only 到 briefing（原样复用 replay_controller 两段式
        # 与 retry 逻辑；patch 0002 + 终点屏校验防线同工厂线）
        if not ensure_home(
            self._driver,
            sentry,
            log_prefix=tag,
            attempts=cfg.pre_retry_attempts,
            settle_timeout_s=cfg.settle_timeout_s,
            idle_wait_s=cfg.pre_retry_idle_wait_s,
        ):
            summary.update(ok=False, error="pre: StartUp 失败（含重试）")
            return summary
        try:
            nav_ok = navigate_only(
                self._driver,
                stage.stage_code,
                watchdog=sentry,
                endpoint_cfg=self._brief_check,
                max_retries=max(1, cfg.pre_retry_attempts),
            )
        except NavigationError as exc:
            summary.update(ok=False, error=f"nav: {exc}")
            return summary
        if not nav_ok:
            summary.update(ok=False, error="nav: 未到准备界面(endpoint_check_failed)")
            return summary

        run_dir = self._writer.begin(stage.stage_id, f"model-{stage.ref_job_id}")
        job_file = self._write_shell_job(stage)
        shutil.copyfile(job_file, run_dir / "job.json")
        trace = LiveTrace(
            run_dir,
            {
                "stage_id": stage.stage_id,
                "stage_code": stage.stage_code,
                "source": {"type": "model_loop", "ref_job_id": stage.ref_job_id},
                "status": "collecting",
                "started_at_ms": t0_wall,
            },
        )
        for item in records:
            trace.event(item)

        def on_shot(tag_s: str, rel: str) -> None:
            if tag_s == "tick":
                rec("ShotTick", file=rel)
            else:
                rec("Shot", tag=tag_s, file=rel)

        logger = StateLogger(self._driver, run_dir, on_shot=on_shot)
        logger.start()
        logger.snap("briefing")

        # 编队壳：actions 空数组的 Copilot（自动编队+开打，链秒收尾、战斗自由运行）
        shell_tid = self._driver.append_copilot(
            job_file, formation=True, support_unit_usage=cfg.support_unit_usage
        )
        if shell_tid <= 0:
            logger.stop()
            summary.update(ok=False, error=f"shell append tid={shell_tid}")
            (run_dir / "error.txt").write_text(
                f"shell append tid={shell_tid}", encoding="utf-8"
            )
            return summary
        mark = self._driver.mark()
        shell_started = self._driver.start() or (
            wait_idle(self._driver, timeout_s=_IDLE_RESTART_WAIT_S)
            and self._driver.start()
        )
        if not shell_started:
            logger.stop()
            summary.update(ok=False, error="asst.start 失败（编队壳）")
            return summary
        logger.set_active(True)
        shell_terminal, shell_failures = self._wait_shell(sentry, mark, rec)
        print(
            f"{tag} 编队壳收尾={shell_terminal} failures={shell_failures}", flush=True
        )
        wait_idle(self._driver, timeout_s=_IDLE_RESTART_WAIT_S)
        if shell_terminal != "TaskChainCompleted":
            logger.stop()
            self._writer.write_events(run_dir, records)
            summary.update(
                ok=False,
                episode=str(run_dir),
                error=(
                    f"shell 链失败 terminal={shell_terminal}; "
                    + ("; ".join(shell_failures[-3:]) or "无 SubTaskError 记录")
                ),
            )
            return summary

        # 战斗闭环段（判负证据窗口从战斗起手算，口径同 replay_controller）
        battle_mark = sentry.count()
        sentry.set_battle_active(True)
        # 心跳链回收上限秒级（两拍冗余）；动作链放宽到 Deploy 自等待窗口
        # （等费/等 CD 由上游 wait_condition 处理，上限内仍算链未回收）
        hb_timeout_s = max(2.0 * cfg.heartbeat_s, 15.0)
        raw_act_timeout = float(getattr(cfg, "action_timeout_s", self.act_timeout_s))
        act_timeout_s = (
            raw_act_timeout
            if (math.isfinite(raw_act_timeout) and raw_act_timeout > 0.0)
            else self.act_timeout_s
        )
        channel_kwargs: dict[str, Any] = {}
        if cfg.channel_mode == "pure_touch":
            drv_cfg = getattr(self._driver, "_cfg", None)
            cfg_dict = drv_cfg if isinstance(drv_cfg, dict) else None
            tile_pos_dirs = _extract_tile_pos_dirs(cfg_dict)
            if tile_pos_dirs:
                channel_kwargs["tile_pos_dirs"] = tile_pos_dirs
            if cfg_dict is not None:
                from bridge.pure_action_channel import (  # noqa: PLC0415
                    extract_cfg_resolution,
                )

                pkg = cfg_dict.get("package_name") or cfg_dict.get("package")
                if pkg is not None:
                    channel_kwargs["package_name"] = str(pkg)
                res_wh = extract_cfg_resolution(cfg_dict)
                if res_wh is not None:
                    channel_kwargs["device_width"] = res_wh[0]
                    channel_kwargs["device_height"] = res_wh[1]
        channel = make_channel(
            cfg.channel_mode,
            self._driver,
            stage.stage_code,
            hb_timeout_s,
            act_timeout_s,
            **channel_kwargs,
        )
        if cfg.channel_mode == "single_step_inplace" and not channel.open_stage():
            sentry.set_battle_active(False)
            logger.stop()
            summary.update(ok=False, error="SingleStep 开链被拒绝（stage_name?）")
            return summary

        prts_seen: list[str] = []

        def on_event(evt: MaaEvent) -> None:
            rec(evt.msg, details=evt.details)
            d = evt.details if isinstance(evt.details, dict) else {}
            det = d.get("details") if isinstance(d.get("details"), dict) else {}
            t = str(d.get("task") or det.get("task") or d.get("cur_task") or "")
            if t:
                tail = t.rsplit("@", 1)[-1]
                if tail in PRTS_TASKS and tail not in prts_seen:
                    prts_seen.append(tail)

        lifecycle_frame_number = 0
        lifecycle_result_files: list[str] = []

        def on_state(state: dict[str, Any]) -> None:
            states.append(state)
            if trace is not None:
                trace.state(state)

        def on_lifecycle(observation: LifecycleObservation) -> None:
            nonlocal lifecycle_frame_number
            lifecycle_frame_number += 1
            file = f"shots/lifecycle_{lifecycle_frame_number:08d}.png"
            observation.frame.save(run_dir / file)
            if (
                observation.result in ("win", "lost")
                or observation.three_star_confirmed
                or observation.stars is not None
            ):
                lifecycle_result_files.append(file)
            rec(
                "BattleLifecycle",
                active=observation.active,
                result=observation.result,
                stars=observation.stars,
                leak_status=observation.leak_status,
                leak_detected=observation.leak_detected,
                three_star_confirmed=observation.three_star_confirmed,
                home=observation.home,
                scores=observation.scores,
                file=file,
            )

        hud_recognizer, skill_ready_detector = _build_stage_visual_detectors(
            stage, getattr(self._driver, "_cfg", None)
        )
        stage_skill_types: dict[str, str | None] = {}
        stage_costs: dict[str, int | float] = {}
        for oper in stage.opers:
            op_n = str(oper.get("name") or "")
            if not op_n:
                continue
            if oper.get("skill_type"):
                stage_skill_types[op_n] = str(oper["skill_type"])
            raw_c = (
                oper.get("cost")
                if oper.get("cost") is not None
                else oper.get("base_cost")
            )
            if isinstance(raw_c, numbers.Real) and not isinstance(raw_c, bool):
                stage_costs[op_n] = (
                    int(raw_c) if isinstance(raw_c, numbers.Integral) else float(raw_c)
                )
        stage_meta: dict[str, Any] = {}
        if stage_skill_types:
            stage_meta["skill_type_by_name"] = stage_skill_types
        if stage_costs:
            stage_meta["cost_by_name"] = stage_costs

        samples = maa_tick_stream(
            channel=channel,
            driver=self._driver,
            sentry=sentry,
            t0_wall_ms=t0_wall,
            job_tag=f"model-{stage.ref_job_id}",
            stage_code=stage.stage_code,
            heartbeat_s=cfg.heartbeat_s,
            on_event=on_event,
            on_state=on_state,
            observer=lifecycle_observer,
            on_lifecycle=on_lifecycle,
            loss_event_mark=battle_mark,
            capture_frames=True,
            hud_recognizer=hud_recognizer,
        )
        recorded = RecordingPolicy(
            policy, lambda act, tick: rec("LoopAction", action=act, tick=tick)
        )
        stats = battle_decision_loop(
            channel=channel,
            policy=recorded,
            tick_samples=samples,
            cfg=cfg,
            squad_names=[str(o["name"]) for o in stage.opers],
            on_tick=sentry.poll,
            stage_meta=stage_meta or None,
            skill_ready_detector=skill_ready_detector,
        )
        print(
            f"{tag} 闭环收尾 cause={stats.terminal_cause} 采状态拍={stats.ticks} "
            f"心跳={stats.heartbeats} 模型动作={stats.actions_sent} "
            f"动作丢失={stats.actions_lost} "
            f"idle重开={stats.idle_restarts} "
            f"最长无状态连拍={stats.no_state_max_streak}",
            flush=True,
        )
        sentry.set_battle_active(False)
        # 战斗大概率已自然结束；若仍在打（timeout/token 等），停链再推进结算
        self._driver.stop()
        wait_idle(self._driver, timeout_s=_IDLE_RESTART_WAIT_S)

        # 结算抓帧与推进：保留生命周期观测到的真实结算帧 + 补拍 settle 帧
        logger.set_active(False)
        result_files: list[str] = list(lifecycle_result_files)
        rel = logger.snap("settle")
        if not is_dropped_shot(rel) and rel not in result_files:
            result_files.append(rel)
            if (
                not stats.three_star_confirmed
                and stats.stars is None
                and (run_dir / rel).is_file()
            ):
                from PIL import Image  # noqa: PLC0415

                with Image.open(run_dir / rel) as settle_img:
                    snap_obs = lifecycle_observer.observe(
                        settle_img.copy(), single_frame=True
                    )
                if snap_obs.result is not None or snap_obs.stars is not None:
                    stats.terminal_result = snap_obs.result
                    stats.stars = snap_obs.stars
                    stats.leak_status = snap_obs.leak_status
                    stats.leak_detected = (
                        stats.leak_detected or snap_obs.leak_detected
                    )
                    stats.three_star_confirmed = snap_obs.three_star_confirmed
        settle_mark = self._driver.mark()
        settled = wait_settle(
            self._driver, timeout_s=cfg.settle_timeout_s, watchdog=sentry
        )
        settle_events, _ = self._driver.events_since(settle_mark)
        for event in settle_events:
            on_event(event)
            details = event.details if isinstance(event.details, dict) else {}
            if event.msg == "SubTaskExtraInfo" and details.get("what") == "BattleState":
                raw = details.get("details") or {}
                state = battle_state_to_record(
                    raw,
                    int(time.time() * 1000) - t0_wall,
                    job_id=f"model-{stage.ref_job_id}",
                    stage_code=stage.stage_code,
                )
                state["raw_state"] = raw
                on_state(state)
        lost_hits = sentry.hits_since(battle_mark, BLOCKER_SETTLE_LOST)
        logger.stop()

        self._writer.write_events(run_dir, records)
        states_path = self._writer.write_battle_states(run_dir, states)
        state_summary = summarize_states(states)
        verdict = resolve_settlement_metadata(
            lost_confirmed=bool(lost_hits) or stats.leak_status == "defeat",
            three_star_confirmed=stats.three_star_confirmed,
            leak_detected=bool(
                lifecycle_observer.leak_detected or stats.leak_detected
            ),
            stars=stats.stars,
        )
        battle_result = verdict["battle_result"]
        # fail_stage 口径（本运行器）：闭环观测到战斗自然结束 → done；否则战斗段
        # 失败（超时/断流/通道拒收）。编队壳失败在上方提前返回、不产生 episode，
        # 与 replay_controller 的 nav 提前返回同款口径。
        fail_stage = "done" if stats.terminal_cause == "out_of_battle" else "battle"
        ep_ts = time.strftime("%Y%m%d-%H%M%S")
        episode = {
            "episode_id": f"model-loop-{stage.ref_job_id}-{ep_ts}",
            "stage_id": stage.stage_id,
            "stage_code": stage.stage_code,
            "source": {
                "type": "model_loop",
                "ref_job_id": stage.ref_job_id,
                "note": stage.note,
            },
            "job_file": "job.json",
            "effective_squad": stage.opers,
            "result_screen_files": [
                result_files[0] if result_files else "",
                result_files[-1] if result_files else "",
            ],
            "action_events_file": "action_events.jsonl",
            "blockers_dismissed": sentry.events(),
            "battle_result": battle_result,
            "stars": verdict["stars"],
            "leak_status": verdict["leak_status"],
            "leak_detected": verdict["leak_detected"],
            "three_star_confirmed": verdict["three_star_confirmed"],
            "fail_stage": fail_stage,
            "battle_states_file": states_path.name if states_path else None,
            "battle_states": state_summary,
            "prts_detected": prts_seen,
            # 模型闭环附加段：实际下发动作序列 + 闭环统计（结果 JSON 同口径）
            "model_actions": stats.model_actions,
            "model_loop": {
                "terminal_cause": stats.terminal_cause,
                "observed_terminal_result": stats.terminal_result,
                "stars": verdict["stars"],
                "leak_status": verdict["leak_status"],
                "leak_detected": verdict["leak_detected"],
                "three_star_confirmed": verdict["three_star_confirmed"],
                "ticks": stats.ticks,
                "heartbeats": stats.heartbeats,
                "actions_sent": stats.actions_sent,
                "unverified_deploys_reverted": stats.unverified_deploys_reverted,
                "idle_restarts": stats.idle_restarts,
                "no_state_max_streak": stats.no_state_max_streak,
                "battle_started": stats.battle_started,
                "actions_lost": stats.actions_lost,
                "total_proxy": stage.total_proxy,
            },
            "shot_files": None,
            "duration_ms": int((time.time() - t0) * 1000),
            "copilot_actions": 0,
            "settled_back_to_briefing": settled,
            "shots_dropped_black": logger.shots_dropped_black,
        }
        ep_path = self._writer.write_episode(run_dir, episode)
        summary.update(
            ok=True,
            episode=str(ep_path),
            battle_result=battle_result,
            stars=verdict["stars"],
            leak_status=verdict["leak_status"],
            leak_detected=verdict["leak_detected"],
            three_star_confirmed=verdict["three_star_confirmed"],
            fail_stage=fail_stage,
            terminal_cause=stats.terminal_cause,
            actions_sent=stats.actions_sent,
            unverified_deploys_reverted=stats.unverified_deploys_reverted,
            ticks=stats.ticks,
            heartbeats=stats.heartbeats,
            idle_restarts=stats.idle_restarts,
            battle_started=stats.battle_started,
            actions_lost=stats.actions_lost,
            blockers_dismissed=len(sentry.events()),
            settled=settled,
        )
        print(f"{tag} episode -> {ep_path} battle_result={battle_result}", flush=True)
        return summary

    def run(
        self,
        *,
        policy_for: Callable[[MilestoneStage], LoopPolicy],
        only: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """按里程碑列表逐关跑闭环；``policy_for`` 按关构造策略（调方装载模型）。"""
        stages = self._cfg.stages
        if only:
            stages = [s for s in stages if s.stage_id in only or s.stage_code in only]
        if not stages:
            print("[loop] 无待跑关卡")
            return []
        if not self._driver.connect():
            raise RuntimeError("MAA 连接失败")
        summaries = []
        try:
            for stage in stages:
                summaries.append(self._run_stage(stage, policy_for(stage)))
        finally:
            self._driver.close()
        out = self._work / "debug" / f"loop_summary_{int(time.time())}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(summaries, f, ensure_ascii=False, indent=1)
        print(f"[loop] 完成 {len(summaries)} 关 -> {out}")
        win = sum(1 for s in summaries if s.get("battle_result") == "win")
        print(f"[loop] win {win}/{len(summaries)}（口径勿夸大：链路冒烟不是能力证据）")
        return summaries


def _bridge_repo_root() -> Path:
    """bridge 仓根（模块位于 bridge/src/bridge/loop_runner.py）。"""
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    """CLI：从 core 环境运行，PYTHONPATH 注入 bridge/src（跑法见模块 docstring）。

    ``-m bridge.loop_runner`` 的包解析发生在本模块 main 之前，故注入只能经
    环境变量完成（不存在可工作的 ``--bridge-src``，踩过的坑如实说明）。
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    root = _bridge_repo_root()
    parser = argparse.ArgumentParser(description="模型闭环打关运行器（v1 冒烟链路）")
    parser.add_argument(
        "--config",
        default=str(root / "configs" / "loop_milestone_v1.json"),
        help="里程碑配置",
    )
    parser.add_argument(
        "--instance",
        required=True,
        help="实例定义（必须 patched 运行时）",
    )
    parser.add_argument(
        "--nav", default=str(root / "configs" / "nav_main.yaml"), help="导航点位表"
    )
    parser.add_argument("--work", required=True, help="数据落盘根（本地目录）")
    parser.add_argument(
        "--only", default=None, help="只跑指定关卡（stage_id/code，逗号分隔）"
    )
    parser.add_argument("--ckpt", default=None, help="覆盖配置里的 ckpt 路径")
    parser.add_argument("--npz", default=None, help="覆盖配置里的 featvec npz 路径")
    parser.add_argument(
        "--infer-cfg", default=None, help="覆盖配置里的 InferConfig yaml"
    )
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")

    loop_cfg = load_loop_config(args.config)
    ckpt = args.ckpt or loop_cfg.ckpt_path
    infer_cfg = args.infer_cfg or loop_cfg.infer_cfg_path
    npz = args.npz or loop_cfg.npz_path
    if not ckpt or not infer_cfg:
        raise SystemExit("ckpt/infer_cfg 必须用配置 paths 或 CLI 提供（无内置默认值）")

    runner = LoopRunner(args.instance, args.nav, args.work, loop_cfg)

    def policy_for(stage: MilestoneStage) -> LoopPolicy:
        return load_core_policy(
            ckpt_path=ckpt,
            npz_path=npz,
            infer_cfg_path=infer_cfg,
            stage=stage,
            infer_overrides=loop_cfg.infer_overrides,
        )

    only = set(args.only.split(",")) if args.only else None
    summaries = runner.run(policy_for=policy_for, only=only)
    ok = sum(1 for s in summaries if s.get("ok"))
    print(f"[loop] 流程成功 {ok}/{len(summaries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
