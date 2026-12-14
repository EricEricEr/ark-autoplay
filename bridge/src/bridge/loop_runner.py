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
import importlib
import inspect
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
from typing import Any, Protocol

from ark_core.evaluation.attribution import (
    attribute_episode_failure,
)
from ark_core.protocol.action_cooldown import (
    DEFAULT_DEPLOY_COOLDOWN_S,
    DEFAULT_RETREAT_COOLDOWN_S,
    ActionCooldownGate,
    extract_action_cooldown_key,
)
from ark_core.runtime.battle_ledger import (
    MAX_PLAUSIBLE_DP as MAX_PLAUSIBLE_DP,
)
from ark_core.runtime.battle_ledger import (
    BattleLedger as BattleLedger,
)
from ark_core.runtime.battle_ledger import (
    is_dp_drop_confirmed as is_dp_drop_confirmed,
)
from ark_core.runtime.battle_ledger import (
    synthesize_operator_deployments,
)

from bridge.adaptive_decision import (
    DEFAULT_MAX_SKIP_TICKS,
    AdaptiveDecisionGate,
    EpisodicMilestoneTracker,
)
from bridge.battle_lifecycle import BattleLifecycleObserver, LifecycleObservation
from bridge.battle_state import (
    FREE_SLOT_BEHAVIORS,
    FREE_SLOT_TOKEN_IDS,
    INSTANT_CONSUME_TOKEN_IDS,
    NON_RETREATABLE_TOKEN_IDS,
    WATER_PLATFORM_TOKEN_IDS,
    battle_state_to_record,
    infer_default_slot_cost,
    summarize_states,
)
from bridge.blocker_watchdog import (
    BLOCKER_SETTLE_LOST,
    BlockerSentry,
    detect_blocker,
    is_mission_accomplished_banner,
    resolve_settlement_metadata,
)
from bridge.episode_writer import EpisodeWriter
from bridge.live_trace import LiveTrace
from bridge.maa_driver import MaaDriver, MaaEvent, load_instance_config
from bridge.nav_maa import (
    PRTS_TASKS,
    NavigationError,
    navigate_only,
    wait_idle,
    wait_settle,
)
from bridge.operator_data import (
    resolve_operator_base_cost,
    resolve_operator_respawn_seconds,
)
from bridge.pure_post_battle import (
    PureBattleLifecycleObserver,
    pure_wait_settle,
)
from bridge.pure_post_battle import (
    PureSettleOutcome as PureSettleOutcome,
)
from bridge.pure_post_battle import (
    StandalonePureCombatResult as StandalonePureCombatResult,
)
from bridge.pure_post_battle import (
    assert_zero_maacore_loaded as assert_zero_maacore_loaded,
)
from bridge.pure_post_battle import (
    classify_post_battle_screen as classify_post_battle_screen,
)
from bridge.pure_post_battle import (
    run_standalone_pure_combat as run_standalone_pure_combat,
)
from bridge.replay_controller import assert_patched_runtime, ensure_home
from bridge.state_logger import StateLogger, is_black_frame, is_dropped_shot
from bridge.visual_tactical_perception import (
    VisualTacticalPerceptionTracker,
    normalize_coarse_visual_grid,
    quantize_ally_hp_ratio,
)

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
    use_maa_heartbeat: bool = True
    """是否使用 MAA Output 心跳；pure_touch 且为 False 时启用零 MAA 纯视觉节拍流。"""
    use_pure_post_battle: bool = False
    """战后是否启用零 MAA / 零模板的 pure_wait_settle（跳过 AVG、读星并退回关外）。"""
    enable_adaptive_gate: bool = False
    """是否启用自适应稀疏决策门控（平稳攒费拍跳过重度推理，降低普通 CPU 负载）。"""
    adaptive_gate_max_skip: int = DEFAULT_MAX_SKIP_TICKS
    """自适应门控最长连续跳过拍数上限（到达后强制唤醒一次策略推理保底）。"""
    enable_episodic_memory: bool = True
    """是否向合成状态挂载双时间尺度战局里程碑记忆快照（非特权、纯视觉兼容）。"""
    enable_action_cooldown: bool = False
    """是否启用执行层 Deploy/Retreat 最小冷却节流（默认 False 保旧测兼容）。"""
    min_deploy_cooldown_s: float = DEFAULT_DEPLOY_COOLDOWN_S
    """Deploy 最小冷却秒数（1x 基准）。"""
    min_retreat_cooldown_s: float = DEFAULT_RETREAT_COOLDOWN_S
    """Retreat 最小冷却秒数（1x 基准）。"""
    speedup_cooldown_scale: float = 0.5
    """2x 倍速下的冷却时长缩放系数。"""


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
    """里程碑配置整体：运行参数 + 路径 + 关卡列表 + 可插拔策略配置。"""

    run: LoopRunConfig
    stages: list[MilestoneStage]
    ckpt_path: str | None = None
    npz_path: str | None = None
    infer_cfg_path: str | None = None
    infer_overrides: dict[str, Any] | None = None
    """core ``InferConfig`` 字段覆盖（``dataclasses.replace`` 粒度）——里程碑
    关卡专属调参留在 bridge 侧，不污染 core 的 infer_v1.yaml（连带其单测）。"""
    policy_spec: str | None = None
    """策略规格标识（如 ``"track_a_v1"``、``"unified_v8"``、``"unified_v9"``）。"""
    policy_factory: str | None = None
    """外部策略执行器导入工厂（如 ``"pkg.mod:Cls"``，严禁硬编码私有路径）。"""
    policy_kwargs: dict[str, Any] | None = None
    """传给外部策略执行器构造函数的附加关键字参数。"""
    stage45_bundle_dir: str | None = None
    """（可选）阶段 4.5 分版本本地资产包目录；非空且战败时自动生成卡关建议。"""
    roster_state_path: str | None = None
    """（可选）本机名册 JSON 路径（仅本机计算，严禁上传），供阶段 4.5 战败诊断使用。"""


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
        use_maa_heartbeat=bool(r.get("use_maa_heartbeat", True)),
        use_pure_post_battle=bool(r.get("use_pure_post_battle", False)),
        enable_adaptive_gate=bool(r.get("enable_adaptive_gate", False)),
        adaptive_gate_max_skip=int(
            r.get("adaptive_gate_max_skip", DEFAULT_MAX_SKIP_TICKS)
        ),
        enable_episodic_memory=bool(r.get("enable_episodic_memory", True)),
        enable_action_cooldown=bool(r.get("enable_action_cooldown", True)),
        min_deploy_cooldown_s=float(
            r.get("min_deploy_cooldown_s", DEFAULT_DEPLOY_COOLDOWN_S)
        ),
        min_retreat_cooldown_s=float(
            r.get("min_retreat_cooldown_s", DEFAULT_RETREAT_COOLDOWN_S)
        ),
        speedup_cooldown_scale=float(r.get("speedup_cooldown_scale", 0.5)),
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

    raw_pspec = raw.get("policy_spec")
    policy_spec = os.path.expandvars(str(raw_pspec)).strip() if raw_pspec else None
    raw_pfac = raw.get("policy_factory")
    policy_factory = os.path.expandvars(str(raw_pfac)).strip() if raw_pfac else None
    p_kwargs = raw.get("policy_kwargs")
    if p_kwargs is not None and not isinstance(p_kwargs, dict):
        raise ValueError("policy_kwargs 必须是 mapping")
    if p_kwargs:
        p_kwargs = {k: v for k, v in p_kwargs.items() if not k.startswith("_")}

    return LoopConfig(
        run=run,
        stages=stages,
        ckpt_path=config_path("ckpt"),
        npz_path=config_path("npz"),
        infer_cfg_path=config_path("infer_cfg"),
        infer_overrides=overrides,
        policy_spec=policy_spec,
        policy_factory=policy_factory,
        policy_kwargs=p_kwargs,
        stage45_bundle_dir=config_path("stage45_bundle_dir"),
        roster_state_path=config_path("roster_state"),
    )


# ---------------------------------------------------------------------------
# 决策与下发通道的抽象（纯逻辑测试的注入点）
# ---------------------------------------------------------------------------


class LoopPolicy(Protocol):
    """模型侧决策接口（track_a_v1 与 unified_v8/v9 共用签名）。"""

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

    def reset_episode(self) -> None:
        reset_fn = getattr(self._inner, "reset_episode", None)
        if callable(reset_fn):
            reset_fn()

    def set_stage(self, stage_id: str, roster: list[dict[str, Any]]) -> None:
        bind_fn = getattr(self._inner, "set_stage", None)
        if callable(bind_fn):
            bind_fn(stage_id, roster)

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
    adaptive_gate_skips: int = 0
    """自适应稀疏决策门控在平稳过渡拍跳过的策略前向推理次数。"""
    cooldown_suppressed: int = 0
    """被执行层最小冷却节流门控拦截的动作次数。"""
    action_execution_records: list[dict[str, Any]] = field(default_factory=list)
    """Deploy / Retreat 执行证据记录（含 7 个标准归因字段）。"""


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


def _valid_int_val(val: Any) -> int | None:
    if isinstance(val, numbers.Integral) and not isinstance(val, bool):
        return int(val)
    return None


def _parse_action_grid_rc(act: dict[str, Any]) -> tuple[int, int] | None:
    """从动作字典的 `location=[col, row]` 或显式整数 `row`/`col` 提取 `(row, col)`。"""
    loc = _parse_deploy_location(act.get("location"))
    if loc is not None:
        return loc
    r = _valid_int_val(act.get("row"))
    c = _valid_int_val(act.get("col"))
    if r is not None and c is not None:
        return r, c
    return None


def _entity_match_keys(entry: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for k in (
        "runtime_id",
        "supply_id",
        "manual_id",
        "card_key",
        "key",
        "token_id",
        "id",
        "name",
    ):
        v = entry.get(k)
        if v is not None and str(v).strip():
            keys.add(str(v).strip())
    return keys


def _find_matching_card(
    cards: list[dict[str, Any]], act: dict[str, Any]
) -> dict[str, Any] | None:
    act_keys = _entity_match_keys(act)
    if not act_keys:
        return None
    for card in cards:
        if act_keys & _entity_match_keys(card):
            return card
    return None


def _remove_matching_deployed_virtual(
    pool: list[dict[str, Any]],
    act: dict[str, Any],
    coords: tuple[int, int] | None,
) -> bool:
    """在虚拟在场列表中按坐标优先、其次唯一 ID / 名称精确移除单个实体。"""
    if coords is not None:
        tr, tc = coords
        for idx, item in enumerate(pool):
            ir = _valid_int_val(item.get("row"))
            ic = _valid_int_val(item.get("col"))
            if ir == tr and ic == tc:
                pool.pop(idx)
                return True
        return False

    for uniq_k in ("runtime_id", "supply_id"):
        uval = act.get(uniq_k)
        if uval is not None and str(uval).strip():
            for idx, item in enumerate(pool):
                if str(item.get(uniq_k) or "") == str(uval).strip():
                    pool.pop(idx)
                    return True

    act_keys = _entity_match_keys(act)
    if not act_keys:
        return False
    for idx in range(len(pool) - 1, -1, -1):
        if act_keys & _entity_match_keys(pool[idx]):
            pool.pop(idx)
            return True
    return False


_DEFAULT_DEVICE_MAX_USES: dict[str, int] = {
    "trap_008_farm": 1,
}


def _is_device_auto_or_passive(ent: dict[str, Any]) -> bool:
    if ent.get("is_auto_skill") is True:
        return True
    sk_t = str(ent.get("skill_type") or "").strip().upper()
    return sk_t in ("AUTO", "PASSIVE")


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
    stage_tokens: list[dict[str, Any]] | None = None,
    summon_cards: list[dict[str, Any]] | None = None,
    stage_devices: list[dict[str, Any]] | None = None,
    map_obstacles: list[dict[str, Any]] | None = None,
    entity_skill_ready_by_key: dict[str, bool | None] | None = None,
    coarse_visual_grid: dict[str, Any] | None = None,
    ally_visual_status_by_name: dict[str, dict[str, Any]] | None = None,
    cooldown_until_by_name: dict[str, float] | None = None,
) -> dict[str, Any]:
    """原始心跳快照 + 编队名册 + 已下发动作台账 → 喂给模型的完整状态。

    保持前 3 个位置参数完全向后兼容，同时支持 ``v9`` 虚拟实体台账：
    - 维护 ``deployed_tokens`` 与 ``deployed_summons`` 在场坐标台账；
    - 收到 ``Deploy*`` 与 ``Retreat*`` 时增删在场记录并扣减虚拟手牌库存；
    - ``remaining_slots`` 仅扣减编队干员与 ``slot_cost >= 1`` 的召唤物，
      免占部署位道具（``slot_cost == 0``）绝不扣减 ``remaining_slots``。
    """
    emit_dep_meta: dict[str, dict[str, Any]] = {}
    for item in emit.get("deployed") or ():
        if isinstance(item, dict) and item.get("name"):
            emit_dep_meta[str(item["name"])] = item

    emit_hand_meta: dict[str, dict[str, Any]] = {}
    emit_hand_cost: dict[str, int | float] = {}
    for item in emit.get("hand") or ():
        if isinstance(item, dict) and item.get("name"):
            h_name = str(item["name"])
            emit_hand_meta[h_name] = item
            raw_c = item.get("cost")
            if isinstance(raw_c, numbers.Real) and not isinstance(raw_c, bool):
                emit_hand_cost[h_name] = (
                    int(raw_c) if isinstance(raw_c, numbers.Integral) else float(raw_c)
                )

    already_synth = bool(emit.get("synthesized"))
    raw_stage_tokens = (
        stage_tokens if stage_tokens is not None else emit.get("stage_tokens")
    )
    raw_summon_cards = (
        summon_cards if summon_cards is not None else emit.get("summon_cards")
    )
    raw_stage_devices = (
        stage_devices if stage_devices is not None else emit.get("stage_devices")
    )
    raw_map_obstacles = (
        map_obstacles if map_obstacles is not None else emit.get("map_obstacles")
    )

    tok_cards: list[dict[str, Any]] = [
        dict(t) for t in (raw_stage_tokens or ()) if isinstance(t, dict)
    ]
    sum_cards: list[dict[str, Any]] = [
        dict(s) for s in (raw_summon_cards or ()) if isinstance(s, dict)
    ]
    dep_tokens: list[dict[str, Any]] = [
        dict(dt) for dt in (emit.get("deployed_tokens") or ()) if isinstance(dt, dict)
    ]
    dep_summons: list[dict[str, Any]] = [
        dict(ds) for ds in (emit.get("deployed_summons") or ()) if isinstance(ds, dict)
    ]

    known_tok_keys: set[str] = set()
    for tc in tok_cards:
        known_tok_keys.update(_entity_match_keys(tc))
    known_sum_keys: set[str] = set()
    for sc in sum_cards:
        known_sum_keys.update(_entity_match_keys(sc))

    dev_list: list[dict[str, Any]] = [
        dict(sd) for sd in (raw_stage_devices or ()) if isinstance(sd, dict)
    ]
    known_dev_keys: set[str] = set()
    for sd_item in dev_list:
        known_dev_keys.update(_entity_match_keys(sd_item))
    device_trigger_counts: list[int] = [0] * len(dev_list)

    has_virtual_activity = False
    # 常规干员在场坐标/朝向委托 ark_core.runtime.battle_ledger，消除漂移
    deployed_by_name: dict[str, dict[str, Any]] = {}
    base_op_deployed = synthesize_operator_deployments(squad_names, history)
    for op_name, base_entry in base_op_deployed.items():
        entry: dict[str, Any] = dict(base_entry)
        sk_type: Any = (
            skill_type_by_name[op_name]
            if skill_type_by_name is not None and op_name in skill_type_by_name
            else emit_dep_meta.get(op_name, {}).get("skill_type")
        )
        if isinstance(sk_type, str) and sk_type.strip():
            entry["skill_type"] = sk_type.strip()

        sk_ready: Any = (
            skill_ready_by_name[op_name]
            if skill_ready_by_name is not None and op_name in skill_ready_by_name
            else emit_dep_meta.get(op_name, {}).get("skill_ready")
        )
        if isinstance(sk_ready, bool):
            entry["skill_ready"] = sk_ready

        ally_vis = (
            ally_visual_status_by_name.get(op_name)
            if ally_visual_status_by_name is not None
            else None
        )
        raw_hp_c: Any = (
            ally_vis.get("hp_ratio_coarse")
            if isinstance(ally_vis, dict) and "hp_ratio_coarse" in ally_vis
            else emit_dep_meta.get(op_name, {}).get("hp_ratio_coarse")
        )
        if (
            isinstance(raw_hp_c, numbers.Real)
            and not isinstance(raw_hp_c, bool)
            and math.isfinite(float(raw_hp_c))
        ):
            f_hp_c = float(raw_hp_c)
            entry["hp_ratio_coarse"] = (
                0.0 if f_hp_c <= 0.0 else quantize_ally_hp_ratio(f_hp_c)
            )

        raw_up_c: Any = (
            ally_vis.get("under_pressure")
            if isinstance(ally_vis, dict) and "under_pressure" in ally_vis
            else emit_dep_meta.get(op_name, {}).get("under_pressure")
        )
        if isinstance(raw_up_c, bool):
            entry["under_pressure"] = 1 if raw_up_c else 0
        elif isinstance(raw_up_c, numbers.Real) and math.isfinite(float(raw_up_c)):
            entry["under_pressure"] = 1 if float(raw_up_c) >= 0.5 else 0

        raw_sc_emit = emit_dep_meta.get(op_name, {}).get("slot_cost")
        sc_emit_int = _valid_int_val(raw_sc_emit)
        if sc_emit_int is not None and sc_emit_int >= 0:
            entry["slot_cost"] = sc_emit_int

        deployed_by_name[op_name] = entry

    speedup_toggles = 0

    for act in history:
        atype = str(act.get("type") or "")
        if atype == "SpeedUp":
            speedup_toggles += 1
            continue

        name = str(act.get("name") or "")
        v9_kind = str(act.get("v9_kind") or "").strip().lower()
        act_id = str(act.get("token_id") or act.get("id") or "").strip()
        act_keys = _entity_match_keys(act)

        # 1. 常规干员基础在场映射已合成，此处仅补动作级 slot_cost 覆写
        if (
            name
            and name in squad_names
            and atype in ("Deploy", "Retreat")
            and v9_kind not in ("token", "stage_token", "summon", "stage_device")
        ):
            if atype == "Deploy" and name in deployed_by_name:
                sc_int = _valid_int_val(act.get("slot_cost"))
                if sc_int is not None and sc_int >= 0:
                    deployed_by_name[name]["slot_cost"] = sc_int
            continue

        # 2. 虚拟关卡道具（Token）部署与撤回
        is_tok_deploy = atype == "DeployToken" or (
            atype == "Deploy"
            and (
                v9_kind in ("token", "stage_token")
                or bool(act_keys & known_tok_keys)
                or act_id in FREE_SLOT_TOKEN_IDS
                or act_id.startswith("trap_")
                or str(act.get("behavior") or "").strip().lower() in FREE_SLOT_BEHAVIORS
                or name.strip().lower() in ("roadblock", "障碍物")
            )
        )
        if is_tok_deploy:
            has_virtual_activity = True
            coords = _parse_action_grid_rc(act)
            matched_tc = _find_matching_card(tok_cards, act)
            tok_id = str(
                act.get("token_id")
                or act.get("id")
                or (matched_tc or {}).get("id")
                or name
                or "trap_001_crate"
            )
            tok_name = str(name or (matched_tc or {}).get("name") or tok_id)
            if (
                already_synth
                and stage_tokens is None
                and coords is not None
                and any(
                    _valid_int_val(dt.get("row")) == coords[0]
                    and _valid_int_val(dt.get("col")) == coords[1]
                    and str(dt.get("id") or "") == tok_id
                    for dt in dep_tokens
                )
            ):
                continue

            if matched_tc is not None:
                matched_tc["used_cnt"] = (
                    _valid_int_val(matched_tc.get("used_cnt")) or 0
                ) + 1
                max_u_tc = _valid_int_val(matched_tc.get("max_uses"))
                if max_u_tc is not None and max_u_tc > 0:
                    matched_tc["remaining_uses"] = max(
                        0, max_u_tc - int(matched_tc["used_cnt"])
                    )
                for sk_k in ("count", "stock"):
                    cur_c = _valid_int_val(matched_tc.get(sk_k))
                    if cur_c is not None:
                        matched_tc[sk_k] = max(0, cur_c - 1)

            beh = str(
                act.get("behavior") or (matched_tc or {}).get("behavior") or ""
            ).strip()
            is_instant_tok = bool(
                act.get("instant_consume")
                or (matched_tc or {}).get("instant_consume")
                or tok_id in INSTANT_CONSUME_TOKEN_IDS
            )
            if is_instant_tok:
                # 瞬发自毁/附着不留场道具：只扣库存并记入 used_cnt，绝不写入占格台账！
                continue

            is_water_plat = bool(
                act.get("is_water_platform")
                or (matched_tc or {}).get("is_water_platform")
                or tok_id in WATER_PLATFORM_TOKEN_IDS
                or beh.lower() == "platform"
            )
            is_obs = (
                False
                if is_water_plat
                else bool(
                    act.get("obstacle")
                    or (matched_tc or {}).get("obstacle")
                    or tok_id
                    in ("trap_001_crate", "trap_020_roadblock", "trap_044_duruin")
                    or beh.lower() == "roadblock"
                    or tok_name.lower() in ("roadblock", "障碍物")
                )
            )
            raw_ret_flag = act.get("retreatable", (matched_tc or {}).get("retreatable"))
            if (
                raw_ret_flag is False
                or is_water_plat
                or tok_id in NON_RETREATABLE_TOKEN_IDS
            ):
                tok_retreatable = False
            elif raw_ret_flag is True:
                tok_retreatable = True
            else:
                tok_retreatable = True

            tok_sc = infer_default_slot_cost(
                matched_tc if matched_tc is not None else act,
                default_for_operator=0,
            )
            if _valid_int_val(act.get("slot_cost")) is not None:
                tok_sc = max(0, int(act["slot_cost"]))
            dt_rec: dict[str, Any] = {
                "id": tok_id,
                "name": tok_name,
                "obstacle": is_obs,
                "retreatable": tok_retreatable,
                "slot_cost": tok_sc,
            }
            if is_water_plat:
                dt_rec["is_water_platform"] = True
            if coords is not None:
                dt_rec["row"], dt_rec["col"] = coords
            if beh:
                dt_rec["behavior"] = beh
            if act.get("supply_id"):
                dt_rec["supply_id"] = act["supply_id"]
            if act.get("runtime_id") is not None:
                dt_rec["runtime_id"] = act["runtime_id"]
            if isinstance(act.get("direction"), str) and act["direction"]:
                dt_rec["direction"] = str(act["direction"])

            if coords is not None:
                dep_tokens = [
                    x
                    for x in dep_tokens
                    if not (
                        _valid_int_val(x.get("row")) == coords[0]
                        and _valid_int_val(x.get("col")) == coords[1]
                        and str(x.get("id") or "") == tok_id
                    )
                ]
            dep_tokens.append(dt_rec)
            continue

        is_tok_retreat = atype == "RetreatToken" or (
            atype == "Retreat"
            and (
                v9_kind in ("token", "stage_token")
                or bool(act_keys & known_tok_keys)
                or any(
                    bool(act_keys & _entity_match_keys(dt))
                    and dt.get("retreatable") is not False
                    for dt in dep_tokens
                )
                or act_id.startswith(("trap_", "stage-supply:"))
                or name.strip().lower() in ("roadblock", "障碍物")
            )
        )
        if is_tok_retreat:
            has_virtual_activity = True
            coords = _parse_action_grid_rc(act)
            # 不可撤退道具（地雷 trap_012_mine、双竹筏）禁止撤回
            retreatable_pool = [
                dt for dt in dep_tokens if dt.get("retreatable") is not False
            ]
            if _remove_matching_deployed_virtual(retreatable_pool, act, coords):
                kept_ids = {id(x) for x in retreatable_pool}
                dep_tokens = [
                    dt
                    for dt in dep_tokens
                    if dt.get("retreatable") is False or id(dt) in kept_ids
                ]
            continue

        # 2b. 场地机关（StageDevice）触发次数记账（供限次装置扣减剩余次数）
        is_dev_skill = atype == "SkillDevice" or (
            atype == "Skill"
            and dev_list
            and (
                v9_kind == "stage_device"
                or bool(act_keys & known_dev_keys)
                or _parse_action_grid_rc(act) is not None
            )
        )
        if is_dev_skill and dev_list and not already_synth:
            rc_dev = _parse_action_grid_rc(act)
            for d_idx, dev_ent in enumerate(dev_list):
                dr_i = _valid_int_val(dev_ent.get("row"))
                dc_i = _valid_int_val(dev_ent.get("col"))
                coord_hit = (
                    rc_dev is not None
                    and dr_i is not None
                    and dc_i is not None
                    and (dr_i, dc_i) == rc_dev
                )
                key_hit = rc_dev is None and bool(
                    act_keys & _entity_match_keys(dev_ent)
                )
                if coord_hit or key_hit:
                    device_trigger_counts[d_idx] += 1
                    break

        # 3. 虚拟召唤物（Summon）部署与撤回
        is_sum_deploy = atype == "DeploySummon" or (
            atype == "Deploy"
            and (
                v9_kind == "summon"
                or bool(act_keys & known_sum_keys)
                or act_id.startswith(("summon:", "token_"))
            )
        )
        if is_sum_deploy:
            has_virtual_activity = True
            coords = _parse_action_grid_rc(act)
            matched_sc = _find_matching_card(sum_cards, act)
            sum_id = str(
                act.get("id")
                or act.get("token_id")
                or (matched_sc or {}).get("token_id")
                or (matched_sc or {}).get("id")
                or name
            )
            sum_name = str(name or (matched_sc or {}).get("name") or sum_id)
            if (
                already_synth
                and summon_cards is None
                and coords is not None
                and any(
                    _valid_int_val(ds.get("row")) == coords[0]
                    and _valid_int_val(ds.get("col")) == coords[1]
                    and str(ds.get("id") or "") == sum_id
                    for ds in dep_summons
                )
            ):
                continue

            if matched_sc is not None:
                for sk_k in ("stock", "count"):
                    cur_s = _valid_int_val(matched_sc.get(sk_k))
                    if cur_s is not None:
                        matched_sc[sk_k] = max(0, cur_s - 1)

            sum_slot_cost = infer_default_slot_cost(
                matched_sc if matched_sc is not None else act,
                default_for_operator=0,
            )
            if _valid_int_val(act.get("slot_cost")) is not None:
                sum_slot_cost = max(0, int(act["slot_cost"]))
            elif _valid_int_val(act.get("deployment_slot_cost")) is not None:
                sum_slot_cost = max(0, int(act["deployment_slot_cost"]))

            ds_rec: dict[str, Any] = {
                "id": sum_id,
                "name": sum_name,
                "slot_cost": sum_slot_cost,
                "retreatable": True,
            }
            if coords is not None:
                ds_rec["row"], ds_rec["col"] = coords
            ckey = (
                act.get("card_key")
                or (matched_sc or {}).get("key")
                or (matched_sc or {}).get("card_key")
            )
            if ckey:
                ds_rec["card_key"] = str(ckey)
            tok_id_s = act.get("token_id") or (matched_sc or {}).get("token_id")
            if tok_id_s:
                ds_rec["token_id"] = str(tok_id_s)
            if act.get("runtime_id") is not None:
                ds_rec["runtime_id"] = act["runtime_id"]
            if isinstance(act.get("direction"), str) and act["direction"]:
                ds_rec["direction"] = str(act["direction"])
            dep_summons.append(ds_rec)
            continue

        is_sum_retreat = atype == "RetreatSummon" or (
            atype == "Retreat"
            and (
                v9_kind == "summon"
                or bool(act_keys & known_sum_keys)
                or any(bool(act_keys & _entity_match_keys(ds)) for ds in dep_summons)
                or act_id.startswith(("summon:", "token:", "token_"))
            )
        )
        if is_sum_retreat:
            has_virtual_activity = True
            coords = _parse_action_grid_rc(act)
            _remove_matching_deployed_virtual(dep_summons, act, coords)
            continue

    # 同步刷新虚拟手牌库存与在场激活上限标记
    for tc in tok_cards:
        tc_keys = _entity_match_keys(tc)
        act_cnt = sum(1 for dt in dep_tokens if bool(tc_keys & _entity_match_keys(dt)))
        if "active_count" in tc or act_cnt > 0:
            tc["active_count"] = act_cnt
        tc["slot_cost"] = infer_default_slot_cost(tc, default_for_operator=0)
        rem_cnt = _valid_int_val(tc.get("count"))
        if rem_cnt is None:
            rem_cnt = _valid_int_val(tc.get("stock"))
        max_act = _valid_int_val(tc.get("max_active"))
        is_cool = bool(tc.get("cooling", False))
        if (
            (rem_cnt is not None and rem_cnt <= 0)
            or is_cool
            or (max_act is not None and max_act > 0 and act_cnt >= max_act)
        ):
            tc["available"] = False
        elif "available" not in tc:
            tc["available"] = True

    for sc in sum_cards:
        sc_keys = _entity_match_keys(sc)
        dep_cnt = sum(1 for ds in dep_summons if bool(sc_keys & _entity_match_keys(ds)))
        if "deployed" in sc or dep_cnt > 0:
            sc["deployed"] = dep_cnt
        sc["slot_cost"] = infer_default_slot_cost(sc, default_for_operator=0)
        rem_stk = _valid_int_val(sc.get("stock"))
        if rem_stk is None:
            rem_stk = _valid_int_val(sc.get("count"))
        max_dep = _valid_int_val(sc.get("max_deploy_count"))
        is_cool = bool(sc.get("cooling", False))
        if (
            (rem_stk is not None and rem_stk <= 0)
            or is_cool
            or (max_dep is not None and max_dep > 0 and dep_cnt >= max_dep)
        ):
            sc["available"] = False
        elif "available" not in sc:
            sc["available"] = True

    # 同步场地机关与在场召唤物的视觉 skill_ready 覆盖，以及机关限次 / 自动技能硬过滤
    if entity_skill_ready_by_key:
        for pool_e in (dev_list, dep_summons):
            for ent in pool_e:
                er, ec = _valid_int_val(ent.get("row")), _valid_int_val(ent.get("col"))
                coord_tag = f"@{er},{ec}" if (er is not None and ec is not None) else ""
                hit_val: bool | None = None
                if coord_tag and coord_tag in entity_skill_ready_by_key:
                    hit_val = entity_skill_ready_by_key[coord_tag]
                else:
                    for ek in _entity_match_keys(ent):
                        if ek in entity_skill_ready_by_key:
                            hit_val = entity_skill_ready_by_key[ek]
                            break
                if isinstance(hit_val, bool):
                    ent["skill_ready"] = hit_val
                    if "charging" in ent:
                        ent["charging"] = not hit_val

    for d_idx, dev_ent in enumerate(dev_list):
        dev_id = str(dev_ent.get("id") or "").strip()
        explicit_max = _valid_int_val(dev_ent.get("max_uses"))
        eff_max_uses = (
            explicit_max
            if (explicit_max is not None and explicit_max > 0)
            else _DEFAULT_DEVICE_MAX_USES.get(dev_id)
        )
        if eff_max_uses is not None:
            base_used = _valid_int_val(dev_ent.get("used_cnt")) or 0
            total_used = base_used + device_trigger_counts[d_idx]
            rem_uses = max(0, eff_max_uses - total_used)
            dev_ent["max_uses"] = eff_max_uses
            dev_ent["used_cnt"] = total_used
            dev_ent["remaining_uses"] = rem_uses
            if rem_uses <= 0:
                dev_ent["skill_ready"] = False
                if "charging" in dev_ent:
                    dev_ent["charging"] = False
        if _is_device_auto_or_passive(dev_ent):
            dev_ent["skill_ready"] = False

    bsec_now: float | None = None
    raw_bsec_for_cd = (
        battle_seconds if battle_seconds is not None else emit.get("battle_seconds")
    )
    if (
        isinstance(raw_bsec_for_cd, numbers.Real)
        and not isinstance(raw_bsec_for_cd, bool)
        and math.isfinite(float(raw_bsec_for_cd))
    ):
        bsec_now = float(raw_bsec_for_cd)

    hand: list[dict[str, Any]] = []
    for n in squad_names:
        if n in deployed_by_name:
            continue
        cd_rem: float | None = None
        if cooldown_until_by_name is not None:
            cd_until = cooldown_until_by_name.get(n)
            if (
                cd_until is not None
                and isinstance(cd_until, numbers.Real)
                and not isinstance(cd_until, bool)
            ):
                now_g = 0.0 if bsec_now is None else bsec_now
                if float(cd_until) > now_g + 1e-6:
                    is_cooling_op = True
                    cd_rem = round(float(cd_until) - now_g, 2)
                else:
                    is_cooling_op = False
            else:
                is_cooling_op = False
        else:
            is_cooling_op = _was_retreated(n, history)

        card: dict[str, Any] = {
            "name": n,
            "available": not is_cooling_op,
            "cooling": is_cooling_op,
        }
        if cooldown_until_by_name is None:
            # 保持旧式 3 参纯函数调用向后兼容（available=True, cooling=_was_retreated）
            card["available"] = True
        if cd_rem is not None:
            card["cooldown_rem"] = cd_rem
        c_val: Any = (
            cost_by_name[n]
            if cost_by_name is not None and n in cost_by_name
            else emit_hand_cost.get(n)
        )
        if isinstance(c_val, numbers.Real) and not isinstance(c_val, bool):
            card["cost"] = (
                int(c_val) if isinstance(c_val, numbers.Integral) else float(c_val)
            )
        src_h = emit_hand_meta.get(n)
        if src_h is not None:
            for opt_k in (
                "id",
                "rect",
                "index",
                "slot_index",
                "slot_cost",
                "choose_facing",
                "cooldown_rem",
            ):
                if opt_k in src_h and opt_k not in card:
                    card[opt_k] = src_h[opt_k]
        hand.append(card)

    water_plat_cells: list[list[int]] = []
    for dt_w in dep_tokens:
        dt_id = str(dt_w.get("token_id") or dt_w.get("id") or "").strip()
        if (
            bool(dt_w.get("is_water_platform"))
            or dt_id in WATER_PLATFORM_TOKEN_IDS
            or str(dt_w.get("behavior") or "").strip().lower() == "platform"
        ):
            wr = _valid_int_val(dt_w.get("row"))
            wc = _valid_int_val(dt_w.get("col"))
            if wr is not None and wc is not None and [wr, wc] not in water_plat_cells:
                water_plat_cells.append([wr, wc])

    deployed = list(deployed_by_name.values())
    out: dict[str, Any] = {
        **emit,
        "in_battle": True,
        "hand": hand,
        "deployed": deployed,
        "synthesized": True,
    }
    if water_plat_cells:
        out["water_platform_cells"] = water_plat_cells
    if raw_stage_tokens is not None or tok_cards:
        out["stage_tokens"] = tok_cards
    if (
        "deployed_tokens" in emit
        or raw_stage_tokens is not None
        or dep_tokens
        or has_virtual_activity
    ):
        out["deployed_tokens"] = dep_tokens
    if raw_summon_cards is not None or sum_cards:
        out["summon_cards"] = sum_cards
    if "deployed_summons" in emit or raw_summon_cards is not None or dep_summons:
        out["deployed_summons"] = dep_summons
    if raw_stage_devices is not None:
        out["stage_devices"] = dev_list
    if raw_map_obstacles is not None:
        out["map_obstacles"] = [
            dict(mo) for mo in raw_map_obstacles if isinstance(mo, dict)
        ]

    if isinstance(emit.get("hud_speed_2x"), bool) and "in_speedup" not in emit:
        out["in_speedup"] = bool(emit["hud_speed_2x"])
    elif "in_speedup" in emit or speedup_toggles > 0:
        out["in_speedup"] = bool(emit.get("in_speedup", False)) ^ (
            speedup_toggles % 2 == 1
        )

    # 仅统计在场编队干员（默认 slot_cost=1）及占槽召唤物（slot_cost >= 1）；
    # 路障箱/地雷/夹子/水上平台等 slot_cost == 0 的道具绝不扣减 remaining_slots！
    occupied_unit_slots = 0
    for d_op in deployed:
        op_sc = _valid_int_val(d_op.get("slot_cost"))
        occupied_unit_slots += op_sc if (op_sc is not None and op_sc >= 0) else 1
    for d_sum in dep_summons:
        s_sc = _valid_int_val(d_sum.get("slot_cost", d_sum.get("deployment_slot_cost")))
        if s_sc is not None and s_sc >= 1:
            occupied_unit_slots += s_sc
    for d_tok in dep_tokens:
        t_sc = _valid_int_val(d_tok.get("slot_cost"))
        if t_sc is not None and t_sc >= 1:
            occupied_unit_slots += t_sc

    ul_val = unit_limit if unit_limit is not None else emit.get("unit_limit")
    if (
        isinstance(ul_val, numbers.Integral)
        and not isinstance(ul_val, bool)
        and int(ul_val) > 0
    ):
        out["unit_limit"] = int(ul_val)
        out["remaining_slots"] = max(0, int(ul_val) - occupied_unit_slots)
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

    raw_cvg = (
        coarse_visual_grid
        if coarse_visual_grid is not None
        else emit.get("coarse_visual_grid")
    )
    if raw_cvg is not None:
        norm_cvg = normalize_coarse_visual_grid(raw_cvg)
        if norm_cvg is not None:
            out["coarse_visual_grid"] = norm_cvg
        else:
            out.pop("coarse_visual_grid", None)

    return out


_SKILL_ACTION_TYPES = ("Skill", "SkillDevice", "SkillSummon")
_RETREAT_ACTION_TYPES = ("Retreat", "RetreatToken", "RetreatSummon")


def _is_valid_grid_rc(row: int, col: int, synth_state: dict[str, Any]) -> bool:
    if row < 0 or col < 0:
        return False
    map_hw = synth_state.get("map_hw")
    if (
        isinstance(map_hw, (list, tuple))
        and len(map_hw) == 2
        and _valid_int_val(map_hw[0]) is not None
        and _valid_int_val(map_hw[1]) is not None
        and int(map_hw[0]) > 0
        and int(map_hw[1]) > 0
    ):
        return row < int(map_hw[0]) and col < int(map_hw[1])
    return True


def attach_deployed_location(
    action: dict[str, Any], synth_state: dict[str, Any]
) -> dict[str, Any] | None:
    """为 ``Skill*`` / ``Retreat*`` 动作校验并补齐目标坐标 ``[col, row]``。

    支持：
    - ``Skill`` / ``SkillDevice`` / ``SkillSummon`` 与
      ``Retreat`` / ``RetreatToken`` / ``RetreatSummon``；
    - 若动作已携带合法网格坐标 ``location: [col, row]``，直接校验并保留放行；
    - 若未携带坐标，则在 ``deployed``、``deployed_tokens``、``deployed_summons``、
      ``stage_devices`` 台账中查找绑定坐标；找不到合法坐标则返回 ``None`` 拒绝盲发。
    """
    atype = str(action.get("type") or "")
    if atype not in (*_SKILL_ACTION_TYPES, *_RETREAT_ACTION_TYPES):
        return dict(action)

    # 1. 若动作自身已携带合法网格坐标，校验不可撤退道具 / 自动或耗尽机关后保留放行
    explicit_rc = _parse_action_grid_rc(action)
    v9_kind = str(action.get("v9_kind") or "").strip().lower()
    deployed = synth_state.get("deployed") or ()
    deployed_tokens = synth_state.get("deployed_tokens") or ()
    deployed_summons = synth_state.get("deployed_summons") or ()
    stage_devices = synth_state.get("stage_devices") or ()

    if explicit_rc is not None:
        r_exp, c_exp = explicit_rc
        if not _is_valid_grid_rc(r_exp, c_exp, synth_state):
            return None
        if atype == "SkillDevice" or (atype == "Skill" and v9_kind == "stage_device"):
            for sd_c in stage_devices:
                if (
                    isinstance(sd_c, dict)
                    and _valid_int_val(sd_c.get("row")) == r_exp
                    and _valid_int_val(sd_c.get("col")) == c_exp
                    and (
                        _is_device_auto_or_passive(sd_c)
                        or _valid_int_val(sd_c.get("remaining_uses")) == 0
                    )
                ):
                    return None
        elif atype == "RetreatToken" or (
            atype == "Retreat" and v9_kind in ("token", "stage_token")
        ):
            for dt_c in deployed_tokens:
                if (
                    isinstance(dt_c, dict)
                    and _valid_int_val(dt_c.get("row")) == r_exp
                    and _valid_int_val(dt_c.get("col")) == c_exp
                    and dt_c.get("retreatable") is False
                ):
                    return None
        out = dict(action)
        out["location"] = [int(c_exp), int(r_exp)]
        return out

    # 2. 未带坐标时，在对应在场台账中查找绑定坐标
    query_keys = _entity_match_keys(action)
    if not query_keys:
        return None

    if atype == "SkillDevice" or (atype == "Skill" and v9_kind == "stage_device"):
        candidate_pools: tuple[Any, ...] = (stage_devices,)
    elif atype == "SkillSummon" or (atype == "Skill" and v9_kind == "summon"):
        candidate_pools = (deployed_summons,)
    elif atype == "RetreatToken" or (
        atype == "Retreat" and v9_kind in ("token", "stage_token")
    ):
        candidate_pools = (deployed_tokens,)
    elif atype == "RetreatSummon" or (atype == "Retreat" and v9_kind == "summon"):
        candidate_pools = (deployed_summons,)
    elif atype == "Skill":
        candidate_pools = (deployed, stage_devices, deployed_summons)
    else:
        candidate_pools = (deployed, deployed_tokens, deployed_summons)

    name_exact = str(action.get("name") or "")
    for pool in candidate_pools:
        for item in pool:
            if not isinstance(item, dict):
                continue
            matched = bool(
                name_exact and str(item.get("name") or "") == name_exact
            ) or bool(query_keys & _entity_match_keys(item))
            if not matched:
                continue
            if (
                pool is stage_devices
                and atype in _SKILL_ACTION_TYPES
                and (
                    _is_device_auto_or_passive(item)
                    or _valid_int_val(item.get("remaining_uses")) == 0
                )
            ):
                continue
            if (
                pool is deployed_tokens
                and atype in _RETREAT_ACTION_TYPES
                and (item.get("retreatable") is False)
            ):
                continue
            row = _valid_int_val(item.get("row"))
            col = _valid_int_val(item.get("col"))
            if (
                row is not None
                and col is not None
                and _is_valid_grid_rc(row, col, synth_state)
            ):
                out = dict(action)
                out["location"] = [int(col), int(row)]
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
    disable_natural_cost_regen: bool | None = None,
    cost_regen_scale: float | None = None,
) -> bool:
    """核验上一拍已下发的 ``Deploy`` 在紧接下一帧是否完全未扣部署费（幽灵部署）。

    已考虑：
    1. 部署前已在场先锋自动回费脉冲（``vanguard_dp_gain``）；
    2. 潜能减费容差（``potential_cost_tolerance``）与低费机器人容差；
    3. 特殊回费关词条（如 ``LS-6`` ``disable_natural_cost_regen=True`` 零自然回费、
       ``CE-6`` ``cost_regen_scale=0.5`` 慢回费）。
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
    # 与 ark_core.runtime.battle_ledger.MAX_PLAUSIBLE_DP 统一的 DP 脏读保护
    if (
        float(prev_costs) < 0.0
        or float(prev_costs) > float(MAX_PLAUSIBLE_DP)
        or float(new_costs) < 0.0
        or float(new_costs) > float(MAX_PLAUSIBLE_DP)
    ):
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

    no_regen = bool(
        disable_natural_cost_regen
        if disable_natural_cost_regen is not None
        else (
            pending.get("disable_natural_cost_regen")
            or state.get("disable_natural_cost_regen")
            or False
        )
    )
    raw_rscale: Any = (
        cost_regen_scale
        if cost_regen_scale is not None
        else (
            pending.get("cost_regen_scale")
            if pending.get("cost_regen_scale") is not None
            else state.get("cost_regen_scale", 1.0)
        )
    )
    eff_rscale = (
        0.0
        if no_regen
        else (
            max(0.0, float(raw_rscale))
            if (
                isinstance(raw_rscale, numbers.Real)
                and not isinstance(raw_rscale, bool)
            )
            else 1.0
        )
    )

    dt_s = (int(new_t_ms) - int(prev_t_ms)) / 1000.0
    dp_rate = (2.0 if pending.get("in_2x") else 1.0) * eff_rscale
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
        max_possible_landed = min(
            cap_dp, float(prev_costs) + dt_s * dp_rate + extra_dp - 4.0
        ) + float(margin)
        return float(new_costs) > max_possible_landed

    return True


def _remove_last_identity(items: list[dict[str, Any]], target: dict[str, Any]) -> bool:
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
        if str(act.get("v9_kind") or "").strip().lower() in (
            "token",
            "stage_token",
            "summon",
            "stage_device",
        ):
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
    v9_visual_detector: Any | None = None,
    hand_bar_recognizer: Any | None = None,
    deploy_abort_backoff_ticks: int = 6,
    auto_unpause_streak: int = 3,
    stalemate_timeout_s: float = 150.0,
    blocked_tile_cooldown_ticks: int = 35,
    skill_repeat_window_ticks: int = 10,
    cooldown_gate: ActionCooldownGate | None = None,
    on_action_execution: Callable[[dict[str, Any]], None] | None = None,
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
       状态（台账 hand/deployed + 虚拟实体 + ``in_battle=True``）；出动作则下发并入
       台账，**下发被拒/回收超时不中止循环**（``actions_lost`` 计数）；
       动作上限兜底（``action_cap``）。

    判终分支为正交枚举，便于下游按原因记账；``states`` 不由本函数持有，
    调用方在生成 ``tick_samples`` 时就地落盘。
    """
    reset_ep = getattr(policy, "reset_episode", None)
    if callable(reset_ep):
        reset_ep()

    meta = stage_meta or {}
    raw_cost_map: dict[str, int | float] = (
        dict(meta["cost_by_name"]) if isinstance(meta.get("cost_by_name"), dict) else {}
    )
    for sq_name in squad_names:
        if sq_name not in raw_cost_map:
            auto_c = resolve_operator_base_cost(sq_name, raw_cost_map)
            if auto_c is not None:
                raw_cost_map[sq_name] = auto_c
    cost_by_name: dict[str, int | float] | None = raw_cost_map or None

    respawn_time_by_name: dict[str, float] = (
        {
            str(k): float(v)
            for k, v in meta["respawn_time_by_name"].items()
            if isinstance(v, numbers.Real) and not isinstance(v, bool)
        }
        if isinstance(meta.get("respawn_time_by_name"), dict)
        else {}
    )
    subprofession_by_name: dict[str, str] = (
        {
            str(k): str(v)
            for k, v in meta["subprofession_by_name"].items()
            if v is not None and str(v).strip()
        }
        if isinstance(meta.get("subprofession_by_name"), dict)
        else {}
    )
    meta_disable_regen = bool(meta.get("disable_natural_cost_regen", False))
    raw_meta_rscale = meta.get("cost_regen_scale", 1.0)
    meta_regen_scale = (
        max(0.0, float(raw_meta_rscale))
        if (
            isinstance(raw_meta_rscale, numbers.Real)
            and not isinstance(raw_meta_rscale, bool)
        )
        else 1.0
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
    meta_stage_tokens: list[dict[str, Any]] | None = (
        [dict(x) for x in meta["stage_tokens"] if isinstance(x, dict)]
        if isinstance(meta.get("stage_tokens"), list)
        else None
    )
    meta_summon_cards: list[dict[str, Any]] | None = (
        [dict(x) for x in meta["summon_cards"] if isinstance(x, dict)]
        if isinstance(meta.get("summon_cards"), list)
        else None
    )
    meta_stage_devices: list[dict[str, Any]] | None = (
        [dict(x) for x in meta["stage_devices"] if isinstance(x, dict)]
        if isinstance(meta.get("stage_devices"), list)
        else None
    )
    meta_map_obstacles: list[dict[str, Any]] | None = (
        [dict(x) for x in meta["map_obstacles"] if isinstance(x, dict)]
        if isinstance(meta.get("map_obstacles"), list)
        else None
    )

    v9_det = (
        v9_visual_detector if v9_visual_detector is not None else skill_ready_detector
    )
    for det_reset_obj in (skill_ready_detector, v9_det):
        if det_reset_obj is None:
            continue
        reset_det_fn = getattr(det_reset_obj, "reset_episode", None)
        if callable(reset_det_fn):
            reset_det_fn()
        if det_reset_obj is v9_det:
            break

    stats = LoopStats()
    t0 = clock()
    history: list[dict[str, Any]] = []
    no_state = 0
    prev_sig: tuple[Any, Any, Any] | None = None
    change_streak = 0
    frozen_streak = 0
    pending_deploy: dict[str, Any] | None = None
    pending_exec_record: dict[str, Any] | None = None

    eff_cooldown_gate: ActionCooldownGate | None = cooldown_gate
    if eff_cooldown_gate is None and bool(
        getattr(cfg, "enable_action_cooldown", False)
    ):
        eff_cooldown_gate = ActionCooldownGate(
            min_deploy_cooldown_s=float(
                getattr(cfg, "min_deploy_cooldown_s", DEFAULT_DEPLOY_COOLDOWN_S)
            ),
            min_retreat_cooldown_s=float(
                getattr(cfg, "min_retreat_cooldown_s", DEFAULT_RETREAT_COOLDOWN_S)
            ),
            clock_fn=clock,
        )
    if eff_cooldown_gate is not None:
        set_cd_fn = getattr(channel, "set_cooldown_gate", None)
        if callable(set_cd_fn):
            set_cd_fn(eff_cooldown_gate, defer_cooldown_record=True)

    def _emit_exec_record(
        rec_dict: dict[str, Any], *, defer_callback: bool = False
    ) -> dict[str, Any]:
        stats.action_execution_records.append(rec_dict)
        if len(stats.action_execution_records) > 2000:
            stats.action_execution_records = stats.action_execution_records[-2000:]
        if not defer_callback and on_action_execution is not None:
            with contextlib.suppress(Exception):
                on_action_execution(dict(rec_dict))
        return rec_dict

    def _build_exec_record(
        act: dict[str, Any],
        *,
        tick_idx: int,
        t_ms: Any,
        success: bool,
        pre_costs: float | None,
        post_costs: float | None,
        blocked_by_cost_or_limit: bool,
        diamond_detect_reason: str | None,
        touch_dispatched: bool,
        touch_error: str | None,
        action_cooldown_suppressed: bool,
        expected_cost: float | None = None,
        remaining_slots: int | None = None,
        reverted_ghost_deploy: bool = False,
    ) -> dict[str, Any]:
        atype_r, slot_k, _, is_virt = extract_action_cooldown_key(act)
        rc_r = _parse_action_grid_rc(act)
        loc_r = [int(rc_r[1]), int(rc_r[0])] if rc_r is not None else None
        return {
            "action_type": atype_r,
            "operator_name": str(act.get("name") or act.get("id") or ""),
            "slot_key": slot_k,
            "location": loc_r,
            "tick": int(tick_idx),
            "t_ms": (
                t_ms if isinstance(t_ms, int) and not isinstance(t_ms, bool) else None
            ),
            "success": bool(success),
            "is_virtual_slot": bool(is_virt),
            "pre_action_costs": pre_costs,
            "post_action_costs": post_costs,
            "blocked_by_cost_or_limit": bool(blocked_by_cost_or_limit),
            "diamond_detect_reason": diamond_detect_reason,
            "touch_dispatched": bool(touch_dispatched),
            "touch_error": touch_error,
            "action_cooldown_suppressed": bool(action_cooldown_suppressed),
            "reverted_ghost_deploy": bool(reverted_ghost_deploy),
            "remaining_slots": remaining_slots,
            "expected_cost": expected_cost,
        }

    def _opt_real_cost(val: Any) -> float | None:
        if (
            isinstance(val, numbers.Real)
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        ):
            return float(val)
        return None

    def _resolve_expected_cost(
        act: dict[str, Any], synth_obj: dict[str, Any]
    ) -> float | None:
        nm = str(act.get("name") or "")
        if cost_by_name is not None and nm in cost_by_name:
            return float(cost_by_name[nm])
        c_act = _opt_real_cost(act.get("cost"))
        if c_act is not None:
            return c_act
        v_card = _find_matching_card(
            [
                *(synth_obj.get("stage_tokens") or ()),
                *(synth_obj.get("summon_cards") or ()),
            ],
            act,
        )
        if v_card is not None:
            return _opt_real_cost(v_card.get("cost"))
        return None

    battle_elapsed_s = 0.0
    prev_battle_t_ms: int | None = None
    prev_clock_s: float | None = None
    prev_in_2x = False

    # 再部署冷却截止游戏秒台账与在场干员纯视觉阵亡离场跟踪台账
    _cooldown_until_game_s: dict[str, float] = {}
    _deployed_since_game_s: dict[str, float] = {}
    _defeat_empty_streak: dict[str, int] = {}
    _recent_low_hp_seen: dict[str, bool] = {}
    _dynamic_granted_bonus_by_id: dict[str, int] = {}
    _deploy_backoff_until_tick: dict[str, int] = {}
    _consecutive_paused_ticks: int = 0
    _orphan_cancel_btn_streak: int = 0
    _offscreen_tiles: set[tuple[int, int]] = set()
    _pre_offscreen_fn = getattr(channel, "compute_offscreen_tiles", None)
    if callable(_pre_offscreen_fn):
        try:
            _init_off = _pre_offscreen_fn()
            if _init_off:
                _offscreen_tiles.update((int(c), int(r)) for (c, r) in _init_off)
        except Exception:  # noqa: BLE001
            pass
    _blocked_tile_fail_counts: dict[tuple[int, int], int] = {}
    _blocked_tile_cooldown_until_tick: dict[tuple[int, int], int] = {}
    _skill_last_sent_tick: dict[str, int] = {}
    _skill_repeat_streak: dict[str, int] = {}
    _skill_cooldown_until_tick: dict[str, int] = {}
    _stalemate_last_sig: tuple[int, int | None] | None = None
    _stalemate_since_wall: float | None = None
    _last_hand_bar_snap: Any = None

    _hand_roster_entries: list[dict[str, Any]] = []
    if isinstance(meta.get("policy_roster"), (list, tuple)) and meta["policy_roster"]:
        for _op in meta["policy_roster"]:
            if isinstance(_op, dict) and str(_op.get("name") or "").strip():
                _nm = str(_op["name"]).strip()
                _c_v = (
                    cost_by_name.get(_nm)
                    if cost_by_name is not None and _nm in cost_by_name
                    else _op.get("cost")
                )
                _hand_roster_entries.append(
                    {
                        "name": _nm,
                        "id": str(_op.get("id") or ""),
                        "cost": _c_v if _c_v is not None else 99,
                    }
                )
    if not _hand_roster_entries:
        for _nm in squad_names:
            _hand_roster_entries.append(
                {
                    "name": _nm,
                    "id": "",
                    "cost": (
                        cost_by_name.get(_nm, 99) if cost_by_name is not None else 99
                    ),
                }
            )
    if hand_bar_recognizer is not None:
        _reset_hb = getattr(hand_bar_recognizer, "reset", None)
        if callable(_reset_hb):
            _reset_hb()

    def _respawn_duration_for(op_name: str) -> float:
        return resolve_operator_respawn_seconds(
            op_name,
            respawn_overrides=respawn_time_by_name,
            subprofession=subprofession_by_name.get(op_name),
        )

    def _effective_meta_stage_tokens() -> list[dict[str, Any]] | None:
        if meta_stage_tokens is None:
            return None
        if not _dynamic_granted_bonus_by_id:
            return meta_stage_tokens
        out_toks: list[dict[str, Any]] = []
        for t_item in meta_stage_tokens:
            tc_copy = dict(t_item)
            tid_k = str(
                tc_copy.get("id")
                or tc_copy.get("token_id")
                or tc_copy.get("name")
                or ""
            )
            bonus = _dynamic_granted_bonus_by_id.get(tid_k, 0)
            if bonus > 0:
                base_c = _valid_int_val(tc_copy.get("count")) or 0
                tc_copy["count"] = base_c + bonus
                if "stock" in tc_copy:
                    base_s = _valid_int_val(tc_copy.get("stock")) or 0
                    tc_copy["stock"] = base_s + bonus
            out_toks.append(tc_copy)
        return out_toks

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
        has_t_ms = isinstance(st.get("t_ms"), numbers.Integral) and not isinstance(
            st.get("t_ms"), bool
        )
        if has_t_ms:
            cur_t_ms = int(st["t_ms"])
            if prev_battle_t_ms is not None and cur_t_ms >= prev_battle_t_ms:
                dt_wall_s = (cur_t_ms - prev_battle_t_ms) / 1000.0
                battle_elapsed_s += dt_wall_s * (2.0 if prev_in_2x else 1.0)
            prev_battle_t_ms = cur_t_ms
            return round(battle_elapsed_s, 3)
        raw_st_bsec = st.get("battle_seconds")
        if (
            isinstance(raw_st_bsec, numbers.Real)
            and not isinstance(raw_st_bsec, bool)
            and math.isfinite(float(raw_st_bsec))
            and float(raw_st_bsec) >= 0.0
        ):
            battle_elapsed_s = float(raw_st_bsec)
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
        entity_sk_ready: dict[str, bool | None] | None = None,
        coarse_vis_grid: dict[str, Any] | None = None,
        ally_vis_status: dict[str, dict[str, Any]] | None = None,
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
            stage_tokens=(
                _effective_meta_stage_tokens() if "stage_tokens" not in st else None
            ),
            summon_cards=meta_summon_cards if "summon_cards" not in st else None,
            stage_devices=meta_stage_devices if "stage_devices" not in st else None,
            map_obstacles=meta_map_obstacles if "map_obstacles" not in st else None,
            entity_skill_ready_by_key=entity_sk_ready,
            coarse_visual_grid=coarse_vis_grid,
            ally_visual_status_by_name=ally_vis_status,
            cooldown_until_by_name=_cooldown_until_game_s,
        )

    def _apply_v9_hand_perception(
        frame_obj: Any, synth_obj: dict[str, Any], cur_bsec_v: float | None
    ) -> dict[str, Any]:
        if frame_obj is None or v9_det is None:
            return synth_obj
        det_hand_fn = getattr(v9_det, "detect_v9_hand", None)
        if not callable(det_hand_fn):
            return synth_obj
        has_virtual_cards = bool(
            synth_obj.get("stage_tokens") or synth_obj.get("summon_cards")
        )
        has_cooling_hand = any(
            isinstance(h, dict) and bool(h.get("cooling"))
            for h in (synth_obj.get("hand") or ())
        )
        if not (has_virtual_cards or has_cooling_hand):
            return synth_obj
        upd_tok, upd_sum, upd_hand = det_hand_fn(
            frame_obj,
            synth_obj.get("stage_tokens"),
            synth_obj.get("summon_cards"),
            synth_obj.get("hand"),
        )
        for gt in upd_tok:
            if isinstance(gt, dict) and gt.get("dynamic_granted_active"):
                gt_id = str(gt.get("id") or gt.get("token_id") or gt.get("name") or "")
                if gt_id:
                    # 记录本轮动态发放额度，使后续 DeployToken 可正常扣减库存
                    used_so_far = _valid_int_val(gt.get("used_cnt")) or 0
                    need_bonus = used_so_far + max(
                        1, _valid_int_val(gt.get("count")) or 1
                    )
                    if need_bonus > _dynamic_granted_bonus_by_id.get(gt_id, 0):
                        _dynamic_granted_bonus_by_id[gt_id] = need_bonus
        for uh in upd_hand:
            if not isinstance(uh, dict):
                continue
            h_nm = str(uh.get("name") or "")
            if h_nm and uh.get("visual_ready_unmasked") is True:
                cd_end = _cooldown_until_game_s.get(h_nm)
                # 视觉确认手牌槽位暗色冷却遮罩已完全消退且非刚撤退瞬态帧，解除 cooling
                if (
                    cd_end is None
                    or cur_bsec_v is None
                    or (cd_end - float(cur_bsec_v))
                    <= max(3.5, 0.35 * _respawn_duration_for(h_nm))
                ):
                    _cooldown_until_game_s.pop(h_nm, None)
                    uh["cooling"] = False
                    uh["available"] = True
                    uh.pop("cooldown_rem", None)
        enriched = dict(synth_obj)
        if "stage_tokens" in synth_obj:
            enriched["stage_tokens"] = upd_tok
        if "summon_cards" in synth_obj:
            enriched["summon_cards"] = upd_sum
        enriched["hand"] = upd_hand
        return enriched

    adaptive_gate = (
        AdaptiveDecisionGate(max_skip_ticks=int(cfg.adaptive_gate_max_skip))
        if cfg.enable_adaptive_gate
        else None
    )
    milestone_tracker = (
        EpisodicMilestoneTracker() if cfg.enable_episodic_memory else None
    )
    prev_tick_sent_action = False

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
        if cur_bsec is not None and _cooldown_until_game_s:
            for cd_name in [
                nm
                for nm, until_s in _cooldown_until_game_s.items()
                if float(cur_bsec) + 1e-6 >= float(until_s)
            ]:
                _cooldown_until_game_s.pop(cd_name, None)

        # 自动解冻保护：任何模式下在决策循环顶层若连续多拍误入暂停态，
        # 主动点击一次解除暂停，避免卡死 PAUSE
        if auto_unpause_streak > 0 and state.get("paused") is True:
            _consecutive_paused_ticks += 1
            if _consecutive_paused_ticks >= int(auto_unpause_streak):
                _ensure_ctrl = getattr(channel, "_ensure_controller", None)
                if callable(_ensure_ctrl):
                    with contextlib.suppress(Exception):
                        _ctrl_obj = _ensure_ctrl()
                        if hasattr(_ctrl_obj, "toggle_pause"):
                            _ctrl_obj.toggle_pause()
                _consecutive_paused_ticks = 0
        else:
            _consecutive_paused_ticks = 0

        # 孤儿部署朝向弹窗自愈：若连续 2 拍画面挂着未关闭的红色「× 点击取消」按钮
        # （如 7-18 朝向白菱形卡死子弹时间），主动点击红块强制解除
        if sample.frame is not None:
            _red_cancel_xy: tuple[float, float] | None = None
            with contextlib.suppress(Exception):
                from ark_core.perception.tile_map import (  # noqa: PLC0415
                    detect_deploy_cancel_button_720p,
                )

                _red_cancel_xy = detect_deploy_cancel_button_720p(sample.frame)
            if _red_cancel_xy is not None:
                _orphan_cancel_btn_streak += 1
                if _orphan_cancel_btn_streak >= 2:
                    _ensure_ctrl = getattr(channel, "_ensure_controller", None)
                    if callable(_ensure_ctrl):
                        with contextlib.suppress(Exception):
                            _ctrl_obj = _ensure_ctrl()
                            if hasattr(_ctrl_obj, "tap_logical"):
                                _ctrl_obj.tap_logical(
                                    _red_cancel_xy[0], _red_cancel_xy[1]
                                )
                    _orphan_cancel_btn_streak = 0
                    prev_tick_sent_action = False
                    continue
            else:
                _orphan_cancel_btn_streak = 0

        # 永动机僵局早停保护（如 13-21 / MB-EX-8 满费对耗互打不死）：
        # kills 有效、cost >= 90、未暂停且连续 >= stalemate_timeout_s 无变化时早停
        _cur_kills_raw = state.get("kills")
        _cur_cost_raw = state.get("costs")
        if (
            stalemate_timeout_s > 0.0
            and state.get("paused") is not True
            and isinstance(_cur_kills_raw, int)
            and not isinstance(_cur_kills_raw, bool)
            and isinstance(_cur_cost_raw, (int, float))
            and float(_cur_cost_raw) >= 90.0
        ):
            _cur_st_sig = (
                int(_cur_kills_raw),
                int(cur_life) if isinstance(cur_life, int) else None,
            )
            _now_st_wall = float(clock())
            if _stalemate_last_sig != _cur_st_sig or _stalemate_since_wall is None:
                _stalemate_last_sig = _cur_st_sig
                _stalemate_since_wall = _now_st_wall
            elif (_now_st_wall - _stalemate_since_wall) >= float(stalemate_timeout_s):
                stats.terminal_cause = "battle_stalemate_timeout"
                break
        else:
            _stalemate_since_wall = None

        # 待核验部署机制（Pending Deploy Verification）：
        # 优先使用纯视觉手牌离场核验（抗 DP OCR 噪声与误撤回），
        # 若恰逢部署淡入淡出过渡模糊帧（costs>max_dp 或 life 瞬时丢失）先延迟 1 拍再审，
        # 无视觉手牌识别器时回退 DP 扣费判据。
        if pending_deploy is not None:
            _cur_c_raw = state.get("costs")
            _cur_c_chk = (
                float(_cur_c_raw)
                if isinstance(_cur_c_raw, numbers.Real)
                and not isinstance(_cur_c_raw, bool)
                else None
            )
            _hud_max_dp = float(meta_max_dp) if meta_max_dp is not None else 99.0
            _is_fade_frame = (
                (_cur_c_chk is None and cur_life is None)
                or (_cur_c_chk is not None and _cur_c_chk > _hud_max_dp + 0.5)
                or (
                    cur_life is None
                    and bool(pending_deploy.get("had_valid_life", False))
                )
            )
            if _is_fade_frame and int(pending_deploy.get("_fade_deferred", 0)) < 1:
                pending_deploy["_fade_deferred"] = (
                    int(pending_deploy.get("_fade_deferred", 0)) + 1
                )
            else:
                _ghost_act = pending_deploy["action"]
                _ghost_nm = str(_ghost_act.get("name") or "")
                _ghost_type = str(_ghost_act.get("type") or "")
                _ghost_v9 = str(_ghost_act.get("v9_kind") or "").strip().lower()
                _is_regular_op_dep = (
                    _ghost_type == "Deploy"
                    and _ghost_nm in squad_names
                    and _ghost_v9
                    not in ("token", "stage_token", "summon", "stage_device")
                )
                _prev_c_raw = pending_deploy.get("prev_costs")
                _prev_c_chk = (
                    float(_prev_c_raw)
                    if isinstance(_prev_c_raw, numbers.Real)
                    and not isinstance(_prev_c_raw, bool)
                    else None
                )
                _exp_c_raw = pending_deploy.get("expected_cost")
                _exp_c_chk = (
                    float(_exp_c_raw)
                    if isinstance(_exp_c_raw, numbers.Real)
                    and not isinstance(_exp_c_raw, bool)
                    else None
                )
                _dp_cap = float(_hud_max_dp) if _hud_max_dp is not None else 99.0
                _cost_dropped_ok = (
                    _prev_c_chk is not None
                    and _cur_c_chk is not None
                    and 0.0 <= _prev_c_chk <= _dp_cap
                    and 0.0 <= _cur_c_chk <= _dp_cap
                    and _exp_c_chk is not None
                    and _exp_c_chk >= 4.0
                    and (_prev_c_chk - _cur_c_chk) >= max(2.0, _exp_c_chk - 4.0)
                    and not _is_unspent_ghost_deploy(
                        pending_deploy,
                        state,
                        cfg.deploy_dp_margin,
                        cost_overrides=cost_by_name,
                        max_dp=_hud_max_dp,
                        disable_natural_cost_regen=meta_disable_regen,
                        cost_regen_scale=meta_regen_scale,
                    )
                )
                _should_revert = False
                _visual_decided = False
                if (
                    _is_regular_op_dep
                    and hand_bar_recognizer is not None
                    and sample.frame is not None
                    and hasattr(hand_bar_recognizer, "verify_operator_left_hand")
                ):
                    _cur_dep_set = set(_deployed_since_game_s.keys())
                    _left_ok, _v_det = hand_bar_recognizer.verify_operator_left_hand(
                        sample.frame,
                        _ghost_nm,
                        _hand_roster_entries,
                        pre_snapshot=pending_deploy.get("pre_hand_snap"),
                        deployed_names=_cur_dep_set,
                        cost_dropped_verified=(True if _cost_dropped_ok else None),
                    )
                    _visual_decided = True
                    _should_revert = not bool(_left_ok)
                if not _visual_decided and cfg.verify_deploy_dp:
                    _should_revert = _is_unspent_ghost_deploy(
                        pending_deploy,
                        state,
                        cfg.deploy_dp_margin,
                        cost_overrides=cost_by_name,
                        max_dp=_hud_max_dp,
                        disable_natural_cost_regen=meta_disable_regen,
                        cost_regen_scale=meta_regen_scale,
                    )
                _notify_fn = getattr(policy, "notify_action_result", None)
                if _should_revert:
                    _remove_last_identity(history, _ghost_act)
                    _remove_last_identity(stats.model_actions, _ghost_act)
                    if _ghost_nm:
                        _deployed_since_game_s.pop(_ghost_nm, None)
                        _defeat_empty_streak.pop(_ghost_nm, None)
                        _recent_low_hp_seen.pop(_ghost_nm, None)
                        if deploy_abort_backoff_ticks > 0:
                            _deploy_backoff_until_tick[_ghost_nm] = (
                                stats.ticks + int(deploy_abort_backoff_ticks)
                            )
                    stats.actions_sent = max(0, stats.actions_sent - 1)
                    stats.actions_lost += 1
                    stats.unverified_deploys_reverted += 1
                    if eff_cooldown_gate is not None:
                        eff_cooldown_gate.clear_action_record(_ghost_act)
                    if pending_exec_record is not None:
                        _pre_rem_sl = pending_deploy.get("pre_remaining_slots")
                        _is_v_slot = bool(pending_exec_record.get("is_virtual_slot"))
                        _blk_flag = bool(
                            pending_exec_record.get("blocked_by_cost_or_limit")
                            or (
                                _prev_c_chk is not None
                                and _exp_c_chk is not None
                                and _prev_c_chk + 1e-6 < _exp_c_chk
                            )
                            or (
                                isinstance(_pre_rem_sl, int)
                                and _pre_rem_sl <= 0
                                and not _is_v_slot
                            )
                        )
                        pending_exec_record["success"] = False
                        pending_exec_record["reverted_ghost_deploy"] = True
                        pending_exec_record["post_action_costs"] = _cur_c_chk
                        pending_exec_record["blocked_by_cost_or_limit"] = _blk_flag
                        pending_exec_record["diamond_detect_reason"] = (
                            "cost_or_block_changed"
                            if _blk_flag
                            else "unspent_ghost_deploy"
                        )
                        if on_action_execution is not None:
                            with contextlib.suppress(Exception):
                                on_action_execution(dict(pending_exec_record))
                    if callable(_notify_fn):
                        with contextlib.suppress(Exception):
                            _notify_fn(False)
                else:
                    if pending_exec_record is not None:
                        pending_exec_record["success"] = True
                        pending_exec_record["post_action_costs"] = _cur_c_chk
                        if on_action_execution is not None:
                            with contextlib.suppress(Exception):
                                on_action_execution(dict(pending_exec_record))
                    if eff_cooldown_gate is not None:
                        eff_cooldown_gate.record_action_executed(_ghost_act)
                    if callable(_notify_fn):
                        with contextlib.suppress(Exception):
                            _notify_fn(True)
                pending_deploy = None
                pending_exec_record = None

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

        entity_ready_map: dict[str, bool | None] | None = None
        coarse_grid_obs: dict[str, Any] | None = None
        ally_hp_obs: dict[str, dict[str, Any]] | None = None
        if sample.frame is not None and v9_det is not None:
            det_ent_fn = getattr(v9_det, "detect_v9_entities", None)
            if callable(det_ent_fn):
                v9_ents = [
                    *(base_synth.get("stage_devices") or ()),
                    *(base_synth.get("deployed_summons") or ()),
                ]
                if v9_ents:
                    entity_ready_map = det_ent_fn(sample.frame, v9_ents)
            det_tac_fn = getattr(v9_det, "detect_tactical_perception", None)
            if callable(det_tac_fn):
                tac_res = det_tac_fn(
                    sample.frame,
                    base_synth.get("deployed") or [],
                    camera_shift=state.get("camera_shift"),
                )
                if isinstance(tac_res, dict):
                    if isinstance(tac_res.get("coarse_visual_grid"), dict):
                        coarse_grid_obs = tac_res["coarse_visual_grid"]
                    if isinstance(tac_res.get("ally_status_by_name"), dict):
                        ally_hp_obs = tac_res["ally_status_by_name"]

        # 纯视觉在场干员阵亡离场检测：连续多拍退回空地板且无友军血条/技能就绪图标时，
        # 自动从在场台账移除、释放 remaining_slots 并启动再部署冷却计时！
        if ally_hp_obs and base_synth["deployed"]:
            defeated_now: list[str] = []
            now_g_sec = float(cur_bsec) if cur_bsec is not None else 0.0
            for dep_item in base_synth["deployed"]:
                d_nm = str(dep_item.get("name") or "")
                if not d_nm or d_nm not in ally_hp_obs:
                    continue
                vis_info = ally_hp_obs[d_nm]
                if not isinstance(vis_info, dict):
                    continue
                hp_c_now = vis_info.get("hp_ratio_coarse")
                min_hp_s = vis_info.get("min_hp_seen")
                if (
                    isinstance(hp_c_now, numbers.Real) and 0.0 < float(hp_c_now) <= 0.40
                ) or (isinstance(min_hp_s, numbers.Real) and float(min_hp_s) <= 0.40):
                    _recent_low_hp_seen[d_nm] = True

                sk_is_ready = bool(
                    skill_ready_map is not None and skill_ready_map.get(d_nm) is True
                )
                is_empty_floor = bool(
                    vis_info.get("empty_floor_detected")
                    and not vis_info.get("bar_visible")
                    and not sk_is_ready
                )
                if is_empty_floor:
                    _defeat_empty_streak[d_nm] = _defeat_empty_streak.get(d_nm, 0) + 1
                else:
                    _defeat_empty_streak[d_nm] = 0

                dep_since = _deployed_since_game_s.get(d_nm, 0.0)
                on_field_s = max(0.0, now_g_sec - float(dep_since))
                need_streak = 4 if _recent_low_hp_seen.get(d_nm, False) else 6
                if (
                    on_field_s >= 4.0
                    and _defeat_empty_streak.get(d_nm, 0) >= need_streak
                ):
                    defeated_now.append(d_nm)

            if defeated_now:
                for dead_nm in defeated_now:
                    history.append(
                        {
                            "type": "Retreat",
                            "name": dead_nm,
                            "reason": "visual_defeated",
                        }
                    )
                    _cooldown_until_game_s[dead_nm] = now_g_sec + _respawn_duration_for(
                        dead_nm
                    )
                    _deployed_since_game_s.pop(dead_nm, None)
                    _defeat_empty_streak.pop(dead_nm, None)
                    _recent_low_hp_seen.pop(dead_nm, None)
                    ally_hp_obs.pop(dead_nm, None)
                    if skill_ready_map is not None:
                        skill_ready_map.pop(dead_nm, None)
                base_synth = _build_synth(
                    state, history, bsec=cur_bsec, life_v=cur_life, sk_ready=None
                )

        synth_state = (
            _build_synth(
                state,
                history,
                bsec=cur_bsec,
                life_v=cur_life,
                sk_ready=skill_ready_map,
                entity_sk_ready=entity_ready_map,
                coarse_vis_grid=coarse_grid_obs,
                ally_vis_status=ally_hp_obs,
            )
            if (
                skill_ready_map is not None
                or entity_ready_map is not None
                or coarse_grid_obs is not None
                or ally_hp_obs is not None
            )
            else base_synth
        )
        synth_state = _apply_v9_hand_perception(sample.frame, synth_state, cur_bsec)

        # 纯视觉手牌身份与冷却/槽位像素对齐
        # （杜绝静态盲猜槽位导致抓错卡、抓冷却卡、被鸟笼顶偏）
        _last_hand_bar_snap = None
        if (
            hand_bar_recognizer is not None
            and sample.frame is not None
            and hasattr(hand_bar_recognizer, "recognize_hand")
        ):
            _dep_now_set = {
                str(d.get("name") or "")
                for d in (synth_state.get("deployed") or ())
                if isinstance(d, dict) and d.get("name")
            }
            _stage_toks_now = synth_state.get("stage_tokens")
            _max_extra_toks = (
                max(2, len(_stage_toks_now) + 1)
                if isinstance(_stage_toks_now, list) and _stage_toks_now
                else 2
            )
            try:
                _hb_snap = hand_bar_recognizer.recognize_hand(
                    sample.frame,
                    _hand_roster_entries,
                    deployed_names=_dep_now_set,
                    max_extra_tokens=_max_extra_toks,
                )
            except TypeError:
                _hb_snap = hand_bar_recognizer.recognize_hand(
                    sample.frame,
                    _hand_roster_entries,
                    deployed_names=_dep_now_set,
                )
            _last_hand_bar_snap = _hb_snap
            _orig_hand = synth_state.get("hand") or []
            _rem_expected_cnt = sum(
                1
                for _r_it in _hand_roster_entries
                if str(_r_it.get("name") or "") not in _dep_now_set
            )
            _true_overflow = (
                _hb_snap.total_visible_cards >= 12
                and len(_hb_snap.operator_names_r2l) < _rem_expected_cnt
            )
            _patched_hand: list[dict[str, Any]] = []
            for _h_item in _orig_hand:
                if not isinstance(_h_item, dict):
                    _patched_hand.append(_h_item)
                    continue
                _hc = dict(_h_item)
                _h_nm = str(_hc.get("name") or "")
                _vis_sl = _hb_snap.by_name.get(_h_nm) if _h_nm else None
                if _vis_sl is not None and not _vis_sl.is_token:
                    _hc["rect"] = _vis_sl.to_rect_720p()
                    _hc["slot_index"] = int(_vis_sl.slot_index)
                    _hc["total_visible_cards"] = int(_vis_sl.total_visible_cards)
                    _hc["visual_match_conf"] = float(_vis_sl.match_confidence)
                    if _vis_sl.is_cooling:
                        _hc["cooling"] = True
                        _hc["available"] = False
                elif _true_overflow and _h_nm and _h_nm not in _dep_now_set:
                    # 确认 13+ 卡溢出到左侧屏外：清旧 rect 并标屏外槽位，防误抓邻卡
                    _hc.pop("rect", None)
                    _hc["slot_index"] = int(_hb_snap.total_visible_cards)
                    _hc["total_visible_cards"] = int(_hb_snap.total_visible_cards) + 1
                if _h_nm and stats.ticks < _deploy_backoff_until_tick.get(_h_nm, -1):
                    _hc["available"] = False
                    _hc["deploy_backoff"] = True
                _patched_hand.append(_hc)
            synth_state = dict(synth_state)
            synth_state["hand"] = _patched_hand
            # 若视觉检出任意位置 token 卡（最右侧高费装置或最左侧低费召唤物如鸟笼），
            # 同步更新对应 stage_tokens 真实 rect 与冷却态
            if (
                _hb_snap.token_slot_indices
                and _hb_snap.slots
                and isinstance(synth_state.get("stage_tokens"), list)
                and synth_state["stage_tokens"]
            ):
                _st_list = [
                    dict(x) if isinstance(x, dict) else x
                    for x in synth_state["stage_tokens"]
                ]
                _tok_indices = list(_hb_snap.token_slot_indices)
                # 优先将 slot 0（最右高费装置）对应首项，其余按槽位升序顺序对应
                for _ti, _s_idx in enumerate(_tok_indices):
                    if _ti >= len(_st_list):
                        break
                    if 0 <= _s_idx < len(_hb_snap.slots) and isinstance(
                        _st_list[_ti], dict
                    ):
                        _tok_sl = _hb_snap.slots[_s_idx]
                        _st_list[_ti]["rect"] = _tok_sl.to_rect_720p()
                        _st_list[_ti]["slot_index"] = int(_s_idx)
                        if _tok_sl.is_cooling:
                            _st_list[_ti]["cooling"] = True
                            _st_list[_ti]["available"] = False
                synth_state["stage_tokens"] = _st_list
        elif _deploy_backoff_until_tick:
            _orig_hand_bo = synth_state.get("hand") or []
            _patched_bo: list[dict[str, Any]] = []
            _bo_changed = False
            for _h_item in _orig_hand_bo:
                if isinstance(_h_item, dict):
                    _h_nm = str(_h_item.get("name") or "")
                    _in_bo = _h_nm and (
                        stats.ticks < _deploy_backoff_until_tick.get(_h_nm, -1)
                    )
                    if _in_bo:
                        _hc = dict(_h_item)
                        _hc["available"] = False
                        _hc["deploy_backoff"] = True
                        _patched_bo.append(_hc)
                        _bo_changed = True
                        continue
                _patched_bo.append(_h_item)
            if _bo_changed:
                synth_state = dict(synth_state)
                synth_state["hand"] = _patched_bo
        prev_in_2x = bool(synth_state.get("in_speedup", False))
        _active_blocked_tiles = (
            [
                [c, r]
                for (c, r), exp_tk in sorted(_blocked_tile_cooldown_until_tick.items())
                if stats.ticks < exp_tk
            ]
            if _blocked_tile_cooldown_until_tick
            else []
        )
        _offscreen_list = (
            [[c, r] for (c, r) in sorted(_offscreen_tiles)] if _offscreen_tiles else []
        )
        if _offscreen_list or _active_blocked_tiles:
            synth_state = dict(synth_state)
            if _offscreen_list:
                synth_state["offscreen_tiles"] = _offscreen_list
            if _active_blocked_tiles:
                synth_state["blocked_tiles"] = _active_blocked_tiles
        if milestone_tracker is not None:
            synth_state = dict(synth_state)
            synth_state["dual_timescale_memory"] = milestone_tracker.observe_tick(
                synth_state, tick=stats.ticks
            )

        if eff_cooldown_gate is not None and synth_state.get("hand"):
            _cd_scale = (
                float(getattr(cfg, "speedup_cooldown_scale", 0.5))
                if bool(synth_state.get("in_speedup", False))
                else 1.0
            )
            _hand_items = list(synth_state["hand"])
            _base_hand_mask = [
                bool(isinstance(h, dict) and h.get("available", True))
                for h in _hand_items
            ]
            _masked_hand = eff_cooldown_gate.apply_cooldown_mask(
                _hand_items,
                _base_hand_mask,
                action_type="Deploy",
                slot_key_fn=lambda h: (
                    h.get("slot_key")
                    or h.get("card_key")
                    or h.get("id")
                    or h.get("name")
                    or h.get("slot_index")
                )
                if isinstance(h, dict)
                else h,
                is_virtual_slot_fn=lambda _h: False,
                speedup_scale=_cd_scale,
            )
            _cd_patched_hand: list[Any] = []
            _any_cd_masked = False
            for _h_raw, _base_ok, _cd_ok in zip(
                _hand_items, _base_hand_mask, _masked_hand, strict=True
            ):
                if isinstance(_h_raw, dict) and _base_ok and not _cd_ok:
                    _hc_cd = dict(_h_raw)
                    _hc_cd["available"] = False
                    _hc_cd["action_cooldown_suppressed"] = True
                    _cd_patched_hand.append(_hc_cd)
                    _any_cd_masked = True
                else:
                    _cd_patched_hand.append(_h_raw)
            if _any_cd_masked:
                synth_state = dict(synth_state)
                synth_state["hand"] = _cd_patched_hand

        if adaptive_gate is not None:
            should_invoke, _gate_reason = adaptive_gate.should_invoke_policy(
                synth_state, prev_action_sent=prev_tick_sent_action
            )
            if not should_invoke:
                stats.adaptive_gate_skips += 1
                prev_tick_sent_action = False
                continue

        raw_action = policy.decide(
            synth_state,
            list(history),
            t=stats.ticks,
        )
        if not raw_action:
            prev_tick_sent_action = False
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
                    entity_sk_ready=entity_ready_map,
                    coarse_vis_grid=coarse_grid_obs,
                    ally_vis_status=ally_hp_obs,
                )
                next_synth = _apply_v9_hand_perception(
                    sample.frame, next_synth, cur_bsec
                )
                if _offscreen_list or _active_blocked_tiles:
                    next_synth = dict(next_synth)
                    if _offscreen_list:
                        next_synth["offscreen_tiles"] = _offscreen_list
                    if _active_blocked_tiles:
                        next_synth["blocked_tiles"] = _active_blocked_tiles
                if (
                    isinstance(state.get("hud_speed_2x"), bool)
                    and "in_speedup" not in state
                ):
                    next_synth = dict(next_synth)
                    next_synth["in_speedup"] = not bool(
                        synth_state.get("in_speedup", False)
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
                        and str(follow_act.get("type") or "")
                        in ("Deploy", "DeployToken", "DeploySummon")
                    ):
                        # 开局首名干员尚未下场且当前 1X：先部署再同链开 2X，零抢拍空窗
                        batch = [follow_act, speed_act]
                    else:
                        batch = [speed_act, follow_act]
        else:
            prepared = attach_deployed_location(raw_action, synth_state)
            if prepared is None:
                stats.actions_lost += 1
                _raw_type = str(raw_action.get("type") or "")
                if _raw_type in (
                    "Deploy",
                    "DeployToken",
                    "DeploySummon",
                    *_RETREAT_ACTION_TYPES,
                ):
                    _pre_c_rej = _opt_real_cost(state.get("costs"))
                    _rem_sl_rej = _valid_int_val(synth_state.get("remaining_slots"))
                    _exp_c_rej = _resolve_expected_cost(raw_action, synth_state)
                    _emit_exec_record(
                        _build_exec_record(
                            raw_action,
                            tick_idx=stats.ticks,
                            t_ms=state.get("t_ms"),
                            success=False,
                            pre_costs=_pre_c_rej,
                            post_costs=_pre_c_rej,
                            blocked_by_cost_or_limit=False,
                            diamond_detect_reason="blind_action_rejected",
                            touch_dispatched=False,
                            touch_error=None,
                            action_cooldown_suppressed=False,
                            expected_cost=_exp_c_rej,
                            remaining_slots=_rem_sl_rej,
                        )
                    )
                continue
            batch = [prepared]

        # 屏外格永久屏蔽 / 动态封锁格冷却跳过 / 暖机自动技能防狂点退避 / 执行层冷却节流
        _pre_batch_costs = _opt_real_cost(state.get("costs"))
        _pre_batch_rem_slots = _valid_int_val(synth_state.get("remaining_slots"))
        _eff_cd_scale = (
            float(getattr(cfg, "speedup_cooldown_scale", 0.5))
            if bool(synth_state.get("in_speedup", False))
            else 1.0
        )
        _filtered_batch: list[dict[str, Any]] = []
        for _cand_act in batch:
            _cand_type = str(_cand_act.get("type") or "")
            if _cand_type in ("Deploy", "DeployToken", "DeploySummon"):
                _loc_raw = _cand_act.get("location")
                if isinstance(_loc_raw, (list, tuple)) and len(_loc_raw) >= 2:
                    _tile_key = (int(_loc_raw[0]), int(_loc_raw[1]))
                    if _tile_key in _offscreen_tiles:
                        _emit_exec_record(
                            _build_exec_record(
                                _cand_act,
                                tick_idx=stats.ticks,
                                t_ms=state.get("t_ms"),
                                success=False,
                                pre_costs=_pre_batch_costs,
                                post_costs=_pre_batch_costs,
                                blocked_by_cost_or_limit=False,
                                diamond_detect_reason="offscreen_tile_rejected",
                                touch_dispatched=False,
                                touch_error=None,
                                action_cooldown_suppressed=False,
                                expected_cost=_resolve_expected_cost(
                                    _cand_act, synth_state
                                ),
                                remaining_slots=_pre_batch_rem_slots,
                            )
                        )
                        continue
                    if stats.ticks < _blocked_tile_cooldown_until_tick.get(
                        _tile_key, -1
                    ):
                        _emit_exec_record(
                            _build_exec_record(
                                _cand_act,
                                tick_idx=stats.ticks,
                                t_ms=state.get("t_ms"),
                                success=False,
                                pre_costs=_pre_batch_costs,
                                post_costs=_pre_batch_costs,
                                blocked_by_cost_or_limit=False,
                                diamond_detect_reason="blocked_tile_cooldown",
                                touch_dispatched=False,
                                touch_error=None,
                                action_cooldown_suppressed=False,
                                expected_cost=_resolve_expected_cost(
                                    _cand_act, synth_state
                                ),
                                remaining_slots=_pre_batch_rem_slots,
                            )
                        )
                        continue
                if (
                    eff_cooldown_gate is not None
                    and eff_cooldown_gate.is_action_suppressed(
                        _cand_act, speedup_scale=_eff_cd_scale
                    )
                ):
                    stats.cooldown_suppressed += 1
                    _emit_exec_record(
                        _build_exec_record(
                            _cand_act,
                            tick_idx=stats.ticks,
                            t_ms=state.get("t_ms"),
                            success=False,
                            pre_costs=_pre_batch_costs,
                            post_costs=_pre_batch_costs,
                            blocked_by_cost_or_limit=False,
                            diamond_detect_reason="action_cooldown_suppressed",
                            touch_dispatched=False,
                            touch_error=None,
                            action_cooldown_suppressed=True,
                            expected_cost=_resolve_expected_cost(
                                _cand_act, synth_state
                            ),
                            remaining_slots=_pre_batch_rem_slots,
                        )
                    )
                    continue
            elif _cand_type in _RETREAT_ACTION_TYPES:
                if (
                    eff_cooldown_gate is not None
                    and eff_cooldown_gate.is_action_suppressed(
                        _cand_act, speedup_scale=_eff_cd_scale
                    )
                ):
                    stats.cooldown_suppressed += 1
                    _emit_exec_record(
                        _build_exec_record(
                            _cand_act,
                            tick_idx=stats.ticks,
                            t_ms=state.get("t_ms"),
                            success=False,
                            pre_costs=_pre_batch_costs,
                            post_costs=_pre_batch_costs,
                            blocked_by_cost_or_limit=False,
                            diamond_detect_reason="action_cooldown_suppressed",
                            touch_dispatched=False,
                            touch_error=None,
                            action_cooldown_suppressed=True,
                            remaining_slots=_pre_batch_rem_slots,
                        )
                    )
                    continue
            elif _cand_type in _SKILL_ACTION_TYPES:
                _sk_key = str(_cand_act.get("name") or _cand_act.get("id") or "")
                if _sk_key and stats.ticks < _skill_cooldown_until_tick.get(
                    _sk_key, -1
                ):
                    continue
            _filtered_batch.append(_cand_act)
        if not _filtered_batch:
            prev_tick_sent_action = False
            continue
        batch = _filtered_batch

        update_ctx = getattr(channel, "update_context", None)
        if callable(update_ctx):
            update_ctx(synth_state, list(history))

        if not channel.push_actions(batch):
            # 动作链被拒/回收超时（如 Deploy 拖拽中止、屏外格拦截或动态封锁格）：
            # 计入丢失、不入台账，并按原因精准施加屏外屏蔽 / 封锁格分级冷却 / 干员短退避
            _rej_reason = getattr(channel, "last_deploy_reject_reason", None)
            _rej_tile = getattr(channel, "last_deploy_reject_tile", None)
            _ch_last_exec = getattr(channel, "last_action_execution", None)
            if _rej_reason == "offscreen_tile_rejected" and isinstance(
                _rej_tile, tuple
            ):
                _offscreen_tiles.add((int(_rej_tile[0]), int(_rej_tile[1])))
            elif (
                _rej_reason == "missing_aborted"
                and isinstance(_rej_tile, tuple)
                and blocked_tile_cooldown_ticks > 0
            ):
                _tk = (int(_rej_tile[0]), int(_rej_tile[1]))
                _fc = _blocked_tile_fail_counts.get(_tk, 0) + 1
                _blocked_tile_fail_counts[_tk] = _fc
                _cd_span = (
                    int(blocked_tile_cooldown_ticks)
                    if _fc == 1
                    else (
                        int(blocked_tile_cooldown_ticks) * 2 + 5
                        if _fc == 2
                        else int(blocked_tile_cooldown_ticks) * 4 + 10
                    )
                )
                _blocked_tile_cooldown_until_tick[_tk] = stats.ticks + _cd_span
            if deploy_abort_backoff_ticks > 0:
                for _fail_act in batch:
                    if str(_fail_act.get("type") or "") == "Deploy":
                        _fnm = str(_fail_act.get("name") or "")
                        if _fnm:
                            _deploy_backoff_until_tick[_fnm] = (
                                stats.ticks + int(deploy_abort_backoff_ticks)
                            )
            for _fail_act in batch:
                _fa_type = str(_fail_act.get("type") or "")
                if _fa_type in (
                    "Deploy",
                    "DeployToken",
                    "DeploySummon",
                    *_RETREAT_ACTION_TYPES,
                ):
                    _, _, _, _fa_virt = extract_action_cooldown_key(_fail_act)
                    _fa_exp_c = _resolve_expected_cost(_fail_act, synth_state)
                    _fa_slot_c = _valid_int_val(_fail_act.get("slot_cost"))
                    if _fa_slot_c is None:
                        _fa_slot_c = 0 if _fa_virt else 1
                    _fa_cost_blk = (
                        _fa_type in ("Deploy", "DeployToken", "DeploySummon")
                        and _pre_batch_costs is not None
                        and _fa_exp_c is not None
                        and _pre_batch_costs + 1e-6 < _fa_exp_c
                    )
                    _fa_lim_blk = (
                        _fa_type in ("Deploy", "DeployToken", "DeploySummon")
                        and _fa_slot_c >= 1
                        and _pre_batch_rem_slots is not None
                        and _pre_batch_rem_slots <= 0
                    )
                    _fa_blk = bool(_fa_cost_blk or _fa_lim_blk)
                    if isinstance(_ch_last_exec, dict) and str(
                        _ch_last_exec.get("action_type") or ""
                    ) == _fa_type:
                        _fa_touch_disp = bool(
                            _ch_last_exec.get("touch_dispatched", False)
                        )
                        _fa_touch_err = _ch_last_exec.get("touch_error")
                        _fa_diamond = _ch_last_exec.get("diamond_detect_reason")
                        _fa_blk = bool(
                            _fa_blk
                            or _ch_last_exec.get("blocked_by_cost_or_limit", False)
                        )
                        _fa_cd_sup = bool(
                            _ch_last_exec.get("action_cooldown_suppressed", False)
                        )
                    else:
                        _fa_touch_disp = _rej_reason != "offscreen_tile_rejected"
                        _fa_touch_err = None
                        _fa_cd_sup = _rej_reason == "action_cooldown_suppressed"
                        if _rej_reason == "missing_aborted" and _fa_blk:
                            _fa_diamond = "cost_or_block_changed"
                        else:
                            _fa_diamond = (
                                str(_rej_reason) if _rej_reason else "channel_rejected"
                            )
                    if _fa_cd_sup:
                        stats.cooldown_suppressed += 1
                    _emit_exec_record(
                        _build_exec_record(
                            _fail_act,
                            tick_idx=stats.ticks,
                            t_ms=state.get("t_ms"),
                            success=False,
                            pre_costs=_pre_batch_costs,
                            post_costs=_pre_batch_costs,
                            blocked_by_cost_or_limit=_fa_blk,
                            diamond_detect_reason=_fa_diamond,
                            touch_dispatched=_fa_touch_disp,
                            touch_error=_fa_touch_err,
                            action_cooldown_suppressed=_fa_cd_sup,
                            expected_cost=_fa_exp_c,
                            remaining_slots=_pre_batch_rem_slots,
                        )
                    )
            stats.actions_lost += len(batch)
            _notify_fail_fn = getattr(policy, "notify_action_result", None)
            if callable(_notify_fail_fn):
                with contextlib.suppress(Exception):
                    _notify_fail_fn(False)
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
            if milestone_tracker is not None:
                milestone_tracker.record_action(act, synth_state, tick=stats.ticks)
            atype = str(act.get("type") or "")
            if atype == "SpeedUp":
                prev_in_2x = not prev_in_2x
            elif atype in _SKILL_ACTION_TYPES:
                _sk_nm = str(act.get("name") or act.get("id") or "")
                if _sk_nm and skill_repeat_window_ticks > 0:
                    _prev_sk_t = _skill_last_sent_tick.get(_sk_nm)
                    if (
                        _prev_sk_t is not None
                        and (stats.ticks - _prev_sk_t) <= int(skill_repeat_window_ticks)
                    ):
                        _rep = _skill_repeat_streak.get(_sk_nm, 1) + 1
                        _skill_repeat_streak[_sk_nm] = _rep
                        _sk_cd = 15 if _rep == 2 else (40 if _rep == 3 else 80)
                        _skill_cooldown_until_tick[_sk_nm] = stats.ticks + _sk_cd
                    else:
                        _skill_repeat_streak[_sk_nm] = 1
                    _skill_last_sent_tick[_sk_nm] = stats.ticks
                for det_target in (skill_ready_detector, v9_det):
                    if det_target is None:
                        continue
                    mark_fn = getattr(det_target, "mark_triggered", None)
                    if callable(mark_fn):
                        act_n = str(act.get("name") or act.get("id") or "")
                        if act_n:
                            mark_fn(act_n)
                        rc_sk = _parse_action_grid_rc(act)
                        if rc_sk is not None and det_target is v9_det:
                            mark_coord_fn = getattr(
                                det_target, "mark_entity_triggered", None
                            )
                            if callable(mark_coord_fn):
                                mark_coord_fn(f"@{rc_sk[0]},{rc_sk[1]}")
                    if det_target is v9_det:
                        break
            elif atype in _RETREAT_ACTION_TYPES:
                ret_name = str(act.get("name") or "")
                ret_v9 = str(act.get("v9_kind") or "").strip().lower()
                if (
                    atype == "Retreat"
                    and ret_name in squad_names
                    and ret_v9 not in ("token", "stage_token", "summon", "stage_device")
                ):
                    now_g_ret = float(cur_bsec) if cur_bsec is not None else 0.0
                    _cooldown_until_game_s[ret_name] = (
                        now_g_ret + _respawn_duration_for(ret_name)
                    )
                    _deployed_since_game_s.pop(ret_name, None)
                    _defeat_empty_streak.pop(ret_name, None)
                    _recent_low_hp_seen.pop(ret_name, None)
                    _skill_last_sent_tick.pop(ret_name, None)
                    _skill_repeat_streak.pop(ret_name, None)
                    _skill_cooldown_until_tick.pop(ret_name, None)
                if eff_cooldown_gate is not None:
                    eff_cooldown_gate.record_action_executed(act)
                _ch_ok_ret = getattr(channel, "last_action_execution", None)
                _ret_diamond = (
                    _ch_ok_ret.get("diamond_detect_reason")
                    if isinstance(_ch_ok_ret, dict)
                    and str(_ch_ok_ret.get("action_type") or "") == atype
                    else "retreat_confirmed"
                )
                _emit_exec_record(
                    _build_exec_record(
                        act,
                        tick_idx=stats.ticks,
                        t_ms=state.get("t_ms"),
                        success=True,
                        pre_costs=_pre_batch_costs,
                        post_costs=_pre_batch_costs,
                        blocked_by_cost_or_limit=False,
                        diamond_detect_reason=_ret_diamond,
                        touch_dispatched=True,
                        touch_error=None,
                        action_cooldown_suppressed=False,
                        remaining_slots=_pre_batch_rem_slots,
                    )
                )
            elif atype in ("Deploy", "DeployToken", "DeploySummon"):
                dep_name = str(act.get("name") or "")
                dep_v9 = str(act.get("v9_kind") or "").strip().lower()
                if (
                    atype == "Deploy"
                    and dep_name in squad_names
                    and dep_v9 not in ("token", "stage_token", "summon", "stage_device")
                ):
                    _cooldown_until_game_s.pop(dep_name, None)
                    _deployed_since_game_s[dep_name] = (
                        float(cur_bsec) if cur_bsec is not None else 0.0
                    )
                    _defeat_empty_streak[dep_name] = 0
                    _recent_low_hp_seen[dep_name] = False
                post_synth = _build_synth(
                    state,
                    history,
                    bsec=cur_bsec,
                    life_v=cur_life,
                    sk_ready=skill_ready_map,
                    entity_sk_ready=entity_ready_map,
                )
                prev_in_2x = bool(post_synth.get("in_speedup", False))
                pend: dict[str, Any] = {
                    "action": act,
                    "prev_costs": state.get("costs"),
                    "prev_t_ms": state.get("t_ms"),
                    "in_2x": bool(post_synth.get("in_speedup", False)),
                    "vanguard_dp_gain": pre_vanguard_gain,
                    "potential_cost_tolerance": pot_tol,
                    "disable_natural_cost_regen": meta_disable_regen,
                    "cost_regen_scale": meta_regen_scale,
                    "pre_remaining_slots": _pre_batch_rem_slots,
                }
                if cost_by_name is not None and dep_name in cost_by_name:
                    pend["expected_cost"] = cost_by_name[dep_name]
                elif isinstance(act.get("cost"), numbers.Real) and not isinstance(
                    act.get("cost"), bool
                ):
                    pend["expected_cost"] = float(act["cost"])
                else:
                    v_card = _find_matching_card(
                        [
                            *(synth_state.get("stage_tokens") or ()),
                            *(synth_state.get("summon_cards") or ()),
                        ],
                        act,
                    )
                    if (
                        v_card is not None
                        and isinstance(v_card.get("cost"), numbers.Real)
                        and not isinstance(v_card.get("cost"), bool)
                    ):
                        pend["expected_cost"] = float(v_card["cost"])
                if meta_max_dp is not None:
                    pend["max_dp"] = meta_max_dp
                pend["had_valid_life"] = cur_life is not None
                if _last_hand_bar_snap is not None:
                    pend["pre_hand_snap"] = _last_hand_bar_snap
                pending_deploy = pend

                _, _, _, _dep_is_virt = extract_action_cooldown_key(act)
                _dep_exp_cost = _opt_real_cost(pend.get("expected_cost"))
                _dep_slot_cost = _valid_int_val(act.get("slot_cost"))
                if _dep_slot_cost is None:
                    _dep_slot_cost = 0 if _dep_is_virt else 1
                _dep_cost_blk = (
                    _pre_batch_costs is not None
                    and _dep_exp_cost is not None
                    and _pre_batch_costs + 1e-6 < _dep_exp_cost
                )
                _dep_lim_blk = (
                    _dep_slot_cost >= 1
                    and _pre_batch_rem_slots is not None
                    and _pre_batch_rem_slots <= 0
                )
                _dep_pre_blk = bool(_dep_cost_blk or _dep_lim_blk)
                _ch_ok_dep = getattr(channel, "last_action_execution", None)
                _dep_diamond = (
                    _ch_ok_dep.get("diamond_detect_reason")
                    if isinstance(_ch_ok_dep, dict)
                    and str(_ch_ok_dep.get("action_type") or "") == atype
                    else "confirmed"
                )
                _dep_touch_disp = (
                    bool(_ch_ok_dep.get("touch_dispatched", True))
                    if isinstance(_ch_ok_dep, dict)
                    and str(_ch_ok_dep.get("action_type") or "") == atype
                    else True
                )
                _can_defer_verify = bool(
                    (
                        cfg.verify_deploy_dp
                        and _opt_real_cost(pend.get("prev_costs")) is not None
                        and isinstance(pend.get("prev_t_ms"), numbers.Integral)
                        and not isinstance(pend.get("prev_t_ms"), bool)
                    )
                    or (
                        hand_bar_recognizer is not None
                        and hasattr(hand_bar_recognizer, "verify_operator_left_hand")
                    )
                )
                if _can_defer_verify:
                    pending_exec_record = _emit_exec_record(
                        _build_exec_record(
                            act,
                            tick_idx=stats.ticks,
                            t_ms=state.get("t_ms"),
                            success=True,
                            pre_costs=_pre_batch_costs,
                            post_costs=None,
                            blocked_by_cost_or_limit=_dep_pre_blk,
                            diamond_detect_reason=_dep_diamond,
                            touch_dispatched=_dep_touch_disp,
                            touch_error=None,
                            action_cooldown_suppressed=False,
                            expected_cost=_dep_exp_cost,
                            remaining_slots=_pre_batch_rem_slots,
                        ),
                        defer_callback=True,
                    )
                else:
                    _est_post = (
                        max(0.0, _pre_batch_costs - _dep_exp_cost)
                        if (
                            _pre_batch_costs is not None
                            and _dep_exp_cost is not None
                            and not _dep_pre_blk
                        )
                        else None
                    )
                    if eff_cooldown_gate is not None and not _dep_pre_blk:
                        eff_cooldown_gate.record_action_executed(act)
                    _emit_exec_record(
                        _build_exec_record(
                            act,
                            tick_idx=stats.ticks,
                            t_ms=state.get("t_ms"),
                            success=not _dep_pre_blk,
                            pre_costs=_pre_batch_costs,
                            post_costs=_est_post,
                            blocked_by_cost_or_limit=_dep_pre_blk,
                            diamond_detect_reason=(
                                "cost_or_block_changed"
                                if _dep_pre_blk
                                else _dep_diamond
                            ),
                            touch_dispatched=_dep_touch_disp,
                            touch_error=None,
                            action_cooldown_suppressed=False,
                            expected_cost=_dep_exp_cost,
                            remaining_slots=_pre_batch_rem_slots,
                        )
                    )
                    pending_exec_record = None
        if pending_deploy is None:
            _notify_ok_fn = getattr(policy, "notify_action_result", None)
            if callable(_notify_ok_fn):
                with contextlib.suppress(Exception):
                    _notify_ok_fn(True)
        prev_tick_sent_action = True
    else:
        stats.terminal_cause = "stream_end"
    if pending_exec_record is not None and on_action_execution is not None:
        with contextlib.suppress(Exception):
            on_action_execution(dict(pending_exec_record))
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


def _ensure_pil_rgb_frame(frame: Any) -> Any:
    """将 numpy RGB 数组或 PIL 图像安全规整为 PIL RGB Image（按需惰性转换）。"""
    if hasattr(frame, "save") and hasattr(frame, "convert"):
        return frame
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"期望 3 通道图像，收到 shape={arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def pure_visual_tick_stream(
    *,
    screencap_fn: Callable[[], Any],
    t0_wall_ms: int | None = None,
    job_tag: str = "",
    stage_code: str = "",
    heartbeat_s: float = 0.15,
    hud_recognizer: Any | None = None,
    hud_tracker: Any | None = None,
    expected_total_kills: int | None = None,
    initial_life: int | None = None,
    observer: Any | None = None,
    lifecycle_check_interval_ticks: int = 16,
    sentry: Any | None = None,
    loss_event_mark: int = 0,
    on_event: Callable[[MaaEvent], None] | None = None,
    on_state: Callable[[dict[str, Any]], None] | None = None,
    on_lifecycle: Callable[[LifecycleObservation], None] | None = None,
    on_frame: Callable[[int, Any, dict[str, Any]], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    wall_ms_fn: Callable[[], int] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[TickSample]:
    """阶段 4 零 MAA 心跳纯视觉作战节拍流（战斗全程 0 次 SingleStep / MaaCore 调用）。

    - 每拍按 ``heartbeat_s`` 触发一次 ``screencap_fn()``；若上一拍推理+触控耗时已超过
      ``heartbeat_s``，则 **0ms 零等待**立即采集下一拍；
    - 通过 ``HudRecognizer`` + ``PureVisualHudTracker`` 提取滤波后的
      ``costs``、``kills``、``total_kills``、``life``、``in_battle``、
      ``paused``、``speed_2x``、``leak_detected``，构造与
      ``battle_decision_loop`` 100% 兼容的标准 ``state`` 字典；
    - 终局检测按需触发：当 ``hud_obs.in_battle`` 为 ``True`` 且费用可见时跳过
      昂贵的全套 FFT 结算星模板匹配；一旦脱离战斗态、连续 ``costs is None``
      或到达抽检拍，立即全速调用 ``observer.observe`` 精确产出
      ``terminal_result`` / ``stars`` / ``three_star_confirmed``；
    - 支持 ``on_frame(tick_idx, frame, state)`` 将内存现成帧交由采样落盘队列，
      避免后台竞争截屏。
    """
    if hud_recognizer is None or hud_tracker is None:
        from ark_core.perception.hud import (  # noqa: PLC0415
            HudRecognizer,
            PureVisualHudTracker,
        )

        if hud_recognizer is None:
            hud_recognizer = HudRecognizer()
        if hud_tracker is None:
            hud_tracker = PureVisualHudTracker(
                expected_total_kills=expected_total_kills,
                initial_life=initial_life,
            )

    reset_rec = getattr(hud_recognizer, "reset", None)
    if callable(reset_rec):
        reset_rec()

    now_wall_fn = (
        wall_ms_fn if wall_ms_fn is not None else (lambda: int(time.time() * 1000))
    )
    base_wall_ms = int(now_wall_fn()) if t0_wall_ms is None else int(t0_wall_ms)
    eff_hb_s = max(0.0, float(heartbeat_s))
    eff_lc_interval = max(0, int(lifecycle_check_interval_ticks))

    next_beat_at = 0.0
    tick_idx = 0
    was_active = False
    home_frames = 0
    missing_cost_streak = 0
    leak_detected_any = False

    while True:
        now_c = float(clock())
        if next_beat_at > 0.0 and now_c < next_beat_at:
            sleep_fn(next_beat_at - now_c)

        beat_started_at = float(clock())
        next_beat_at = beat_started_at + eff_hb_s
        tick_idx += 1

        try:
            frame = screencap_fn()
        except Exception as error:  # noqa: BLE001
            if on_event is not None:
                on_event(
                    MaaEvent(
                        int(now_wall_fn()),
                        0,
                        "PureVisualCaptureUnavailable",
                        {"error": f"{type(error).__name__}: {error}"},
                    )
                )
            yield TickSample(
                state=None,
                heartbeat_ok=False,
                leak_status="leaked" if leak_detected_any else "unknown",
                leak_detected=leak_detected_any,
            )
            continue

        if frame is None:
            yield TickSample(
                state=None,
                heartbeat_ok=False,
                leak_status="leaked" if leak_detected_any else "unknown",
                leak_detected=leak_detected_any,
            )
            continue

        t_ms = max(0, int(now_wall_fn()) - base_wall_ms)
        raw_hud = hud_recognizer.recognize(frame)
        hud_obs = hud_tracker.update(raw_hud, now_s=beat_started_at)

        if raw_hud.cost is None:
            missing_cost_streak += 1
        else:
            missing_cost_streak = 0

        if hud_obs.leak_detected:
            leak_detected_any = True
            if observer is not None and hasattr(observer, "leak_detected"):
                observer.leak_detected = True

        raw_details: dict[str, Any] = {
            "in_battle": bool(hud_obs.in_battle),
            "costs": hud_obs.cost,
            "kills": hud_obs.kills,
            "total_kills": hud_obs.total_kills,
            "life": hud_obs.life,
        }
        rec_state = battle_state_to_record(
            raw_details,
            t_ms,
            job_id=job_tag or None,
            stage_code=stage_code or None,
        )
        rec_state["in_battle"] = bool(hud_obs.in_battle)
        rec_state["costs"] = hud_obs.cost
        rec_state["kills"] = hud_obs.kills
        rec_state["total_kills"] = hud_obs.total_kills
        if hud_obs.life is not None:
            rec_state["life"] = int(hud_obs.life)
        rec_state["paused"] = bool(hud_obs.paused)
        rec_state["hud_speed_2x"] = hud_obs.speed_2x
        rec_state["leak_detected"] = bool(leak_detected_any)
        rec_state["raw_state"] = raw_details

        if on_state is not None and hud_obs.in_battle:
            on_state(rec_state)
        if on_frame is not None:
            on_frame(tick_idx, frame, rec_state)

        active: bool | None = bool(hud_obs.in_battle)
        result: str | None = None
        stars: int | None = None
        leak_status = "leaked" if leak_detected_any else "unknown"
        three_star_confirmed = False

        if hud_obs.in_battle:
            was_active = True
            home_frames = 0
            mark_ib = getattr(observer, "mark_in_battle", None)
            if callable(mark_ib):
                mark_ib()

        should_run_observer = observer is not None and (
            not hud_obs.in_battle
            or bool(hud_obs.settlement_detected)
            or missing_cost_streak >= 2
            or (eff_lc_interval > 0 and (tick_idx % eff_lc_interval == 0))
        )

        if should_run_observer:
            assert observer is not None
            try:
                pil_frame = _ensure_pil_rgb_frame(frame)
                observation = observer.observe(pil_frame)
            except Exception as error:  # noqa: BLE001
                if on_event is not None:
                    on_event(
                        MaaEvent(
                            int(now_wall_fn()),
                            0,
                            "LifecycleCaptureUnavailable",
                            {"error": f"{type(error).__name__}: {error}"},
                        )
                    )
                yield TickSample(
                    state=rec_state if hud_obs.in_battle else None,
                    heartbeat_ok=True,
                    battle_active=active,
                    leak_status=leak_status,
                    leak_detected=leak_detected_any,
                    frame=frame,
                    hud_life=hud_obs.life,
                    hud_cost=hud_obs.cost,
                )
                continue

            active = observation.active
            result = observation.result
            stars = observation.stars
            leak_detected_any = leak_detected_any or bool(observation.leak_detected)
            leak_status = (
                "leaked"
                if (leak_detected_any and observation.leak_status == "unknown")
                else observation.leak_status
            )
            three_star_confirmed = observation.three_star_confirmed
            was_active = was_active or observation.active
            home_frames = home_frames + 1 if observation.home and was_active else 0
            if result is None and home_frames >= 2:
                result = "unknown"
            if (
                sentry is not None
                and callable(getattr(sentry, "hits_since", None))
                and sentry.hits_since(loss_event_mark, BLOCKER_SETTLE_LOST)
            ):
                result = "lost"
                stars = 0
                leak_status = "defeat"
                three_star_confirmed = False
            if result == "win" and leak_detected_any:
                result = "lost"
                stars = 2 if stars is None or stars == 3 else stars
                leak_status = "leaked"
                three_star_confirmed = False
            if on_lifecycle is not None:
                on_lifecycle(observation)
        elif observer is None and not hud_obs.in_battle:
            # 零 MAA 模板目录的纯轻量结算/战败视觉判终兜底
            if hud_obs.settlement_detected:
                stars = hud_obs.stars
                if (
                    hud_obs.three_star_confirmed
                    and stars == 3
                    and not leak_detected_any
                ):
                    result = "win"
                    leak_status = "zero_leak"
                    three_star_confirmed = True
                elif stars in (1, 2) or (stars == 3 and leak_detected_any):
                    result = "lost"
                    stars = 2 if stars == 3 else stars
                    leak_status = "leaked"
                    three_star_confirmed = False
            else:
                with contextlib.suppress(Exception):
                    pil_chk = _ensure_pil_rgb_frame(frame)
                    if detect_blocker(
                        pil_chk
                    ) == BLOCKER_SETTLE_LOST and not is_mission_accomplished_banner(
                        pil_chk
                    ):
                        result = "lost"
                        stars = 0
                        leak_status = "defeat"
                        three_star_confirmed = False

        yield TickSample(
            state=rec_state,
            heartbeat_ok=True,
            battle_active=active,
            terminal_result=result,
            stars=stars,
            leak_status=leak_status,
            leak_detected=leak_detected_any,
            three_star_confirmed=three_star_confirmed,
            frame=frame,
            hud_life=hud_obs.life,
            hud_cost=hud_obs.cost,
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


DEFAULT_EXTERNAL_POLICY_FACTORY = "sim_bridge.policy_executor:StagePolicyExecutor"
"""外部统一策略执行器的默认逻辑模块入口（由运行环境 PYTHONPATH 解耦，零硬编码路径）。"""


def _resolve_policy_factory(
    factory: str | Callable[..., Any],
) -> Callable[..., Any]:
    """解析 `pkg.module:Attr` 或 `pkg.module.Attr` 为可调用对象。"""
    if callable(factory):
        return factory
    spec = str(factory).strip()
    if ":" in spec:
        mod_name, attr_name = spec.split(":", 1)
    elif "." in spec:
        mod_name, attr_name = spec.rsplit(".", 1)
    else:
        raise ValueError(f"无法解析策略执行器入口标识: {factory!r}")
    mod = importlib.import_module(mod_name.strip())
    target = getattr(mod, attr_name.strip(), None)
    if not callable(target):
        raise TypeError(f"策略入口不可调用: {factory!r}")
    return target


class PluggablePolicyAdapter:
    """将通用外部策略执行器（如 `StagePolicyExecutor`）适配为 `LoopPolicy` 协议。

    - 支持关卡开始时通过 `set_stage(stage_id, roster)` 绑定地图与编队；
    - 支持每局自动触发 `reset_episode()` 清空单局挂起计划与冷却台账；
    - 当 `use_battle_seconds=True` 时，向秒级策略传递精确 `battle_seconds`。
    """

    def __init__(
        self,
        executor: Any,
        *,
        stage_id: str | None = None,
        roster: list[dict[str, Any]] | None = None,
        use_battle_seconds: bool = True,
    ) -> None:
        if not callable(getattr(executor, "decide", None)):
            raise TypeError(f"外部策略对象缺少可调用的 decide 方法: {executor!r}")
        self.executor = executor
        self._use_battle_seconds = bool(use_battle_seconds)
        self._accepts_t_kw = True
        with contextlib.suppress(TypeError, ValueError):
            sig = inspect.signature(executor.decide)
            params = sig.parameters
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            self._accepts_t_kw = has_var_kw or ("t" in params)

        if stage_id is not None and roster is not None:
            self.set_stage(stage_id, roster)
        else:
            self.reset_episode()

    def set_stage(self, stage_id: str, roster: list[dict[str, Any]]) -> None:
        roster_copy = [dict(o) for o in roster]
        set_stage_fn = getattr(self.executor, "set_stage", None)
        if callable(set_stage_fn):
            set_stage_fn(stage_id, roster_copy)
        self.reset_episode()

    def reset_episode(self) -> None:
        reset_fn = getattr(self.executor, "reset_episode", None)
        if callable(reset_fn):
            reset_fn()

    def decide(
        self,
        battle_state: dict[str, Any],
        history: list[dict[str, Any]],
        *,
        t: int,
    ) -> dict[str, Any] | None:
        t_val: float | int = t
        if self._use_battle_seconds:
            bsec = battle_state.get("battle_seconds")
            if (
                isinstance(bsec, numbers.Real)
                and not isinstance(bsec, bool)
                and math.isfinite(float(bsec))
                and float(bsec) >= 0.0
            ):
                t_val = float(bsec)
        if self._accepts_t_kw:
            return self.executor.decide(battle_state, history, t=t_val)
        return self.executor.decide(battle_state, history)


def _instantiate_external_executor(
    factory_fn: Callable[..., Any],
    *,
    policy_spec: str | None,
    stage: MilestoneStage,
    ckpt_path: str | Path | None,
    extra_kwargs: dict[str, Any] | None,
) -> tuple[Any, bool]:
    """按目标工厂签名自适应注入参数，返回 `(executor, stage_already_bound)`。"""
    kw = dict(extra_kwargs or {})
    roster_copy = [dict(o) for o in stage.opers]

    params: dict[str, inspect.Parameter] = {}
    has_var_kw = False
    has_var_pos = False
    with contextlib.suppress(TypeError, ValueError):
        sig = inspect.signature(factory_fn)
        params = dict(sig.parameters)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        has_var_pos = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values()
        )

    pos_args: list[Any] = []
    if policy_spec:
        if "model_spec" in params:
            pos_param = params["model_spec"]
            if pos_param.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_args.append(policy_spec)
            else:
                kw.setdefault("model_spec", policy_spec)
        elif "policy_spec" in params:
            kw.setdefault("policy_spec", policy_spec)
        elif has_var_pos:
            pos_args.append(policy_spec)

    if ckpt_path:
        ckpt_p = Path(ckpt_path)
        if "checkpoint_path" in params or has_var_kw:
            kw.setdefault("checkpoint_path", ckpt_p)
        elif "ckpt_path" in params:
            kw.setdefault("ckpt_path", str(ckpt_p))

    passed_stage = False
    if "stage" in params:
        kw.setdefault("stage", stage.stage_id)
        passed_stage = True
    elif "stage_id" in params:
        kw.setdefault("stage_id", stage.stage_id)
        passed_stage = True

    passed_roster = False
    if "roster" in params:
        kw.setdefault("roster", roster_copy)
        passed_roster = True
    elif "opers" in params:
        kw.setdefault("opers", roster_copy)
        passed_roster = True

    return factory_fn(*pos_args, **kw), (passed_stage and passed_roster)


def load_loop_policy(
    *,
    stage: MilestoneStage,
    policy_spec: str | None = None,
    policy_executor: Any | Callable[..., Any] | None = None,
    policy_factory: str | Callable[..., Any] | None = None,
    ckpt_path: str | None = None,
    npz_path: str | None = None,
    infer_cfg_path: str | None = None,
    infer_overrides: dict[str, Any] | None = None,
    policy_kwargs: dict[str, Any] | None = None,
    use_battle_seconds: bool = True,
) -> LoopPolicy:
    """统一可插拔策略装载入口（兼容 `track_a_v1` 与 `unified_v8`/`unified_v9`）。

    解耦原则：公开仓不硬编码任何私有仓目录或个人电脑路径，外部执行器通过注入对象、
    `policy_factory` 参数或 `ARK_LOOP_POLICY_FACTORY` 环境变量按模块路径动态解析。
    """
    roster_copy = [dict(o) for o in stage.opers]

    # 1. 直接注入策略实例或工厂回调
    if policy_executor is not None:
        if callable(getattr(policy_executor, "decide", None)) and not inspect.isclass(
            policy_executor
        ):
            return PluggablePolicyAdapter(
                policy_executor,
                stage_id=stage.stage_id,
                roster=roster_copy,
                use_battle_seconds=use_battle_seconds,
            )
        if callable(policy_executor):
            inst, bound = _instantiate_external_executor(
                policy_executor,
                policy_spec=policy_spec,
                stage=stage,
                ckpt_path=ckpt_path,
                extra_kwargs=policy_kwargs,
            )
            return PluggablePolicyAdapter(
                inst,
                stage_id=None if bound else stage.stage_id,
                roster=None if bound else roster_copy,
                use_battle_seconds=use_battle_seconds,
            )
        raise TypeError(f"不支持的 policy_executor 类型: {type(policy_executor)!r}")

    eff_spec = (
        policy_spec.strip()
        if isinstance(policy_spec, str) and policy_spec.strip()
        else (os.environ.get("ARK_LOOP_POLICY_SPEC", "").strip() or None)
    )
    eff_factory = policy_factory or (
        os.environ.get("ARK_LOOP_POLICY_FACTORY", "").strip() or None
    )

    # 2. 默认回退原有 core track_a_v1 路径（100% 向后兼容）
    if (eff_spec is None or eff_spec == "track_a_v1") and eff_factory is None:
        if not ckpt_path or not infer_cfg_path:
            raise ValueError("track_a_v1 模式必须提供 ckpt_path 与 infer_cfg_path")
        return load_core_policy(
            ckpt_path=ckpt_path,
            npz_path=npz_path,
            infer_cfg_path=infer_cfg_path,
            stage=stage,
            infer_overrides=infer_overrides,
        )

    # 3. 外部策略执行器（如 unified_v8 / unified_v9 / rule_baseline）动态装载
    resolved_factory = _resolve_policy_factory(
        eff_factory or DEFAULT_EXTERNAL_POLICY_FACTORY
    )
    inst, bound = _instantiate_external_executor(
        resolved_factory,
        policy_spec=eff_spec,
        stage=stage,
        ckpt_path=ckpt_path,
        extra_kwargs=policy_kwargs,
    )
    return PluggablePolicyAdapter(
        inst,
        stage_id=None if bound else stage.stage_id,
        roster=None if bound else roster_copy,
        use_battle_seconds=use_battle_seconds,
    )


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
    """惰性构造阶段视觉识别器（`HudRecognizer` + 常规干员与 v9 机关/手牌视觉检测器）。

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

    from bridge.v9_perception import (  # noqa: PLC0415
        EntitySkillReadyTracker,
        detect_device_or_summon_skill_ready,
        update_virtual_hand_from_frame,
    )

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
    entity_tracker = EntitySkillReadyTracker(
        confirm_frames=2, post_trigger_cooldown_s=1.2
    )
    tactical_tracker = VisualTacticalPerceptionTracker(projector=projector)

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

        def detect_v9_entities(
            self, frame: Any, entities: list[dict[str, Any]]
        ) -> dict[str, bool | None]:
            """检测场地预置机关与在场召唤物头顶绿色/金色技能就绪徽标。"""
            out: dict[str, bool | None] = {}
            if hasattr(frame, "shape"):
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
            else:
                fw, fh = int(frame.size[0]), int(frame.size[1])
            if fw <= 0 or fh <= 0:
                return out
            proj = projector.scale_to_resolution(fw, fh)
            for ent in entities:
                if not isinstance(ent, dict):
                    continue
                if _is_device_auto_or_passive(ent) or (
                    _valid_int_val(ent.get("remaining_uses")) == 0
                ):
                    row_s = _valid_int_val(ent.get("row"))
                    col_s = _valid_int_val(ent.get("col"))
                    if row_s is not None and col_s is not None:
                        out[f"@{row_s},{col_s}"] = False
                    for id_k in ("runtime_id", "manual_id", "id", "name"):
                        v_s = ent.get(id_k)
                        if v_s is not None and str(v_s).strip():
                            out[str(v_s).strip()] = False
                    continue
                row = ent.get("row")
                col = ent.get("col")
                if (
                    isinstance(row, bool)
                    or isinstance(col, bool)
                    or not isinstance(row, numbers.Integral)
                    or not isinstance(col, numbers.Integral)
                ):
                    continue
                r_i, c_i = int(row), int(col)
                if isinstance(proj, TilePosProjector):
                    tx, ty = proj.tile_to_pixel(r_i, c_i, side=False)
                else:
                    tx, ty = proj.tile_to_pixel(r_i, c_i)
                res = detect_device_or_summon_skill_ready(
                    frame,
                    (tx, ty),
                    coord_space="frame",
                    in_battle=True,
                )
                coord_key = f"@{r_i},{c_i}"
                is_ready = entity_tracker.update(coord_key, res)
                out[coord_key] = is_ready
                for id_k in ("runtime_id", "manual_id", "id", "name"):
                    v = ent.get(id_k)
                    if v is not None and str(v).strip():
                        out[str(v).strip()] = is_ready
            return out

        def detect_v9_hand(
            self,
            frame: Any,
            stage_tokens: list[dict[str, Any]] | None,
            summon_cards: list[dict[str, Any]] | None,
            hand: list[dict[str, Any]] | None,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
            """动态切分混排手牌卡槽并更新道具/召唤卡冷却遮罩与灰阶可用态。"""
            return update_virtual_hand_from_frame(
                frame,
                stage_tokens=stage_tokens,
                summon_cards=summon_cards,
                hand=hand,
            )

        def detect_tactical_perception(
            self,
            frame: Any,
            deployed_entries: list[dict[str, Any]],
            *,
            camera_shift: Any = None,
        ) -> dict[str, Any]:
            """零内存粗粒度视觉态势检测（格级敌情血条/运动 + 友方干员粗粒度血量）。"""
            return tactical_tracker.observe(
                frame,
                deployed=deployed_entries,
                camera_shift=camera_shift,
            )

        def reset_episode(self) -> None:
            tactical_tracker.reset()

        def mark_triggered(self, operator_name: str) -> None:
            if operator_name:
                tracker.mark_triggered(str(operator_name))
                entity_tracker.mark_triggered(str(operator_name))

        def mark_entity_triggered(self, coord_key: str) -> None:
            if coord_key:
                entity_tracker.mark_triggered(str(coord_key))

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
        lifecycle_observer: Any = (
            PureBattleLifecycleObserver()
            if cfg.use_pure_post_battle
            else BattleLifecycleObserver(self._driver._cfg["maa_dir"])
        )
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
            channel_kwargs["enable_action_cooldown"] = cfg.enable_action_cooldown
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
            else:
                auto_base_c = resolve_operator_base_cost(op_n)
                if auto_base_c is not None:
                    stage_costs[op_n] = auto_base_c
        stage_meta: dict[str, Any] = {}
        if stage_skill_types:
            stage_meta["skill_type_by_name"] = stage_skill_types
        if stage_costs:
            stage_meta["cost_by_name"] = stage_costs

        use_pure_visual_hb = bool(
            cfg.channel_mode == "pure_touch" and not cfg.use_maa_heartbeat
        )
        if use_pure_visual_hb:
            # 暂停战斗期后台 StateLogger 竞争截屏，改由 on_frame 抽样复用内存帧落盘
            logger.set_active(False)
            sampled_shot_seq = 0
            last_sampled_shot_s = 0.0
            shots_dir = run_dir / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)

            def _on_pure_visual_frame(
                _tick_idx: int, frame_obj: Any, _st: dict[str, Any]
            ) -> None:
                nonlocal sampled_shot_seq, last_sampled_shot_s
                now_mono = time.monotonic()
                if (now_mono - last_sampled_shot_s) < 1.5:
                    return
                last_sampled_shot_s = now_mono
                with contextlib.suppress(Exception):
                    pil_f = _ensure_pil_rgb_frame(frame_obj)
                    if is_black_frame(pil_f):
                        return
                    sampled_shot_seq += 1
                    rel_f = f"shots/pv_tick_{sampled_shot_seq:05d}.png"
                    pil_f.save(run_dir / rel_f)
                    on_shot("tick", rel_f)

            cap_source = (
                getattr(channel, "_screencap_fn", None) or self._driver.screencap
            )
            samples = pure_visual_tick_stream(
                screencap_fn=cap_source,
                t0_wall_ms=t0_wall,
                job_tag=f"model-{stage.ref_job_id}",
                stage_code=stage.stage_code,
                heartbeat_s=cfg.heartbeat_s,
                hud_recognizer=hud_recognizer,
                observer=lifecycle_observer,
                sentry=sentry,
                loss_event_mark=battle_mark,
                on_event=on_event,
                on_state=on_state,
                on_lifecycle=on_lifecycle,
                on_frame=_on_pure_visual_frame,
            )
        else:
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
            on_tick=None if use_pure_visual_hb else sentry.poll,
            stage_meta=stage_meta or None,
            skill_ready_detector=skill_ready_detector,
            on_action_execution=lambda exec_rec: rec(
                "ActionExecution", record=exec_rec
            ),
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
        if not use_pure_visual_hb or self._driver.running():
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
                    stats.leak_detected = stats.leak_detected or snap_obs.leak_detected
                    stats.three_star_confirmed = snap_obs.three_star_confirmed
        pure_lost_confirmed = False
        if cfg.use_pure_post_battle:
            from bridge.pure_action_channel import (  # noqa: PLC0415
                _extract_frame_wh,
                extract_cfg_resolution,
            )

            drv_cfg_obj = getattr(self._driver, "_cfg", None)
            drv_wh = (
                extract_cfg_resolution(drv_cfg_obj)
                if isinstance(drv_cfg_obj, dict)
                else None
            )
            last_wh: list[tuple[int, int]] = [drv_wh or (1920, 1080)]

            def _pure_settle_cap() -> Any:
                frm = self._driver.screencap()
                fwh = _extract_frame_wh(frm)
                if fwh is not None:
                    last_wh[0] = fwh
                return frm

            ctrl_ref = getattr(channel, "_controller", None)

            def _pure_settle_tap_720p(lx: float, ly: float) -> None:
                if ctrl_ref is not None and callable(
                    getattr(ctrl_ref, "tap_logical", None)
                ):
                    ctrl_ref.tap_logical(lx, ly)
                    return
                dw, dh = last_wh[0]
                dx = max(0, min(dw - 1, int(round(float(lx) * dw / 1280.0))))
                dy = max(0, min(dh - 1, int(round(float(ly) * dh / 720.0))))
                self._driver.tap(dx, dy)

            def _on_steady_settle_frame(frame_obj: Any, cls_obj: Any = None) -> None:
                del cls_obj
                with contextlib.suppress(Exception):
                    pil_s = _ensure_pil_rgb_frame(frame_obj)
                    steady_rel = "shots/pure_steady_settle.png"
                    (run_dir / "shots").mkdir(parents=True, exist_ok=True)
                    pil_s.save(run_dir / steady_rel)
                    if steady_rel not in result_files:
                        result_files.append(steady_rel)
                    on_shot("settle_steady", steady_rel)

            pure_outcome = pure_wait_settle(
                screencap_fn=_pure_settle_cap,
                tap_logical_fn=_pure_settle_tap_720p,
                steady_frame_callback=_on_steady_settle_frame,
                timeout_s=cfg.settle_timeout_s,
                leak_detected=bool(
                    lifecycle_observer.leak_detected or stats.leak_detected
                ),
                hud_recognizer=hud_recognizer,
            )
            settled = pure_outcome.settled_outside_battle
            rec(
                "PurePostBattleSettle",
                battle_result=pure_outcome.battle_result,
                stars=pure_outcome.stars,
                three_star_confirmed=pure_outcome.three_star_confirmed,
                avg_skip_taps=pure_outcome.avg_skip_taps,
                exit_taps=pure_outcome.exit_taps,
                settled=settled,
            )
            if pure_outcome.battle_result == "win":
                stats.stars = pure_outcome.stars
                stats.leak_detected = bool(
                    stats.leak_detected or pure_outcome.leak_detected
                )
                stats.three_star_confirmed = bool(
                    pure_outcome.three_star_confirmed and not stats.leak_detected
                )
                stats.leak_status = pure_outcome.leak_status
            elif pure_outcome.battle_result == "loss":
                pure_lost_confirmed = True
                stats.stars = 0
                stats.leak_status = "defeat"
                stats.three_star_confirmed = False
            lost_hits = sentry.hits_since(battle_mark, BLOCKER_SETTLE_LOST)
        else:
            settle_mark = self._driver.mark()
            settled = wait_settle(
                self._driver, timeout_s=cfg.settle_timeout_s, watchdog=sentry
            )
            settle_events, _ = self._driver.events_since(settle_mark)
            for event in settle_events:
                on_event(event)
                details = event.details if isinstance(event.details, dict) else {}
                if (
                    event.msg == "SubTaskExtraInfo"
                    and details.get("what") == "BattleState"
                ):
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
            lost_confirmed=(
                bool(lost_hits) or pure_lost_confirmed or stats.leak_status == "defeat"
            ),
            three_star_confirmed=stats.three_star_confirmed,
            leak_detected=bool(lifecycle_observer.leak_detected or stats.leak_detected),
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
            "action_execution_records": stats.action_execution_records,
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
                "cooldown_suppressed": stats.cooldown_suppressed,
                "total_proxy": stage.total_proxy,
            },
            "shot_files": None,
            "duration_ms": int((time.time() - t0) * 1000),
            "copilot_actions": 0,
            "settled_back_to_briefing": settled,
            "shots_dropped_black": logger.shots_dropped_black,
        }
        ep_attr = attribute_episode_failure(
            episode,
            action_records=stats.action_execution_records,
            events=records,
        )
        episode["attribution"] = ep_attr.to_dict()
        advice_path_str: str | None = None
        if (
            not verdict["three_star_confirmed"]
            and self._cfg.stage45_bundle_dir
            and self._cfg.roster_state_path
        ):
            try:
                from bridge.tactical_assistant import BridgeTacticalAssistant

                assistant = getattr(self, "_tactical_assistant", None)
                if assistant is None:
                    assistant = BridgeTacticalAssistant.from_paths(
                        stage45_bundle_dir=self._cfg.stage45_bundle_dir
                    )
                    self._tactical_assistant = assistant
                active_names = [
                    str(op.get("name") or "").strip()
                    for op in (stage.opers or ())
                    if isinstance(op, dict) and str(op.get("name") or "").strip()
                ]
                advice_out = run_dir / "stage45_advice.json"
                rep = assistant.diagnose_failure(
                    stage.stage_id or stage.stage_code,
                    self._cfg.roster_state_path,
                    active_squad=active_names or None,
                    observed_failure=True,
                    observed_attempts=1,
                    allow_support=max(0, int(self._cfg.run.support_unit_usage)),
                    failure_attribution=ep_attr.to_dict(),
                    out_path=advice_out,
                )
                if rep is not None:
                    advice_path_str = str(advice_out)
                    episode["stage45_advice"] = {
                        "path": advice_path_str,
                        "confirmed_impossible": rep.confirmed_impossible,
                        "current_best_prob": round(float(rep.current_best_prob), 6),
                        "active_squad_prob": (
                            round(float(rep.active_squad_prob), 6)
                            if rep.active_squad_prob is not None
                            else None
                        ),
                        "top_suggestions": [s.to_dict() for s in rep.suggestions[:3]],
                    }
            except Exception as exc:  # noqa: BLE001 - 诊断失败不得阻断对局落盘
                print(f"{tag} [stage45] 诊断跳过: {exc}", flush=True)
        ep_path = self._writer.write_episode(run_dir, episode)
        summary.update(
            ok=True,
            episode=str(ep_path),
            stage45_advice_path=advice_path_str,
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
            cooldown_suppressed=stats.cooldown_suppressed,
            attribution_category=ep_attr.category,
            attribution_subreason=ep_attr.subreason,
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
    parser.add_argument(
        "--policy-spec",
        default=None,
        help="策略规格（默认 track_a_v1，可选 unified_v8 / unified_v9 等）",
    )
    parser.add_argument(
        "--policy-factory",
        default=None,
        help="外部策略执行器入口（如 pkg.module:ExecutorClass）",
    )
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")

    loop_cfg = load_loop_config(args.config)
    ckpt = args.ckpt or loop_cfg.ckpt_path
    infer_cfg = args.infer_cfg or loop_cfg.infer_cfg_path
    npz = args.npz or loop_cfg.npz_path
    policy_spec = args.policy_spec or loop_cfg.policy_spec
    policy_factory = args.policy_factory or loop_cfg.policy_factory
    is_legacy_core = (
        policy_spec is None or policy_spec == "track_a_v1"
    ) and policy_factory is None
    if is_legacy_core and (not ckpt or not infer_cfg):
        raise SystemExit("ckpt/infer_cfg 必须用配置 paths 或 CLI 提供（无内置默认值）")

    runner = LoopRunner(args.instance, args.nav, args.work, loop_cfg)

    def policy_for(stage: MilestoneStage) -> LoopPolicy:
        return load_loop_policy(
            stage=stage,
            policy_spec=policy_spec,
            policy_factory=policy_factory,
            ckpt_path=ckpt,
            npz_path=npz,
            infer_cfg_path=infer_cfg,
            infer_overrides=loop_cfg.infer_overrides,
            policy_kwargs=loop_cfg.policy_kwargs,
        )

    only = set(args.only.split(",")) if args.only else None
    summaries = runner.run(policy_for=policy_for, only=only)
    ok = sum(1 for s in summaries if s.get("ok"))
    print(f"[loop] 流程成功 {ok}/{len(summaries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
