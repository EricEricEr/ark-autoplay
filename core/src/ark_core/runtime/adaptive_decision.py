"""自适应稀疏决策门控与双时间尺度战局里程碑追踪器（bridge 与 client 共用的唯一实现）。

设计灵感
--------
吸收开源游戏 Agent（如 Lumine 2 的 Adaptive Thinking 与 SASH 双时间尺度记忆）思想，
针对《明日方舟》塔防实时纯视觉闭环做轻量化适配：

1. **自适应稀疏决策门控（``AdaptiveDecisionGate``）**：
   战斗中多数节拍处于纯攒费/平 A 过渡期，无需每拍都执行完整神经网络推理。
   门控以纯 Python 规则检查当前帧是否存在战术变化（新可负担手牌、技能/机关就绪、
   击杀推进、漏怪/临门警报、粗视觉敌情增量、友军血条承压、刚下发动作或达到保底唤醒间隔）；
   仅在需要决策的关键拍唤醒策略，平稳过渡拍直接短路返回 Wait。

2. **双时间尺度战局里程碑追踪器（``EpisodicMilestoneTracker``）**：
   严格基于非特权可见状态（HUD + 台账 + 粗粒度视觉），维护两层训推同构记忆：
   - 低频情景里程碑（``episodic_milestones``）：部署、撤退、开技能、机关触发、
     波次进度跃迁（每 10% 击杀进度）及漏怪警报等关键事件（默认上限 16 条）；
   - 近期高频窗口（``recent_window``）：最近 ``N`` 拍（默认 8 拍）短时快照。

输入兼容
--------
``synth_state`` 同时接受两种表示（历史上 bridge 与 client 各写过一份，现合并于此）：
- bridge 开发期闭环：``coarse_visual_grid``（嵌套 list）与 ``deployed[*].hp_ratio_coarse``；
- client 成品闭环：``coarse_vis_grid`` / ``coarse_ally_hp``（``numpy.ndarray``）。
两种表示同时存在时优先使用 ``ndarray``。

铁律：零 ``torch`` / ``bridge`` / MAA 依赖；``numpy`` 仅为可选依赖。
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

try:  # numpy 为可选依赖：缺失时只走纯 Python 分支
    import numpy as _np
except ImportError:  # pragma: no cover - 运行环境均已安装 numpy
    _np = None  # type: ignore[assignment]

DEFAULT_MAX_SKIP_TICKS: int = 6
DEFAULT_MAX_EPISODES: int = 16
DEFAULT_RECENT_WINDOW: int = 8

#: 不计入情景里程碑的动作类型（大小写不敏感）。
_NON_MILESTONE_ACTIONS: frozenset[str] = frozenset({"wait", "output", "speedup"})


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        fval = float(val)
        return fval if math.isfinite(fval) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except (TypeError, ValueError):
        return default


def _is_ndarray(obj: Any) -> bool:
    return _np is not None and isinstance(obj, _np.ndarray)


def _extract_visual_metrics(
    synth_state: Mapping[str, Any],
) -> tuple[int, float, int, float]:
    """从 ``synth_state`` 提取纯视觉粗粒度指标。

    Returns
    -------
    tuple[int, float, int, float]
        ``(active_tiles, max_near_goal, under_pressure_allies, min_ally_hp)``
    """
    active_tiles = 0
    max_near_goal = 0.0

    cvg_np = synth_state.get("coarse_vis_grid")
    if _is_ndarray(cvg_np) and cvg_np.ndim >= 2 and cvg_np.shape[-1] >= 4:
        grid = cvg_np[0] if cvg_np.ndim == 3 else cvg_np
        active_tiles = int(_np.count_nonzero((grid[:, 0] >= 0.22) | (grid[:, 1] >= 0.5)))
        max_near_goal = float(grid[:, 3].max()) if grid.shape[0] > 0 else 0.0
    else:
        raw_cvg = synth_state.get("coarse_visual_grid")
        if isinstance(raw_cvg, Mapping):
            cells = raw_cvg.get("cells")
            if isinstance(cells, list):
                for row in cells:
                    if not isinstance(row, list):
                        continue
                    for item in row:
                        if (
                            isinstance(item, (list, tuple))
                            and len(item) >= 2
                            and (_safe_float(item[0]) >= 0.22 or _safe_float(item[1]) >= 0.5)
                        ):
                            active_tiles += 1
            alerts = raw_cvg.get("near_goal_alert")
            if isinstance(alerts, list):
                for row in alerts:
                    if not isinstance(row, list):
                        continue
                    for val in row:
                        fv = _safe_float(val)
                        if fv > max_near_goal:
                            max_near_goal = fv

    under_pressure = 0
    min_ally_hp = 1.0
    ally_hp_np = synth_state.get("coarse_ally_hp")
    if _is_ndarray(ally_hp_np) and ally_hp_np.ndim >= 2 and ally_hp_np.shape[-1] >= 2:
        ah = ally_hp_np[0] if ally_hp_np.ndim == 3 else ally_hp_np
        if ah.shape[0] > 0:
            min_ally_hp = float(ah[:, 0].min())
            under_pressure = int(_np.count_nonzero((ah[:, 1] > 0.5) | (ah[:, 0] <= 0.75)))
    else:
        for dep in synth_state.get("deployed") or ():
            if not isinstance(dep, Mapping):
                continue
            hp_c = _safe_float(dep.get("hp_ratio_coarse"), 1.0)
            if hp_c < min_ally_hp:
                min_ally_hp = hp_c
            if bool(dep.get("under_pressure")) or hp_c <= 0.75:
                under_pressure += 1

    return active_tiles, max_near_goal, under_pressure, min_ally_hp


def _is_card_blocked_or_cooling(
    card: Mapping[str, Any],
    *,
    stock_keys: tuple[str, ...] = (),
) -> bool:
    """判断手牌/道具/召唤卡是否处于冷却遮罩、视觉不可用或零库存状态。"""
    if (
        bool(card.get("is_cooling"))
        or bool(card.get("cooling"))
        or bool(card.get("cooldown"))
        or bool(card.get("on_cooldown"))
    ):
        return True
    if card.get("available") is False or card.get("deployable") is False:
        return True
    for sk in stock_keys:
        raw_stk = card.get(sk)
        if raw_stk is not None and not isinstance(raw_stk, bool):
            try:
                if int(raw_stk) <= 0:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def _extract_explicit_cost(card: Mapping[str, Any]) -> float | None:
    """提取手牌明确数值费用；缺失（``None``）或非法值返回 ``None``，严禁静默回退 ``0.0``。"""
    raw = card.get("cost")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _hand_card_key(card: Mapping[str, Any], idx: int) -> str:
    """手牌键：优先 ``char_id``/``id``/``name``；纯视觉无身份时退回槽位序号。"""
    raw_id = card.get("char_id") or card.get("id") or card.get("name")
    if raw_id is not None and str(raw_id).strip():
        return str(raw_id).strip()
    slot_index = card.get("slot_index")
    if slot_index is not None and not isinstance(slot_index, bool):
        return f"slot_idx:{_safe_int(slot_index, idx)}"
    return f"slot:{idx}"


def _extract_affordable_hand_keys(synth_state: Mapping[str, Any]) -> frozenset[str]:
    """提取当前费用可负担、未冷却且库存可用的手牌/关卡道具/召唤物键集合。"""
    raw_costs = synth_state.get("costs")
    if raw_costs is None or isinstance(raw_costs, bool):
        return frozenset()
    costs = _safe_float(raw_costs, 0.0)
    remaining_slots = _safe_int(synth_state.get("remaining_slots"), 1)
    keys: set[str] = set()

    for idx, card in enumerate(synth_state.get("hand") or ()):
        if not isinstance(card, Mapping):
            continue
        if _is_card_blocked_or_cooling(card, stock_keys=("count", "stock")):
            continue
        c_cost = _extract_explicit_cost(card)
        if c_cost is None:
            continue
        slot_cost = _safe_int(card.get("slot_cost"), 1)
        if costs + 1e-6 >= c_cost and (slot_cost <= 0 or remaining_slots >= slot_cost):
            keys.add(f"hand:{_hand_card_key(card, idx)}")

    for tcard in synth_state.get("stage_tokens") or ():
        if not isinstance(tcard, Mapping):
            continue
        if _is_card_blocked_or_cooling(tcard, stock_keys=("count", "stock")):
            continue
        c_cost = _extract_explicit_cost(tcard)
        if c_cost is None:
            continue
        slot_cost = _safe_int(tcard.get("slot_cost"), 0)
        if costs + 1e-6 >= c_cost and (slot_cost <= 0 or remaining_slots >= slot_cost):
            key = str(tcard.get("id") or tcard.get("token_id") or tcard.get("name") or "")
            if key:
                keys.add(f"token:{key}")

    for scard in synth_state.get("summon_cards") or ():
        if not isinstance(scard, Mapping):
            continue
        if _is_card_blocked_or_cooling(scard, stock_keys=("stock", "count")):
            continue
        c_cost = _extract_explicit_cost(scard)
        if c_cost is None:
            continue
        slot_cost = _safe_int(scard.get("slot_cost"), 0)
        if costs + 1e-6 >= c_cost and (slot_cost <= 0 or remaining_slots >= slot_cost):
            key = str(scard.get("id") or scard.get("key") or scard.get("name") or "")
            if key:
                keys.add(f"summon:{key}")

    return frozenset(keys)


def _extract_ready_skill_keys(synth_state: Mapping[str, Any]) -> frozenset[str]:
    """提取当前所有技能/机关已就绪的在场实体标识集合。"""
    ready: set[str] = set()
    for idx_g, group_key in enumerate(("deployed", "deployed_summons", "stage_devices")):
        for idx_e, ent in enumerate(synth_state.get(group_key) or ()):
            if not isinstance(ent, Mapping):
                continue
            if ent.get("skill_ready") is True:
                ent_id = str(
                    ent.get("runtime_id") or ent.get("id") or ent.get("name") or f"{idx_g}:{idx_e}"
                )
                if "row" in ent:
                    row = ent.get("row")
                    col = ent.get("col")
                else:  # 纯视觉台账只有格序号
                    row = ent.get("cell_index", ent.get("cell", -1))
                    col = ent.get("col", 0)
                ready.add(f"{group_key}:{ent_id}@{row},{col}")
    return frozenset(ready)


def _has_any_skill_or_device_ready(synth_state: Mapping[str, Any]) -> bool:
    """检查是否有任何在场手动技能干员、召唤物或场地机关技能就绪。"""
    return bool(_extract_ready_skill_keys(synth_state))


@dataclass
class AdaptiveDecisionGate:
    """自适应稀疏决策门控：在平稳攒费拍跳过重度模型前向，关键变化拍立即唤醒。"""

    max_skip_ticks: int = DEFAULT_MAX_SKIP_TICKS
    enemy_tile_delta_threshold: int = 1
    require_speedup_wakeup: bool = True

    _initialized: bool = field(default=False, init=False)
    _consecutive_skips: int = field(default=0, init=False)
    _total_invocations: int = field(default=0, init=False)
    _total_skips: int = field(default=0, init=False)
    _last_affordable: frozenset[str] = field(default_factory=frozenset, init=False)
    _last_ready_skills: frozenset[str] = field(default_factory=frozenset, init=False)
    _last_kills: int = field(default=0, init=False)
    _last_life: int | None = field(default=None, init=False)
    _last_active_enemy_tiles: int = field(default=0, init=False)
    _last_under_pressure: int = field(default=0, init=False)
    _last_min_ally_hp: float = field(default=1.0, init=False)
    _last_deployed_count: int = field(default=0, init=False)
    _last_max_near_goal: float = field(default=0.0, init=False)
    _last_skill_ready: bool = field(default=False, init=False)

    @property
    def total_invocations(self) -> int:
        return self._total_invocations

    @property
    def total_skips(self) -> int:
        return self._total_skips

    @property
    def consecutive_skips(self) -> int:
        return self._consecutive_skips

    def reset(self) -> None:
        """清空全部观测锚点与计数（新开一局时调用）。"""
        self._initialized = False
        self._consecutive_skips = 0
        self._total_invocations = 0
        self._total_skips = 0
        self._last_affordable = frozenset()
        self._last_ready_skills = frozenset()
        self._last_kills = 0
        self._last_life = None
        self._last_active_enemy_tiles = 0
        self._last_under_pressure = 0
        self._last_min_ally_hp = 1.0
        self._last_deployed_count = 0
        self._last_max_near_goal = 0.0
        self._last_skill_ready = False

    def should_invoke_policy(
        self,
        synth_state: Mapping[str, Any],
        *,
        prev_action_sent: bool = False,
    ) -> tuple[bool, str]:
        """判断当前拍是否应唤醒策略。

        Returns
        -------
        tuple[bool, str]
            ``(invoke, reason)``。``invoke=False`` 表示当前拍可安全短路为 Wait。
        """
        affordable = _extract_affordable_hand_keys(synth_state)
        kills = _safe_int(synth_state.get("kills"), 0)
        raw_life = synth_state.get("life")
        life = _safe_int(raw_life, 0) if raw_life is not None else None
        active_tiles, max_near_goal, under_pressure, min_ally_hp = _extract_visual_metrics(
            synth_state
        )
        deployed_count = len(synth_state.get("deployed") or ())
        ready_skills = _extract_ready_skill_keys(synth_state)
        skill_ready = bool(ready_skills)
        in_speedup = bool(synth_state.get("in_speedup", False))

        reason: str | None = None
        if not self._initialized:
            reason = "first_tick"
        elif prev_action_sent:
            reason = "post_action"
        elif self.max_skip_ticks <= 0 or self._consecutive_skips >= self.max_skip_ticks:
            reason = "max_skip_heartbeat"
        elif self.require_speedup_wakeup and not in_speedup and deployed_count == 0:
            reason = "opening_not_in_speedup"
        elif life is not None and self._last_life is not None and life != self._last_life:
            reason = "life_changed"
        elif bool(ready_skills - self._last_ready_skills) or (
            skill_ready and not self._last_skill_ready
        ):
            reason = "skill_or_device_ready"
        elif max_near_goal > self._last_max_near_goal + 1e-6:
            reason = "near_goal_alert"
        elif under_pressure > 0 and min_ally_hp < self._last_min_ally_hp - 1e-6:
            reason = "ally_hp_dropped"
        elif under_pressure > self._last_under_pressure:
            reason = "ally_under_pressure"
        elif affordable - self._last_affordable:
            reason = "new_affordable_card"
        elif kills != self._last_kills:
            reason = "kills_progressed"
        elif deployed_count != self._last_deployed_count:
            reason = "deployed_count_changed"
        elif abs(active_tiles - self._last_active_enemy_tiles) >= max(
            1, int(self.enemy_tile_delta_threshold)
        ):
            reason = "enemy_visual_delta"

        # 刷新内部观测锚点
        self._initialized = True
        self._last_affordable = affordable
        self._last_ready_skills = ready_skills
        self._last_kills = kills
        self._last_life = life
        self._last_active_enemy_tiles = active_tiles
        self._last_under_pressure = under_pressure
        self._last_min_ally_hp = min_ally_hp
        self._last_deployed_count = deployed_count
        self._last_max_near_goal = float(max_near_goal)
        self._last_skill_ready = bool(skill_ready)

        if reason is not None:
            self._consecutive_skips = 0
            self._total_invocations += 1
            return True, reason

        self._consecutive_skips += 1
        self._total_skips += 1
        return False, "quiescent_wait"


@dataclass
class EpisodicMilestoneTracker:
    """双时间尺度战局记忆追踪器（低频情景里程碑 + 近期高频动态窗口）。"""

    max_episodes: int = DEFAULT_MAX_EPISODES
    recent_window_size: int = DEFAULT_RECENT_WINDOW

    _episodes: deque[dict[str, Any]] = field(init=False)
    _recent: deque[dict[str, Any]] = field(init=False)
    _last_life: int | None = field(default=None, init=False)
    _last_wave_bucket: int = field(default=0, init=False)
    _last_near_goal_high: bool = field(default=False, init=False)
    _ticks_seen: int = field(default=0, init=False)
    _last_action_tick: int = field(default=-1, init=False)

    def __post_init__(self) -> None:
        self._episodes = deque(maxlen=max(1, int(self.max_episodes)))
        self._recent = deque(maxlen=max(2, int(self.recent_window_size)))

    def reset(self) -> None:
        """清空记忆（新开一局时调用）。"""
        self._episodes.clear()
        self._recent.clear()
        self._last_life = None
        self._last_wave_bucket = 0
        self._last_near_goal_high = False
        self._ticks_seen = 0
        self._last_action_tick = -1

    def observe_tick(
        self,
        synth_state: Mapping[str, Any],
        *,
        tick: int | None = None,
    ) -> dict[str, Any]:
        """记录当前观测拍并自动检测状态驱动里程碑，返回双时间尺度记忆快照。"""
        self._ticks_seen += 1
        cur_tick = self._ticks_seen if tick is None else int(tick)
        bsec = _safe_float(synth_state.get("battle_seconds"), 0.0)
        costs = _safe_float(synth_state.get("costs"), 0.0)
        kills = _safe_int(synth_state.get("kills"), 0)
        total_kills = max(0, _safe_int(synth_state.get("total_kills"), 0))
        raw_life = synth_state.get("life")
        life = _safe_int(raw_life, 0) if raw_life is not None else None
        deployed_count = len(synth_state.get("deployed") or ())
        active_tiles, max_near_goal, under_pressure, min_ally_hp = _extract_visual_metrics(
            synth_state
        )

        # 状态驱动的低频里程碑检测
        if life is not None and self._last_life is not None and life < self._last_life:
            self._append_episode(
                event_type="LifeDrop",
                battle_seconds=bsec,
                costs=costs,
                kills=kills,
                total_kills=total_kills,
                life=life,
                actor="",
                location=None,
                direction="",
            )
        if life is not None:
            self._last_life = life

        if total_kills > 0:
            wave_bucket = int((kills * 10) // total_kills)
            if wave_bucket > self._last_wave_bucket:
                self._last_wave_bucket = wave_bucket
                self._append_episode(
                    event_type="WaveProgress",
                    battle_seconds=bsec,
                    costs=costs,
                    kills=kills,
                    total_kills=total_kills,
                    life=life,
                    actor=f"{wave_bucket * 10}%",
                    location=None,
                    direction="",
                )

        near_goal_high = max_near_goal >= 0.5
        if near_goal_high and not self._last_near_goal_high:
            self._append_episode(
                event_type="NearGoalAlert",
                battle_seconds=bsec,
                costs=costs,
                kills=kills,
                total_kills=total_kills,
                life=life,
                actor="",
                location=None,
                direction="",
            )
        self._last_near_goal_high = near_goal_high

        self._recent.append(
            {
                "tick": cur_tick,
                "battle_seconds": round(bsec, 3),
                "costs": round(costs, 2),
                "kills": kills,
                "total_kills": total_kills,
                "life": life,
                "deployed_count": deployed_count,
                "active_enemy_tiles": active_tiles,
                "max_near_goal": round(max_near_goal, 3),
                "under_pressure": under_pressure,
                "min_ally_hp": round(min_ally_hp, 2),
            }
        )
        return self.export_memory_snapshot()

    def record_action(
        self,
        action: Mapping[str, Any],
        synth_state: Mapping[str, Any],
        *,
        tick: int | None = None,
    ) -> None:
        """将已生效下发的战术动作记入低频情景里程碑。"""
        act_type = str(action.get("type") or "")
        if not act_type or act_type.lower() in _NON_MILESTONE_ACTIONS:
            return
        self._last_action_tick = self._ticks_seen if tick is None else int(tick)
        loc = action.get("location")
        loc_list = list(loc) if isinstance(loc, Sequence) and len(loc) == 2 else None
        self._append_episode(
            event_type=act_type,
            battle_seconds=_safe_float(synth_state.get("battle_seconds"), 0.0),
            costs=_safe_float(synth_state.get("costs"), 0.0),
            kills=_safe_int(synth_state.get("kills"), 0),
            total_kills=max(0, _safe_int(synth_state.get("total_kills"), 0)),
            life=(
                _safe_int(synth_state.get("life"), 0)
                if synth_state.get("life") is not None
                else None
            ),
            actor=str(action.get("name") or action.get("id") or action.get("slot_key") or ""),
            location=loc_list,
            direction=str(action.get("direction") or ""),
        )

    def _append_episode(
        self,
        *,
        event_type: str,
        battle_seconds: float,
        costs: float,
        kills: int,
        total_kills: int,
        life: int | None,
        actor: str,
        location: list[Any] | None,
        direction: str,
    ) -> None:
        self._episodes.append(
            {
                "type": event_type,
                "battle_seconds": round(float(battle_seconds), 3),
                "costs": round(float(costs), 2),
                "kills": int(kills),
                "total_kills": int(total_kills),
                "life": life,
                "actor": actor,
                "location": location,
                "direction": direction,
            }
        )

    def export_memory_snapshot(self) -> dict[str, Any]:
        """导出非特权、轻量级双时间尺度记忆快照（供策略执行器或日志消费）。"""
        recent_list = list(self._recent)
        if len(recent_list) >= 2:
            first = recent_list[0]
            last = recent_list[-1]
            dt = max(0.2, float(last["battle_seconds"]) - float(first["battle_seconds"]))
            dp_rate = (float(last["costs"]) - float(first["costs"])) / dt
            kill_rate = (int(last["kills"]) - int(first["kills"])) / dt
            enemy_delta = int(last["active_enemy_tiles"]) - int(first["active_enemy_tiles"])
            pressure_delta = int(last["under_pressure"]) - int(first["under_pressure"])
        else:
            dp_rate = 0.0
            kill_rate = 0.0
            enemy_delta = 0
            pressure_delta = 0

        ticks_since_action = (
            self._ticks_seen - self._last_action_tick
            if self._last_action_tick >= 0
            else self._ticks_seen
        )
        return {
            "schema": "dual_timescale_v1",
            "episodic_milestones": list(self._episodes),
            "recent_window": recent_list,
            "recent_summary": {
                "dp_rate_recent": round(dp_rate, 4),
                "kill_rate_recent": round(kill_rate, 4),
                "enemy_tile_delta": enemy_delta,
                "pressure_delta": pressure_delta,
                "ticks_since_last_action": max(0, int(ticks_since_action)),
                "episode_count": len(self._episodes),
            },
        }


__all__ = [
    "DEFAULT_MAX_EPISODES",
    "DEFAULT_MAX_SKIP_TICKS",
    "DEFAULT_RECENT_WINDOW",
    "AdaptiveDecisionGate",
    "EpisodicMilestoneTracker",
]
