"""根据已有机制资料和账号条件生成合法编队；不伪造练度或通关保证。"""

from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Operator:
    """tags来自开发者资料；未知机制不能被当成满足条件。"""

    name: str
    skills: tuple[str, ...]
    tags: frozenset[str] = frozenset()
    owned: bool = True
    eligible: bool = True


@dataclass(frozen=True)
class Selection:
    name: str
    skill: str
    borrowed: bool = False


@dataclass
class TeamRules:
    """固定阵容也须经过锁定、禁用和全局助战检查。"""

    max_size: int
    support_slots: int = 1
    allow_support: bool = False
    locked: dict[str, str | None] = field(default_factory=dict)
    locked_support: set[str] = field(default_factory=set)
    banned_operators: set[str] = field(default_factory=set)
    banned_skills: set[tuple[str, str]] = field(default_factory=set)
    banned_support: set[str] = field(default_factory=set)
    never_change_preset: bool = False
    failures_before_preset_change: int = 6

    def __post_init__(self) -> None:
        if type(self.max_size) is not int or self.max_size < 1:
            raise ValueError("编队容量必须来自该关资料")
        if type(self.allow_support) is not bool or type(self.never_change_preset) is not bool:
            raise ValueError("编队权限必须为明确布尔值")
        if type(self.support_slots) is not int or not 0 <= self.support_slots <= self.max_size:
            raise ValueError("助战容量无效")
        if (
            type(self.failures_before_preset_change) is not int
            or self.failures_before_preset_change < 1
        ):
            raise ValueError("更改预设编队的失败门槛必须为正整数")


def validate_team(team: list[Selection], roster: list[Operator], rules: TeamRules) -> None:
    """只确认合法性，合法阵容不等于已证明能够通关。"""
    if not team or len(team) > rules.max_size or len({x.name for x in team}) != len(team):
        raise ValueError("编队为空、超容量或干员重复")
    book = {(x.name, not x.owned): x for x in roster}
    if sum(x.borrowed for x in team) > rules.support_slots:
        raise PermissionError("助战数量超过关卡容量")
    for item in team:
        op = book.get((item.name, item.borrowed))
        if op is None or not op.eligible or item.skill not in op.skills:
            raise ValueError("干员或携带技能未在当前可用资料中确认")
        if item.name in rules.banned_operators or (item.name, item.skill) in rules.banned_skills:
            raise PermissionError("编队使用了被禁用的干员或技能")
        if item.borrowed and (not rules.allow_support or item.name in rules.banned_support):
            raise PermissionError("全局助战关闭或该助战被禁用")
    chosen = {x.name: x for x in team}
    for name, skill in rules.locked.items():
        if name not in chosen or (skill is not None and chosen[name].skill != skill):
            raise PermissionError("不得自行解除干员或技能锁定")
    for name in rules.locked_support:
        if name not in chosen or not chosen[name].borrowed:
            raise PermissionError("不得自行解除助战锁定")


def may_change_preset(rules: TeamRules, failures: int, reasons: list[dict]) -> bool:
    """理由须包含已核实证据；超过默认5次即至少6次失败。"""
    return (
        not rules.never_change_preset
        and failures >= rules.failures_before_preset_change
        and any(
            r.get("verified") is True
            and r.get("evidence_id")
            and r.get("kind")
            in {
                "missing_coverage",
                "formation_unavailable",
                "insufficient_healing",
                "unsupported_enemy_mechanic",
            }
            and isinstance(r.get("reason"), str)
            and r["reason"].strip()
            for r in reasons
        )
    )


def plan_team(
    roster: list[Operator],
    rules: TeamRules,
    required_tags: set[str],
    score: Callable[[Operator, str], float] | None = None,
    *,
    consider_support: bool = False,
) -> tuple[list[Selection], dict]:
    """优先全自有，再按已知覆盖缺口选助战；可接入额外评分器。"""
    if rules.banned_operators.intersection(rules.locked):
        raise PermissionError("锁定与禁用冲突，请用户处理")
    candidates = []
    for op in roster:
        if (
            not op.eligible
            or op.name in rules.banned_operators
            or (
                not op.owned
                and (
                    not rules.allow_support
                    or op.name in rules.banned_support
                    or (not consider_support and op.name not in rules.locked_support)
                )
            )
        ):
            continue
        skills = [
            s
            for s in op.skills
            if (op.name, s) not in rules.banned_skills
            and (rules.locked.get(op.name) is None or rules.locked[op.name] == s)
        ]
        for skill in skills:
            candidates.append((op, skill))
    selected = []
    covered = set()
    borrowed = 0

    def add(op, skill):
        nonlocal borrowed
        selected.append(Selection(op.name, skill, not op.owned))
        covered.update(op.tags)
        borrowed += int(not op.owned)

    for name in sorted(set(rules.locked) | rules.locked_support):
        choices = [(o, s) for o, s in candidates if o.name == name]
        if name in rules.locked_support:
            choices = [(o, s) for o, s in choices if not o.owned]
        choices.sort(key=lambda x: (not x[0].owned, x[1]))
        if not choices:
            raise PermissionError("锁定配置不可用；不得自动解锁")
        add(*choices[0])
    if len(selected) > rules.max_size:
        raise PermissionError("锁定干员超过编队容量")
    while len(selected) < rules.max_size:
        available = [
            (o, s)
            for o, s in candidates
            if o.name not in {x.name for x in selected}
            and (o.owned or borrowed < rules.support_slots)
        ]
        own = [(o, s) for o, s in available if o.owned]
        # 先在自有候选中覆盖已知需求；已覆盖则不为填满人数借助战。
        gap = required_tags - covered
        own_gain = [(o, s) for o, s in own if o.tags.intersection(gap)]
        choices = own_gain or (
            [(o, s) for o, s in available if o.tags.intersection(gap)] if gap else own
        )
        choices = choices or own
        if not choices:
            break
        choices.sort(
            key=lambda x: (
                -len(x[0].tags.intersection(gap)),
                -(score(x[0], x[1]) if score else 0),
                not x[0].owned,
                x[0].name,
                x[1],
            )
        )
        add(*choices[0])
    validate_team(selected, roster, rules)
    return selected, {
        "method": "known_mechanism_coverage",
        "covered": sorted(covered),
        "unconfirmed_requirements": sorted(required_tags - covered),
        "proven_clearable": False,
    }
