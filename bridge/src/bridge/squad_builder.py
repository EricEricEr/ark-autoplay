"""编队兼容入口：规划、合法性与界面应用分开。"""

from ark_core.autoplay.team import (
    Operator,
    Selection,
    TeamRules,
    plan_team,
    validate_team,
)


class SquadBuilder:
    """实例化不操作游戏，所有候选遵守当前账号和用户配置。"""

    def __init__(self, roster: list[Operator], rules: TeamRules, *, apply=None):
        self.roster, self.rules, self.apply = roster, rules, apply

    def plan(self, required_tags: set[str], *, consider_support=False):
        return plan_team(self.roster, self.rules, required_tags, consider_support=consider_support)

    def build(self, squad: list[Selection]) -> None:
        validate_team(squad, self.roster, self.rules)
        if self.apply is None:
            raise ValueError("尚未绑定当前模拟器的编队执行器")
        self.apply(squad)

    def variants(self, squad: list[Selection], n: int) -> list[list[Selection]]:
        """生成明确请求数量的合法变体，不穷举组合或解除锁定。"""
        if type(n) is not int or n < 0:
            raise ValueError("变体数量必须为非负整数")
        validate_team(squad, self.roster, self.rules)
        output = [list(squad)] if n else []
        if len(output) >= n:
            return output
        seen = {tuple((s.name, s.skill, s.borrowed) for s in squad)}
        for operator in self.roster:
            for skill in operator.skills:
                for index, old in enumerate(squad):
                    if old.name in self.rules.locked or old.name in self.rules.locked_support:
                        continue
                    variant = list(squad)
                    variant[index] = Selection(operator.name, skill, not operator.owned)
                    identity = tuple((s.name, s.skill, s.borrowed) for s in variant)
                    if identity in seen:
                        continue
                    try:
                        validate_team(variant, self.roster, self.rules)
                    except (ValueError, PermissionError):
                        continue
                    output.append(variant)
                    seen.add(identity)
                    if len(output) >= n:
                        return output
        return output
