"""按实际净消耗记账，未知返还保留开战预占，分配不使用浮点近似。"""

from dataclasses import dataclass, field
from fractions import Fraction


def amount(value: int | str | Fraction) -> Fraction:
    """预算允许精确平分；禁止布尔、负数及浮点输入。"""
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise ValueError("预算必须为非负整数或精确分数")
    result = Fraction(value)
    if result < 0:
        raise ValueError("预算不能为负")
    return result


@dataclass
class StageBudget:
    """上限为None表示未限制；显式单关上限不被自动分配抬高。"""

    key: str
    consumes_sanity: bool = True
    explicit: Fraction | None = None
    cap: Fraction | None = None
    finished: bool = False


@dataclass
class Charge:
    """一次已预占的开战消耗；返还未知时refund保持None。"""

    attempt: str
    stage: str
    cost: Fraction
    refund: Fraction | None = None

    @property
    def committed(self) -> Fraction:
        return self.cost - (self.refund if self.refund is not None else 0)


@dataclass
class BudgetLedger:
    """跨暂停、重启保留同一份预算；配置变化和完成关卡时才重新分配。"""

    total: Fraction | None = None
    stages: dict[str, StageBudget] = field(default_factory=dict)
    charges: dict[str, Charge] = field(default_factory=dict)

    def used(self, stage: str | None = None) -> Fraction:
        return sum(
            (c.committed for c in self.charges.values() if stage is None or c.stage == stage),
            Fraction(),
        )

    def validate(self) -> None:
        if self.total is not None:
            self.total = amount(self.total)
        reserved = Fraction()
        for stage in self.stages.values():
            if stage.explicit is not None:
                stage.explicit = amount(stage.explicit)
                if stage.consumes_sanity:
                    reserved += self.used(stage.key) if stage.finished else stage.explicit
        if self.total is not None and reserved > self.total:
            raise ValueError("单关预算合计超过总预算，请先调整")

    def rebalance(self) -> None:
        """扣除已消耗和显式单关保留额，再平分未消耗预算。"""
        self.validate()
        floating = []
        explicit_remaining = Fraction()
        for stage in self.stages.values():
            if not stage.consumes_sanity:
                stage.cap = None
            elif stage.explicit is not None:
                stage.cap = stage.explicit
                if not stage.finished:
                    explicit_remaining += max(Fraction(), stage.explicit - self.used(stage.key))
            elif not stage.finished:
                floating.append(stage)
        remainder = (
            None
            if self.total is None
            else max(Fraction(), self.total - self.used() - explicit_remaining)
        )
        for stage in floating:
            stage.cap = (
                None if remainder is None else self.used(stage.key) + remainder / len(floating)
            )

    def can_start(self, key: str, cost: int | Fraction) -> bool:
        charge = amount(cost)
        stage = self.stages[key]
        if stage.finished:
            return False
        if not stage.consumes_sanity:
            if charge:
                raise ValueError("无理智消耗关卡不能预占理智")
            return True
        return (self.total is None or self.used() + charge <= self.total) and (
            stage.cap is None or self.used(key) + charge <= stage.cap
        )

    def reserve(self, attempt: str, key: str, cost: int) -> None:
        """幂等预占；同一尝试不得被改写成另一笔扣费。"""
        value = amount(cost)
        if attempt in self.charges:
            old = self.charges[attempt]
            if old.stage != key or old.cost != value:
                raise ValueError("尝试编号已绑定其他扣费")
            return
        if not self.can_start(key, value):
            raise PermissionError("该关剩余预算不足以支付下一次开战")
        self.charges[attempt] = Charge(attempt, key, value)

    def settle(self, attempt: str, refund: int | None) -> None:
        """None不会猜成零；重复确认不重复返还，矛盾回执拒绝覆盖。"""
        charge = self.charges[attempt]
        if refund is None:
            return
        value = amount(refund)
        if value > charge.cost:
            raise ValueError("返还超过该次已确认开战扣费")
        if charge.refund is not None and charge.refund != value:
            raise ValueError("结算回执与已确认返还不一致")
        changed = charge.refund is None
        charge.refund = value
        if changed and self.stages[charge.stage].finished:
            self.rebalance()

    def finish(self, key: str) -> None:
        self.stages[key].finished = True
        self.rebalance()

    def to_dict(self) -> dict:
        return {
            "total": None if self.total is None else str(self.total),
            "stages": {
                k: {
                    "key": s.key,
                    "consumes_sanity": s.consumes_sanity,
                    "explicit": None if s.explicit is None else str(s.explicit),
                    "cap": None if s.cap is None else str(s.cap),
                    "finished": s.finished,
                }
                for k, s in self.stages.items()
            },
            "charges": {
                k: {
                    "attempt": c.attempt,
                    "stage": c.stage,
                    "cost": str(c.cost),
                    "refund": None if c.refund is None else str(c.refund),
                }
                for k, c in self.charges.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "BudgetLedger":
        result = cls(None if raw["total"] is None else amount(raw["total"]))
        for key, value in raw["stages"].items():
            item = dict(value)
            for name in ("explicit", "cap"):
                item[name] = None if item[name] is None else amount(item[name])
            result.stages[key] = StageBudget(**item)
        for key, value in raw["charges"].items():
            item = dict(value)
            item["cost"] = amount(item["cost"])
            item["refund"] = None if item["refund"] is None else amount(item["refund"])
            result.charges[key] = Charge(**item)
        result.validate()
        return result
