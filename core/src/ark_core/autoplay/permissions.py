"""账号补给授权、当次任务用量和15分钟恢复窗口。"""

from dataclasses import dataclass, field


def natural(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name}必须为非负整数")
    return value


@dataclass
class ResourcePolicy:
    """授权按账号保存；上限与累计用量属于任务，不因继续而清零。"""

    account: str
    medicine_allowed: bool = False
    originite_allowed: bool = False
    medicine_limit: int = 0
    originite_limit: int = 0
    uses: dict[str, dict] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.account:
            raise ValueError("必须绑定账号")
        if type(self.medicine_allowed) is not bool or type(self.originite_allowed) is not bool:
            raise ValueError("补给授权必须为明确布尔值")
        natural(self.medicine_limit, "理智药上限")
        natural(self.originite_limit, "源石上限")

    def used(self, kind: str) -> int:
        return sum(
            row["count"]
            for row in self.uses.values()
            if row["kind"] == kind and row["state"] != "not_used"
        )

    def next_supply(self, account: str, available: dict[str, int]) -> str | None:
        if account != self.account:
            raise PermissionError("账号与补给授权不一致")
        for kind, allowed, limit in (
            ("medicine", self.medicine_allowed, self.medicine_limit),
            ("originite", self.originite_allowed, self.originite_limit),
        ):
            if allowed and self.used(kind) < limit:
                if kind not in available or available[kind] is None:
                    return None  # 未确认药物库存时，不能当作无药而跳到源石。
                stock = natural(available[kind], "补给库存")
                if stock > 0:
                    return kind
        return None

    def reserve(self, operation: str, account: str, kind: str, available: dict[str, int]) -> None:
        """输入前预占一次用量，未知执行结果不能释放后再重复补给。"""
        if operation in self.uses:
            if self.uses[operation]["kind"] != kind:
                raise ValueError("补给操作编号冲突")
            return
        if self.next_supply(account, available) != kind:
            raise PermissionError("补给未授权、已达上限或不符合先药后源石顺序")
        self.uses[operation] = {"kind": kind, "count": 1, "state": "pending"}

    def confirm(self, operation: str, used: bool | None) -> None:
        if used is None:
            return
        if type(used) is not bool:
            raise ValueError("补给回执必须为布尔或未知")
        row = self.uses[operation]
        value = "used" if used else "not_used"
        if row["state"] != "pending" and row["state"] != value:
            raise ValueError("补给回执矛盾")
        row["state"] = value


@dataclass
class RecoveryWindow:
    """从本窗口第一次恢复尝试开始计15分钟；跨暂停与重启保留计数。"""

    start: float | None = None
    attempts: int = 0
    last_seen: float | None = None

    def request(self, now: float) -> bool:
        # 系统时钟回拨不能清空窗口或多获得次数。
        effective = max(now, self.last_seen if self.last_seen is not None else now)
        self.last_seen = effective
        if self.start is None or effective - self.start >= 900:
            self.start, self.attempts = effective, 0
        if self.attempts >= 3:
            return False
        self.attempts += 1
        return True
