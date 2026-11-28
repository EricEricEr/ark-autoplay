"""input.chain：多级触控回退链（MuMu nemu_ipc → ADB input）。"""

from __future__ import annotations

from dataclasses import dataclass

from client.input.base import InputError, TouchBackend


@dataclass
class FallbackTouchChain(TouchBackend):
    """按优先级尝试触控通道，主通道异常时自动回退至备用通道。"""

    backends: list[TouchBackend]
    active_backend_name: str | None = None

    def __post_init__(self) -> None:
        if not self.backends:
            raise ValueError("FallbackTouchChain 至少需要 1 个触控后端")

    @property
    def name(self) -> str:
        return self.active_backend_name or self.backends[0].name

    def is_available(self) -> bool:
        return any(b.is_available() for b in self.backends)

    def _ordered(self) -> list[TouchBackend]:
        if self.active_backend_name is None:
            return list(self.backends)
        primary = [b for b in self.backends if b.name == self.active_backend_name]
        others = [b for b in self.backends if b.name != self.active_backend_name]
        return [*primary, *others]

    def _dispatch(self, fn_name: str, *args: object, **kwargs: object) -> None:
        errors: list[str] = []
        for backend in self._ordered():
            if not backend.is_available():
                continue
            try:
                getattr(backend, fn_name)(*args, **kwargs)
                self.active_backend_name = backend.name
                return
            except Exception as exc:
                errors.append(f"{backend.name}.{fn_name}: {exc}")
        raise InputError(f"所有触控后端执行 {fn_name} 失败: {'; '.join(errors)}")

    def touch_down(self, contact: int, x: int, y: int) -> None:
        self._dispatch("touch_down", contact, x, y)

    def touch_move(self, contact: int, x: int, y: int) -> None:
        self._dispatch("touch_move", contact, x, y)

    def touch_up(self, contact: int) -> None:
        self._dispatch("touch_up", contact)

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        self._dispatch("tap", x, y, hold_ms=hold_ms)

    def swipe(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 240,
        steps: int = 12,
        hold_end_ms: int = 30,
    ) -> None:
        self._dispatch(
            "swipe",
            x1,
            y1,
            x2,
            y2,
            duration_ms=duration_ms,
            steps=steps,
            hold_end_ms=hold_end_ms,
        )

    def key_press(self, android_keycode: int) -> None:
        self._dispatch("key_press", android_keycode)
