"""capture.chain：多级高速截图回退链（MuMu nemu_ipc → Win32 DXGI/GDI → ADB screencap）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from client.capture.base import CaptureBackend, CaptureError, CaptureFrame


@dataclass
class BackendHealth:
    """单个截图后端运行期健康统计。"""

    name: str
    successes: int = 0
    failures: int = 0
    last_error: str | None = None
    last_latency_ms: float = 0.0


@dataclass
class FallbackCaptureChain:
    """按优先级依次尝试的高速截图链，任一通道异常时自动平滑降级到下一后端。"""

    backends: list[CaptureBackend]
    health: dict[str, BackendHealth] = field(default_factory=dict)
    active_backend_name: str | None = None

    def __post_init__(self) -> None:
        if not self.backends:
            raise ValueError("FallbackCaptureChain 至少需要 1 个后端")
        for b in self.backends:
            self.health.setdefault(b.name, BackendHealth(name=b.name))

    def connect(self) -> str:
        """按优先级连接首个可用后端并返回其名称。"""
        errors: list[str] = []
        for backend in self.backends:
            if not backend.is_available():
                continue
            try:
                backend.connect()
                self.active_backend_name = backend.name
                return backend.name
            except Exception as exc:
                self.health[backend.name].failures += 1
                self.health[backend.name].last_error = str(exc)
                errors.append(f"{backend.name}: {exc}")
        raise CaptureError(f"所有截图后端均连接失败: {'; '.join(errors)}")

    def capture(self) -> CaptureFrame:
        """抓帧并在主后端报错时自动回退至备用通道。"""
        ordered: Sequence[CaptureBackend]
        if self.active_backend_name is not None:
            primary = [b for b in self.backends if b.name == self.active_backend_name]
            others = [b for b in self.backends if b.name != self.active_backend_name]
            ordered = [*primary, *others]
        else:
            ordered = self.backends

        errors: list[str] = []
        for backend in ordered:
            if not backend.is_available():
                continue
            try:
                frame = backend.capture()
                st = self.health[backend.name]
                st.successes += 1
                st.last_latency_ms = frame.latency_ms
                st.last_error = None
                self.active_backend_name = backend.name
                return frame
            except Exception as exc:
                st = self.health[backend.name]
                st.failures += 1
                st.last_error = str(exc)
                errors.append(f"{backend.name}: {exc}")
        raise CaptureError(f"所有截图后端抓帧失败: {'; '.join(errors)}")

    def _active_backend(self) -> CaptureBackend:
        if self.active_backend_name is not None:
            for backend in self.backends:
                if backend.name == self.active_backend_name:
                    return backend
        return self.backends[0]

    def get_size(self) -> tuple[int, int]:
        """返回当前活跃截图后端的输出尺寸 ``(width, height)``。"""
        return self._active_backend().get_size()

    def get_native_size(self) -> tuple[int, int]:
        """返回当前活跃截图后端的设备物理分辨率（不受下采样 ``target_size`` 影响）。"""
        backend = self._active_backend()
        native_fn = getattr(backend, "get_native_size", None)
        if callable(native_fn):
            size = native_fn()
            if isinstance(size, tuple) and len(size) == 2:
                return int(size[0]), int(size[1])
        return backend.get_size()

    def close(self) -> None:
        for backend in self.backends:
            try:
                backend.close()
            except Exception:
                pass
        self.active_backend_name = None
