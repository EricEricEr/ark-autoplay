"""capture.base：高速截图抽象接口、帧结构与分辨率规范化。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from PIL import Image


class CaptureError(RuntimeError):
    """屏幕截图异常。"""


@dataclass(frozen=True)
class CaptureFrame:
    """统一 RGB 截图帧及元数据。"""

    image: np.ndarray  # shape: (H, W, 3), dtype: uint8, RGB top-down
    width: int
    height: int
    timestamp_ns: int
    backend: str
    instance_id: str | int = 0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CaptureBackend(Protocol):
    """截图后端统一协议（MuMu nemu_ipc / Win32 DXGI·GDI / ADB screencap）。"""

    @property
    def name(self) -> str: ...

    def is_available(self) -> bool: ...

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def get_size(self) -> tuple[int, int]: ...

    def capture(self) -> CaptureFrame: ...


def normalize_rgb_frame(
    image: np.ndarray,
    *,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """确保图像为连续 RGB uint8 `(H, W, 3)`，并按需缩放至目标分辨率 `(width, height)`。"""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise CaptureError(f"无效帧形状: {arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr = np.ascontiguousarray(arr)
    if target_size is not None:
        tw, th = int(target_size[0]), int(target_size[1])
        if arr.shape[1] != tw or arr.shape[0] != th:
            pil = Image.fromarray(arr, mode="RGB").resize(
                (tw, th), Image.Resampling.BILINEAR
            )
            arr = np.asarray(pil, dtype=np.uint8)
    return arr
