"""真实战斗生命周期识别：按 HUD/严格 3 星无漏结算/局内漏怪与主页证据判定。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bridge.blocker_watchdog import (
    BLOCKER_SETTLE_LOST,
    detect_blocker,
    is_mission_accomplished_banner,
)

_STATIC_TWO_STAR_SCORE_MIN = 0.965
"""静态定格 2 星结算页模板分下限（实测定格 2 星 0.988~0.998，3 星动画残帧 ~0.922）。"""

_UNLIT_THIRD_STAR_CYAN_MAX = 0.05
"""未点亮第 3 颗星的青色高亮占比上限（实测 2 星定格页为 0.000）。"""


def normalized_template_score(image: np.ndarray, template: np.ndarray) -> float:
    """FFT归一化互相关；不新增OpenCV依赖，不改变或裁掉原始采样帧。"""
    image = np.asarray(image, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    height, width = template.shape[:2]
    ih, iw = image.shape[:2]
    if height > ih or width > iw or not height or not width:
        return 0.0
    centered = template - template.mean(axis=(0, 1), keepdims=True)
    energy = float((centered * centered).sum())
    if energy <= 0:
        return 0.0
    shape = (ih + height - 1, iw + width - 1)
    numerator = np.zeros((ih - height + 1, iw - width + 1))
    for channel in range(3):
        correlation = np.fft.irfft2(
            np.fft.rfft2(image[..., channel], s=shape)
            * np.conj(np.fft.rfft2(centered[..., channel], s=shape)),
            s=shape,
        )
        numerator += correlation[: ih - height + 1, : iw - width + 1]

    def window_sum(array):
        integral = np.pad(array, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
        return (
            integral[height:, width:]
            - integral[:-height, width:]
            - integral[height:, :-width]
            + integral[:-height, :-width]
        )

    sums = window_sum(image)
    squared = window_sum(image * image)
    variance = np.maximum(
        0.0, squared.sum(-1) - (sums * sums).sum(-1) / (height * width)
    )
    denominator = np.sqrt(variance * energy)
    scores = np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12
    )
    return float(np.clip(scores.max(), -1.0, 1.0))


def third_star_cyan_ratio(
    normalized_rgb: np.ndarray, roi: list[int] | tuple[int, int, int, int]
) -> float:
    """计算 1280x720 画面上结算页第 3 颗星区域青色高亮像素占比。"""
    x, y, width, height = roi
    patch = np.asarray(normalized_rgb[y : y + height, x : x + width], dtype=np.int32)
    if patch.size == 0 or patch.ndim != 3 or patch.shape[2] < 3:
        return 0.0
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    cyan = (b > 170) & (g > 150) & (b - r > 45)
    return float(cyan.mean())


def top_bar_leak_badge_hit(
    normalized_rgb: np.ndarray, badge_cfg: dict[str, Any]
) -> tuple[bool, int]:
    """检测 1280x720 局内顶栏防卫点旁红色扣血胶囊气泡（红底 + 白字 `-1`）。"""
    x, y, width, height = badge_cfg["roi"]
    patch = np.asarray(normalized_rgb[y : y + height, x : x + width], dtype=np.int32)
    if patch.size == 0 or patch.ndim != 3 or patch.shape[2] < 3:
        return False, 0
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    red_mask = (r > 155) & (g < 45) & (b < 45) & (r - g > 110)
    white_mask = (r > 210) & (g > 210) & (b > 210)
    red_px = int(red_mask.sum())
    white_px = int(white_mask.sum())
    hit = red_px >= int(badge_cfg["red_pixels"]) and white_px >= int(
        badge_cfg.get("white_pixels", 8)
    )
    return hit, red_px


@dataclass
class LifecycleObservation:
    """本帧真实画面证据及原图，所有证据均可随轨迹保存。

    胜利标准：仅 3 星零漏怪（``stars == 3`` 且全程 ``not leak_detected``）才标记
    ``result == "win"``；2 星 / 1 星有漏怪过关一律标记 ``result == "lost"`` 且
    ``leak_status == "leaked"``，保持 ``result`` 在 ``"win" | "lost" | None`` 契约内。
    """

    active: bool
    result: str | None
    home: bool
    scores: dict[str, Any]
    frame: Image.Image
    stars: int | None = None
    leak_status: str = "unknown"
    leak_detected: bool = False
    three_star_confirmed: bool = False


class BattleLifecycleObserver:
    """复用当前MAA资产识别真实终局与局内漏怪，依赖只有项目已有Pillow与numpy。"""

    def __init__(self, maa_dir: str | Path) -> None:
        self.config = json.loads(
            (Path(__file__).parent / "resources/battle_lifecycle.json").read_text(
                encoding="utf-8"
            )
        )
        directory = Path(maa_dir).expanduser()
        root = directory / "resource/template"
        if not root.is_dir():
            raise ValueError(
                f"采集运行库目录无效：{directory}\n"
                "未找到 resource/template。请在‘任务与设置 → 采集运行库’选择"
                "配套运行库的根文件夹，里面应直接包含 MaaCore.dll、resource、Python；"
                "数据保存目录和采集助手软件目录不能代替运行库。"
            )
        self.templates = {}
        paths = {}
        for group in self.config["templates"].values():
            for name in group["names"]:
                path = next(root.rglob(name), None)
                if path is None:
                    raise ValueError(
                        f"采集运行库缺少战斗识别模板：{name}\n"
                        f"所选运行库：{directory}\n"
                        "请完整解压配套运行库，再在‘任务与设置 → 采集运行库’"
                        "选择直接包含 MaaCore.dll、resource、Python 的文件夹。"
                    )
                paths[name] = path
        for name, path in paths.items():
            try:
                with Image.open(path) as template:
                    self.templates[name] = np.asarray(template.convert("RGB"))
            except OSError as error:
                raise ValueError(
                    f"采集运行库中的战斗识别模板无法读取：{name}\n"
                    f"所选运行库：{directory}\n请完整解压配套运行库后重新选择。"
                ) from error
        self.leak_detected: bool = False
        self._non_three_star_streak: int = 0

    def reset(self) -> None:
        """重置跨帧漏怪累积与结算星级动画消抖计数（新对局开始时调用）。"""
        self.leak_detected = False
        self._non_three_star_streak = 0

    def observe(
        self, frame: Image.Image, *, single_frame: bool = False
    ) -> LifecycleObservation:
        normalized = np.asarray(frame.convert("RGB").resize((1280, 720)))
        scores: dict[str, Any] = {}
        matches: dict[str, bool] = {}
        for kind, group in self.config["templates"].items():
            x, y, width, height = group["roi"]
            patch = normalized[y : y + height, x : x + width]
            score = max(
                normalized_template_score(patch, self.templates[name])
                for name in group["names"]
            )
            scores[kind] = score
            matches[kind] = score >= group["threshold"]
        scores["stars"] = max(
            scores["stars_3"], scores["stars_2"], scores["stars_adverse"]
        )
        pause = self.config["pause"]
        x, y, width, height = pause["roi"]
        crop = Image.fromarray(normalized[y : y + height, x : x + width]).convert("L")
        pause_count = int((np.asarray(crop) > pause["luminance"]).sum())
        scores["pause_bright_pixels"] = pause_count

        cyan_cfg = self.config["third_star_cyan"]
        cyan_ratio = third_star_cyan_ratio(normalized, cyan_cfg["roi"])
        scores["third_star_cyan_ratio"] = cyan_ratio

        lost_blocker = (
            detect_blocker(frame) == BLOCKER_SETTLE_LOST
            and not is_mission_accomplished_banner(frame)
        )
        normal_three_star = (
            matches["result_marker"]
            and matches["stars_3"]
            and scores["stars_3"] > scores["stars_2"]
            and cyan_ratio >= float(cyan_cfg["ratio"])
            and not lost_blocker
        )
        adverse_three_star = (
            matches["result_marker"] and matches["stars_adverse"] and not lost_blocker
        )
        three_star_hit = normal_three_star or adverse_three_star

        leaked_clear = False
        if (
            matches["result_marker"]
            and matches["stars_2"]
            and not three_star_hit
            and not lost_blocker
            and cyan_ratio < _UNLIT_THIRD_STAR_CYAN_MAX
        ):
            static_two_star = scores["stars_2"] >= _STATIC_TWO_STAR_SCORE_MIN
            if single_frame:
                leaked_clear = static_two_star
            elif (
                self.leak_detected
                or static_two_star
                or self._non_three_star_streak >= 1
            ):
                leaked_clear = True
            else:
                self._non_three_star_streak += 1
        else:
            self._non_three_star_streak = 0

        hud_active = (
            pause_count > pause["pixels"]
            and matches["cost_marker"]
            and not three_star_hit
            and not leaked_clear
            and not lost_blocker
        )
        frame_leak = False
        badge_red_px = 0
        if hud_active:
            hp_template_leak = (
                matches["hp_leak"] and scores["hp_leak"] > scores["hp_flag"]
            )
            badge_leak, badge_red_px = top_bar_leak_badge_hit(
                normalized, self.config["top_leak_badge"]
            )
            frame_leak = bool(hp_template_leak or badge_leak)
            if frame_leak:
                self.leak_detected = True
        scores["top_leak_red_pixels"] = badge_red_px
        scores["frame_leak_detected"] = frame_leak
        scores["leak_detected"] = self.leak_detected

        result: str | None = None
        stars: int | None = None
        leak_status = "leaked" if self.leak_detected else "unknown"
        three_star_confirmed = False

        if lost_blocker:
            result = "lost"
            stars = 0
            leak_status = "defeat"
        elif leaked_clear:
            self.leak_detected = True
            scores["leak_detected"] = True
            result = "lost"
            stars = 2
            leak_status = "leaked"
        elif three_star_hit:
            if not self.leak_detected:
                result = "win"
                stars = 3
                leak_status = "zero_leak"
                three_star_confirmed = True
            else:
                result = "lost"
                stars = 2
                leak_status = "leaked"

        active = hud_active and result is None
        return LifecycleObservation(
            active,
            result,
            matches["home"],
            scores,
            frame,
            stars=stars,
            leak_status=leak_status,
            leak_detected=self.leak_detected,
            three_star_confirmed=three_star_confirmed,
        )
