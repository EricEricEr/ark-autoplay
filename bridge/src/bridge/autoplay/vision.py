"""截图观察端：复用已有生命周期识别，三星、暂停、账号及理智分别取证。"""

import hashlib
import subprocess
import time
import uuid
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from ark_core.autoplay.runtime import Observation


class ZeroStarResult:
    """使用有来源摘要的零星结算标定，联合检查结果标题与未点亮星标。"""

    def __init__(self, specification: dict):
        import numpy as np

        self.specification = specification
        path = Path(specification["file"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != specification["sha256"]:
            raise ValueError("零星结算标定摘要不匹配")
        with np.load(path, allow_pickle=False) as source:
            self.header, self.stars = source["header"].copy(), source["stars"].copy()
        thresholds = specification["thresholds"]
        self.body = (self.stars.max(-1).astype(float) - self.stars.min(-1)) < thresholds[
            "gray_template_chroma"
        ]
        self.body &= self.stars.mean(-1) > thresholds["gray_template_luminance"]
        if not self.body.any():
            raise ValueError("标定中没有可核实的灰色星标")

    def matches(self, frame) -> bool:
        import numpy as np

        from bridge.battle_lifecycle import normalized_template_score

        specification = self.specification
        image = np.asarray(frame.convert("RGB").resize(tuple(specification["resolution"])))

        def crop(roi):
            x, y, width, height = roi
            return image[y : y + height, x : x + width]

        header, stars = crop(specification["header_roi"]), crop(specification["stars_roi"])
        if header.shape != self.header.shape or stars.shape != self.stars.shape:
            return False
        limits = specification["thresholds"]
        chroma = stars.max(-1).astype(float) - stars.min(-1)
        return bool(
            normalized_template_score(header, self.header) >= limits["header_similarity"]
            and normalized_template_score(stars, self.stars) >= limits["stars_similarity"]
            and chroma[self.body].mean() <= limits["observed_max_chroma"]
            and stars.mean(-1)[self.body].mean() <= limits["observed_max_luminance"]
        )


class ScreenshotObserver:
    """所有读取器都只接收同一张当前截图，不接收结局标签或未来画面。"""

    def __init__(
        self,
        driver,
        maa_dir: Path,
        *,
        account_reader: Callable,
        sanity_reader: Callable,
        pause_reader: Callable,
        state_reader: Callable,
        feature_builder: Callable,
        supply_reader: Callable,
        refund_reader: Callable,
        annihilation_reader: Callable | None = None,
        frame_begin: Callable | None = None,
        settlement_calibration: dict | None = None,
    ):
        from bridge.battle_lifecycle import BattleLifecycleObserver

        self.driver = driver
        self.lifecycle = BattleLifecycleObserver(maa_dir)
        self.account_reader, self.sanity_reader = account_reader, sanity_reader
        self.pause_reader, self.state_reader = pause_reader, state_reader
        self.feature_builder, self.supply_reader = feature_builder, supply_reader
        self.refund_reader, self.annihilation_reader = (
            refund_reader,
            annihilation_reader,
        )
        self.frame_begin = frame_begin
        self.was_active = False
        self.last_frame = None
        self.last_t_ms = None
        self.attempt_scope = uuid.uuid4().hex
        self.capture_session = uuid.uuid4().hex
        self.elapsed_ns = 0
        self.running_frame_ns: int | None = None
        self.capture_index = 0
        self.verified_briefing = None
        self.zero_result = (
            ZeroStarResult(settlement_calibration) if settlement_calibration else None
        )

    def arm_attempt(
        self, scope: str | None = None, briefing: Observation | None = None, *, elapsed_ns=0
    ) -> None:
        """开始新局或载入已经核实的暂停时钟。"""
        self.attempt_scope = scope or uuid.uuid4().hex
        self.elapsed_ns = elapsed_ns
        self.running_frame_ns = None
        self.capture_index = 0
        self.was_active = False
        self.verified_briefing = briefing

    def _stars(self, frame):
        import numpy as np

        from bridge.battle_lifecycle import normalized_template_score

        image = np.asarray(frame.convert("RGB").resize((1280, 720)))
        group = self.lifecycle.config["templates"]["stars"]
        x, y, width, height = group["roi"]
        patch = image[y : y + height, x : x + width]
        scores = {
            number: normalized_template_score(patch, self.lifecycle.templates[name])
            for number, name in (
                (2, "StageDrops-Stars-2.png"),
                (3, "StageDrops-Stars-3.png"),
            )
        }
        # 不能把生命周期识别中的普通win（可为二星）直接变成三星。
        passed = [number for number, value in scores.items() if value >= group["threshold"]]
        return passed[0] if len(passed) == 1 else None

    def __call__(self):
        try:
            frame = self.driver.screencap()
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            raise ConnectionError("截图读取失败：" + str(error)) from error
        capture_ns = time.monotonic_ns()
        self.capture_index += 1
        digest = hashlib.sha256(frame.tobytes()).hexdigest()
        session = getattr(self, "capture_session", "fixture")
        frame_id = f"{self.attempt_scope}:{session}:{self.capture_index}:{digest[:16]}"
        self.last_frame = frame
        life = self.lifecycle.observe(frame)
        if self.frame_begin:
            self.frame_begin(frame, active=life.active, home=life.home)
        paused = self.pause_reader(frame)
        result = None
        zero_result = self.zero_result.matches(frame) if self.zero_result else False
        stars = (
            0
            if zero_result
            else self._stars(frame)
            if life.scores["result_marker"] >= 0.9
            else None
        )
        if life.result or zero_result:
            result = {
                "victory": life.result == "win" and not zero_result,
                "stars": stars,
                "refund": self.refund_reader(frame),
            }
            if self.annihilation_reader:
                result["kills"] = self.annihilation_reader(frame)
        raw = self.state_reader(frame)
        active = (life.active or paused is True) and result is None
        in_battle = True if active else False
        if not active and result is None and self.was_active:
            if life.home:
                result = {"victory": None, "stars": None, "refund": self.refund_reader(frame)}
                self.was_active = False
            else:
                in_battle = None  # 过场帧不冒充明确离开战斗。
        self.was_active = (self.was_active or active) and result is None
        if active and paused is False:
            if self.running_frame_ns is not None and capture_ns >= self.running_frame_ns:
                self.elapsed_ns += capture_ns - self.running_frame_ns
            self.running_frame_ns = capture_ns
        else:
            self.running_frame_ns = None
        t_ms = self.elapsed_ns // 1_000_000
        self.last_t_ms = t_ms
        features = self.feature_builder(frame, raw, t_ms)
        if features is None:
            features = {"observed": deepcopy(raw), "t_ms": t_ms}
        features["clock_basis"] = "observed_running_battle_time"
        features["observation_ref"] = {
            "frame_id": frame_id,
            "capture_ns": capture_ns,
            "attempt_scope": self.attempt_scope,
        }
        account = self.account_reader(frame)
        stage_code = raw.get("stage_code")
        operation_type = raw.get("operation_type")
        briefing = getattr(self, "verified_briefing", None)
        if result is not None:
            # 结算关卡由结算页读取，不能使用准备页或计划的关卡编号。
            stage_code = raw.get("result_stage_code")
            operation_type = raw.get("result_operation_type")
            self.verified_briefing = None
        elif life.home:
            self.verified_briefing = None
        elif active and briefing is not None and account == briefing.account:
            # 战斗界面不一定显示关卡编号。只有刚核对过的准备页能给本次受控开战绑定身份。
            if stage_code not in (None, briefing.stage_code) or operation_type not in (
                None,
                briefing.operation_type,
            ):
                self.verified_briefing = None
            else:
                stage_code = stage_code or briefing.stage_code
                operation_type = operation_type or briefing.operation_type
                if raw.get("auto_deploy_active") is None and (
                    isinstance(briefing.features, dict)
                    and (briefing.features.get("observed") or {}).get("auto_deploy_active") is False
                ):
                    raw = {**raw, "auto_deploy_active": False}
                    observed_units = features.get("observed")
                    features["observed"] = (
                        {**observed_units, "auto_deploy_active": False}
                        if isinstance(observed_units, dict)
                        else raw
                    )
        evidence = [
            {
                "kind": "screenshot_observation",
                "verified": True,
                "evidence_id": frame_id,
                "frame_id": frame_id,
                "capture_ns": capture_ns,
                "pixels_sha256": digest,
                "account": account,
                "attempt_scope": self.attempt_scope,
                "stage_code": stage_code,
                "operation_type": operation_type,
                "in_battle": in_battle,
                "stage_binding": (
                    briefing.frame_id if active and briefing and self.verified_briefing else None
                ),
                "scores": life.scores,
            }
        ]
        if result is not None and type(result.get("victory")) is bool:
            evidence.append(
                {
                    "kind": "settlement",
                    "verified": True,
                    "evidence_id": frame_id,
                    "frame_id": frame_id,
                    "victory": result["victory"],
                    "stars": result.get("stars"),
                    "kills": result.get("kills"),
                    "refund": result.get("refund"),
                }
            )
        return Observation(
            account=account,
            in_battle=in_battle,
            paused=paused,
            sanity=self.sanity_reader(frame),
            supplies=self.supply_reader(frame),
            result=result,
            features=features,
            evidence=evidence,
            frame_id=frame_id,
            capture_ns=capture_ns,
            attempt_scope=self.attempt_scope,
            stage_code=stage_code,
            operation_type=operation_type,
            pixels_sha256=digest,
        )
