"""按配置读取当前截图；不把固定配置值充当实时账号、理智或暂停状态。"""

import atexit
import base64
import hashlib
import io
import json
import math
import queue
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

STAGE_DASHES = str.maketrans("一—–−－", "-----")
TEMPLATE_READERS = ("template", "pause_indicator", "positive_template")


def roi(value: list[int] | None, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """ROI采用截图像素坐标，越界或负数直接拒绝。"""
    if not isinstance(value, list) or len(value) != 4 or any(type(x) is not int for x in value):
        raise ValueError("识别区域必须为四个整数")
    x, y, width, height = value
    if min(x, y) < 0 or min(width, height) <= 0 or x + width > size[0] or y + height > size[1]:
        raise ValueError("识别区域超出已校准分辨率")
    return x, y, x + width, y + height


class WindowsMemoryOcr:
    """同一进程复用系统OCR初始化，每次仍单独处理当前截图。"""

    def __init__(self, powershell: Path, timeout_s: float = 15) -> None:
        self.powershell = Path(powershell)
        self.timeout_s = timeout_s
        self.last_error = ""
        self.process: subprocess.Popen | None = None
        self.responses: queue.Queue = queue.Queue()
        self.lock = threading.RLock()

    def _start(self) -> None:
        self.responses = queue.Queue()
        script = Path(__file__).with_name("ocr_memory.ps1")
        args = [str(self.powershell), "-NoProfile", "-NonInteractive", "-File", str(script)]
        self.process = subprocess.Popen(
            [*args, "-Stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        stdout, responses = self.process.stdout, self.responses
        assert stdout is not None

        def receive():
            try:
                for line in stdout:
                    responses.put(line)
            finally:
                responses.put(None)

        threading.Thread(target=receive, daemon=True).start()
        atexit.register(self.close)

    def close(self) -> None:
        with self.lock:
            process, self.process = self.process, None
            if process is None:
                return
            atexit.unregister(self.close)
            if process.poll() is None:
                if process.stdin is not None:
                    process.stdin.close()
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()

    def read(self, images: dict[str, Any]) -> dict[str, str]:
        payload = []
        for name, image in images.items():
            memory = io.BytesIO()
            image.save(memory, format="PNG")
            payload.append(
                {"name": name, "png": base64.b64encode(memory.getvalue()).decode("ascii")}
            )
        request = (json.dumps({"images": payload}) + "\n").encode("utf-8")
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self.close()
                self._start()
            process = self.process
            assert process is not None and process.stdin is not None
            try:
                process.stdin.write(request)
                process.stdin.flush()
                line = self.responses.get(timeout=self.timeout_s)
                if line is None:
                    raise RuntimeError("Windows OCR提前退出")
                result = json.loads(line.decode("utf-8-sig"))
                if result.get("error"):
                    raise RuntimeError(result["error"])
            except (OSError, ValueError, RuntimeError, queue.Empty) as error:
                self.last_error = str(error)
                self.close()
                raise RuntimeError("Windows OCR无法读取当前画面") from error
            self.last_error = ""
            return result["text"]


class FrameReaders:
    """一帧只运行一次OCR；数字及账号必须符合明确格式，歧义保留未知。"""

    def __init__(self, config: dict, root: Path, ocr: Any) -> None:
        from PIL import Image

        self.config, self.root, self.ocr = config, Path(root), ocr
        self.size = tuple(config["resolution"])
        self.templates = {}
        self.integer_templates: dict[str, list[tuple[int, Any]]] = {}
        self.values: dict[str, Any] = {}
        self.previous: dict[str, Any] = {}
        self.counts: dict[str, int] = {}
        self.identity: str | None = None
        self.battle_identity: str | None = None
        self.controlled_transition = False
        self.home = False
        self.unit_scene: str | None = None
        self.unit_values: dict = {}
        self.unit_reader = None
        if config.get("unit_observers"):
            from .unit_reader import ScreenUnits

            self.unit_reader = ScreenUnits(config["unit_observers"], self.root, self.size)
        fields = config["fields"]
        self.guards = {spec["requires"] for spec in fields.values() if "requires" in spec}
        for guard in self.guards:
            spec = fields.get(guard, {})
            if (
                spec.get("kind") not in ("template", "positive_template")
                or "requires" in spec
                or spec.get("matched_value", True) is not True
            ):
                raise ValueError("界面门控须引用独立的正向模板")
        for name, spec in fields.items():
            x0, y0, x1, y1 = roi(spec["roi"], self.size)
            max_error = spec.get("max_mean_pixel_error")
            if max_error is not None and (
                type(max_error) not in (float, int)
                or not math.isfinite(max_error)
                or not 0 <= max_error <= 255
            ):
                raise ValueError("OCR模板像素差阈值无效")
            if spec["kind"] in TEMPLATE_READERS:
                if "matched_value" in spec and (
                    spec["kind"] != "positive_template" or type(spec["matched_value"]) is not bool
                ):
                    raise ValueError("只有单向模板可指定匹配时的布尔值")
                for key in ("true", "false"):
                    if spec.get(key):
                        path = (self.root / spec[key]).resolve()
                        if spec.get(f"{key}_sha256") is not None and (
                            hashlib.sha256(path.read_bytes()).hexdigest() != spec[f"{key}_sha256"]
                        ):
                            raise ValueError("界面模板与已核实摘要不符")
                        with Image.open(path) as image:
                            if max_error is not None and image.size != (x1 - x0, y1 - y0):
                                raise ValueError("像素对比模板尺寸与读取区域不一致")
                            self.templates[str(path)] = image.convert("RGB").copy()
            elif spec["kind"] == "integer_template":
                threshold = spec.get("threshold")
                if (
                    type(threshold) not in (float, int)
                    or not math.isfinite(threshold) or not 0 < threshold <= 1
                    or max_error is None
                ):
                    raise ValueError("数字模板须有明确的相似度和像素差限制")
                options = []
                for item in spec.get("templates", []):
                    value = item["value"]
                    if type(value) is not int or value < 0:
                        raise ValueError("数字模板须来自已核实的非负读数")
                    path = (self.root / item["image"]).resolve()
                    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                        raise ValueError("数字模板与已核实摘要不符")
                    with Image.open(path) as image:
                        if image.size != (x1 - x0, y1 - y0):
                            raise ValueError("数字模板尺寸与读取区域不一致")
                        options.append((value, image.convert("RGB")))
                if not options:
                    raise ValueError("读数缺少数字模板")
                self.integer_templates[name] = options

    def invalidate_identity(self) -> None:
        self.identity = None
        self.battle_identity = None
        self.controlled_transition = False
        self.previous.clear()
        self.counts.clear()

    def begin_transition(self) -> None:
        if self.identity is None:
            raise PermissionError("受控界面操作前须先核对账号")
        self.controlled_transition = True

    def end_transition(self) -> None:
        self.controlled_transition = False

    def confirm_identity(self, account: str) -> None:
        """只由用户明确核对当前账号后调用，不从配置自动执行。"""
        if not isinstance(account, str) or not account:
            raise ValueError("账号确认无效")
        self.identity = account

    def _template_value(self, frame: Any, spec: dict) -> bool | None:
        import numpy as np

        from bridge.battle_lifecycle import normalized_template_score

        crop = np.asarray(frame.crop(roi(spec["roi"], self.size)).convert("RGB"))
        matches = []
        for key, result in (("true", True), ("false", False)):
            if key == "false" and spec["kind"] == "positive_template":
                continue
            if spec.get(key):
                template = np.asarray(self.templates[str((self.root / spec[key]).resolve())])
                max_error = spec.get("max_mean_pixel_error")
                if (
                    normalized_template_score(crop, template) >= spec["threshold"]
                    and (max_error is None or np.abs(crop.astype(np.int16) - template).mean()
                         <= max_error)
                ):
                    matches.append(spec.get("matched_value", result))
        return matches[0] if len(matches) == 1 else None

    def _integer_template_value(self, frame: Any, name: str, spec: dict) -> int | None:
        import numpy as np

        from bridge.battle_lifecycle import normalized_template_score

        crop = np.asarray(frame.crop(roi(spec["roi"], self.size)).convert("RGB"), dtype=np.int16)
        matches = {
            value
            for value, template in self.integer_templates[name]
            if np.abs(crop - np.asarray(template)).mean() <= spec["max_mean_pixel_error"]
            and normalized_template_score(crop, np.asarray(template)) >= spec["threshold"]
        }
        return matches.pop() if len(matches) == 1 else None

    def begin(self, frame: Any, *, active: bool, home: bool) -> None:
        self.home = home
        if frame.size != self.size:
            self.invalidate_identity()
            raise ValueError("截图分辨率与识别配置不符，需重新校准")
        fields = self.config["fields"]
        gates = {name: self._template_value(frame, fields[name]) for name in self.guards}
        images = {}
        for name, spec in fields.items():
            if "requires" in spec and gates.get(spec["requires"]) is not True:
                continue
            if spec["kind"] in ("integer", "identity", "text"):
                cropped = frame.crop(roi(spec["roi"], self.size))
                if spec.get("autocontrast") is True:
                    from PIL import ImageOps

                    cropped = ImageOps.autocontrast(cropped.convert("L"))
                if "binary_threshold" in spec:
                    threshold = spec["binary_threshold"]
                    if type(threshold) is not int or not 0 <= threshold <= 255:
                        raise ValueError("OCR二值化阈值无效")
                    if not spec.get("threshold_after_scale", False):
                        cropped = cropped.convert("L").point(
                            lambda pixel: 0 if pixel >= threshold else 255
                        )
                scale = spec.get("scale", 2)
                cropped = cropped.resize(
                    (round(cropped.width * scale), round(cropped.height * scale))
                )
                if "binary_threshold" in spec and spec.get("threshold_after_scale", False):
                    cropped = cropped.convert("L").point(
                        lambda pixel: 0 if pixel >= spec["binary_threshold"] else 255
                    )
                border = spec.get("white_border", 0)
                if type(border) is not int or not 0 <= border <= 64:
                    raise ValueError("OCR边距无效")
                if border:
                    from PIL import ImageOps

                    cropped = ImageOps.expand(cropped, border=border, fill="white")
                images[name] = cropped
            elif spec["kind"] == "pause_indicator":
                images[name] = frame.crop(roi(spec["text_roi"], self.size))
        texts = self.ocr.read(images) if images else {}
        values = {}
        for name, spec in fields.items():
            if "requires" in spec and gates.get(spec["requires"]) is not True:
                self.previous.pop(name, None)
                self.counts.pop(name, None)
                values[name] = None
                continue
            value = None
            if spec["kind"] in ("integer", "identity", "text"):
                text = re.sub(r"\s+", "", texts.get(name, ""))
                match = re.fullmatch(spec["pattern"], text)
                if match:
                    token = match.group("value")
                    if spec["kind"] == "integer":
                        if token.isascii() and token.isdecimal():
                            value = int(token)
                    elif spec["kind"] == "identity":
                        value = spec["identities"].get(token)
                        if value is None:
                            value = "unmapped:" + hashlib.sha256(token.encode()).hexdigest()[:16]
                    else:
                        value = spec["values"].get(token) if "values" in spec else token
                        if isinstance(value, str) and name in ("stage_code", "result_stage_code"):
                            value = value.translate(STAGE_DASHES)
                self.counts[name] = (
                    self.counts.get(name, 0) + 1
                    if value is not None and self.previous.get(name) == value
                    else 1
                )
                self.previous[name] = value
                if self.counts[name] < spec.get("stable_frames", 2):
                    value = None
            elif spec["kind"] in TEMPLATE_READERS:
                value = gates[name] if name in gates else self._template_value(frame, spec)
                if spec["kind"] == "pause_indicator":
                    text = re.sub(r"\s+", "", texts.get(name, ""))
                    paused_text = re.fullmatch(spec["true_pattern"], text) is not None
                    if paused_text:
                        value = None if value is False else True
            elif spec["kind"] == "integer_template":
                value = self._integer_template_value(frame, name, spec)
            values[name] = value
        observed = values.get("account")
        if home:
            self.battle_identity = None
        if observed is not None:
            self.identity = observed
        elif home:
            self.identity = None
        elif self.battle_identity is not None:
            self.identity = self.battle_identity
        elif not (active or values.get("paused") is True or self.controlled_transition):
            self.identity = None
        if active and self.identity is not None:
            self.battle_identity = self.identity
            self.controlled_transition = False
        # 只在已验证的同一场战斗内继承身份；回主页或恢复游戏后重新读取。
        values["account"] = self.identity
        self.values = values
        self.unit_values = (
            self.unit_reader.read(frame, self.unit_scene, values) if self.unit_reader else {}
        )
        if self.unit_reader and self.unit_scene is not None:
            scene = self.unit_reader.scenes.get(self.unit_scene)
            if scene and scene.get("deployment_hud") is not None:
                for name in ("costs", "deployment_slots"):
                    self.values[name] = self.unit_values.get(name)

    def get(self, name: str) -> Any:
        if name == "sanity" and self.home and self.values.get(name) is None:
            return self.values.get("sanity_home")
        if (
            name == "refund"
            and "refund_present" in self.config["fields"]
            and self.values.get("refund_present") is not True
        ):
            return None
        return self.values.get(name)

    def state(self) -> dict:
        result = {
            name: self.values[name]
            for name in (
                "costs",
                "kills",
                "total_kills",
                "deployment_slots",
                "in_speedup",
                "bullet_time_active",
                "stage_code",
                "operation_type",
                "result_stage_code",
                "result_operation_type",
                "stage_preview",
                "auto_deploy_active",
            )
            if self.values.get(name) is not None
        }
        return {**result, **self.unit_values}

    def evidence_readiness(self, scenes: dict[str, tuple[int, int]] | None = None) -> dict:
        """区分有校准资料与通过实时效果验收。"""
        fields = self.config["fields"]
        required = {
            "stage_code",
            "operation_type",
            "stage_preview",
            "result_stage_code",
            "result_operation_type",
            "auto_deploy_active",
        }
        missing_fields = sorted(required - fields.keys())
        units_required = {
            "unit_presence_and_location",
            "unit_direction",
            "unit_skill",
            "grid_occupancy",
            "unit_cards",
        }
        configured = scenes if scenes is not None else {}
        missing_by_stage = {}
        for key, dimensions in configured.items():
            caps = self.unit_reader.capabilities(key, dimensions) if self.unit_reader else set()
            missing = units_required - caps
            if missing:
                missing_by_stage[key] = sorted(missing)
            elif self.unit_reader:
                guard = self.unit_reader.scenes[key]["board_visible_field"]
                if guard not in fields:
                    missing_by_stage[key] = ["board_visibility"]
        return {
            "ready": bool(configured) and not missing_fields and not missing_by_stage,
            "missing": missing_fields,
            "missing_by_stage": missing_by_stage,
        }

    def supplies(self) -> dict:
        return {
            kind: self.values[kind]
            for kind in ("medicine", "originite")
            if self.values.get(kind) is not None
        }
