"""从本地资料装配任务、教师、读数与执行器；设备连接延迟到用户开始之后。"""

import json
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ark_core.autoplay.axis import StrategyPolicy
from ark_core.autoplay.evidence_contract import CONTRACT_VERSION, frame_matches, frame_ref
from ark_core.autoplay.permissions import ResourcePolicy
from ark_core.autoplay.runtime import AutoplayService
from ark_core.autoplay.store import TaskStore
from ark_core.autoplay.task import Task
from ark_core.autoplay.team import Operator

from .profile import preflight, read_profile, resolve
from .readers import FrameReaders, WindowsMemoryOcr


def load_inputs(profile: dict, root: Path) -> tuple[dict, list[Operator], dict]:
    """资料明确关联当前账号；不从任务文件继承账号补给授权。"""
    import numpy as np
    from ark_core.autoplay.features import DEPLOYMENT_CATEGORIES

    task = json.loads(resolve(root, profile["task"]).read_text(encoding="utf-8-sig"))
    roster = json.loads(resolve(root, profile["roster"]).read_text(encoding="utf-8-sig"))
    book_path = resolve(root, profile["scenes"])
    book = json.loads(book_path.read_text(encoding="utf-8-sig"))
    if (
        not task.get("account")
        or roster.get("account") != task["account"]
        or book.get("account") != task["account"]
    ):
        raise ValueError("任务、名册及练度资料不属于同一账号")
    operators = []
    for op in roster["operators"]:
        if (
            not op.get("name")
            or not op.get("skills")
            or any(not isinstance(s, str) for s in op["skills"])
        ):
            raise ValueError("名册干员身份或可携带技能未确认")
        if type(op.get("owned", True)) is not bool or type(op.get("eligible", True)) is not bool:
            raise ValueError("持有及执行条件须明确为布尔")
        operators.append(
            Operator(
                op["name"],
                tuple(op["skills"]),
                frozenset(op.get("tags", [])),
                op.get("owned", True),
                op.get("eligible", True),
            )
        )
    if not operators or len({(o.name, o.owned) for o in operators}) != len(operators):
        raise ValueError("名册为空或身份重复")
    scenes = {}
    for stage in task["stages"]:
        item = book["stages"][stage["stage_id"]]
        if (
            type(item["rows"]) is not int
            or type(item["cols"]) is not int
            or min(item["rows"], item["cols"]) < 1
        ):
            raise ValueError("地图行列数无效")
        file = resolve(book_path.parent, item["file"])
        from ark_core.autoplay.teacher import sha256

        if sha256(file) != item["sha256"]:
            raise ValueError("关卡资料摘要不一致")
        with np.load(file, allow_pickle=False) as arrays:
            payload = {
                k: arrays[k].copy()
                for k in (
                    "grid",
                    "static_features",
                    "static_known",
                    "conditions",
                    "conditions_observed",
                    "conditions_default",
                )
            }
            if "deployment_categories" in arrays.files:
                payload["deployment_categories"] = arrays["deployment_categories"].copy()
        names = item["names"]
        nq = len(names)
        if (
            not nq
            or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != nq
            or payload["grid"].shape != (item["rows"] * item["cols"], 11)
        ):
            raise ValueError("地图或干员槽位不一致")
        if (
            payload["static_features"].shape != payload["static_known"].shape
            or payload["static_features"].shape[0] != nq
        ):
            raise ValueError("干员静态特征及未知掩码不一致")
        for field in ("conditions", "conditions_observed", "conditions_default"):
            if payload[field].shape != (nq, 8):
                raise ValueError("账号练度字段或掩码不完整")
        for field in ("static_known", "conditions_observed", "conditions_default"):
            if payload[field].dtype != np.bool_:
                raise ValueError("未知掩码必须为布尔数组，不能由数值占位猜填")
        categories = payload.get("deployment_categories")
        if categories is not None and (
            categories.shape != (nq,)
            or not np.issubdtype(categories.dtype, np.integer)
            or not np.isin(categories, [0, *DEPLOYMENT_CATEGORIES.values()]).all()
        ):
            raise ValueError("部署类别与已核实的编队槽位不一致")
        limit = item.get("deployed_limit")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("关卡部署上限无效")
        if not all(np.isfinite(value).all() for value in payload.values()):
            raise ValueError("关卡或练度特征包含非有限值")
        scenes[stage["stage_id"]] = {**item, **payload}
    return task, operators, scenes


class LazyDriver:
    """创建会话和窗口时不加载DLL；首次实际观察时才连接。"""

    def __init__(self, factory: Callable) -> None:
        self.factory = factory
        self.value = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.get_driver(), name)

    def get_driver(self) -> Any:
        if self.value is None:
            self.value = self.factory()
            if not self.value.connect():
                self.value = None
                raise ConnectionError("无法连接所选MuMu实例")
        return self.value

    def connect(self) -> bool:
        self.get_driver()
        return True

    def close(self) -> None:
        if self.value is not None:
            self.value.close()
            self.value = None


class LazyTeacher:
    """权重装载与准备动作分开，模型不完整时不导航、不开战。"""

    def __init__(self, spec: dict, root: Path) -> None:
        self.spec, self.root, self.value = spec, root, None
        self.teacher_checkpoint_sha256: str | None = None

    def load(self) -> StrategyPolicy:
        if self.value is None:
            from ark_core.autoplay.teacher import TeacherPolicyAdapter, load_local_teacher

            teacher, metadata = load_local_teacher(
                resolve(self.root, self.spec["experiment"]),
                self.spec["kind"],
                self.spec["seed"],
                self.spec.get("device", "cpu"),
            )
            self.teacher_checkpoint_sha256 = metadata["checkpoint_sha256"]
            self.value = StrategyPolicy(
                TeacherPolicyAdapter(
                    teacher,
                    decoding=self.spec.get("decoding", "original"),
                    decision_horizon_ms=self.spec.get("decision_horizon_ms", 500),
                )
            )
        return self.value

    def reset(self, stage: dict, team: list) -> None:
        self.load().reset(stage, team)

    def candidates(self, observation: Any, history: list[dict]) -> list[dict]:
        if self.value is None:
            raise RuntimeError("教师尚未装载")
        return self.value.candidates(observation, history)

    @property
    def decision_source(self) -> str:
        return self.value.decision_source if self.value else "unknown"

    @property
    def decision_deadline_ns(self) -> int | None:
        return self.value.decision_deadline_ns if self.value else None

    def acknowledge(self, applied: bool | None) -> None:
        if self.value:
            self.value.acknowledge(applied)

    def paused_state(self) -> dict | None:
        return self.value.paused_state() if self.value else None


class SceneBinding:
    """将本次实际编队映射到对应资料槽位，不借用示范中的动作答案。"""

    def __init__(self, scenes: dict, readers: FrameReaders, teacher: LazyTeacher) -> None:
        self.scenes, self.readers, self.teacher = scenes, readers, teacher
        self.scene = None
        self.previous_action: dict | None = None

    def select(self, stage: dict, team: list) -> None:
        import numpy as np
        from ark_core.autoplay.features import Scene

        data = self.scenes[stage["stage_id"]]
        indices = [data["names"].index(op.name) for op in team]

        def take(name):
            return np.asarray(data[name])[indices].copy()

        conditions = take("conditions")
        conditions_observed = take("conditions_observed").astype(bool)
        static_features = take("static_features")
        static_known = take("static_known").astype(bool)
        # The formation's selected slot is known even when mastery is unreadable.
        # Do not overwrite or reuse another skill's level/mastery fields.
        for index, choice in enumerate(team):
            slot = stage.get("skill_slots", {}).get(choice.name, {}).get(choice.skill)
            if slot is None and choice.skill in ("1", "2", "3"):
                slot = int(choice.skill)
            if type(slot) is not int or slot not in (1, 2, 3):
                raise ValueError("所选技能缺少明确槽位")
            conditions[index, 2], conditions_observed[index, 2] = slot, True
            offset = data.get("condition_feature_offset")
            if offset is not None:
                scales = np.asarray(data["condition_scales"], np.float32)
                if scales.shape != (8,) or not np.isfinite(scales).all() or (scales <= 0).any():
                    raise ValueError("练度特征归一化尺度无效")
                static_features[index, offset + 2] = slot / scales[2]
                static_features[index, offset + 8 + 2] = 1
                static_known[index, offset + 2] = True

        self.scene = Scene(
            data["rows"],
            data["cols"],
            data["grid"],
            [o.name for o in team],
            static_features,
            static_known,
            conditions,
            conditions_observed,
            take("conditions_default").astype(bool),
            data["global_names"],
            take("deployment_categories") if "deployment_categories" in data else None,
            data.get("deployed_limit"),
        )
        self.previous_action = None

    def frame(self, image: Any, raw: dict, t_ms: int) -> dict | None:
        if self.scene is None:
            return None
        import numpy as np
        from ark_core.autoplay.features import current_features, preprocess_rgb

        cfg = self.teacher.value.local.teacher.cfg if self.teacher.value else None
        if cfg is None:
            return None
        data = current_features(
            self.scene,
            raw,
            t_ms,
            self.previous_action,
            require_observed=True,
        )
        hw = (
            cfg["video_image_hw"]
            if self.teacher.spec["kind"].startswith("vjepa")
            else cfg["image_hw"]
        )
        data["pixels"] = preprocess_rgb(np.asarray(image.convert("RGB")), hw)
        return data

    def warmup(self) -> None:
        """在打开战斗前准备首帧计算，重置用于局内决策的状态。"""
        if self.scene is None or self.teacher.value is None:
            return
        import numpy as np
        from ark_core.autoplay.features import current_features

        model = self.teacher.value.local.teacher
        key = "video_image_hw" if model.kind.startswith("vjepa") else "image_hw"
        h, w = model.cfg[key]
        features = current_features(self.scene, {}, 0, require_observed=True)
        try:
            prefix = model.prefix_image(np.zeros((3, h, w), dtype=np.float32))
            model.encode_prefix(prefix, features)
            if model.device.startswith("cuda"):
                import torch

                torch.cuda.synchronize()
        finally:
            model.reset()


class ControlRecipes:
    """只执行配置中的截图确认与模拟点击，不允许配置任意程序或Shell命令。"""

    def __init__(
        self,
        profile: dict,
        driver: LazyDriver,
        readers: FrameReaders,
        observe: Callable,
        account: str | None = None,
    ):
        self.profile, self.driver, self.readers, self.observe = profile, driver, readers, observe
        self.account = account

    def checked_observe(self):
        observation = self.observe()
        if self.account and observation.account is not None and observation.account != self.account:
            raise PermissionError("当前账号与任务不符，停止界面操作")
        return observation

    def run(self, name: str, resource: str | None = None) -> bool | None:
        begin = getattr(self.readers, "begin_transition", None)
        end = getattr(self.readers, "end_transition", None)
        if resource and callable(begin):
            self.checked_observe()
            begin()
        try:
            return self._run(name, resource)
        finally:
            if resource and callable(end):
                end()

    def _run(self, name: str, resource: str | None = None) -> bool | None:
        steps = self.profile.get("recipes", {}).get(name)
        if not steps:
            raise ValueError("缺少该界面流程的已校准操作配置")
        original = self.checked_observe() if resource else None
        for step in steps:
            if step["kind"] in ("restart_game", "restart_emulator"):
                if name != "recover" or resource is not None:
                    raise PermissionError("补给不能触发重启流程")
                self.restart(step["kind"])
                continue
            self.checked_observe()
            if step["kind"] == "maa_task":
                if (
                    name != "exit_battle"
                    or resource is not None
                    or step.get("require") != "paused"
                    or self.readers.get("paused") is not True
                    or step.get("task_names") != ["RoguelikeBattleExitBegin"]
                ):
                    raise PermissionError("退出战斗须绑定暂停证据与明确的退出流程")
                mark = self.driver.mark()
                if self.driver.append_task("Custom", {"task_names": step["task_names"]}) <= 0:
                    return None
                if not self.driver.start():
                    return None
                self.driver.wait_chain(step.get("timeout_s", 30), mark=mark)
                continue
            if step["kind"] == "wait_for":
                deadline = time.monotonic() + step.get("timeout_s", 15)
                while self.readers.get(step["require"]) is not True and time.monotonic() < deadline:
                    time.sleep(0.2)
                    self.checked_observe()
                if self.readers.get(step["require"]) is not True:
                    return None
                continue
            if step.get("require") and self.readers.get(step["require"]) is not True:
                return None
            if step["kind"] == "confirm_resource":
                if step.get("resource") != resource or not step.get("require"):
                    raise PermissionError("补给确认必须匹配本次授权的资源及对应界面证据")
            elif step["kind"] != "tap":
                raise ValueError("不支持的界面操作")
            self.driver.tap(*step["xy"])
        after = self.checked_observe()
        if resource:
            return (
                True
                if original is not None
                and after.sanity is not None
                and original.sanity is not None
                and after.sanity > original.sanity
                else None
            )
        return True if after.in_battle is False else None

    def restart(self, kind: str) -> None:
        """命令参数来自已选实例，不允许配置任意命令字符串。"""
        settings = self.profile["recovery_device"]
        if self.driver.value is not None:
            self.driver.value.close()
            self.driver.value = None
        if kind == "restart_game":
            package = settings["package"]
            component = settings["activity"]
            if (
                package
                not in (
                    "com.hypergryph.arknights",
                    "com.hypergryph.arknights.bilibili",
                )
                or not re.fullmatch(r"[\w.]+/[\w.$]+", component)
                or not component.startswith(package + "/")
            ):
                raise ValueError("恢复配置不是所选明日方舟版本")
            prefix = [settings["adb"], "-s", settings["address"], "shell", "am"]
            commands = [prefix + ["force-stop", package], prefix + ["start", "-n", component]]
        else:
            index = str(settings["instance"])
            if not index.isdecimal():
                raise ValueError("MuMu实例编号未确认")
            commands = [
                [settings["manager"], "control", "-v", index, verb]
                for verb in ("shutdown", "launch")
            ]
        for command in commands:
            try:
                subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    timeout=30,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (subprocess.SubprocessError, OSError) as error:
                raise ConnectionError("指定设备的恢复操作未成功") from error


def build_session(
    path: Path, *, execute: bool = False, driver_factory: Callable | None = None
) -> AutoplayService:
    """执行开关只允许装配；任务仍暂停，直到用户在窗口点击开始。"""
    if execute is not True:
        raise PermissionError("默认只做启动前检查，不连接游戏")
    report = preflight(path)
    if not report["ready"]:
        raise ValueError("启动配置不完整：" + "；".join(report["errors"]))
    profile, root = read_profile(path)
    spec, roster, scenes = load_inputs(profile, root)
    from bridge.maa_driver import MaaDriver, load_instance_config

    config = load_instance_config(resolve(root, profile["instance"]))
    # 所有补给通过任务台账，禁止MAA自动补药绕过累计数量上限。
    config["resource_policy"] = {"allow_medicine": False, "allow_originite": False}
    data_root = resolve(root, profile["data_root"])
    store = TaskStore(data_root / "tasks.sqlite")
    try:
        task = store.load(spec["task_id"])
        if task.account != spec["account"]:
            raise ValueError("已有任务属于其他账号")
    except KeyError:
        limits = spec.get("supply_limits", {})
        task = Task(
            spec["task_id"],
            spec["account"],
            spec["stages"],
            total_budget=spec.get("total_budget"),
            resources=ResourcePolicy(
                spec["account"],
                medicine_limit=limits.get("medicine", 0),
                originite_limit=limits.get("originite", 0),
            ),
            report_every=spec.get("report_every", 5),
            continue_mode=spec.get("continue_mode", "all"),
        )
        task.recording_enabled = spec.get("recording_authorized") is True
        store.save(task)
    driver = LazyDriver(driver_factory or (lambda: MaaDriver(config, data_root / "maa_user")))
    readers = FrameReaders(
        profile["readers"], root, WindowsMemoryOcr(resolve(root, profile["powershell"]))
    )
    teacher = LazyTeacher(profile["teacher"], root)
    binding = SceneBinding(scenes, readers, teacher)
    from .vision import ScreenshotObserver

    observer = ScreenshotObserver(
        driver,
        Path(config["maa_dir"]),
        frame_begin=readers.begin,
        account_reader=lambda _: readers.get("account"),
        sanity_reader=lambda _: readers.get("sanity"),
        pause_reader=lambda _: readers.get("paused"),
        state_reader=lambda _: readers.state(),
        feature_builder=binding.frame,
        settlement_calibration=(
            {
                **profile["settlement_calibration"],
                "file": str(resolve(root, profile["settlement_calibration"]["file"])),
            }
            if profile.get("settlement_calibration")
            else None
        ),
        supply_reader=lambda _: readers.supplies(),
        refund_reader=lambda _: readers.get("refund"),
        annihilation_reader=lambda _: readers.get("annihilation_kills"),
    )

    def observe():
        if task.state in ("paused", "manual", "awaiting_battle_choice") and task.active is None:
            readers.end_transition()
        value = observer()
        if readers.get("account") is None or (value.in_battle is False and value.sanity is None):
            value = observer()  # 连续观测用于一致性校验，返回的特征只使用较新的当前帧。
        return value

    recipes = ControlRecipes(profile, driver, readers, observe, task.account)
    navigation = json.loads(resolve(root, profile["navigation"]).read_text(encoding="utf-8"))

    def navigate(stage):
        from bridge.blocker_watchdog import BlockerSentry
        from bridge.nav_maa import navigate_only
        from bridge.replay_controller import ensure_home

        teacher.load()
        native = driver.get_driver()
        sentry = BlockerSentry(native, int(time.time() * 1000))
        return ensure_home(native, sentry) and navigate_only(
            native,
            stage["stage_code"],
            watchdog=sentry,
            endpoint_cfg=navigation["brief_blue_check"],
        )

    def recover():
        readers.invalidate_identity()
        if driver.value is not None:
            driver.value.stop()
        return bool(recipes.run("recover"))

    from .maa_backend import MaaGameBackend

    class BoundBackend(MaaGameBackend):
        evidence_contract_version = CONTRACT_VERSION
        recording = None
        context_attempt = None

        def validation_readiness(self):
            configured = {
                row["stage_code"] + "|" + row.get("operation_type", "normal"): (
                    scenes[row["stage_id"]]["rows"],
                    scenes[row["stage_id"]]["cols"],
                )
                for row in spec["stages"]
            }
            return readers.evidence_readiness(configured)

        def accept_verified_action(self, action):
            binding.previous_action = dict(action)

        def observe_for_verification(self, identity, pending):
            if observer.attempt_scope != identity["attempt"]:
                # 重启后可读取真实结算；不把已存的关卡当成当前可视身份。
                observer.arm_attempt(identity["attempt"])
            readers.unit_scene = identity["stage_code"] + "|" + identity["operation_type"]
            return super().observe_for_verification(identity, pending)

        def close_recording(self, observation=None):
            if self.recording is None:
                return
            if observation is not None and observer.last_frame is not None:
                observer.last_frame.save(self.recording.directory / "result.png")
                (self.recording.directory / "result.local.json").write_text(
                    json.dumps(
                        {
                            "result": observation.result,
                            "evidence": observation.evidence,
                            "t_ms": observer.last_t_ms,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            self.recording.stop()
            self.recording = None

        def observe(self):
            observation = super().observe()
            if observation.result is not None:
                self.close_recording(observation)
            if self.recording is not None:
                import shutil

                if shutil.disk_usage(data_root).free <= 35 * 1024**3:
                    task.request_pause()
                    task.reason = "记录空间不足，正在暂停任务"
                    self.close_recording()
            return observation

        def prepare(self, stage, team):
            readers.begin_transition()
            try:
                binding.select(stage, team)
                teacher.load()
                binding.warmup()
                readers.unit_scene = (
                    stage["stage_code"] + "|" + stage.get("operation_type", "normal")
                )
                super().prepare(stage, team)
                if task.recording_enabled:
                    import uuid

                    from .evidence import NativeRecording

                    data_root.mkdir(parents=True, exist_ok=True)
                    self.recording = NativeRecording(
                        config["adb_path"],
                        config["adb_host"] + ":" + str(config["adb_port"]),
                        data_root / ("recording-" + uuid.uuid4().hex),
                    )
                    self.recording.start()
            except Exception:
                self.close_recording()
                readers.end_transition()
                raise

        def confirm_account(self, account):
            readers.confirm_identity(account)

        def restore_context(self, stage, team):
            identity = task.evidence_identity()
            attempt = identity["attempt"]
            if self.context_attempt == attempt and observer.attempt_scope == attempt:
                return True
            if not task.active:
                raise PermissionError("当前战斗缺少可核实的暂停记录")
            checkpoint = task.active.get("paused_continuity")
            if not isinstance(checkpoint, dict):
                raise PermissionError("中断前未保存已确认的暂停状态，请核对结算或选择重开")
            elapsed = checkpoint.get("elapsed_ns")
            if type(elapsed) is not int or elapsed < 0:
                raise ValueError("暂停记录缺少有效战斗计时")
            saved = checkpoint.get("frame")
            paused_policy = checkpoint.get("policy")
            if not isinstance(saved, dict) or not frame_matches(saved, **identity):
                raise PermissionError("暂停记录与本局身份不一致")
            if not isinstance(paused_policy, dict):
                raise PermissionError("暂停记录缺少策略状态")
            binding.select(stage, team)
            policy = teacher.load()
            if checkpoint.get("teacher_sha256") != teacher.teacher_checkpoint_sha256:
                raise PermissionError("暂停前后的教师权重不一致")
            if observer.attempt_scope != identity["attempt"]:
                observer.arm_attempt(attempt)
            readers.unit_scene = identity["stage_code"] + "|" + identity["operation_type"]
            current = self.observe()
            proof = frame_ref(current)
            if (
                current.paused is not True
                or proof is None
                or not frame_matches(proof, **identity)
                or proof["pixels_sha256"] != saved["pixels_sha256"]
                or proof["capture_ns"] <= saved["capture_ns"]
            ):
                raise PermissionError("当前画面未核实为同一暂停位置，请核对结算或选择重开")
            observer.elapsed_ns = elapsed
            observer.running_frame_ns = None
            policy.reset(stage, team)
            policy.restore_paused_state(paused_policy)
            if task.executed_history:
                binding.previous_action = dict(task.executed_history[-1])
            self.bind_stage_channel(stage)
            self.context_attempt = attempt
            return True

        def save_pause_continuity(self, latest):
            if not task.active or task.pending_input:
                return
            identity = task.evidence_identity()
            if self.context_attempt != identity["attempt"]:
                return
            if latest.paused is not True:
                latest = self.observe()
            proof = frame_ref(latest)
            state = teacher.paused_state()
            if (
                latest.paused is True
                and frame_matches(proof, **identity)
                and state is not None
                and (binding.previous_action is None or task.recording_enabled)
            ):
                task.active["paused_continuity"] = {
                    "frame": proof,
                    "elapsed_ns": observer.elapsed_ns,
                    "teacher_sha256": teacher.teacher_checkpoint_sha256,
                    "policy": state,
                }

        def begin(self, stage):
            observer.arm_attempt(task.active["id"] if task.active else None, self.verified_briefing)
            self.context_attempt = observer.attempt_scope
            return super().begin(stage)

        def on_command_before(self, operation, action, before):
            if self.recording is not None and observer.last_frame is not None:
                observer.last_frame.save(self.recording.directory / f"before-{operation}.png")
                with (self.recording.directory / "commands.local.jsonl").open(
                    "a", encoding="utf-8"
                ) as stream:
                    stream.write(
                        json.dumps(
                            {
                                "operation": operation,
                                "source": teacher.decision_source,
                                "action": action,
                                "t_ms": (before.features or {}).get("t_ms"),
                                "frame_id": before.frame_id,
                                "raw_observation": (before.features or {}).get("observed", {}),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        def execute(self, action, operation, *, deadline_ns=None):
            applied = super().execute(action, operation, deadline_ns=deadline_ns)
            if self.recording is not None:
                with (self.recording.directory / "receipts.local.jsonl").open(
                    "a", encoding="utf-8"
                ) as stream:
                    stream.write(
                        json.dumps(
                            {
                                "operation": operation,
                                "applied": applied,
                                "actual_action_success_verified": applied is True,
                                "detail": self.command_receipts[-1]
                                if self.command_receipts
                                and self.command_receipts[-1]["operation"] == operation
                                else None,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            return applied

    backend = BoundBackend(
        driver,
        observe,
        data_root / "runtime",
        device_key=config["adb_host"] + ":" + str(config["adb_port"]),
        navigate=navigate,
        pause_xy=tuple(profile["controls"]["pause"]),
        resume_xy=tuple(profile["controls"]["resume"]),
        supply=lambda kind: recipes.run(kind, kind),
        recover=recover,
        exit_battle=lambda: recipes.run("exit_battle"),
    )
    return AutoplayService(store, task, backend, teacher, roster)
