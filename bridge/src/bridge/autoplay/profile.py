"""会话配置与启动前检查：检查文件和资料，不加载DLL或连接模拟器。"""

import json
import math
import re
from pathlib import Path

from .readers import TEMPLATE_READERS, roi


def resolve(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("缺少配置路径")
    return (root / value).resolve()


def read_profile(path: Path) -> tuple[dict, Path]:
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema") != "autoplay_session/1":
        raise ValueError("会话配置版本无效")
    return data, path.parent


def empty_profile(powershell: str = "") -> dict:
    """只给出配置结构，未校准字段保持空缺，不能直接执行。"""
    return {
        "schema": "autoplay_session/1",
        "instance": "",
        "task": "",
        "roster": "",
        "scenes": "",
        "navigation": "",
        "data_root": "",
        "powershell": powershell,
        "teacher": {"experiment": "", "kind": "", "seed": None, "device": "cpu"},
        "readers": {
            "resolution": [1920, 1080],
            "fields": {
                "account": {
                    "kind": "identity",
                    "roi": None,
                    "pattern": r"(?P<value>\d+)",
                    "identities": {},
                },
                "sanity": {"kind": "integer", "roi": None, "pattern": r"(?P<value>\d+)/\d+"},
                "paused": {
                    "kind": "template",
                    "roi": None,
                    "true": "",
                    "false": "",
                    "threshold": None,
                },
            },
        },
        "controls": {"pause": None, "resume": None},
        "recipes": {"recover": [], "exit_battle": []},
    }


def preflight(path: Path) -> dict:
    """只报告真实检查结果；缺项不自动补成固定账号、满理智或就绪。"""
    errors, checked = [], []
    try:
        profile, root = read_profile(path)
    except (OSError, ValueError, TypeError) as error:
        return {"ready": False, "errors": [str(error)], "checked": [], "game_connected": False}

    def check(name, function):
        try:
            function()
            checked.append(name)
        except (OSError, ValueError, KeyError, TypeError, ImportError, re.error) as error:
            errors.append(f"{name}: {error}")

    def files():
        for key in ("instance", "task", "roster", "scenes", "navigation"):
            if not resolve(root, profile[key]).is_file():
                raise ValueError(f"{key}文件不存在")
        data = resolve(root, profile["data_root"])
        if data.drive.upper() == "C:":
            raise ValueError("任务资料请选择非C盘目录")

    check("files_and_data_root", files)

    def readers():
        config = profile["readers"]
        size = tuple(config["resolution"])
        if len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
            raise ValueError("缺少已校准的截图分辨率")
        fields = config["fields"]
        if not {"account", "sanity", "paused"}.issubset(fields):
            raise ValueError("账号、理智、暂停读取器缺失")
        for name, spec in fields.items():
            roi(spec["roi"], size)
            if spec["kind"] in ("integer", "identity", "text"):
                regex = re.compile(spec["pattern"])
                if "value" not in regex.groupindex:
                    raise ValueError(f"{name}格式须指定value分组")
                scale = spec.get("scale", 2)
                if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
                    raise ValueError("OCR缩放比例无效")
                if (
                    type(spec.get("stable_frames", 2)) is not int
                    or spec.get("stable_frames", 2) < 1
                ):
                    raise ValueError("连续观测次数无效")
                if spec["kind"] == "identity" and not spec.get("identities"):
                    raise ValueError("账号读取器缺少明确身份映射")
            elif spec["kind"] in TEMPLATE_READERS:
                if not 0 < spec["threshold"] <= 1:
                    raise ValueError("模板阈值无效")
                keys = {
                    "template": ("true", "false"),
                    "pause_indicator": ("false",),
                    "positive_template": ("true",),
                }[spec["kind"]]
                for key in keys:
                    if not spec.get(key) or not resolve(root, spec[key]).is_file():
                        raise ValueError(f"{name}缺少所需的{key}模板")
                if spec["kind"] == "pause_indicator":
                    roi(spec["text_roi"], size)
                    if not spec.get("true_pattern"):
                        raise ValueError("暂停文字规则缺失")
                    re.compile(spec["true_pattern"])
            elif spec["kind"] != "integer_template":
                raise ValueError(f"不支持的读取器类型：{name}")
        if (
            fields["account"]["kind"] != "identity"
            or fields["sanity"]["kind"] != "integer"
            or fields["paused"]["kind"] not in ("template", "pause_indicator")
        ):
            raise ValueError("关键读取器类型不正确，禁止固定值代替识别")
        for name in ("pause", "resume"):
            point = profile["controls"][name]
            if (
                len(point) != 2
                or any(type(v) is not int for v in point)
                or not (0 <= point[0] < size[0] and 0 <= point[1] < size[1])
            ):
                raise ValueError("暂停或继续位置未校准")
        recipes = profile.get("recipes", {})
        if not {"recover", "exit_battle"}.issubset(recipes):
            raise ValueError("缺少恢复或退出重开流程")
        for name, steps in recipes.items():
            if name not in ("recover", "exit_battle", "medicine", "originite") or not steps:
                raise ValueError("界面流程名称无效或步骤为空")
            confirmations = 0
            for step in steps:
                kind = step["kind"]
                if kind in ("restart_game", "restart_emulator"):
                    if name != "recover":
                        raise ValueError("重启操作只允许用于故障恢复")
                    device = profile["recovery_device"]
                    if kind == "restart_game":
                        package = device["package"]
                        if (
                            package
                            not in (
                                "com.hypergryph.arknights",
                                "com.hypergryph.arknights.bilibili",
                            )
                            or not re.fullmatch(r"[\w.]+/[\w.$]+", device["activity"])
                            or not device["activity"].startswith(package + "/")
                        ):
                            raise ValueError("恢复配置不是已指定的明日方舟版本")
                    elif (
                        not str(device["instance"]).isdecimal()
                        or not Path(device["manager"]).is_file()
                    ):
                        raise ValueError("MuMu恢复路径或实例编号无效")
                    continue
                if kind == "maa_task":
                    if name != "exit_battle" or step.get("require") != "paused":
                        raise ValueError("退出任务只可在明确暂停后执行")
                    if step.get("task_names") != ["RoguelikeBattleExitBegin"]:
                        raise ValueError("不支持的退出任务流程")
                    continue
                if (
                    kind not in ("tap", "confirm_resource", "wait_for")
                    or step.get("require") not in fields
                ):
                    raise ValueError("界面操作必须绑定明确的当前状态读取器")
                if fields[step["require"]]["kind"] != "template":
                    raise ValueError("界面操作须用明确的布尔状态作为前置证据")
                if kind != "wait_for":
                    x, y = step["xy"]
                    if (
                        type(x) is not int
                        or type(y) is not int
                        or not (0 <= x < size[0] and 0 <= y < size[1])
                    ):
                        raise ValueError("界面操作位置越界")
                if kind == "confirm_resource":
                    confirmations += 1
                    if step.get("resource") != name:
                        raise ValueError("补给确认类型与流程不一致")
            if name in ("medicine", "originite") and confirmations != 1:
                raise ValueError("一次补给流程必须只有一次资源确认")

    check("reader_bindings", readers)

    def runtime():
        from bridge.collector.discovery import check_runtime
        from bridge.maa_driver import load_instance_config

        instance = load_instance_config(resolve(root, profile["instance"]))
        if not Path(instance["adb_path"]).is_file():
            raise ValueError("现有ADB路径无效")
        device = profile.get("recovery_device", {})
        if device and (
            Path(device["adb"]).resolve() != Path(instance["adb_path"]).resolve()
            or device["address"] != instance["adb_host"] + ":" + str(instance["adb_port"])
        ):
            raise ValueError("恢复设备与所选实例不一致")
        check_runtime(Path(instance["maa_dir"]))

    check("patched_runtime", runtime)

    def model():
        from ark_core.autoplay.teacher import inspect_checkpoint

        spec = profile["teacher"]
        if spec.get("decoding", "original") not in ("original", "joint"):
            raise ValueError("教师解码方式无效")
        directory = resolve(root, spec["experiment"])
        cfg, _, _ = inspect_checkpoint(directory, spec["kind"], spec["seed"])
        horizon = spec.get("decision_horizon_ms", 500)
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("决策间隔必须是正整数毫秒")
        if (
            cfg.get("decision_horizon_s") is not None
            and horizon != cfg["decision_horizon_s"] * 1000
        ):
            raise ValueError("运行触发间隔与权重验证时的口径不一致")

    check("existing_teacher_checkpoint", model)

    def materials():
        from .session import load_inputs

        task, operators, scenes = load_inputs(profile, root)
        from ark_core.autoplay.task import Task

        Task(
            task["task_id"], task["account"], task["stages"], total_budget=task.get("total_budget")
        )
        identities = profile["readers"]["fields"]["account"]["identities"]
        if task["account"] not in identities.values():
            raise ValueError("账号识别结果无法对应任务账号")
        for stage in task["stages"]:
            if not stage.get("stage_code") or not stage.get("materials_ready"):
                raise ValueError("目标关卡未提供完整运行资料")
            if "max_size" not in stage.get("team_rules", {}):
                raise ValueError("缺少关卡编队容量")
            if not {o.name for o in operators if o.eligible}.issubset(
                set(scenes[stage["stage_id"]]["names"])
            ):
                raise ValueError("关卡资料没有覆盖账号可用干员，不能完整规划编队")
        import numpy as np

        experiment = resolve(root, profile["teacher"]["experiment"])
        index = json.loads((experiment / "input-index.local.json").read_text(encoding="utf-8"))
        entry = index["entries"][0]
        source = Path(entry["path"]).resolve()
        if not source.is_relative_to(experiment):
            raise ValueError("教师输入规格指向实验目录之外")
        with np.load(source, allow_pickle=False) as data:
            candidate_dim = data["timeline_candidates"].shape[-1]
            history_dim = data["timeline_history"].shape[-1]
        for scene in scenes.values():
            feature_dim = scene["static_features"].shape[1]
            global_count = len(scene["global_names"]) + 2
            if (
                2 * feature_dim + 24 + 34 != candidate_dim
                or 5 + feature_dim + global_count + 2 + 5 + 4 != history_dim
                or global_count != entry["global_count"]
            ):
                raise ValueError("地图、干员或对象词表布局与已训练教师不一致")

    check("account_roster_and_stage_materials", materials)
    live_evidence = {"ready": False, "missing": [], "missing_by_stage": {}}
    if not errors:
        from .readers import FrameReaders
        from .session import load_inputs

        try:
            task, _, scenes = load_inputs(profile, root)
            checks = {
                stage["stage_code"] + "|" + stage.get("operation_type", "normal"): (
                    scenes[stage["stage_id"]]["rows"],
                    scenes[stage["stage_id"]]["cols"],
                )
                for stage in task["stages"]
            }
            live_evidence = FrameReaders(profile["readers"], root, None).evidence_readiness(checks)
        except (KeyError, ValueError, OSError, TypeError) as error:
            live_evidence["missing"].append(str(error))
    if not profile.get("powershell") or not resolve(root, profile["powershell"]).is_file():
        errors.append("windows_ocr: 未指定现有PowerShell")
    return {
        "ready": not errors,
        "errors": errors,
        "checked": checked,
        "game_connected": False,
        "dll_loaded": False,
        "model_loaded": False,
        "runtime_recognition_accuracy_verified": False,
        "configuration_ready_only": True,
        "closed_loop_evidence_ready": live_evidence["ready"],
        "runtime_evidence_blockers": live_evidence,
    }
