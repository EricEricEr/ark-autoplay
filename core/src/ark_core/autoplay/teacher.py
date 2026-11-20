"""已有本地教师的流式推理及完整动作评分；不下载或训练权重。"""

import hashlib
import importlib.util
import json
import math
import sys
import threading
import types
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

VERSIONED_SCHEMAS = {"teacher_decision_policy/3": 3, "teacher_decision_policy/4": 4}


def sha256(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for value in iter(lambda: stream.read(4 * 1024**2), b""):
            result.update(value)
    return result.hexdigest()


_LOAD_LOCK = threading.RLock()


@contextmanager
def _readonly_common(root, *, input_schema=None):
    """兼容实验源码的纯读取依赖，避开其原common中的目录创建副作用。"""
    old = sys.modules.get("common")
    shim = types.ModuleType("common")
    values = {
        "ROOT": root,
        "BASE": root.parent,
        "sha": sha256,
        "Path": Path,
        "json": json,
        "sys": sys,
    }
    if input_schema is not None:
        values.update(
            BASE=root.parent.parent,
            SOURCE_ROOT=root.parent.parent / "teacher-backbone-compare-20261112",
            INPUT_SCHEMA_VERSION=input_schema,
        )
    for name, value in values.items():
        setattr(shim, name, value)
    setattr(shim, "__all__", list(values))
    sys.modules["common"] = shim
    try:
        yield
    finally:
        if old is None:
            sys.modules.pop("common", None)
        else:
            sys.modules["common"] = old


def _module(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("无法读取已核验的教师源码")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def inspect_checkpoint(experiment: Path, kind: str, seed: int) -> tuple[dict, dict, Path]:
    """核对检查点和用于生成它的源码版本，不加载模型。"""
    root = Path(experiment).resolve()
    cfg = json.loads((root / "config.local.json").read_text(encoding="utf-8"))
    if kind not in cfg["candidates"] or seed not in cfg["seeds"]:
        raise ValueError("模型或随机种子未在本地比较范围内")
    report = json.loads(
        (root / "runs" / kind / f"seed-{seed}" / "training-result.local.json").read_text(
            encoding="utf-8"
        )
    )
    if report.get("strict_best_weight_reload_and_validation_reproduction") is not True:
        raise ValueError("候选尚未通过最佳权重重载核验")
    path = Path(report["checkpoint"]).resolve()
    if not path.is_relative_to(root) or sha256(path) != report["checkpoint_sha256"]:
        raise ValueError("权重身份或摘要不匹配")
    input_schema = VERSIONED_SCHEMAS.get(cfg.get("model_schema") or "")
    if input_schema is not None:
        index = json.loads((root / "model-compatibility.local.json").read_text(encoding="utf-8"))
        if (
            index.get("schema") != report.get("model_schema")
            or index.get("schema") != cfg["model_schema"]
            or index.get("input_schema_version") != input_schema
            or cfg.get("input_schema_version") != input_schema
            or index.get("protocol_sha256") != report.get("protocol_sha256")
            or index["checkpoints"].get(f"{kind}:{seed}") != report["checkpoint_sha256"]
        ):
            raise ValueError("权重版本与新版推理协议不一致")
        for filename in (
            "teacher_policy.py",
            "teacher_backbones.py",
            "timing_objective.py",
            "config.local.json",
        ):
            if sha256(root / filename) != index["sources"][filename]:
                raise ValueError("推理源码与已验证实验版本不一致")
    else:
        preflight = json.loads(
            (root / "preflight" / f"{kind}.local.json").read_text(encoding="utf-8")
        )
        for filename, key in (
            ("teacher_policy.py", "policy_module_sha256"),
            ("teacher_backbones.py", "backbone_module_sha256"),
        ):
            if sha256(root / filename) != preflight[key]:
                raise ValueError("推理源码与已验证实验版本不一致")
    return cfg, report, path


def load_local_teacher(experiment: Path, kind: str, seed: int, device: str = "cpu"):
    """已通过重载核验的权重才可装载。"""
    import torch

    root = experiment.resolve()
    cfg, report, path = inspect_checkpoint(root, kind, seed)
    input_schema = VERSIONED_SCHEMAS.get(cfg.get("model_schema") or "")
    # 所需依赖来自现有环境和已下载vendor；此入口无网络请求。
    assets = root.parent.parent / "teacher-backbone-compare-20261112" if input_schema else root
    vendor = str(assets / "vendor")
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    with _LOAD_LOCK, _readonly_common(root, input_schema=input_schema):
        backbones = _module(root / "teacher_backbones.py", "_ark_readonly_backbones")
        original_timing = sys.modules.get("timing_objective")
        try:
            if input_schema is not None:
                sys.modules["timing_objective"] = _module(
                    root / "timing_objective.py", "_ark_readonly_timing"
                )
            policy_module = _module(root / "teacher_policy.py", "_ark_readonly_policy")
        finally:
            if input_schema is not None:
                if original_timing is None:
                    sys.modules.pop("timing_objective", None)
                else:
                    sys.modules["timing_objective"] = original_timing
        base, metadata = backbones.official(kind, "cpu")
        tail = backbones.TrainableTail(base, kind, cfg)
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if input_schema is not None and (
            saved.get("model_schema") != report["model_schema"]
            or saved.get("protocol_sha256") != report["protocol_sha256"]
        ):
            raise ValueError("权重内部协议与验收记录不符")
        state = saved["model"]
        width = state["state_proj.0.weight"].shape[0]
        model = policy_module.TeacherPolicy(
            tail,
            state["candidate_proj.0.weight"].shape[1],
            state["history_proj.weight"].shape[1],
            state["global_objects.weight"].shape[0],
            width=width,
        )
        model.load_state_dict(state, strict=True)
        del state, saved
    base.eval().to(device)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return OnlineTeacher(model, base, backbones.prefix, kind, cfg, device), {
        "kind": kind,
        "seed": seed,
        "checkpoint_sha256": report["checkpoint_sha256"],
        "model_schema": cfg.get("model_schema", "teacher_comparison_v1"),
        "base": metadata,
        "training_started": False,
        "weights_updated": False,
    }


class OnlineTeacher:
    """保留因果GRU状态，逐帧调用与同一前缀的整段计算等价。"""

    def __init__(self, model, base=None, prefix_fn=None, kind="dinov2_b", cfg=None, device="cpu"):
        self.model, self.base, self.prefix_fn = model, base, prefix_fn
        self.kind, self.cfg, self.device = kind, cfg or {}, device
        self.hidden = None
        self.clip_frames = int(self.cfg.get("video_causal_frames", 8))
        self.frames = deque(maxlen=self.clip_frames)

    def reset(self) -> None:
        self.hidden = None
        self.frames.clear()

    def prefix_image(self, normalized: Any) -> Any:
        import torch

        if self.prefix_fn is None:
            raise ValueError("尚未加载视觉前缀")

        pixels = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        if self.kind.startswith("vjepa"):
            self.frames.append(pixels)
            frames = list(self.frames)
            frames = [frames[0]] * (self.clip_frames - len(frames)) + frames
            pixels = torch.stack(frames, 1)[None]
        else:
            pixels = pixels[None]
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")),
        ):
            value = self.prefix_fn(
                self.base, self.kind, pixels, self.cfg["train_backbone_last_blocks"]
            )
            return value.to(torch.float16).float()  # 与训练时前缀缓存精度一致。

    def encode_prefix(self, prefix: Any, features: dict) -> tuple[Any, Any, Any]:
        import torch

        model = self.model

        def tensor(key):
            value = torch.as_tensor(features[key], dtype=torch.float32, device=self.device)[None]
            if key == "state" and self.cfg.get("input_schema_version") == 4:
                value = value.clone()
                value[:, -1] = 0
            return value

        with torch.inference_mode():
            visual = model.projected_chunk(prefix.to(self.device))
            _, dimension, height, width = visual.shape
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, height, device=self.device),
                torch.linspace(-1, 1, width, device=self.device),
                indexing="ij",
            )
            pixels = visual.flatten(2).transpose(1, 2) + model.pixel_position(
                torch.stack([xx, yy], -1).reshape(1, -1, 2)
            )
            grid = model.cell_proj(tensor("cells"))
            affinity = torch.softmax(
                torch.bmm(grid, pixels.transpose(1, 2)) / math.sqrt(dimension), -1
            )
            grid = grid + torch.bmm(affinity, pixels)
            objects = model.candidate_proj(tensor("candidates"))
            context = model.fusion(
                torch.cat(
                    [
                        pixels.mean(1),
                        grid.mean(1),
                        objects.mean(1),
                        model.state_proj(tensor("state")),
                        model.history_proj(tensor("history")),
                    ],
                    -1,
                )
            )
            context, self.hidden = model.temporal(context.unsqueeze(0), self.hidden)
            return context[0, 0], grid[0], objects[0]

    def _legal_targets(self, context: Any, features: dict) -> Any:
        import torch

        legal = torch.as_tensor(features["legal_target"], dtype=torch.bool, device=self.device)
        if (
            self.cfg.get("input_schema_version") == 4
            and features.get("current_frame_legality") is True
        ):
            # A missing deployment or skill is a reason to wait. The legal
            # mask must never turn that preference into a different tactic.
            with torch.inference_mode():
                types = 3 if features.get("tactical_only") is True else len(legal)
                preferred = self.model.type_head(context)[:types].argmax()
                legal = legal & (torch.arange(len(legal), device=self.device) == preferred)[:, None]
        return legal

    def original_actions(self, encoded: tuple, features: dict) -> tuple[list[dict], float]:
        """默认沿用已离线评估的解码顺序，便于判断实战差异来源。"""
        import torch

        from ark_core.protocol.action import DIRECTIONS

        context, grid, candidates = encoded
        device = self.device
        data = {
            "action_pre_indices": torch.tensor([0], device=device),
            "legal_target": self._legal_targets(context, features)[None],
            "legal_cells": torch.as_tensor(
                features["legal_cells"], dtype=torch.bool, device=device
            )[None],
        }
        model_input = (context[None], grid[None], candidates[None])
        with torch.inference_mode():
            output = self.model.decode(model_input, data, teacher=False)
            delay = float(output["delay_s"][0])
            if not bool(output["valid_action"][0]):
                return [], delay
            kind = int(output["type_logits"][0].argmax())
            target = int(output["target_logits"][0].argmax())
            action: dict = {"type": ["Deploy", "Skill", "Retreat", "SpeedUp", "BulletTime"][kind]}
            if kind < 3:
                name = features["names"][target]
                if not name:
                    return [], delay
                action["name"] = name
            if kind == 0:
                if features.get("current_frame_legality") is True:
                    allowed = features.get("deploy_cells_by_target")
                    if allowed is None or not allowed[target].any():
                        return [], delay
                    data["legal_cells"] = torch.as_tensor(
                        allowed[target], dtype=torch.bool, device=device
                    )[None]
                    output = self.model.decode(model_input, data, teacher=False)
                cell = int(output["cell_logits"][0].argmax())
                direction = int(output["direction_logits"][0].argmax())
                action["location"] = list(features["locations"][cell])
                action["direction"] = DIRECTIONS[direction]
            return [action], delay

    def ranked_actions(self, encoded: tuple, features: dict) -> tuple[list[dict], float]:
        """比较所有合法完整候选，不在前置字段处直接固定一个argmax。"""
        import torch

        from ark_core.protocol.action import DIRECTIONS

        context, grid, candidates = encoded
        model = self.model
        with torch.inference_mode():
            objects = torch.cat([model.global_objects.weight, candidates], 0)
            kind_logits = model.type_head(context)
            legal = self._legal_targets(context, features)
            shared_cells = torch.as_tensor(
                features["legal_cells"], dtype=torch.bool, device=self.device
            )
            strict = features.get("current_frame_legality") is True
            deploy_cells = features.get("deploy_cells_by_target") if strict else None
            if deploy_cells is not None:
                deploy_cells = torch.as_tensor(deploy_cells, dtype=torch.bool, device=self.device)
                legal = legal.clone()
                legal[0] &= deploy_cells.any(-1)
            elif strict:
                legal = legal.clone()
                legal[0] = False
            if legal.shape != (5, len(objects)) or len(features["names"]) != len(objects):
                raise ValueError("对象布局与教师词表不一致")
            types_allowed = legal.any(-1)
            if not types_allowed.any():
                return [], float(model.delay_head(context).item())
            kind_log = torch.log_softmax(kind_logits.masked_fill(~types_allowed, -torch.inf), -1)
            scored = []
            for kind in range(5):
                if not types_allowed[kind]:
                    continue
                action_context = context + model.action_kind.weight[kind]
                if kind in (3, 4):
                    scored.append(
                        (
                            float(kind_log[kind]),
                            {"type": "SpeedUp" if kind == 3 else "BulletTime"},
                        )
                    )
                    continue
                targets = (objects @ model.target_query(action_context)) / math.sqrt(model.width)
                targets = torch.log_softmax(targets.masked_fill(~legal[kind], -torch.inf), -1)
                for target in torch.where(legal[kind])[0].tolist():
                    name = features["names"][target]
                    if not name:
                        continue
                    score = float(kind_log[kind] + targets[target])
                    if kind != 0:
                        scored.append(
                            (
                                score,
                                {
                                    "type": "Skill" if kind == 1 else "Retreat",
                                    "name": name,
                                },
                            )
                        )
                        continue
                    cells_allowed = (
                        deploy_cells[target] if deploy_cells is not None else shared_cells
                    )
                    if not cells_allowed.any():
                        continue
                    selected = objects[target]
                    query = model.cell_query(torch.cat([action_context, selected]))
                    cells = torch.log_softmax(
                        ((grid @ query) / math.sqrt(model.width)).masked_fill(
                            ~cells_allowed, -torch.inf
                        ),
                        -1,
                    )
                    indices = torch.where(cells_allowed)[0]
                    contexts = action_context.expand(len(indices), -1)
                    selected_objects = selected.expand(len(indices), -1)
                    directions = torch.log_softmax(
                        model.direction_head(
                            torch.cat([contexts, selected_objects, grid[indices]], -1)
                        )[:, :4],
                        -1,
                    )
                    for position, cell in enumerate(indices.tolist()):
                        for direction in range(4):
                            scored.append(
                                (
                                    score + float(cells[cell] + directions[position, direction]),
                                    {
                                        "type": "Deploy",
                                        "name": name,
                                        "location": list(features["locations"][cell]),
                                        "direction": DIRECTIONS[direction],
                                    },
                                )
                            )
            scored.sort(key=lambda row: (-row[0], json.dumps(row[1], sort_keys=True)))
            return [action for _, action in scored], float(model.delay_head(context).item())


class TeacherPolicyAdapter:
    """用当前帧的动作与时间预测一起决定是否发送。"""

    decision_source = "teacher"

    def __init__(
        self, teacher: OnlineTeacher, *, decoding: str = "original", decision_horizon_ms: int = 500
    ):
        if decoding not in ("original", "joint"):
            raise ValueError("不支持的教师解码方式")
        self.teacher = teacher
        self.decoding = decoding
        if type(decision_horizon_ms) is not int or decision_horizon_ms <= 0:
            raise ValueError("决策间隔必须是正整数毫秒")
        self.decision_horizon_ms = decision_horizon_ms
        self.last_frame = -1
        self.tactical_only = False
        self.decision_deadline_ns: int | None = None

    def reset(self, stage: dict, team: list) -> None:
        self.teacher.reset()
        self.last_frame = -1
        self.tactical_only = stage.get("teacher_only") is True
        self.decision_deadline_ns = None

    def paused_state(self) -> dict | None:
        teacher = self.teacher
        if teacher.kind.startswith("vjepa") or teacher.hidden is None:
            return None
        return {"hidden": teacher.hidden.detach().cpu().tolist(), "last_frame": self.last_frame}

    def restore_paused_state(self, state: dict) -> None:
        import torch

        teacher = self.teacher
        last_frame = state.get("last_frame")
        if teacher.kind.startswith("vjepa") or type(last_frame) is not int or last_frame < 0:
            raise ValueError("缺少与当前教师兼容的连续观测状态")
        hidden = torch.as_tensor(state["hidden"], dtype=torch.float32, device=teacher.device)
        temporal = teacher.model.temporal
        if hidden.shape != (temporal.num_layers, 1, temporal.hidden_size):
            raise ValueError("教师连续状态的形状与权重不符")
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError("教师连续状态包含非有限数值")
        teacher.hidden = hidden
        self.last_frame = last_frame
        self.decision_deadline_ns = None

    def candidates(self, observation: Any, history: list[dict]) -> list[dict]:
        self.decision_deadline_ns = None
        features = observation.features
        if not isinstance(features, dict) or "t_ms" not in features:
            raise ValueError("当前观察缺少教师特征")
        now = features.get("observation_ref", {}).get("capture_ns", features["t_ms"])
        if now <= self.last_frame:
            return []  # 同一画面不重复推进历史或重复执行。
        self.last_frame = now
        if self.tactical_only:
            legal = features["legal_target"].copy()
            legal[3:] = False
            features = {**features, "legal_target": legal, "tactical_only": True}
        prefix = features.get("prefix")
        if prefix is None:
            prefix = self.teacher.prefix_image(features["pixels"])
        encoded = self.teacher.encode_prefix(prefix, features)
        if self.decoding == "original" and (
            not self.tactical_only
            or self.teacher.cfg.get("model_schema") in VERSIONED_SCHEMAS
        ):
            actions, delay = self.teacher.original_actions(encoded, features)
        else:
            actions, delay = self.teacher.ranked_actions(encoded, features)
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("教师给出无效延时")
        # 每次预测的延时都以当前帧为原点。用同一帧的延时判断同一帧提出的动作。
        if delay * 1000 > self.decision_horizon_ms or not actions:
            return []
        capture_ns = features.get("observation_ref", {}).get("capture_ns")
        if type(capture_ns) is int and capture_ns >= 0:
            self.decision_deadline_ns = capture_ns + self.decision_horizon_ms * 1_000_000
        return actions

    def acknowledge(self, applied: bool | None) -> None:
        """动作历史由验证台账维护。"""
