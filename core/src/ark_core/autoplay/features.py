"""用当前观测构造教师输入；标签、未来帧、结算不属于接口。"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

# stagefeat 的 build_encoding。高低地形与可部署类别分列。
DEPLOYMENT_CATEGORIES = {"MELEE": 1, "RANGED": 2}
BUILD_ALL = 3


@dataclass
class Scene:
    """地图与机制资料由开发者提供，编队练度由当前账号提供。"""

    rows: int
    cols: int
    grid: np.ndarray
    names: list[str]
    static_features: np.ndarray
    static_known: np.ndarray
    conditions: np.ndarray
    conditions_observed: np.ndarray
    conditions_default: np.ndarray
    global_names: list[str]
    deployment_categories: np.ndarray | None = None
    deployed_limit: int | None = None


def current_units(scene: Scene, raw: dict, values: np.ndarray, known: np.ndarray) -> dict:
    """统一画面与同帧核验的在场、位置、朝向和技能状态。"""
    from ark_core.training.observed_units import list_complete
    from ark_core.training.policy_input_v3 import grid_position

    original = raw.get("deployed", [])
    entries = original if isinstance(original, list) else []
    names = Counter(row.get("name") for row in entries)
    deployed = {
        row["name"]: dict(row)
        for row in entries
        if isinstance(row.get("name"), str) and names[row["name"]] == 1
    }
    complete = list_complete(raw, "deployed") and len(deployed) == len(entries)
    for index, name in enumerate(scene.names):
        if names[name] > 1 or not known[index, 0] or values[index, 0] != 1:
            if name in names:
                complete = False
            deployed.pop(name, None)
            continue
        row = deployed.setdefault(name, {"name": name})
        if name not in names:
            complete = False
        direct = grid_position(row, scene.rows, scene.cols)
        alternative = grid_position({"location": row.get("location")}, scene.rows, scene.cols)
        conflict = direct is not None and alternative is not None and direct != alternative
        for key in ("row", "col", "location", "direction", "skill_ready", "skill_active"):
            row.pop(key, None)
        if known[index, 5:7].all() and not conflict:
            row["row"] = round(float(values[index, 5]) * max(1, scene.rows - 1))
            row["col"] = round(float(values[index, 6]) * max(1, scene.cols - 1))
        if known[index, 7:11].all() and values[index, 7:11].sum() == 1:
            row["direction"] = ("Up", "Down", "Left", "Right")[int(values[index, 7:11].argmax())]
        for key, column in (("skill_ready", 11), ("skill_active", 16)):
            if known[index, column]:
                row[key] = bool(values[index, column])
    positions = Counter(grid_position(row, scene.rows, scene.cols) for row in deployed.values())
    for row in deployed.values():
        position = grid_position(row, scene.rows, scene.cols)
        if position is not None and positions[position] > 1:
            complete = False
            for key in ("row", "col", "location"):
                row.pop(key, None)
    flags = {**raw.get("_list_complete", {}), "deployed": complete}
    return {**raw, "deployed": list(deployed.values()), "deployed_complete": complete,
            "_list_complete": flags}


def current_features(
    scene: Scene,
    raw: dict,
    t_ms: int,
    previous_action: dict | None = None,
    *,
    require_observed: bool = False,
) -> dict:
    """复用修正后的观测编码器；不存在动作答案参数。"""
    from ark_core.training.observed_units import summary_state
    from ark_core.training.policy_input_v3 import dynamic_state

    nq, nc, ng = len(scene.names), scene.rows * scene.cols, len(scene.global_names) + 2
    if scene.grid.shape != (nc, 11) or len(set(scene.names)) != nq:
        raise ValueError("地图、格子特征或编队身份不一致")
    if t_ms < 0 or type(t_ms) is not int:
        raise ValueError("观测时刻无效")
    if require_observed and isinstance(raw.get("hand"), list):
        counts = Counter(item.get("name") for item in raw["hand"])
        if any(count > 1 for count in counts.values()):
            raw = {
                **raw,
                "hand": [item for item in raw["hand"] if counts[item.get("name")] == 1],
                "hand_complete": False,
            }
    state, smask = summary_state(raw, 0, 1, nq)
    smask[9] = False
    dynamic, dmask, occupied, occupied_known = dynamic_state(
        raw, scene.names, scene.rows, scene.cols, 100, 10000, 100
    )
    observation = current_units(scene, raw, dynamic, dmask) if require_observed else None
    if observation is not None:
        from .evidence_contract import unit_location

        located = np.asarray(
            [unit_location(observation, name) is not None for name in scene.names], dtype=bool
        )
        dmask[~located, 5:7] = False
    static = np.concatenate(
        [
            scene.static_features * scene.static_known,
            scene.static_known,
            scene.conditions * (scene.conditions_observed | scene.conditions_default),
            scene.conditions_observed,
            scene.conditions_default,
        ],
        -1,
    ).astype(np.float32)
    candidates = np.concatenate([static, dynamic * dmask, dmask], -1).astype(np.float32)
    state_input = np.concatenate([state * smask, smask, [t_ms / 100000.0]]).astype(np.float32)
    cells = np.concatenate(
        [
            scene.grid,
            occupied[:, None] * occupied_known[:, None],
            occupied_known[:, None],
        ],
        -1,
    ).astype(np.float32)
    from ark_core.training.action_legality import target_masks

    complete_dynamic = np.zeros((1, ng + nq, dynamic.shape[-1]), np.float32)
    complete_known = np.zeros_like(complete_dynamic, bool)
    complete_dynamic[0, ng:], complete_known[0, ng:] = dynamic, dmask
    partial = {
        **raw,
        "hand_complete": False,
        "deployed_complete": False,
        "_list_complete": {"hand": False, "deployed": False},
    }
    global_dynamic, global_known, _, _ = dynamic_state(
        partial, scene.global_names, scene.rows, scene.cols, 100, 10000, 100
    )
    global_known[:, 0] = False
    complete_dynamic[0, 1 : ng - 1], complete_known[0, 1 : ng - 1] = (
        global_dynamic,
        global_known,
    )
    present = {r.get("name") for k in ("hand", "deployed") for r in raw.get(k, [])}
    executable = np.zeros(ng + nq, bool)
    executable[ng:] = True
    for index, name in enumerate(scene.global_names, 1):
        if name in present:
            executable[index] = True
    legal = target_masks(complete_dynamic, complete_known, state[None], smask[None], executable)[0]
    build = scene.grid[:, 1]
    legal_cells = ((scene.grid[:, 2] > 0) | (build < 0)) & ~(occupied_known & (occupied == 1))
    deploy_cells_by_target = None
    if observation is not None:
        legal = legal.copy()
        unit, known = complete_dynamic[0], complete_known[0]
        active = known[:, 0] & (unit[:, 0] == 1)
        location_known = known[:, 5] & known[:, 6]
        legal[0] &= known[:, 1] & (unit[:, 1] == 1) & known[:, 2] & (unit[:, 2] == 1)
        legal[0] &= known[:, 4] & bool(smask[0]) & (unit[:, 4] <= state[0])
        legal[1] &= active & location_known & known[:, 11] & (unit[:, 11] == 1)
        legal[2] &= active & location_known
        empty = occupied_known & (occupied == 0)
        legal_cells &= empty & (scene.grid[:, 2] > 0)
        legal_cells &= np.isin(build, [*DEPLOYMENT_CATEGORIES.values(), BUILD_ALL])
        deploy_cells_by_target = np.zeros((ng + nq, nc), bool)
        if scene.deployment_categories is not None:
            categories = np.asarray(scene.deployment_categories)
            if categories.shape != (nq,):
                raise ValueError("部署类别与编队槽位不一致")
            known_category = np.isin(categories, tuple(DEPLOYMENT_CATEGORIES.values()))
            deploy_cells_by_target[ng:] = (
                known_category[:, None]
                & legal_cells[None, :]
                & ((categories[:, None] == build[None, :]) | (build[None, :] == BUILD_ALL))
            )
        legal[0] &= deploy_cells_by_target.any(axis=-1)
        remaining = raw.get("deployment_slots")
        if type(remaining) is int and remaining >= 0:
            if remaining == 0:
                legal[0] = False
        elif scene.deployed_limit is not None:
            deployed = sum(row["name"] in scene.names for row in observation["deployed"])
            if not observation["deployed_complete"] or deployed >= scene.deployed_limit:
                legal[0] = False
        legal[3:, 1:] = False
        legal[3, 0] &= type(raw.get("in_speedup")) is bool
        legal[4, 0] &= type(raw.get("bullet_time_active")) is bool
    else:
        legal[0] &= bool(legal_cells.any())
    feature_dim = scene.static_features.shape[1]
    history = np.zeros(5 + feature_dim + ng + 2 + 5 + 4, np.float32)
    from ark_core.protocol.action import ACTION_TYPES, DIRECTIONS

    aliases = {
        "Deploy": "deploy",
        "Skill": "skill",
        "Retreat": "retreat",
        "SpeedUp": "speed",
        "BulletTime": "bullet_time",
    }
    if previous_action and previous_action.get("type") in aliases:
        history[ACTION_TYPES.index(aliases[previous_action["type"]])] = 1
        at = 5
        name = previous_action.get("name")
        known_target = name in scene.names or name in scene.global_names
        if name in scene.names:
            history[at : at + feature_dim] = scene.static_features[scene.names.index(name)]
        at += feature_dim
        if name in scene.global_names:
            history[at + scene.global_names.index(name) + 1] = 1
        at += ng
        location = previous_action.get("location")
        known_cell = isinstance(location, (tuple, list)) and len(location) == 2
        if isinstance(location, (tuple, list)) and len(location) == 2:
            col, row = location
            history[at : at + 2] = [
                row / max(1, scene.rows - 1),
                col / max(1, scene.cols - 1),
            ]
        at += 2
        direction = previous_action.get("direction")
        if direction in DIRECTIONS:
            history[at + DIRECTIONS.index(direction)] = 1
        history[-4:] = [1, known_target, known_cell, direction in DIRECTIONS]
    values = {
        "state": state_input,
        "candidates": candidates,
        "cells": cells,
        "history": history,
        "legal_target": legal,
        "legal_cells": legal_cells,
        "names": [None, *scene.global_names, None, *scene.names],
        "locations": [[c, r] for r in range(scene.rows) for c in range(scene.cols)],
        "t_ms": t_ms,
        "current_frame_legality": require_observed,
    }
    if observation is not None:
        values["observed"] = observation
        values["deploy_cells_by_target"] = deploy_cells_by_target
    if not all(np.isfinite(values[k]).all() for k in ("state", "candidates", "cells", "history")):
        raise ValueError("观测包含非有限数值")
    return values


def action_allowed(features: dict, action: dict) -> bool:
    """下发前用较新画面重新检查类型、对象和部署参数。"""
    kinds = {"Deploy": 0, "Skill": 1, "Retreat": 2, "SpeedUp": 3, "BulletTime": 4}
    name = action.get("type")
    kind = kinds.get(name) if isinstance(name, str) else None
    if kind is None or features.get("current_frame_legality") is not True:
        return False
    if kind >= 3:
        return bool(features["legal_target"][kind, 0])
    slots = [i for i, name in enumerate(features["names"]) if name == action.get("name")]
    if len(slots) != 1 or not features["legal_target"][kind, slots[0]]:
        return False
    if kind != 0:
        return True
    pos = action.get("location")
    deploy_cells = features.get("deploy_cells_by_target")
    return (
        deploy_cells is not None
        and isinstance(pos, list)
        and len(pos) == 2
        and all(type(x) is int for x in pos)
        and pos in features["locations"]
        and bool(deploy_cells[slots[0], features["locations"].index(pos)])
        and action.get("direction") in ("Right", "Down", "Left", "Up")
    )


def preprocess_rgb(image, hw, padding=(0, 0, 0, 0)):
    """仅去除来源明确声明的边框，再等比保留整幅战场与手牌。"""
    import cv2

    top, bottom, left, right = padding
    height, width = image.shape[:2]
    if (
        any(type(x) is not int or x < 0 for x in padding)
        or top + bottom >= height
        or left + right >= width
    ):
        raise ValueError("画面边框无效")
    image = image[top : height - bottom, left : width - right]
    h, w = hw
    scale = min(w / image.shape[1], h / image.shape[0])
    nw, nh = round(image.shape[1] * scale), round(image.shape[0] * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.empty((h, w, 3), np.float32)
    mean = np.asarray([0.485, 0.456, 0.406], np.float32)
    canvas[:] = mean
    y, x = (h - nh) // 2, (w - nw) // 2
    canvas[y : y + nh, x : x + nw] = resized / 255.0
    return ((canvas - mean) / np.asarray([0.229, 0.224, 0.225], np.float32)).transpose(2, 0, 1)
