"""从当前截图的校准区域识别手牌、场上单位和明确空格。"""

import hashlib
import math
from pathlib import Path
from typing import Any

from .readers import roi


def _patch_vectors(patches):
    import numpy as np

    images = np.asarray(patches, dtype=np.float64)
    centered = images - images.mean(axis=(1, 2), keepdims=True)
    rows = centered.reshape(len(images), -1)
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, length, out=np.zeros_like(rows), where=length > 1e-12)


def _template_scores(crop, reference_shape, vectors):
    import numpy as np

    h, w = reference_shape
    windows = np.lib.stride_tricks.sliding_window_view(crop, (h, w), axis=(0, 1))
    images = windows.transpose(0, 1, 3, 4, 2).reshape(-1, h, w, crop.shape[-1])
    return np.clip((_patch_vectors(images) @ vectors.T).max(axis=0), -1.0, 1.0)


def _agreed_fields(matches):
    return {
        key: value
        for key, value in matches[0].items()
        if all(key in option and option[key] == value for option in matches[1:])
    }


def _read_card(value, values):
    card = dict(value)
    cost_read = card.pop("cost_read", None)
    cost_match = card.pop("cost_match_field", None)
    price_confirmed = (not cost_read or values.get(cost_read) == card.get("cost")) and (
        not cost_match or values.get(cost_match) is True
    )
    if not price_confirmed:
        card.pop("cost", None)
        card.pop("available", None)
    return card


class ScreenUnits:
    """单张截图只记录排他匹配的视觉事实，保留遮挡和候选冲突。"""

    def __init__(self, config: dict, root: Path, size: tuple[int, int]) -> None:
        import numpy as np
        from PIL import Image

        self.scenes: dict[str, dict] = {}
        self.size = size
        for key, scene in config.items():
            hud = None
            if "deployment_hud" in scene:
                from .deployment_hud import DeploymentHud

                if scene.get("hand"):
                    raise ValueError("Choose one calibrated hand reader per scene")
                hud = DeploymentHud(scene["deployment_hud"], root, size)
            rows, cols = scene["rows"], scene["cols"]
            if (
                type(rows) is not int
                or type(cols) is not int
                or min(rows, cols) < 1
                or not scene.get("board_visible_field")
            ):
                raise ValueError("场上单位校准缺少地图尺寸或可见性条件")
            regions = {group: [] for group in ("hand", "deployed", "retreat_confirmations")}
            for group in regions:
                for region in scene.get(group, []):
                    box = roi(region["roi"], size)
                    margin = region.get("template_inset", 0)
                    expected = (
                        (box[2] - box[0] - 2 * margin, box[3] - box[1] - 2 * margin)
                        if (type(margin) is int and margin >= 0)
                        else (0, 0)
                    )
                    if min(expected) <= 0:
                        raise ValueError("单位模板搜索范围无效")
                    cell = region.get("cell")
                    if group == "deployed" and (
                        not isinstance(cell, list)
                        or len(cell) != 2
                        or any(type(i) is not int for i in cell)
                        or not (0 <= cell[0] < cols and 0 <= cell[1] < rows)
                    ):
                        raise ValueError("场上识别区域缺少有效格子坐标")
                    options = []
                    for item in region["templates"]:
                        path = (root / item["image"]).resolve()
                        image_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                        if image_hash != item["sha256"]:
                            raise ValueError("单位模板与校准摘要不符")
                        with Image.open(path) as image:
                            image = image.convert("RGB")
                            if image.size != expected:
                                raise ValueError("单位模板与识别区域尺寸不一致")
                            values = np.array(image)
                        threshold = item["threshold"]
                        if (
                            type(threshold) not in (float, int)
                            or not math.isfinite(threshold)
                            or not 0 < threshold <= 1
                        ):
                            raise ValueError("单位模板识别阈值无效")
                        value = item["value"]
                        if value is not None and (
                            not isinstance(value, dict)
                            or not isinstance(value.get("name"), str)
                            or not value["name"]
                        ):
                            raise ValueError("单位模板缺少经过核实的身份")
                        skill_fields = value.get("skill_fields") if value is not None else None
                        if skill_fields is not None and (
                            group != "deployed"
                            or not isinstance(skill_fields, dict)
                            or any(
                                field not in ("skill_ready", "skill_active")
                                or not self._valid_skill_sources(sources)
                                for field, sources in skill_fields.items()
                            )
                        ):
                            raise ValueError("技能读数必须关联已核实单位及当前画面字段")
                        max_error = item.get("max_mean_pixel_error")
                        if max_error is not None and (
                            margin > 0
                            or type(max_error) not in (float, int)
                            or not math.isfinite(max_error)
                            or not 0 <= max_error <= 255
                        ):
                            raise ValueError("单位模板的像素差阈值无效")
                        options.append((threshold, values, value, max_error))
                    if not options:
                        raise ValueError("单位识别区域缺少校准模板")
                    regions[group].append(
                        {
                            "box": box,
                            "cell": cell,
                            "options": options,
                            "reference_shape": (expected[1], expected[0]),
                            "vectors": _patch_vectors(np.stack([item[1] for item in options])),
                        }
                    )
            coords = [tuple(region["cell"]) for region in regions["deployed"]]
            if len(set(coords)) != len(coords):
                raise ValueError("同一格不能配置多组相互覆盖的区域")
            self.scenes[key] = {
                "deployment_hud": hud,
                "regions": regions,
                "board_visible_field": scene["board_visible_field"],
                "grid_size": rows * cols,
                "dims": (rows, cols),
            }

    @staticmethod
    def _valid_skill_sources(sources: Any) -> bool:
        if isinstance(sources, str):
            return bool(sources)
        return (
            isinstance(sources, list)
            and bool(sources)
            and all(isinstance(name, str) and name for name in sources)
        )

    def capabilities(self, key: str, dimensions: tuple[int, int] | None = None) -> set[str]:
        scene = self.scenes.get(key)
        if not scene or (dimensions is not None and scene["dims"] != dimensions):
            return set()
        regions = scene["regions"]
        available = set()
        if scene["deployment_hud"] is not None:
            available.add("unit_cards")
        for region in regions["hand"]:
            if any(
                value and type(value.get("cost")) is int and value.get("available") is True
                for _, _, value, _ in region["options"]
            ):
                available.add("unit_cards")
        for region in regions["deployed"]:
            options = region["options"]
            if any(value is not None for _, _, value, _ in options):
                available.add("unit_presence_and_location")
            if any(
                value and value.get("direction") in ("Up", "Down", "Left", "Right")
                for _, _, value, _ in options
            ):
                available.add("unit_direction")
            if any(
                value
                and type(value.get("skill_ready")) is bool
                and type(value.get("skill_active")) is bool
                for _, _, value, _ in options
            ):
                available.add("unit_skill")
        if len(regions["deployed"]) == scene["grid_size"] and all(
            any(value is None for _, _, value, _ in region["options"])
            for region in regions["deployed"]
        ):
            available.add("grid_occupancy")
        if regions["retreat_confirmations"]:
            available.add("retreat_event")
        return available

    def read(self, frame: Any, key: str | None, values: dict) -> dict:
        import numpy as np

        if key is None:
            return {}
        scene = self.scenes.get(key)
        if (
            scene is None
            or frame.size != self.size
            or values.get(scene["board_visible_field"]) is not True
        ):
            return {}
        output: dict[str, Any] = {
            "deployed": [],
            "hand": [],
            "observed_empty_cells": [],
            "observed_occupied_cells": [],
            "retreat_confirmations": [],
            "deployed_complete": False,
        }
        for group, regions in scene["regions"].items():
            for region in regions:
                cell = region["cell"]
                crop = np.asarray(frame.crop(region["box"]).convert("RGB"))
                scores = _template_scores(crop, region["reference_shape"], region["vectors"])
                matches = [
                    value
                    for (threshold, template, value, max_error), score in zip(
                        region["options"], scores, strict=True
                    )
                    if score >= threshold
                    and (
                        max_error is None
                        or np.abs(crop.astype(np.int16) - template).mean() <= max_error
                    )
                ]
                if not matches:
                    continue
                if group == "deployed":
                    if all(value is None for value in matches):
                        output["observed_empty_cells"].append(cell.copy())
                    elif all(value is not None for value in matches):
                        output["observed_occupied_cells"].append(cell.copy())
                        if len({value["name"] for value in matches}) != 1:
                            continue
                        agreed = _agreed_fields(matches)
                        for field, sources in agreed.pop("skill_fields", {}).items():
                            if isinstance(sources, str):
                                sources = [sources]
                            signals = {
                                values[name] for name in sources if type(values.get(name)) is bool
                            }
                            if len(signals) == 1:
                                observed = signals.pop()
                                if agreed.get(field, observed) == observed:
                                    agreed[field] = observed
                                else:
                                    agreed.pop(field, None)
                            elif signals:
                                agreed.pop(field, None)
                        output[group].append({**agreed, "col": cell[0], "row": cell[1]})
                    continue
                if any(value is None for value in matches):
                    continue
                if group == "hand":
                    if len({value["name"] for value in matches}) == 1:
                        cards = [_read_card(value, values) for value in matches]
                        output[group].append(_agreed_fields(cards))
                elif all(value == matches[0] for value in matches[1:]):
                    output[group].append(matches[0]["name"])
        names = [value["name"] for value in output["deployed"]]
        repeated = {name for name in names if names.count(name) > 1}
        output["deployed"] = [r for r in output["deployed"] if r["name"] not in repeated]
        output["deployed_complete"] = (
            not repeated and len(names) + len(output["observed_empty_cells"]) == scene["grid_size"]
        )
        if scene["deployment_hud"] is not None:
            output.update(scene["deployment_hud"].read(frame))
        return output
