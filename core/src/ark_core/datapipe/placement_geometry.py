"""从关卡和干员的静态资料构造选格特征。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..protocol.action import GRID_CHANNELS
from .routefeat import WALK_MODE, walk_route_cells

TERRAIN_CHANNELS = 7
PLACEMENT_CHANNELS = 10
END_DISTANCE_CHANNEL = 13


@dataclass(frozen=True)
class PlacementMap:
    """坐标与 stagefeat 一致，按行存放格子。"""

    rows: int
    cols: int
    cells: np.ndarray
    build: np.ndarray
    walking: np.ndarray
    traffic: np.ndarray


def _shift(array: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """对每格读取相对偏移处的值，图外补零。"""
    rows, cols = array.shape
    result = np.zeros_like(array)
    if abs(dr) < rows and abs(dc) < cols:
        rs, re = max(0, -dr), min(rows, rows - dr)
        cs, ce = max(0, -dc), min(cols, cols - dc)
        result[rs:re, cs:ce] = array[rs + dr : re + dr, cs + dc : ce + dc]
    return result


def _distance(coords: np.ndarray, targets: np.ndarray, diagonal: float) -> np.ndarray:
    if len(targets) == 0:
        return np.ones(len(coords), dtype=np.float32)
    return (np.abs(coords[:, None] - targets).sum(axis=2).min(axis=1) / diagonal).astype(np.float32)


def placement_map(stage: dict[str, Any]) -> PlacementMap:
    """编码合法地形、路线密度和每格到出怪点及防守终点的距离。"""
    rows, cols = int(stage["rows"]), int(stage["cols"])
    grid = np.asarray(stage["grid"], dtype=np.int32).reshape(rows * cols, GRID_CHANNELS)
    build = grid[:, 1].copy()
    coords = np.indices((rows, cols), dtype=np.float32).reshape(2, -1).T
    positions = coords / np.maximum([rows - 1, cols - 1], 1)
    terrain = np.column_stack(
        (positions, grid[:, 0] == 1, build == 1, build == 2, build == 3, grid[:, 2] > 0)
    )

    walking = np.zeros((rows, cols), dtype=np.float32)
    traffic = np.zeros_like(walking)
    for route in stage.get("routes") or []:
        if not route or route["mode"] not in (0, 1):
            continue
        start, end = route["start"], route["end"]
        points = [*start, *(route.get("points") or []), *end]
        trace = {"routes": [{**route, "mode": WALK_MODE, "points": points}]}
        cells = sorted(walk_route_cells(trace, rows, cols))
        if not cells:
            continue
        rr, cc = zip(*cells, strict=True)
        traffic[rr, cc] += 1
        if route["mode"] == WALK_MODE:
            walking[rr, cc] += 1

    block_route = walking > 0
    covered = traffic > 0
    cardinal = ((0, 1), (1, 0), (0, -1), (-1, 0))
    near_route = [_shift(traffic, r, c) for r, c in cardinal]
    near_build = [_shift((build == 2).reshape(rows, cols), r, c) for r, c in cardinal]
    diameter = float(max(1, rows + cols - 2))
    features = np.column_stack(
        (
            terrain,
            grid[:, 3:5],
            block_route.reshape(-1),
            np.log1p(walking.reshape(-1)),
            np.log1p(traffic.reshape(-1)),
            _distance(coords, coords[grid[:, 3] > 0], diameter),
            _distance(coords, coords[grid[:, 4] > 0], diameter),
            _distance(coords, coords[covered.reshape(-1)], diameter),
            *(np.log1p(v.reshape(-1)) for v in near_route),
            *(v.reshape(-1) for v in near_build),
        )
    ).astype(np.float32)
    return PlacementMap(rows, cols, features, build, walking, traffic)


def placement_features(
    stage: PlacementMap,
    allowed_builds: tuple[int, ...],
    right_range: tuple[tuple[int, int], ...],
    *,
    blocks: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回合法格、每格每方向覆盖格数和供模型使用的组合特征。"""
    legal = np.isin(stage.build, allowed_builds)
    block = blocks & (stage.walking.reshape(-1) > 0) & legal
    traffic = stage.traffic
    covered = traffic > 0
    counts = np.zeros((4, stage.rows, stage.cols), dtype=np.float32)
    flow = np.zeros_like(counts)
    for x, y in right_range:
        for direction, (dr, dc) in enumerate(((y, x), (x, -y), (-y, -x), (-x, y))):
            counts[direction] += _shift(covered, dr, dc)
            flow[direction] += _shift(traffic, dr, dc)
    counts = counts.reshape(4, -1).T
    features = np.column_stack(
        (
            block,
            np.log1p(counts),
            np.log1p(flow.reshape(4, -1).T),
            np.full(len(legal), bool(right_range)),
        )
    ).astype(np.float32)
    return legal, counts, features
