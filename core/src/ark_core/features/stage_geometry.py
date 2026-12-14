"""stage_geometry：M1 关卡通用几何先验与 45 维格级张量构造器（纯标准库 + NumPy）。

负责计算：
1. 敌军路径必经度（Route Must-Pass Betweenness / Centrality）与关键咽喉分数
   ``critical_chokepoint_score``（基于可通行拓扑与路障可改道绕行距离增量）；
2. 高台覆盖度（Highland Coverage Prior）：高台格向四向标准 3×3 / 3×4 射程内覆盖的
   地面路径必经格加权面积与多路径交汇度；
3. 对齐 ``v10_4``（37 维）与 ``v11``（45 维）格级静态张量与 ``range_route_cov [H*W, 4]``。
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .mechanics_registry import encode_special_tile, is_tile_ground_walkable

V10_4_CELL_DIM = 37
V11_CELL_DIM = 45

# 标准 3×4 四向朝向覆盖偏置（局部前向 0..3 格，左右 ±1 格）
_STD_3X4_OFFSETS: tuple[tuple[int, int], ...] = tuple(
    (dr, dc) for dr in (-1, 0, 1) for dc in (0, 1, 2, 3)
)
_CARDINAL_DIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (0, -1), (-1, 0))

_NUMERIC_H_TO_STR = {"0": "LOWLAND", "1": "HIGHLAND"}
_NUMERIC_BUILD_TO_INT = {
    "0": 0,
    "NONE": 0,
    "1": 1,
    "MELEE": 1,
    "2": 2,
    "RANGED": 2,
    "3": 3,
    "ALL": 3,
}
_MOVE_CHECKPOINT_TYPES = frozenset(
    {"MOVE", "PATROL_MOVE", "APPEAR_AT_POS", "MAP_OFFSET_MOVE", "0", 0, "6", 6, "2", 2}
)
_WAIT_CHECKPOINT_TYPES = frozenset(
    {
        "WAIT_FOR_SECONDS",
        "WAIT_CURRENT_FRAGMENT_TIME",
        "WAIT_CURRENT_WAVE_TIME",
        "WAIT_BOSSRUSH_WAVE",
        "1",
        1,
        "3",
        3,
        "4",
        4,
    }
)
_DISAPPEAR_CHECKPOINT_TYPES = frozenset({"DISAPPEAR", "5", 5})


def _shift_2d(arr: np.ndarray, dr: int, dc: int) -> np.ndarray:
    rows, cols = arr.shape
    out = np.zeros_like(arr)
    if abs(dr) < rows and abs(dc) < cols:
        rs, re = max(0, -dr), min(rows, rows - dr)
        cs, ce = max(0, -dc), min(cols, cols - dc)
        out[rs:re, cs:ce] = arr[rs + dr : re + dr, cs + dc : ce + dc]
    return out


def _manhattan_dist_to(coords: np.ndarray, targets: np.ndarray, diameter: float) -> np.ndarray:
    if len(targets) == 0:
        return np.ones((len(coords),), dtype=np.float32)
    d = np.abs(coords[:, None, :] - targets[None, :, :]).sum(axis=2).min(axis=1)
    return (d / max(1.0, diameter)).astype(np.float32)


def _euclid_dist_to(coords: np.ndarray, targets: np.ndarray, diameter: float) -> np.ndarray:
    if len(targets) == 0:
        return np.ones((len(coords),), dtype=np.float32)
    d = np.linalg.norm(coords[:, None, :] - targets[None, :, :], axis=-1).min(axis=1)
    return np.clip(d / max(1.0, diameter), 0.0, 1.0).astype(np.float32)


def _bfs_shortest_path(
    walkable: np.ndarray,
    sr: int,
    sc: int,
    er: int,
    ec: int,
    blocked_rc: tuple[int, int] | None = None,
) -> list[tuple[int, int]] | None:
    rows, cols = walkable.shape
    if not (0 <= sr < rows and 0 <= sc < cols and 0 <= er < rows and 0 <= ec < cols):
        return None
    if blocked_rc is not None and ((sr, sc) == blocked_rc or (er, ec) == blocked_rc):
        return None
    if (sr, sc) == (er, ec):
        return [(sr, sc)]
    parent: dict[tuple[int, int], tuple[int, int] | None] = {(sr, sc): None}
    q: deque[tuple[int, int]] = deque([(sr, sc)])
    while q:
        cr, cc = q.popleft()
        if (cr, cc) == (er, ec):
            path: list[tuple[int, int]] = []
            cur: tuple[int, int] | None = (er, ec)
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path
        for dr, dc in _CARDINAL_DIRS:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if blocked_rc is not None and (nr, nc) == blocked_rc:
                continue
            if (nr, nc) in parent:
                continue
            if bool(walkable[nr, nc]) or (nr, nc) == (er, ec):
                parent[(nr, nc)] = (cr, cc)
                q.append((nr, nc))
    return None


def _try_axis_walkable_segment(
    walkable: np.ndarray, r0: int, c0: int, r1: int, c1: int
) -> list[tuple[int, int]] | None:
    if r0 == r1:
        sc = 1 if c1 >= c0 else -1
        seg = [(r0, c) for c in range(c0, c1 + sc, sc)]
        if all(bool(walkable[r, c]) or (r, c) == (r1, c1) for r, c in seg):
            return seg
    elif c0 == c1:
        sr = 1 if r1 >= r0 else -1
        seg = [(r, c0) for r in range(r0, r1 + sr, sr)]
        if all(bool(walkable[r, c]) or (r, c) == (r1, c1) for r, c in seg):
            return seg
    return None


def _rasterize_l_segment(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    cells: list[tuple[int, int]] = []
    sr = 1 if r1 >= r0 else -1
    for r in range(r0, r1 + sr, sr):
        cells.append((r, c0))
    sc = 1 if c1 >= c0 else -1
    for c in range(c0 + sc, c1 + sc, sc):
        cells.append((r1, c))
    return cells


def _extract_route_cells_and_waits(
    route: Mapping[str, Any],
    rows: int,
    cols: int,
    *,
    walkable: np.ndarray,
    routes_bottom_up: bool = True,
) -> tuple[int, list[tuple[int, int]], list[tuple[int, int, float]]]:
    """解析单条路线为 ``(mode [0=WALK,1=FLY,-1=INVALID], 格子序列, 停留点列表)``。"""
    raw_mode = route.get("mode", route.get("motionMode", route.get("motion", -1)))
    if raw_mode in ("WALK", "walk", 0, "0"):
        mode = 0
    elif raw_mode in ("FLY", "fly", 1, "1"):
        mode = 1
    else:
        return -1, [], []

    def _norm_pt(pt: Any) -> tuple[int, int] | None:
        if isinstance(pt, Mapping) and ("row" in pt or "col" in pt):
            rb, cb = int(round(float(pt.get("row", 0)))), int(round(float(pt.get("col", 0))))
        elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
            rb, cb = int(round(float(pt[0]))), int(round(float(pt[1])))
        else:
            return None
        rt = (rows - 1 - rb) if routes_bottom_up else rb
        if 0 <= rt < rows and 0 <= cb < cols:
            return rt, cb
        return (min(max(0, rt), rows - 1), min(max(0, cb), cols - 1))

    start_pt = _norm_pt(route.get("start") if "start" in route else route.get("startPosition"))
    end_pt = _norm_pt(route.get("end") if "end" in route else route.get("endPosition"))

    # 支持已预处理的 stagefeat points 数组
    waypoints: list[tuple[int, int]] = []
    waits: list[tuple[int, int, float]] = []
    if start_pt is not None:
        waypoints.append(start_pt)

    if "points" in route and isinstance(route.get("points"), Sequence):
        pts_flat = [int(x) for x in (route.get("points") or ())]
        for i in range(0, len(pts_flat) - 1, 2):
            pt_n = _norm_pt((pts_flat[i], pts_flat[i + 1]))
            if pt_n is not None and (not waypoints or waypoints[-1] != pt_n):
                waypoints.append(pt_n)
        for wm in route.get("wait_ms") or ():
            if waypoints:
                waits.append((waypoints[-1][0], waypoints[-1][1], float(wm) / 1000.0))
    else:
        cur = start_pt or (0, 0)
        in_tunnel = False
        seg_breaks: set[int] = set()
        for cp in route.get("checkpoints") or ():
            if not isinstance(cp, Mapping):
                continue
            ct = cp.get("type")
            if ct in _DISAPPEAR_CHECKPOINT_TYPES:
                seg_breaks.add(len(waypoints))
                in_tunnel = True
            elif ct in _WAIT_CHECKPOINT_TYPES:
                sec = float(cp.get("time") or 0.0)
                if sec > 0.0 and 0 <= cur[0] < rows and 0 <= cur[1] < cols:
                    waits.append((cur[0], cur[1], sec))
            elif ct in _MOVE_CHECKPOINT_TYPES or str(ct) in ("APPEAR_AT_POS",):
                nxt = _norm_pt(cp.get("pos") if "pos" in cp else cp.get("position"))
                if nxt is not None:
                    if in_tunnel:
                        seg_breaks.add(len(waypoints))
                        in_tunnel = False
                    waypoints.append(nxt)
                    cur = nxt
        if end_pt is not None and (not waypoints or waypoints[-1] != end_pt):
            if not in_tunnel:
                waypoints.append(end_pt)
        cells: list[tuple[int, int]] = []
        for idx in range(len(waypoints) - 1):
            if (idx + 1) in seg_breaks:
                continue
            a, b = waypoints[idx], waypoints[idx + 1]
            if mode == 0:
                sp = _try_axis_walkable_segment(walkable, a[0], a[1], b[0], b[1])
                if sp is None:
                    sp = _bfs_shortest_path(walkable, a[0], a[1], b[0], b[1])
                seg = sp if sp is not None else _rasterize_l_segment(a[0], a[1], b[0], b[1])
            else:
                seg = _rasterize_l_segment(a[0], a[1], b[0], b[1])
            for cell in seg:
                if not cells or cells[-1] != cell:
                    cells.append(cell)
        if not cells and waypoints:
            cells = list(dict.fromkeys(waypoints))
        return mode, cells, waits

    if end_pt is not None and (not waypoints or waypoints[-1] != end_pt):
        waypoints.append(end_pt)
    cells_out: list[tuple[int, int]] = []
    for idx in range(len(waypoints) - 1):
        a, b = waypoints[idx], waypoints[idx + 1]
        if mode == 0:
            sp = _bfs_shortest_path(walkable, a[0], a[1], b[0], b[1])
            seg = sp if sp is not None else _rasterize_l_segment(a[0], a[1], b[0], b[1])
        else:
            seg = _rasterize_l_segment(a[0], a[1], b[0], b[1])
        for cell in seg:
            if not cells_out or cells_out[-1] != cell:
                cells_out.append(cell)
    if not cells_out and waypoints:
        cells_out = list(dict.fromkeys(waypoints))
    return mode, cells_out, waits


@dataclass(frozen=True)
class StageGeometryPrior:
    """单关完整静态地形与 M1 路径必经度/高台覆盖度几何先验。"""

    stage_id: str
    rows: int
    cols: int
    tile_keys_grid: tuple[tuple[str, ...], ...]
    walkable_grid: np.ndarray  # [H, W] bool
    build_grid: np.ndarray  # [H*W] int32 (0=NONE,1=MELEE,2=RANGED,3=ALL)
    legal_cells: np.ndarray  # [H*W] bool
    highland_cells: frozenset[int]
    route_must_pass: np.ndarray  # [H*W] float32（敌军路径必经度，归一化/对数加权）
    critical_chokepoint_score: np.ndarray  # [H*W] float32（咽喉/阻塞绕行惩罚）
    highland_coverage_prior: np.ndarray  # [H*W] float32（高台 3×4 四向最优覆盖必经格加权面积）
    highland_route_intersection: np.ndarray  # [H*W] float32（高台覆盖多路径交汇度）
    static_cells_37: np.ndarray  # [H*W, 37] float32（对齐 v10_4）
    static_cells_45: np.ndarray  # [H*W, 45] float32（对齐 v11）
    stage_opts_6: np.ndarray  # [6] float32
    stage_global_prior_16: np.ndarray  # [16] float32（供 SquadBuilder / 关级汇总消费）
    walking_grid: np.ndarray | None = None  # [H, W] float32（每格地面敌军路线数）
    traffic_grid: np.ndarray | None = None  # [H, W] float32（每格敌军总路线数=地面+空中）


def compute_stage_geometry_priors(
    stage: Mapping[str, Any],
    *,
    devices: Sequence[Mapping[str, Any]] = (),
    forbid_rc: Iterable[tuple[int, int]] = (),
    elite_enemy_ids: Iterable[str] = (),
    ranged_enemy_ids: Iterable[str] = (),
    routes_bottom_up: bool = True,
) -> StageGeometryPrior:
    """从关卡字典计算全量静态格级张量与敌军路径必经度/高台覆盖度先验（纯 NumPy）。"""
    sid = str(stage.get("stage_id") or stage.get("stageId") or "")
    raw_grid = stage.get("grid") or ()
    rows = int(stage.get("rows") or len(raw_grid) or 1)
    cols = int(stage.get("cols") or (len(raw_grid[0]) if raw_grid else 1))
    n_cells = rows * cols

    tile_keys_list: list[tuple[str, ...]] = []
    h_arr = np.zeros((n_cells,), dtype=np.int32)
    b_arr = np.zeros((n_cells,), dtype=np.int32)
    deploy_arr = np.zeros((n_cells,), dtype=np.float32)
    start_arr = np.zeros((n_cells,), dtype=np.float32)
    end_arr = np.zeros((n_cells,), dtype=np.float32)
    walkable = np.ones((rows, cols), dtype=np.bool_)
    special_8 = np.zeros((n_cells, 8), dtype=np.float32)
    highlands: set[int] = set()

    for r in range(rows):
        row_raw = raw_grid[r] if r < len(raw_grid) and isinstance(raw_grid[r], Sequence) else ()
        row_names: list[str] = []
        for c in range(cols):
            cell = row_raw[c] if c < len(row_raw) and isinstance(row_raw[c], Mapping) else {}
            tkey = str(cell.get("key") or cell.get("tileKey") or "tile_road")
            row_names.append(tkey)
            raw_h = str(cell.get("h") or cell.get("heightType") or "LOWLAND")
            h_norm = _NUMERIC_H_TO_STR.get(raw_h, raw_h).upper()
            raw_b = str(cell.get("build") or cell.get("buildableType") or "NONE")
            b_int = _NUMERIC_BUILD_TO_INT.get(raw_b.upper(), 0)
            idx = r * cols + c
            h_arr[idx] = 1 if h_norm == "HIGHLAND" else 0
            b_arr[idx] = b_int
            deploy_arr[idx] = 1.0 if b_int in (1, 2, 3) else 0.0
            if tkey in ("tile_start", "tile_flystart") or "start" in tkey:
                start_arr[idx] = 1.0
            if (
                tkey == "tile_end"
                or tkey.endswith("_end")
                or tkey.startswith("tile_end_")
                or tkey == "tile_enemygoal"
            ):
                end_arr[idx] = 1.0
            if h_arr[idx] == 1 or "wall" in tkey:
                highlands.add(idx)
            walkable[r, c] = is_tile_ground_walkable(tkey, h_norm)
            special_8[idx] = encode_special_tile(tkey)
        tile_keys_list.append(tuple(row_names))

    forbid_set = {
        (int(r), int(c)) for r, c in forbid_rc if 0 <= int(r) < rows and 0 <= int(c) < cols
    }
    legal_cells = deploy_arr > 0.5
    for fr, fc in forbid_set:
        legal_cells[fr * cols + fc] = False

    # 解析路线与出怪加权；若无显式 routes 则按红门->蓝门拓扑兜底
    raw_routes: list[Any] = list(stage.get("routes") or ())
    effective_routes_bottom_up = bool(routes_bottom_up)
    if not raw_routes:
        s_pts = [(idx // cols, idx % cols) for idx in np.flatnonzero(start_arr > 0.5).tolist()]
        e_pts = [(idx // cols, idx % cols) for idx in np.flatnonzero(end_arr > 0.5).tolist()]
        if s_pts and e_pts:
            effective_routes_bottom_up = False
            for sr, sc in s_pts[:8]:
                best_ep = min(e_pts, key=lambda ep: abs(ep[0] - sr) + abs(ep[1] - sc))
                raw_routes.append(
                    {
                        "motionMode": "WALK",
                        "startPosition": {"row": sr, "col": sc},
                        "endPosition": {"row": best_ep[0], "col": best_ep[1]},
                    }
                )
    spawns = stage.get("spawns") or ()
    elite_set = set(elite_enemy_ids)
    ranged_set = set(ranged_enemy_ids)

    route_weight = np.ones((len(raw_routes),), dtype=np.float32)
    route_ground_spawns = np.zeros((len(raw_routes),), dtype=np.float32)
    route_early_spawns = np.zeros((len(raw_routes),), dtype=np.float32)
    route_elite_spawns = np.zeros((len(raw_routes),), dtype=np.float32)
    route_ranged_spawns = np.zeros((len(raw_routes),), dtype=np.float32)

    if spawns:
        route_weight.fill(0.0)
        for sp in spawns:
            if not isinstance(sp, Mapping):
                continue
            ridx_raw = sp.get("route") if "route" in sp else sp.get("routeIndex")
            ridx = int(ridx_raw if ridx_raw is not None else 0)
            if not (0 <= ridx < len(raw_routes)):
                continue
            cnt = float(max(1, int(sp.get("count") or 1)))
            t_raw = sp.get("t_ms")
            t_ms = float(t_raw) if t_raw is not None else (float(sp.get("t") or 0.0) * 1000.0)
            eid = str(sp.get("enemy_id") or sp.get("enemy") or "")
            route_weight[ridx] += cnt
            route_ground_spawns[ridx] += cnt
            if t_ms <= 30000.0:
                route_early_spawns[ridx] += cnt
            if eid in elite_set:
                route_elite_spawns[ridx] += cnt
            if eid in ranged_set:
                route_ranged_spawns[ridx] += cnt

    walking_2d = np.zeros((rows, cols), dtype=np.float32)
    traffic_2d = np.zeros((rows, cols), dtype=np.float32)
    grid_sp = np.zeros((6, rows, cols), dtype=np.float32)
    must_pass_2d = np.zeros((rows, cols), dtype=np.float32)
    route_distinct_2d = np.zeros((rows, cols), dtype=np.float32)
    chokepoint_2d = np.zeros((rows, cols), dtype=np.float32)

    parsed_ground_endpoints: list[
        tuple[tuple[int, int], tuple[int, int], float, list[tuple[int, int]]]
    ] = []
    total_w = 0.0
    fly_cnt = 0.0

    for ridx, r_obj in enumerate(raw_routes):
        if not isinstance(r_obj, Mapping):
            continue
        mode, r_cells, waits = _extract_route_cells_and_waits(
            r_obj,
            rows,
            cols,
            walkable=walkable,
            routes_bottom_up=effective_routes_bottom_up,
        )
        if mode not in (0, 1) or not r_cells:
            continue
        w_r = (
            float(route_weight[ridx])
            if ridx < len(route_weight) and route_weight[ridx] > 0.0
            else (1.0 if not spawns else 0.0)
        )
        if w_r <= 0.0 and spawns:
            continue
        w_eff = max(1.0, w_r)
        total_w += w_eff
        uniq_cells = list(dict.fromkeys(r_cells))
        for rr, cc in uniq_cells:
            traffic_2d[rr, cc] += 1.0
            route_distinct_2d[rr, cc] += 1.0
            must_pass_2d[rr, cc] += w_eff
            if mode == 0:
                walking_2d[rr, cc] += 1.0
                grid_sp[0, rr, cc] += route_ground_spawns[ridx] if spawns else 1.0
            else:
                grid_sp[1, rr, cc] += route_ground_spawns[ridx] if spawns else 1.0
            grid_sp[2, rr, cc] += route_early_spawns[ridx]
            grid_sp[3, rr, cc] += route_elite_spawns[ridx]
            grid_sp[4, rr, cc] += route_ranged_spawns[ridx]
        if mode == 1:
            fly_cnt += route_ground_spawns[ridx] if spawns else 1.0
        else:
            parsed_ground_endpoints.append((r_cells[0], r_cells[-1], w_eff, uniq_cells))
        for wr, wc, wsec in waits:
            if 0 <= wr < rows and 0 <= wc < cols:
                grid_sp[5, wr, wc] = max(grid_sp[5, wr, wc], wsec)

    # 归一化路径必经度
    route_must_pass = (must_pass_2d.reshape(-1) / max(1.0, total_w)).astype(np.float32)

    # 关键咽喉分数：按去重后的 (起点, 终点) 对仅在最短路径格上检测阻塞绕行增量（极速精确）
    if parsed_ground_endpoints:
        pair_weights: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
        for sp_pt, ep_pt, w_eff, _uniq in parsed_ground_endpoints:
            pair_weights[(sp_pt, ep_pt)] = pair_weights.get((sp_pt, ep_pt), 0.0) + w_eff

        walk_list = walkable.reshape(-1).tolist()

        def _fast_bfs_len(s_r: int, s_c: int, e_r: int, e_c: int, blk_idx: int) -> int | None:
            s_i = s_r * cols + s_c
            e_i = e_r * cols + e_c
            if s_i == blk_idx or e_i == blk_idx:
                return None
            if s_i == e_i:
                return 1
            dist_arr = [-1] * n_cells
            dist_arr[s_i] = 1
            q_fast = [s_i]
            head = 0
            while head < len(q_fast):
                cur = q_fast[head]
                head += 1
                d_cur = dist_arr[cur]
                r_c = cur // cols
                c_c = cur - r_c * cols
                if c_c + 1 < cols:
                    nxt = cur + 1
                    if nxt != blk_idx and dist_arr[nxt] == -1 and (walk_list[nxt] or nxt == e_i):
                        if nxt == e_i:
                            return d_cur + 1
                        dist_arr[nxt] = d_cur + 1
                        q_fast.append(nxt)
                if c_c > 0:
                    nxt = cur - 1
                    if nxt != blk_idx and dist_arr[nxt] == -1 and (walk_list[nxt] or nxt == e_i):
                        if nxt == e_i:
                            return d_cur + 1
                        dist_arr[nxt] = d_cur + 1
                        q_fast.append(nxt)
                if r_c + 1 < rows:
                    nxt = cur + cols
                    if nxt != blk_idx and dist_arr[nxt] == -1 and (walk_list[nxt] or nxt == e_i):
                        if nxt == e_i:
                            return d_cur + 1
                        dist_arr[nxt] = d_cur + 1
                        q_fast.append(nxt)
                if r_c > 0:
                    nxt = cur - cols
                    if nxt != blk_idx and dist_arr[nxt] == -1 and (walk_list[nxt] or nxt == e_i):
                        if nxt == e_i:
                            return d_cur + 1
                        dist_arr[nxt] = d_cur + 1
                        q_fast.append(nxt)
            return None

        chokepoint_flat = np.zeros((n_cells,), dtype=np.float32)
        for (sp_pt, ep_pt), w_pair in pair_weights.items():
            sp_path = _bfs_shortest_path(walkable, sp_pt[0], sp_pt[1], ep_pt[0], ep_pt[1])
            if not sp_path or len(sp_path) <= 2:
                continue
            b_len = len(sp_path)
            for cr, cc in sp_path[1:-1]:
                blk_idx = cr * cols + cc
                alt_len = _fast_bfs_len(sp_pt[0], sp_pt[1], ep_pt[0], ep_pt[1], blk_idx)
                if alt_len is None:
                    chokepoint_flat[blk_idx] += w_pair * 1.0
                else:
                    delta = max(0, alt_len - b_len)
                    if delta > 0:
                        chokepoint_flat[blk_idx] += w_pair * min(
                            1.0, float(delta) / float(max(2, b_len))
                        )
        chokepoint_2d = (chokepoint_flat / max(1.0, total_w)).reshape(rows, cols)

    critical_chokepoint = np.clip(chokepoint_2d.reshape(-1), 0.0, 2.0).astype(np.float32)

    # 高台覆盖度先验：高台格向四向 3×4 射程覆盖到的地面路径必经格加权面积与多路径交汇度
    must_pass_ground_2d = np.where(walking_2d > 0.0, must_pass_2d / max(1.0, total_w), 0.0)
    highland_cov_2d = np.zeros((rows, cols), dtype=np.float32)
    highland_inter_2d = np.zeros((rows, cols), dtype=np.float32)
    max_3x4_area = float(len(_STD_3X4_OFFSETS))
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if idx not in highlands:
                continue
            best_area = 0.0
            best_inter = 0.0
            for d_idx in range(4):
                cov_sum = 0.0
                inter_max = 0.0
                for lr, lc in _STD_3X4_OFFSETS:
                    # local (lr, lc) -> rotated world (dr, dc)
                    if d_idx == 0:  # RIGHT
                        dr, dc = lr, lc
                    elif d_idx == 1:  # DOWN
                        dr, dc = lc, -lr
                    elif d_idx == 2:  # LEFT
                        dr, dc = -lr, -lc
                    else:  # UP
                        dr, dc = -lc, lr
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and walking_2d[nr, nc] > 0.0:
                        cov_sum += float(must_pass_ground_2d[nr, nc])
                        inter_max = max(inter_max, float(route_distinct_2d[nr, nc]))
                best_area = max(best_area, cov_sum)
                best_inter = max(best_inter, inter_max)
            highland_cov_2d[r, c] = min(1.0, best_area / max(1.0, max_3x4_area * 0.25))
            highland_inter_2d[r, c] = min(1.0, best_inter / max(1.0, float(len(raw_routes))))

    highland_coverage = highland_cov_2d.reshape(-1).astype(np.float32)
    highland_intersection = highland_inter_2d.reshape(-1).astype(np.float32)

    # ---- 构建 37 维 v10_4 同构 static_cells_37 ----
    coords = np.indices((rows, cols), dtype=np.float32).reshape(2, -1).T
    positions = coords / np.maximum([rows - 1, cols - 1], 1)
    diameter = float(max(1, rows + cols - 2))
    euclid_diam = float(max(1.0, math.hypot(max(0, rows - 1), max(0, cols - 1))))

    block_route = (walking_2d > 0).reshape(-1).astype(np.float32)
    covered = (traffic_2d > 0).reshape(-1)
    near_route = [_shift_2d(traffic_2d, dr, dc).reshape(-1) for dr, dc in _CARDINAL_DIRS]
    ranged_2d = (b_arr == 2).reshape(rows, cols).astype(np.float32)
    near_ranged = [_shift_2d(ranged_2d, dr, dc).reshape(-1) for dr, dc in _CARDINAL_DIRS]

    placement_23 = np.column_stack(
        (
            positions[:, 0],
            positions[:, 1],
            (h_arr == 1).astype(np.float32),
            (b_arr == 1).astype(np.float32),
            (b_arr == 2).astype(np.float32),
            (b_arr == 3).astype(np.float32),
            deploy_arr,
            start_arr,
            end_arr,
            block_route,
            np.log1p(walking_2d.reshape(-1)),
            np.log1p(traffic_2d.reshape(-1)),
            _manhattan_dist_to(coords, coords[start_arr > 0.5], diameter),
            _manhattan_dist_to(coords, coords[end_arr > 0.5], diameter),
            _manhattan_dist_to(coords, coords[covered], diameter),
            *(np.log1p(v) for v in near_route),
            *near_ranged,
        )
    ).astype(np.float32)

    history_6 = np.zeros((n_cells, 6), dtype=np.float32)
    spawn_8 = np.zeros((n_cells, 8), dtype=np.float32)
    spawn_8[:, :6] = np.log1p(grid_sp.reshape(6, -1).T)
    spawn_8[:, 6] = _euclid_dist_to(coords, coords[start_arr > 0.5], euclid_diam)
    spawn_8[:, 7] = _euclid_dist_to(coords, coords[end_arr > 0.5], euclid_diam)

    cells_37 = np.concatenate((placement_23, history_6, spawn_8), axis=1).astype(np.float32)

    # ---- 构建 8 维 M1 新增通用通道 → static_cells_45 ----
    device_here = np.zeros((n_cells,), dtype=np.float32)
    for dev in devices:
        if not isinstance(dev, Mapping):
            continue
        dr = dev.get("row")
        dc = dev.get("col")
        if isinstance(dr, (int, np.integer)) and isinstance(dc, (int, np.integer)):
            ri, ci = int(dr), int(dc)
            if 0 <= ri < rows and 0 <= ci < cols:
                device_here[ri * cols + ci] = 1.0

    rcm_affinity = special_8[:, 6]
    hazard_or_cold = np.clip(special_8[:, 0] + special_8[:, 1], 0.0, 1.0)
    tactical_or_forbid = np.clip(
        special_8[:, 2] + special_8[:, 3] + special_8[:, 4] + special_8[:, 5] + special_8[:, 7],
        0.0,
        2.0,
    )
    m1_extra_8 = np.column_stack(
        (
            route_must_pass,
            critical_chokepoint,
            highland_coverage,
            highland_intersection,
            device_here,
            rcm_affinity,
            hazard_or_cold,
            tactical_or_forbid,
        )
    ).astype(np.float32)
    cells_45 = np.concatenate((cells_37, m1_extra_8), axis=1).astype(np.float32)

    # ---- 6 维 stage_opts 与 16 维全局先验摘要 ----
    raw_opts = stage.get("options")
    options: Mapping[str, Any] = raw_opts if isinstance(raw_opts, Mapping) else {}
    cost_inc = float(options.get("costIncreaseTime") or stage.get("opt_cost_increase_time") or 1.0)
    dp_rate = 1.0 / max(cost_inc, 0.25) if cost_inc < 1e6 else 0.0
    init_c = float(options.get("initialCost") or stage.get("opt_initial_cost") or 10.0)
    max_c = float(options.get("maxCost") or stage.get("opt_max_cost") or 99.0)
    char_lim = float(options.get("characterLimit") or stage.get("opt_character_limit") or 8.0)
    max_life = float(options.get("maxLifePoint") or stage.get("opt_max_life_point") or 3.0)
    n_sp = (
        float(sum(max(1, int(sp.get("count") or 1)) for sp in spawns if isinstance(sp, Mapping)))
        if spawns
        else 0.0
    )

    stage_opts_6 = np.asarray(
        [
            float(np.clip(init_c / 30.0, 0.0, 3.0)),
            float(np.clip(max_c / 99.0, 0.0, 3.0)),
            float(np.clip(dp_rate, 0.0, 4.0)),
            float(np.clip(char_lim / 12.0, 0.0, 3.0)),
            float(math.log1p(n_sp) / 5.0),
            float(fly_cnt / max(n_sp, 1.0)),
        ],
        dtype=np.float32,
    )

    melee_cnt = float(np.sum((b_arr == 1) | (b_arr == 3)))
    ranged_cnt = float(np.sum((b_arr == 2) | (b_arr == 3)))
    stage_global_16 = np.asarray(
        [
            melee_cnt / float(max(1, n_cells)),
            ranged_cnt / float(max(1, n_cells)),
            float(np.mean(route_must_pass)),
            float(np.max(route_must_pass)) if n_cells else 0.0,
            float(np.sum(critical_chokepoint > 0.5)) / float(max(1, n_cells)),
            float(np.max(critical_chokepoint)) if n_cells else 0.0,
            float(np.mean(highland_coverage[list(highlands)])) if highlands else 0.0,
            float(np.max(highland_coverage)) if n_cells else 0.0,
            float(np.max(highland_intersection)) if n_cells else 0.0,
            float(np.sum(device_here > 0.5)) / float(max(1, n_cells)),
            float(np.sum(special_8[:, 0] > 0.5)) / float(max(1, n_cells)),  # hazard
            float(np.sum(special_8[:, 1] > 0.5)) / float(max(1, n_cells)),  # cold
            float(np.sum(special_8[:, 3] > 0.5)) / float(max(1, n_cells)),  # stealth brush
            float(np.sum(special_8[:, 4] > 0.5)) / float(max(1, n_cells)),  # pit/water
            float(np.sum(special_8[:, 5] > 0.5)) / float(max(1, n_cells)),  # tunnel
            min(1.0, max_life / 10.0),
        ],
        dtype=np.float32,
    )

    return StageGeometryPrior(
        stage_id=sid,
        rows=rows,
        cols=cols,
        tile_keys_grid=tuple(tile_keys_list),
        walkable_grid=walkable,
        build_grid=b_arr,
        legal_cells=legal_cells,
        highland_cells=frozenset(highlands),
        route_must_pass=route_must_pass,
        critical_chokepoint_score=critical_chokepoint,
        highland_coverage_prior=highland_coverage,
        highland_route_intersection=highland_intersection,
        static_cells_37=cells_37,
        static_cells_45=cells_45,
        stage_opts_6=stage_opts_6,
        stage_global_prior_16=stage_global_16,
        walking_grid=walking_2d.astype(np.float32),
        traffic_grid=traffic_2d.astype(np.float32),
    )


def compute_operator_pair_features_10(
    range_pts: Iterable[tuple[int, int]],
    *,
    rows: int,
    cols: int,
    build_grid: np.ndarray,
    walking_grid: np.ndarray,
    traffic_grid: np.ndarray,
    position: str = "",
    op_blocks: bool = False,
) -> np.ndarray:
    """计算与 ``placement_features`` 同构的 10 维单干员格级空间先验 ``[H*W, 10]``。

    通道布局严格对齐 ``UnifiedTacticalPolicy`` / ``v11_model._calc_soft_biases`` 期望：
    - ``[0]``: 地面阻挡标记 ``op_blocks & (walking_grid > 0) & legal_build``；
    - ``[1:5]``: 四向（RIGHT/DOWN/LEFT/UP）覆盖的敌军路线格数 ``log1p(cov_4)``
      （纯敌军路线，无敌方路线方向严格为 ``0.0``，不含高台杂讯）；
    - ``[5:9]``: 四向射程覆盖的敌军路线流量 ``log1p(flow_4)``（无敌方路线方向严格为 ``0.0``）；
    - ``[9]``: ``has_range`` 标记（存在有效射程点为 ``1.0``，否则 ``0.0``）。
    """
    n_cells = int(rows) * int(cols)
    out = np.zeros((n_cells, 10), dtype=np.float32)
    b_flat = np.asarray(build_grid, dtype=np.int32).reshape(-1)
    walk_2d = np.asarray(walking_grid, dtype=np.float32).reshape(rows, cols)
    traf_2d = np.asarray(traffic_grid, dtype=np.float32).reshape(rows, cols)

    pos_u = str(position or "").strip().upper()
    if pos_u == "MELEE":
        allowed = (1, 3)
    elif pos_u == "RANGED":
        allowed = (2, 3)
    else:
        allowed = (1, 2, 3)
    legal_build = np.isin(b_flat, allowed)
    if bool(op_blocks):
        out[:, 0] = ((walk_2d.reshape(-1) > 0.0) & legal_build).astype(np.float32)

    pts = list(range_pts)
    if not pts:
        return out

    covered = (traf_2d > 0.0).astype(np.float32)
    counts = np.zeros((4, rows, cols), dtype=np.float32)
    flow = np.zeros((4, rows, cols), dtype=np.float32)
    for lr, lc in pts:
        ri, ci = int(lr), int(lc)
        for d_idx, (dr, dc) in enumerate(((ri, ci), (ci, -ri), (-ri, -ci), (-ci, ri))):
            counts[d_idx] += _shift_2d(covered, dr, dc)
            flow[d_idx] += _shift_2d(traf_2d, dr, dc)

    out[:, 1:5] = np.log1p(counts.reshape(4, -1).T)
    out[:, 5:9] = np.log1p(flow.reshape(4, -1).T)
    out[:, 9] = 1.0
    return out


def compute_range_route_coverage_4(
    range_pts: Iterable[tuple[int, int]],
    *,
    rows: int,
    cols: int,
    route_must_pass: np.ndarray,
    chokepoint_score: np.ndarray,
    highland_coverage: np.ndarray,
    walkable_grid: np.ndarray,
) -> np.ndarray:
    """为单个干员配置计算每格四向攻击范围与路径必经度/咽喉/协同覆盖 ``[H*W, 4]``（SPEC §1.2）。

    四通道依次为四向（RIGHT/DOWN/LEFT/UP）最优覆盖的加权路径必经度，
    或每格在四向旋转射程下覆盖的 ``(must_pass + 0.5*chokepoint + 0.25*highland)`` 均值。
    """
    n_cells = rows * cols
    out = np.zeros((n_cells, 4), dtype=np.float32)
    pts = list(range_pts)
    if not pts:
        return out
    mp_2d = route_must_pass.reshape(rows, cols)
    cp_2d = chokepoint_score.reshape(rows, cols)
    hl_2d = highland_coverage.reshape(rows, cols)
    walk_f = walkable_grid.astype(np.float32)
    comb = mp_2d * (0.5 + 0.5 * walk_f) + 0.5 * cp_2d + 0.25 * hl_2d
    norm_den = float(max(1, len(pts)))

    for d_idx in range(4):
        acc = np.zeros((rows, cols), dtype=np.float32)
        for lr, lc in pts:
            if d_idx == 0:
                dr, dc = int(lr), int(lc)
            elif d_idx == 1:
                dr, dc = int(lc), -int(lr)
            elif d_idx == 2:
                dr, dc = -int(lr), -int(lc)
            else:
                dr, dc = -int(lc), int(lr)
            acc += _shift_2d(comb, dr, dc)
        out[:, d_idx] = np.clip(acc.reshape(-1) / norm_den, 0.0, 2.0)
    return out
