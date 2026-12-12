"""tile_map：720p 战斗相机透视几何网格投影与单应标定映射。

坐标系约定：
- ``core`` 网格坐标 `(row, col)`：`row=0` 在地图最上方（屏幕上方），向下递增至 `rows-1`；
  `col=0` 在地图最左侧（屏幕左侧），向右递增至 `cols-1`。
- ``gamedata`` 坐标：可使用 :func:`gamedata_row_to_core_row` 与
  :func:`core_row_to_gamedata_row` 显式互转（`core_row = rows - 1 - gamedata_row`）。
- 世界坐标 `(X, Y, Z)`：
  `X = (col - (cols - 1) / 2) * tile_size`（向右为正）
  `Y = ((rows - 1) / 2 - row) * tile_size`（向上/远离相机为正）
  `Z = elevation`（地面 `0.0`，高台典型值 `0.4`）
- 720p 基线分辨率：`1280×720`（16:9），支持任意分辨率等比/非等比缩放与 4+ 点 DLT 单应标定。
"""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

OriginConvention = Literal["top_left", "bottom_left"]

BASELINE_720P_WIDTH = 1280
BASELINE_720P_HEIGHT = 720
DEFAULT_HIGHLAND_ELEVATION = 0.40
DEFAULT_SIDE_HIGHLAND_Y_OFFSET_720P = 22.0


def gamedata_row_to_core_row(gamedata_row: int | float, rows: int) -> float:
    """将 GameData（底原点 `row=0` 在下）行号转为 core（顶原点 `row=0` 在上）行号。"""
    return float(rows - 1) - float(gamedata_row)


def core_row_to_gamedata_row(core_row: int | float, rows: int) -> float:
    """将 core（顶原点 `row=0` 在上）行号转为 GameData（底原点 `row=0` 在下）行号。"""
    return float(rows - 1) - float(core_row)


@dataclass(frozen=True)
class TileHit:
    """屏幕像素反投影到棋盘平面的结果。"""

    row_float: float
    col_float: float
    row: int
    col: int
    in_bounds: bool
    elevation: float


@dataclass(frozen=True)
class CameraIntrinsics:
    """针孔相机内参。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(
        cls,
        width: int = BASELINE_720P_WIDTH,
        height: int = BASELINE_720P_HEIGHT,
        fov_y_deg: float = 38.0,
        cx_ratio: float = 0.5,
        cy_ratio: float = 0.48,
    ) -> CameraIntrinsics:
        """由垂直视场角（度）与光心比例构造内参。"""
        if width <= 0 or height <= 0:
            raise ValueError(f"分辨率必须为正，收到 {width}x{height}")
        if not (5.0 <= fov_y_deg <= 140.0):
            raise ValueError(f"fov_y_deg 超出合理范围: {fov_y_deg}")
        fy = (height * 0.5) / math.tan(math.radians(fov_y_deg * 0.5))
        fx = fy
        return cls(
            width=int(width),
            height=int(height),
            fx=float(fx),
            fy=float(fy),
            cx=float(width * cx_ratio),
            cy=float(height * cy_ratio),
        )

    def matrix(self) -> np.ndarray:
        """返回 3×3 内参矩阵 `K`。"""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def scaled(self, new_width: int, new_height: int) -> CameraIntrinsics:
        """按目标分辨率缩放内参（适配 720p ↔ 1080p 等不同画幅）。"""
        if new_width <= 0 or new_height <= 0:
            raise ValueError(f"目标分辨率必须为正，收到 {new_width}x{new_height}")
        sx = float(new_width) / float(self.width)
        sy = float(new_height) / float(self.height)
        return CameraIntrinsics(
            width=int(new_width),
            height=int(new_height),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
        )


@dataclass(frozen=True)
class CameraExtrinsics:
    """战斗相机外参（世界坐标系观察参数）。

    `pitch_deg` 为相机光轴相对水平面的俯仰角（例如 `58°` 表示向下俯视 `58°`，
    `90°` 为垂直正射俯视）；`yaw_deg` / `roll_deg` 为可选航向/滚转微调。
    """

    target_x: float = 0.0
    target_y: float = 0.0
    target_z: float = 0.0
    distance: float = 13.0
    pitch_deg: float = 58.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0

    def camera_position(self) -> np.ndarray:
        """计算相机光心在世界坐标系中的位置 `C [3]`。"""
        pitch = math.radians(self.pitch_deg)
        yaw = math.radians(self.yaw_deg)
        horiz = self.distance * math.cos(pitch)
        cx = self.target_x - horiz * math.sin(yaw)
        cy = self.target_y - horiz * math.cos(yaw)
        cz = self.target_z + self.distance * math.sin(pitch)
        return np.array([cx, cy, cz], dtype=np.float64)

    def rotation_matrix(self) -> np.ndarray:
        """构造世界到相机坐标系的 3×3 正交旋转矩阵 `R`（`x` 右、`y` 下、`z` 前）。"""
        cam_pos = self.camera_position()
        target = np.array([self.target_x, self.target_y, self.target_z], dtype=np.float64)
        forward = target - cam_pos
        norm_f = float(np.linalg.norm(forward))
        if norm_f < 1e-9:
            raise ValueError("相机位置与目标点重合")
        z_cam = forward / norm_f

        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(z_cam, world_up))) > 0.999:
            yaw = math.radians(self.yaw_deg)
            world_up = np.array([math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)

        x_cam = np.cross(z_cam, world_up)
        x_cam = x_cam / float(np.linalg.norm(x_cam))
        y_cam = np.cross(z_cam, x_cam)
        y_cam = y_cam / float(np.linalg.norm(y_cam))

        if abs(self.roll_deg) > 1e-9:
            roll = math.radians(self.roll_deg)
            cr, sr = math.cos(roll), math.sin(roll)
            x_r = cr * x_cam + sr * y_cam
            y_r = -sr * x_cam + cr * y_cam
            x_cam, y_cam = x_r, y_r

        # R 的三行分别是相机 x(右), y(下), z(前) 轴在世界系下的单位向量
        return np.stack((x_cam, y_cam, z_cam), axis=0)


class BattleCameraModel:
    """720p 战斗场景透视几何网格投影器（正/逆解析精确互逆）。"""

    def __init__(
        self,
        rows: int,
        cols: int,
        intrinsics: CameraIntrinsics,
        extrinsics: CameraExtrinsics,
        *,
        tile_size: float = 1.0,
        highland_elevation: float = DEFAULT_HIGHLAND_ELEVATION,
        origin: OriginConvention = "top_left",
    ) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError(f"地图行列必须为正，收到 rows={rows}, cols={cols}")
        self.rows = int(rows)
        self.cols = int(cols)
        self.intrinsics = intrinsics
        self.extrinsics = extrinsics
        self.tile_size = float(tile_size)
        self.highland_elevation = float(highland_elevation)
        self.origin: OriginConvention = origin

        self._K = intrinsics.matrix()
        self._K_inv = np.linalg.inv(self._K)
        self._R = extrinsics.rotation_matrix()
        self._C = extrinsics.camera_position()
        self._t = -self._R @ self._C
        self._P = self._K @ np.hstack((self._R, self._t[:, None]))

    @classmethod
    def default_720p(
        cls,
        rows: int,
        cols: int,
        *,
        pitch_deg: float = 58.0,
        fov_y_deg: float = 38.0,
        highland_elevation: float = DEFAULT_HIGHLAND_ELEVATION,
        origin: OriginConvention = "top_left",
        play_x_margin: tuple[float, float] = (0.08, 0.92),
        play_y_margin: tuple[float, float] = (0.11, 0.80),
    ) -> BattleCameraModel:
        """按关卡棋盘尺寸自动拟合 1280×720 战斗视口，生成常规俯仰透视相机模型。"""
        intr = CameraIntrinsics.from_fov(
            width=BASELINE_720P_WIDTH,
            height=BASELINE_720P_HEIGHT,
            fov_y_deg=fov_y_deg,
            cx_ratio=0.5,
            cy_ratio=0.46,
        )
        # 先按经验距离初始化，再迭代调节 distance 与 target_y 使整个棋盘恰好落入核心战斗区域
        half_w = max(cols * 0.5, 0.5)
        half_h = max(rows * 0.5, 0.5)
        avail_w = (play_x_margin[1] - play_x_margin[0]) * intr.width
        avail_h = (play_y_margin[1] - play_y_margin[0]) * intr.height
        pitch_rad = math.radians(pitch_deg)

        dist_x = (2.0 * half_w * intr.fx) / max(avail_w, 1.0)
        dist_y = (2.0 * half_h * math.sin(pitch_rad) * intr.fy) / max(avail_h, 1.0)
        distance = max(dist_x, dist_y, 6.0)

        target_y = 0.0
        for _ in range(4):
            ext = CameraExtrinsics(
                target_x=0.0,
                target_y=target_y,
                target_z=0.0,
                distance=distance,
                pitch_deg=pitch_deg,
            )
            probe = cls(
                rows,
                cols,
                intr,
                ext,
                highland_elevation=highland_elevation,
                origin=origin,
            )
            corners_r = np.array([-0.5, rows - 0.5, rows - 0.5, -0.5], dtype=np.float64)
            corners_c = np.array([-0.5, -0.5, cols - 0.5, cols - 0.5], dtype=np.float64)
            px, py = probe.project_tiles(corners_r, corners_c, elevation=0.0)
            span_x = float(px.max() - px.min())
            span_y = float(py.max() - py.min())
            scale_needed = max(span_x / avail_w, span_y / avail_h)
            distance *= max(scale_needed, 0.2)

            desired_mid_y = 0.5 * (play_y_margin[0] + play_y_margin[1]) * intr.height
            cur_mid_y = 0.5 * float(py.min() + py.max())
            # 屏幕 y 过大（偏下）说明 target_y 需要减小（相机瞄准更下方，棋盘在画面中上移）
            pixel_err = cur_mid_y - desired_mid_y
            target_y -= (pixel_err / max(intr.fy, 1.0)) * distance / max(math.sin(pitch_rad), 0.25)

        final_ext = CameraExtrinsics(
            target_x=0.0,
            target_y=target_y,
            target_z=0.0,
            distance=distance,
            pitch_deg=pitch_deg,
        )
        return cls(
            rows,
            cols,
            intr,
            final_ext,
            highland_elevation=highland_elevation,
            origin=origin,
        )

    def scale_to_resolution(self, width: int, height: int) -> BattleCameraModel:
        """缩放相机内参以匹配新分辨率（如 1920×1080）。"""
        return BattleCameraModel(
            self.rows,
            self.cols,
            self.intrinsics.scaled(width, height),
            self.extrinsics,
            tile_size=self.tile_size,
            highland_elevation=self.highland_elevation,
            origin=self.origin,
        )

    def with_camera_shift(
        self,
        *,
        dx_tiles: float = 0.0,
        dy_tiles: float = 0.0,
        delta_pitch_deg: float = 0.0,
        delta_yaw_deg: float = 0.0,
    ) -> BattleCameraModel:
        """模拟选中干员卡时的镜头平移/微倾偏移（bullet-time camera shift）。"""
        new_ext = CameraExtrinsics(
            target_x=self.extrinsics.target_x + dx_tiles * self.tile_size,
            target_y=self.extrinsics.target_y + dy_tiles * self.tile_size,
            target_z=self.extrinsics.target_z,
            distance=self.extrinsics.distance,
            pitch_deg=float(np.clip(self.extrinsics.pitch_deg + delta_pitch_deg, 15.0, 89.0)),
            yaw_deg=self.extrinsics.yaw_deg + delta_yaw_deg,
            roll_deg=self.extrinsics.roll_deg,
        )
        return BattleCameraModel(
            self.rows,
            self.cols,
            self.intrinsics,
            new_ext,
            tile_size=self.tile_size,
            highland_elevation=self.highland_elevation,
            origin=self.origin,
        )

    def tile_to_world(
        self,
        row: np.ndarray | float,
        col: np.ndarray | float,
        elevation: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """将棋盘格子 `(row, col)` 与高度 `elevation` 转换为世界坐标 `(X, Y, Z)`。"""
        r_arr = np.asarray(row, dtype=np.float64)
        c_arr = np.asarray(col, dtype=np.float64)
        z_arr = np.asarray(elevation, dtype=np.float64)

        x_w = (c_arr - (self.cols - 1) * 0.5) * self.tile_size
        if self.origin == "top_left":
            y_w = ((self.rows - 1) * 0.5 - r_arr) * self.tile_size
        else:
            y_w = (r_arr - (self.rows - 1) * 0.5) * self.tile_size
        z_w = np.broadcast_to(z_arr, np.broadcast_shapes(r_arr.shape, c_arr.shape, z_arr.shape))
        x_w, y_w, z_w = np.broadcast_arrays(x_w, y_w, z_w)
        return x_w, y_w, z_w

    def world_to_tile(
        self, x_w: np.ndarray | float, y_w: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """将世界平面 `(X, Y)` 转换为连续棋盘坐标 `(row_float, col_float)`。"""
        x_arr = np.asarray(x_w, dtype=np.float64)
        y_arr = np.asarray(y_w, dtype=np.float64)
        col_f = x_arr / self.tile_size + (self.cols - 1) * 0.5
        if self.origin == "top_left":
            row_f = (self.rows - 1) * 0.5 - y_arr / self.tile_size
        else:
            row_f = y_arr / self.tile_size + (self.rows - 1) * 0.5
        return row_f, col_f

    def project_tiles(
        self,
        rows: np.ndarray | float,
        cols: np.ndarray | float,
        elevation: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """向量化正投影：格子 `(row, col, elevation)` → 屏幕像素 `(x, y)`。"""
        xw, yw, zw = self.tile_to_world(rows, cols, elevation)
        pts = np.stack((xw, yw, zw, np.ones_like(xw)), axis=-1)  # [..., 4]
        proj = pts @ self._P.T  # [..., 3]
        denom = np.where(np.abs(proj[..., 2]) > 1e-9, proj[..., 2], 1e-9)
        u = proj[..., 0] / denom
        v = proj[..., 1] / denom
        return u, v

    def tile_to_pixel(
        self,
        row: int | float,
        col: int | float,
        *,
        is_highland: bool = False,
        elevation: float | None = None,
    ) -> tuple[float, float]:
        """单格中心点正投影：`(row, col)` → `(x, y)` 像素坐标。"""
        elev = (
            float(elevation)
            if elevation is not None
            else (self.highland_elevation if is_highland else 0.0)
        )
        u, v = self.project_tiles(float(row), float(col), elev)
        return float(u), float(v)

    def pixel_to_tile(
        self,
        x: float,
        y: float,
        *,
        is_highland: bool = False,
        elevation: float | None = None,
    ) -> TileHit:
        """射线-平面精确求交反投影：屏幕像素 `(x, y)` → 棋盘格子 `(row, col)`。"""
        elev = (
            float(elevation)
            if elevation is not None
            else (self.highland_elevation if is_highland else 0.0)
        )
        ray_cam = self._K_inv @ np.array([float(x), float(y), 1.0], dtype=np.float64)
        ray_world = self._R.T @ ray_cam
        dz = float(ray_world[2])
        if abs(dz) < 1e-9:
            raise ValueError("视线射线与地面平行，无法反投影")
        t = (elev - float(self._C[2])) / dz
        if t <= 0.0:
            raise ValueError(f"反投影交点位于相机后方 (t={t:.4f})")

        hit_w = self._C + t * ray_world
        row_f_arr, col_f_arr = self.world_to_tile(hit_w[0], hit_w[1])
        row_f = float(row_f_arr)
        col_f = float(col_f_arr)
        r_int = int(math.floor(row_f + 0.5))
        c_int = int(math.floor(col_f + 0.5))
        in_bounds = (
            -0.5 <= row_f <= self.rows - 0.5
            and -0.5 <= col_f <= self.cols - 0.5
            and 0 <= r_int < self.rows
            and 0 <= c_int < self.cols
        )
        return TileHit(
            row_float=row_f,
            col_float=col_f,
            row=r_int,
            col=c_int,
            in_bounds=in_bounds,
            elevation=elev,
        )

    def tile_quad_pixels(
        self,
        row: int,
        col: int,
        *,
        is_highland: bool = False,
        elevation: float | None = None,
    ) -> np.ndarray:
        """返回指定格子四角（左上、右上、右下、左下）的 `[4, 2]` 屏幕像素坐标。"""
        elev = (
            float(elevation)
            if elevation is not None
            else (self.highland_elevation if is_highland else 0.0)
        )
        if self.origin == "top_left":
            rs = np.array([row - 0.5, row - 0.5, row + 0.5, row + 0.5], dtype=np.float64)
        else:
            rs = np.array([row + 0.5, row + 0.5, row - 0.5, row - 0.5], dtype=np.float64)
        cs = np.array([col - 0.5, col + 0.5, col + 0.5, col - 0.5], dtype=np.float64)
        u, v = self.project_tiles(rs, cs, elev)
        return np.stack((u, v), axis=-1)

    def tile_bounding_box(
        self,
        row: int,
        col: int,
        *,
        is_highland: bool = False,
        elevation: float | None = None,
    ) -> tuple[int, int, int, int]:
        """返回指定格子投影外接矩形 `(x1, y1, x2, y2)`（钳位至图像分辨率内）。"""
        quad = self.tile_quad_pixels(row, col, is_highland=is_highland, elevation=elevation)
        x1 = int(max(0, math.floor(float(quad[:, 0].min()))))
        y1 = int(max(0, math.floor(float(quad[:, 1].min()))))
        x2 = int(min(self.intrinsics.width, math.ceil(float(quad[:, 0].max()))))
        y2 = int(min(self.intrinsics.height, math.ceil(float(quad[:, 1].max()))))
        return x1, y1, x2, y2

    def to_dict(self) -> dict[str, Any]:
        """序列化相机参数配置。"""
        return {
            "rows": self.rows,
            "cols": self.cols,
            "tile_size": self.tile_size,
            "highland_elevation": self.highland_elevation,
            "origin": self.origin,
            "intrinsics": {
                "width": self.intrinsics.width,
                "height": self.intrinsics.height,
                "fx": self.intrinsics.fx,
                "fy": self.intrinsics.fy,
                "cx": self.intrinsics.cx,
                "cy": self.intrinsics.cy,
            },
            "extrinsics": {
                "target_x": self.extrinsics.target_x,
                "target_y": self.extrinsics.target_y,
                "target_z": self.extrinsics.target_z,
                "distance": self.extrinsics.distance,
                "pitch_deg": self.extrinsics.pitch_deg,
                "yaw_deg": self.extrinsics.yaw_deg,
                "roll_deg": self.extrinsics.roll_deg,
            },
        }


class HomographyTileMapper:
    """基于 4+ 对地面格点-屏幕像素对应关系（DLT SVD）的平面单应网格映射器。"""

    def __init__(self, H_tile_to_px: np.ndarray, rows: int, cols: int) -> None:
        h_mat = np.asarray(H_tile_to_px, dtype=np.float64)
        if h_mat.shape != (3, 3):
            raise ValueError(f"单应矩阵形状必须为 (3, 3)，收到 {h_mat.shape}")
        self.H = h_mat / (h_mat[2, 2] if abs(h_mat[2, 2]) > 1e-12 else 1.0)
        self.H_inv = np.linalg.inv(self.H)
        self.rows = int(rows)
        self.cols = int(cols)

    @classmethod
    def from_correspondences(
        cls,
        tile_rc: np.ndarray | Sequence[tuple[float, float]],
        screen_xy: np.ndarray | Sequence[tuple[float, float]],
        *,
        rows: int,
        cols: int,
    ) -> HomographyTileMapper:
        """从至少 4 组 `(row, col) ↔ (x, y)` 对应点用归一化 DLT 拟合单应矩阵。"""
        src = np.asarray(tile_rc, dtype=np.float64)  # (N, 2) -> (row, col)
        dst = np.asarray(screen_xy, dtype=np.float64)  # (N, 2) -> (x, y)
        if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 4:
            raise ValueError("DLT 单应标定至少需要 4 对形状相同的 2D 点")

        def _norm_matrix(pts: np.ndarray) -> np.ndarray:
            mean = pts.mean(axis=0)
            dist = np.sqrt(((pts - mean) ** 2).sum(axis=1)).mean()
            s = math.sqrt(2.0) / max(float(dist), 1e-9)
            return np.array(
                [[s, 0.0, -s * mean[0]], [0.0, s, -s * mean[1]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )

        t_src = _norm_matrix(src)
        t_dst = _norm_matrix(dst)
        src_h = np.hstack((src, np.ones((len(src), 1), dtype=np.float64))) @ t_src.T
        dst_h = np.hstack((dst, np.ones((len(dst), 1), dtype=np.float64))) @ t_dst.T

        a_rows: list[list[float]] = []
        for (r, c, _), (x, y, _) in zip(src_h, dst_h, strict=True):
            a_rows.append([-r, -c, -1.0, 0.0, 0.0, 0.0, x * r, x * c, x])
            a_rows.append([0.0, 0.0, 0.0, -r, -c, -1.0, y * r, y * c, y])
        _, _, vt = np.linalg.svd(np.asarray(a_rows, dtype=np.float64))
        h_norm = vt[-1].reshape(3, 3)
        h_mat = np.linalg.inv(t_dst) @ h_norm @ t_src
        return cls(h_mat, rows=rows, cols=cols)

    def tile_to_pixel(self, row: float, col: float) -> tuple[float, float]:
        """格子 `(row, col)` → 屏幕像素 `(x, y)`。"""
        v = self.H @ np.array([float(row), float(col), 1.0], dtype=np.float64)
        w = v[2] if abs(v[2]) > 1e-9 else 1e-9
        return float(v[0] / w), float(v[1] / w)

    def pixel_to_tile(self, x: float, y: float) -> TileHit:
        """屏幕像素 `(x, y)` → 格子 `(row, col)`。"""
        v = self.H_inv @ np.array([float(x), float(y), 1.0], dtype=np.float64)
        w = v[2] if abs(v[2]) > 1e-9 else 1e-9
        rf, cf = float(v[0] / w), float(v[1] / w)
        ri, ci = int(math.floor(rf + 0.5)), int(math.floor(cf + 0.5))
        in_b = 0 <= ri < self.rows and 0 <= ci < self.cols
        return TileHit(
            row_float=rf,
            col_float=cf,
            row=ri,
            col=ci,
            in_bounds=in_b,
            elevation=0.0,
        )


@dataclass(frozen=True)
class TilePosLevel:
    """`Arknights-Tile-Pos` 单关几何与相机视角配置（纯 Python 数据结构）。"""

    stage_id: str
    code: str
    level_id: str
    name: str
    rows: int
    cols: int
    view_normal: tuple[float, float, float]
    view_side: tuple[float, float, float]
    height_types: tuple[tuple[int, ...], ...]
    buildable_types: tuple[tuple[int, ...], ...]
    tile_keys: tuple[tuple[str, ...], ...]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TilePosLevel:
        rows = int(data["height"])
        cols = int(data["width"])
        if rows <= 0 or cols <= 0:
            raise ValueError(f"TilePosLevel 行列必须为正，收到 {rows}x{cols}")

        views = data.get("view") or []
        if not views:
            raise ValueError("TilePosLevel 缺少 view 相机外参")
        v0 = views[0]
        v1 = views[1] if len(views) > 1 else views[0]
        view_normal = (float(v0[0]), float(v0[1]), float(v0[2]))
        view_side = (float(v1[0]), float(v1[1]), float(v1[2]))

        raw_tiles = data.get("tiles") or []
        h_rows: list[tuple[int, ...]] = []
        b_rows: list[tuple[int, ...]] = []
        k_rows: list[tuple[str, ...]] = []
        for r in range(rows):
            row_items = raw_tiles[r] if r < len(raw_tiles) else []
            hr: list[int] = []
            br: list[int] = []
            kr: list[str] = []
            for c in range(cols):
                item = (
                    row_items[c] if c < len(row_items) and isinstance(row_items[c], Mapping) else {}
                )
                hr.append(int(item.get("heightType", 0)))
                br.append(int(item.get("buildableType", 0)))
                kr.append(str(item.get("tileKey", "")))
            h_rows.append(tuple(hr))
            b_rows.append(tuple(br))
            k_rows.append(tuple(kr))

        return cls(
            stage_id=str(data.get("stageId", "")),
            code=str(data.get("code", "")),
            level_id=str(data.get("levelId", "")),
            name=str(data.get("name", "")),
            rows=rows,
            cols=cols,
            view_normal=view_normal,
            view_side=view_side,
            height_types=tuple(h_rows),
            buildable_types=tuple(b_rows),
            tile_keys=tuple(k_rows),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> TilePosLevel:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, Mapping):
            raise ValueError(f"TilePosLevel JSON 根对象必须是 mapping: {path}")
        return cls.from_dict(data)

    def is_highland(self, row: int, col: int) -> bool:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return self.height_types[row][col] > 0
        return False


_TILE_POS_DIR_INDEX_CACHE: dict[Path, dict[str, Path]] = {}


def _build_tile_pos_dir_index(directory: Path) -> dict[str, Path]:
    cached = _TILE_POS_DIR_INDEX_CACHE.get(directory)
    if cached is not None:
        return cached
    index: dict[str, Path] = {}
    for p in directory.glob("*.json"):
        try:
            with open(p, encoding="utf-8") as f:
                head = json.load(f)
        except Exception:
            continue
        if not isinstance(head, Mapping):
            continue
        for k in ("stageId", "code", "levelId"):
            val = str(head.get(k) or "").strip()
            if val:
                index.setdefault(val, p)
                index.setdefault(val.lower(), p)
    _TILE_POS_DIR_INDEX_CACHE[directory] = index
    return index


def load_tile_pos_level(
    stage_key: str,
    search_dirs: Sequence[str | Path] | None = None,
) -> TilePosLevel | None:
    """从给定目录列表按 `stageId` / `code` / `levelId` 加载 `Arknights-Tile-Pos` JSON。

    若 `search_dirs` 为空、目录不存在或未命中，安全返回 `None` 而不抛出异常。
    """
    key = str(stage_key or "").strip()
    if not key or not search_dirs:
        return None
    key_lower = key.lower()

    for raw_dir in search_dirs:
        directory = Path(raw_dir)
        if not directory.is_dir():
            continue
        # 1. 快速文件名匹配
        for cand_name in (f"{key}.json",):
            cand = directory / cand_name
            if cand.is_file():
                try:
                    return TilePosLevel.from_json_file(cand)
                except Exception:
                    pass
        # 2. 前缀匹配（如 main_01-12-obt-main-level_main_01-12.json）
        for cand in sorted(directory.glob(f"{key}-*.json")):
            if cand.is_file():
                try:
                    lvl = TilePosLevel.from_json_file(cand)
                    if key_lower in (
                        lvl.stage_id.lower(),
                        lvl.code.lower(),
                        lvl.level_id.lower(),
                    ):
                        return lvl
                except Exception:
                    continue
        # 3. 索引扫描
        idx = _build_tile_pos_dir_index(directory)
        matched = idx.get(key) or idx.get(key_lower)
        if matched is not None and matched.is_file():
            try:
                return TilePosLevel.from_json_file(matched)
            except Exception:
                continue
    return None


class TilePosProjector:
    """基于 `Arknights-Tile-Pos` 的纯 Python `TileCalc2` 投影器 + 侧视高台校准。"""

    def __init__(
        self,
        level: TilePosLevel,
        *,
        width: int = BASELINE_720P_WIDTH,
        height: int = BASELINE_720P_HEIGHT,
        highland_y_offset_720p: float = DEFAULT_SIDE_HIGHLAND_Y_OFFSET_720P,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"分辨率必须为正，收到 {width}x{height}")
        self.level = level
        self.width = int(width)
        self.height = int(height)
        self.highland_y_offset_720p = float(highland_y_offset_720p)
        self._cam_mat_cache: dict[tuple[Any, ...], np.ndarray] = {}

    def scale_to_resolution(self, width: int, height: int) -> TilePosProjector:
        """返回适配新分辨率的投影器实例。"""
        return TilePosProjector(
            self.level,
            width=int(width),
            height=int(height),
            highland_y_offset_720p=self.highland_y_offset_720p,
        )

    def _camera_pos(self, side: bool) -> tuple[float, float, float]:
        vx, vy, vz = self.level.view_side if side else self.level.view_normal
        from_ratio = 9.0 / 16.0
        to_ratio = 3.0 / 4.0
        ratio = float(self.height) / float(self.width)
        t = (from_ratio - ratio) / (from_ratio - to_ratio)
        return (vx - 1.4 * t, vy - 2.8 * t, vz)

    def _camera_matrix(
        self,
        pos: tuple[float, float, float],
        *,
        side: bool,
        fov_2_y_deg: float = 20.0,
        far_c: float = 1000.0,
        near_c: float = 0.3,
    ) -> np.ndarray:
        cache_key = (pos, side, fov_2_y_deg, far_c, near_c)
        cached = self._cam_mat_cache.get(cache_key)
        if cached is not None:
            return cached
        deg = math.pi / 180.0
        euler_0 = (10.0 * deg) if side else 0.0
        euler_1 = 30.0 * deg

        cos_y = math.cos(euler_0)
        sin_y = math.sin(euler_0)
        cos_x = math.cos(euler_1)
        sin_x = math.sin(euler_1)
        tan_f = math.tan(fov_2_y_deg * deg)
        ratio = float(self.height) / float(self.width)

        translate = np.array(
            [
                [1.0, 0.0, 0.0, -pos[0]],
                [0.0, 1.0, 0.0, -pos[1]],
                [0.0, 0.0, 1.0, -pos[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        matrix_y = np.array(
            [
                [cos_y, 0.0, sin_y, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-sin_y, 0.0, cos_y, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        matrix_x = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, cos_x, -sin_x, 0.0],
                [0.0, -sin_x, -cos_x, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        proj = np.array(
            [
                [ratio / tan_f, 0.0, 0.0, 0.0],
                [0.0, 1.0 / tan_f, 0.0, 0.0],
                [
                    0.0,
                    0.0,
                    -(far_c + near_c) / (far_c - near_c),
                    -(2.0 * far_c * near_c) / (far_c - near_c),
                ],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        res = proj @ matrix_x @ matrix_y @ translate
        self._cam_mat_cache[cache_key] = res
        return res

    def world_to_pixel(
        self,
        x_w: float,
        y_w: float,
        z_w: float,
        *,
        side: bool = False,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[float, float]:
        """按 `TileCalc2::world_to_screen` 将世界坐标投影为屏幕像素。"""
        base_pos = self._camera_pos(side)
        pos_cam = (
            base_pos[0] + float(offset[0]),
            base_pos[1] + float(offset[1]),
            base_pos[2] + float(offset[2]),
        )
        mat = self._camera_matrix(pos_cam, side=side)
        xw = float(x_w)
        yw = float(y_w)
        zw = float(z_w)
        c0 = float(mat[0, 0] * xw + mat[0, 1] * yw + mat[0, 2] * zw + mat[0, 3])
        c1 = float(mat[1, 0] * xw + mat[1, 1] * yw + mat[1, 2] * zw + mat[1, 3])
        c3 = float(mat[3, 0] * xw + mat[3, 1] * yw + mat[3, 2] * zw + mat[3, 3])
        w = c3 if abs(c3) > 1e-12 else 1e-12
        ndc_x = c0 / w
        ndc_y = c1 / w
        u = (ndc_x + 1.0) * 0.5 * float(self.width)
        v = (1.0 - ndc_y) * 0.5 * float(self.height)
        return float(u), float(v)

    def tile_to_pixel(
        self,
        row: int | float,
        col: int | float,
        *,
        side: bool = False,
        is_highland: bool | None = None,
        calibrate_highland_drop: bool = True,
    ) -> tuple[float, float]:
        """将 `(row, col)` 投影为屏幕像素；`side=True` 且高台时自动施加顶面中心下偏校准。"""
        if is_highland is None:
            r_int = int(round(float(row)))
            c_int = int(round(float(col)))
            highland = self.level.is_highland(r_int, c_int)
        else:
            highland = bool(is_highland)

        x_w = float(col) - (self.level.cols - 1) * 0.5
        y_w = (self.level.rows - 1) * 0.5 - float(row)
        z_w = -0.4 if highland else 0.0
        u, v = self.world_to_pixel(x_w, y_w, z_w, side=side)
        if side and calibrate_highland_drop and highland:
            v += self.highland_y_offset_720p * (float(self.height) / float(BASELINE_720P_HEIGHT))
        return float(u), float(v)

    def skill_button_pixel(self, *, has_multi_stages: bool = False) -> tuple[float, float]:
        """按 `TileCalc2::get_skill_screen_pos` 计算选中干员面板后技能按钮屏幕坐标。"""
        rel_x = 1.3143386840820312 + (self.level.view_normal[0] if has_multi_stages else 0.0)
        rel_y = -1.314337134361267
        rel_z = -0.3967874050140381
        return self.world_to_pixel(rel_x, rel_y, rel_z, side=True)

    def retreat_button_pixel(self, *, has_multi_stages: bool = False) -> tuple[float, float]:
        """按 `TileCalc2::get_retreat_screen_pos` 计算选中干员面板后撤退按钮屏幕坐标。"""
        rel_x = -1.3143386840820312 + (self.level.view_normal[0] if has_multi_stages else 0.0)
        rel_y = 1.314337134361267
        rel_z = -0.3967874050140381
        return self.world_to_pixel(rel_x, rel_y, rel_z, side=True)


@dataclass(frozen=True)
class DeployDiamondResult:
    """面板弹出后干员朝向菱形/轮盘中心视觉检测结果。"""

    center_xy: tuple[float, float]
    bbox: tuple[int, int, int, int]
    mode: Literal["direction_wheel", "orange_cluster", "pause_white_diamond"]
    confidence: float
    pixel_count: int


def _to_rgb_array(frame: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(frame, Image.Image):
        img = frame if frame.mode == "RGB" else frame.convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"期望 3 通道图像，收到 shape={arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _box_sum_integral(mask: np.ndarray, radius: int) -> np.ndarray:
    """纯 numpy 积分图滑窗求 `[y-r, y+r] x [x-r, x+r]` 区域和。"""
    h, w = mask.shape
    r = max(1, int(radius))
    ii = (
        np.pad(mask.astype(np.int32), ((1, 0), (1, 0)), mode="constant")
        .cumsum(axis=0)
        .cumsum(axis=1)
    )
    ys = np.arange(h)
    xs = np.arange(w)
    y1 = np.clip(ys - r, 0, h)
    y2 = np.clip(ys + r + 1, 0, h)
    x1 = np.clip(xs - r, 0, w)
    x2 = np.clip(xs + r + 1, 0, w)
    return (
        ii[y2[:, None], x2[None, :]]
        - ii[y1[:, None], x2[None, :]]
        - ii[y2[:, None], x1[None, :]]
        + ii[y1[:, None], x1[None, :]]
    )


def _detect_direction_wheel_roi(
    rgb: np.ndarray,
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    *,
    sx: float,
    sy: float,
    expected_xy: tuple[float, float] | None,
) -> DeployDiamondResult | None:
    """Stage A：检测四向白箭头对称簇 + 暗圆环核心，不受偏心攻击范围拉偏。"""
    patch = rgb[ry1:ry2, rx1:rx2]
    ph, pw = patch.shape[:2]
    if ph < int(round(64 * sy)) or pw < int(round(64 * sx)):
        return None

    p = patch.astype(np.int32)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    white = (r > 215) & (g > 215) & (b > 215)
    min_total_white = max(32, int(round(60 * sx * sy)))
    if int(white.sum()) < min_total_white:
        return None
    dark = (r < 60) & (g < 60) & (b < 60)

    s = 0.5 * (sx + sy)
    step = max(2, int(round(4 * s)))
    box_r = max(5, int(round(12 * s)))
    w_sum = _box_sum_integral(white, box_r)[::step, ::step]
    d_sum = _box_sum_integral(dark, max(6, int(round(16 * s))))[::step, ::step]
    gh, gw = w_sum.shape

    min_arm_px = max(8, int(round(20 * sx * sy)))
    min_center_dark = max(25, int(round(60 * sx * sy)))
    box_area = (2 * box_r + 1) ** 2

    best_score = -1.0
    best_cy_px = 0.0
    best_cx_px = 0.0
    best_d_px = 0
    best_white_cnt = 0

    for d_720 in (46.0, 62.0, 78.0, 96.0):
        d_grid = max(3, int(round((d_720 * s) / step)))
        diag_grid = max(2, int(round(d_grid * 0.7071)))
        if 2 * d_grid + 2 >= gh or 2 * d_grid + 2 >= gw:
            continue

        ys_sl = slice(d_grid, gh - d_grid)
        xs_sl = slice(d_grid, gw - d_grid)
        up = w_sum[0 : gh - 2 * d_grid, xs_sl]
        down = w_sum[2 * d_grid : gh, xs_sl]
        left = w_sum[ys_sl, 0 : gw - 2 * d_grid]
        right = w_sum[ys_sl, 2 * d_grid : gw]
        center_dark = d_sum[ys_sl, xs_sl]
        center_white = w_sum[ys_sl, xs_sl]

        # 对角线同距处白色像素：用于排除整片大白块误检
        d_y1 = slice(d_grid - diag_grid, gh - d_grid - diag_grid)
        d_y2 = slice(d_grid + diag_grid, gh - d_grid + diag_grid)
        d_x1 = slice(d_grid - diag_grid, gw - d_grid - diag_grid)
        d_x2 = slice(d_grid + diag_grid, gw - d_grid + diag_grid)
        d_tl = w_sum[d_y1, d_x1]
        d_tr = w_sum[d_y1, d_x2]
        d_bl = w_sum[d_y2, d_x1]
        d_br = w_sum[d_y2, d_x2]

        min_arm = np.minimum(np.minimum(up, down), np.minimum(left, right))
        arm_sum = up + down + left + right
        diag_sum = d_tl + d_tr + d_bl + d_br

        valid = (
            (min_arm >= min_arm_px)
            & (center_dark >= min_center_dark)
            & (center_white < 0.35 * box_area)
            & (arm_sum > 1.8 * diag_sum + 2 * min_arm_px)
        )
        if not valid.any():
            continue

        score_map = (
            min_arm.astype(np.float64)
            + 0.30 * arm_sum.astype(np.float64)
            - 0.70 * diag_sum.astype(np.float64)
            + 0.10 * np.minimum(center_dark, 4 * min_center_dark).astype(np.float64)
        )
        if expected_xy is not None:
            gy_idx, gx_idx = np.mgrid[d_grid : gh - d_grid, d_grid : gw - d_grid]
            px_x = rx1 + gx_idx * step
            px_y = ry1 + gy_idx * step
            dist = np.hypot(px_x - expected_xy[0], px_y - expected_xy[1])
            score_map = score_map / (1.0 + 0.0012 * dist)

        score_map = np.where(valid, score_map, -1.0)
        flat_idx = int(np.argmax(score_map))
        iy, ix = np.unravel_index(flat_idx, score_map.shape)
        cand_score = float(score_map[iy, ix])
        if cand_score > best_score:
            best_score = cand_score
            best_cy_px = float(ry1 + (iy + d_grid) * step)
            best_cx_px = float(rx1 + (ix + d_grid) * step)
            best_d_px = int(round(d_720 * s))
            best_white_cnt = int(arm_sum[iy, ix])

    if best_score <= 0.0:
        return None

    # 在四向箭簇外框内做一次亚像素中心精修
    pad = best_d_px + box_r
    bx1 = max(rx1, int(round(best_cx_px - pad)))
    by1 = max(ry1, int(round(best_cy_px - pad)))
    bx2 = min(rx2, int(round(best_cx_px + pad)))
    by2 = min(ry2, int(round(best_cy_px + pad)))
    sub = rgb[by1:by2, bx1:bx2].astype(np.int32)
    sub_white = (sub[..., 0] > 215) & (sub[..., 1] > 215) & (sub[..., 2] > 215)
    wy, wx = np.nonzero(sub_white)
    if len(wx) >= 4:
        # 仅保留距离初估中心 [0.45*d, 1.35*d] 的四向箭头像素求对称中心
        dx_arr = (bx1 + wx.astype(np.float64)) - best_cx_px
        dy_arr = (by1 + wy.astype(np.float64)) - best_cy_px
        rad = np.hypot(dx_arr, dy_arr)
        ring_sel = (rad >= 0.40 * best_d_px) & (rad <= 1.45 * best_d_px)
        if ring_sel.sum() >= 16:
            cx_ref = float(bx1 + wx[ring_sel].mean())
            cy_ref = float(by1 + wy[ring_sel].mean())
            # 与初估中心融合防止单侧缺箭拉偏
            best_cx_px = 0.5 * best_cx_px + 0.5 * cx_ref
            best_cy_px = 0.5 * best_cy_px + 0.5 * cy_ref

    conf = float(min(0.99, 0.72 + best_score / max(20.0 * min_arm_px, 1.0)))
    return DeployDiamondResult(
        center_xy=(float(best_cx_px), float(best_cy_px)),
        bbox=(bx1, by1, bx2, by2),
        mode="direction_wheel",
        confidence=conf,
        pixel_count=best_white_cnt,
    )


def _detect_orange_cluster_roi(
    rgb: np.ndarray,
    valid_mask: np.ndarray,
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    *,
    sx: float,
    sy: float,
    expected_xy: tuple[float, float] | None,
) -> DeployDiamondResult | None:
    """Stage B：在屏蔽左面板/底牌栏后的区域内识别橙黑菱形高亮主簇中心。"""
    sub_rgb = rgb[ry1:ry2, rx1:rx2]
    sub_valid = valid_mask[ry1:ry2, rx1:rx2]
    ph, pw = sub_rgb.shape[:2]
    if ph <= 0 or pw <= 0:
        return None

    p = sub_rgb.astype(np.int32)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    orange = sub_valid & (r > 190) & (g >= 75) & (g <= 180) & (b < 60) & ((r - g) >= 40)
    # 真实单格橙黑高亮范围至少覆盖 ~65x55@720p 且 >=900 像素；
    # 干员橙色技力条（高 7..21px、200..850px@1080p）或脚下朝向小箭头（宽 35px）必须直接拒判
    min_cluster_px = max(400, int(round(900 * sx * sy)))
    total_orange = int(orange.sum())
    if total_orange < min_cluster_px:
        return None

    cell = max(8, int(round(16 * 0.5 * (sx + sy))))
    gh = (ph + cell - 1) // cell
    gw = (pw + cell - 1) // cell
    pad_h = gh * cell - ph
    pad_w = gw * cell - pw
    padded = np.pad(orange, ((0, pad_h), (0, pad_w)), mode="constant")
    cell_counts = padded.reshape(gh, cell, gw, cell).sum(axis=(1, 3))
    min_cell_px = max(6, int(round(0.04 * cell * cell)))
    active = cell_counts >= min_cell_px
    if not active.any():
        return None

    # 8-邻域粗网格连通分量聚类
    visited = np.zeros((gh, gw), dtype=bool)
    components: list[tuple[list[tuple[int, int]], int]] = []
    for gy in range(gh):
        for gx in range(gw):
            if not active[gy, gx] or visited[gy, gx]:
                continue
            q: deque[tuple[int, int]] = deque([(gy, gx)])
            visited[gy, gx] = True
            cells: list[tuple[int, int]] = []
            px_sum = 0
            while q:
                cy_g, cx_g = q.popleft()
                cells.append((cy_g, cx_g))
                px_sum += int(cell_counts[cy_g, cx_g])
                for ny in range(max(0, cy_g - 1), min(gh, cy_g + 2)):
                    for nx in range(max(0, cx_g - 1), min(gw, cx_g + 2)):
                        if active[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if px_sum >= min_cluster_px:
                components.append((cells, px_sum))

    if not components:
        return None

    best_comp: list[tuple[int, int]] | None = None
    best_rank = -1.0
    for cells, px_sum in components:
        cy_mean = rx1 + float(sum(c[1] for c in cells)) / len(cells) * cell + 0.5 * cell
        ry_mean = ry1 + float(sum(c[0] for c in cells)) / len(cells) * cell + 0.5 * cell
        if expected_xy is not None:
            dist = math.hypot(cy_mean - expected_xy[0], ry_mean - expected_xy[1])
            rank = float(px_sum) / (1.0 + 0.002 * dist)
        else:
            rank = float(px_sum)
        if rank > best_rank:
            best_rank = rank
            best_comp = cells

    assert best_comp is not None
    comp_grid_mask = np.zeros((gh, gw), dtype=bool)
    for cy_g, cx_g in best_comp:
        comp_grid_mask[cy_g, cx_g] = True
    pixel_mask_padded = np.repeat(np.repeat(comp_grid_mask, cell, axis=0), cell, axis=1)
    pixel_mask = pixel_mask_padded[:ph, :pw] & orange
    ys, xs = np.nonzero(pixel_mask)
    if len(xs) < min_cluster_px:
        return None

    gx_coords = rx1 + xs.astype(np.float64)
    gy_coords = ry1 + ys.astype(np.float64)
    cx = float(gx_coords.mean())
    cy = float(gy_coords.mean())
    x1 = int(gx_coords.min())
    y1 = int(gy_coords.min())
    x2 = int(gx_coords.max()) + 1
    y2 = int(gy_coords.max()) + 1
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    if bbox_w < int(round(65.0 * sx)) or bbox_h < int(round(55.0 * sy)):
        return None
    # 若主簇跨度显著超过单格（如 3×4 远距攻击范围）且提供 expected_xy，
    # 在主簇前景掩码内取靠近 expected_xy 一侧的单格级核心窗口，避免远端攻击范围拉偏质心
    if expected_xy is not None and (bbox_w > 190.0 * sx or bbox_h > 190.0 * sy):
        pad_x = min(45.0 * sx, 0.25 * float(bbox_w))
        pad_y = min(45.0 * sy, 0.25 * float(bbox_h))
        ax = min(max(float(expected_xy[0]), float(x1) + pad_x), float(x2) - pad_x)
        ay = min(max(float(expected_xy[1]), float(y1) + pad_y), float(y2) - pad_y)
        local_sel = (np.abs(gx_coords - ax) <= 80.0 * sx) & (np.abs(gy_coords - ay) <= 80.0 * sy)
        if int(local_sel.sum()) >= max(60, min_cluster_px // 2):
            cx = float(gx_coords[local_sel].mean())
            cy = float(gy_coords[local_sel].mean())
    px_count = int(len(xs))
    conf = float(min(0.95, 0.45 + float(px_count) / max(1.0, 2200.0 * sx * sy)))
    return DeployDiamondResult(
        center_xy=(cx, cy),
        bbox=(x1, y1, x2, y2),
        mode="orange_cluster",
        confidence=conf,
        pixel_count=px_count,
    )


def _detect_pause_white_diamond_roi(
    rgb: np.ndarray,
    *,
    sx: float,
    sy: float,
    exp_frame_xy: tuple[float, float],
    exclude_left_panel_ratio: float = 0.33,
    exclude_bottom_cards_ratio: float = 0.85,
) -> DeployDiamondResult | None:
    """Stage C：部署压暗遮罩下检测纯白 45° 大菱形外框中心（全向四边/角部截断自适应）。

    真机客户端部署朝向大白菱形处于最高渲染图层（压在左面板与顶栏之上），1080p 半径约
    `350~395px`，靠左/顶排/底排/极右部署时可能被屏幕边或底部手牌栏截断 1~2 条斜边：
    - 精准屏蔽底部手牌栏 (`x >= 0.36*W, y >= 0.815*H`)、顶栏中央敌数白字与最左端文字竖条，
      并剔除紧贴菱形左上侧的红色「× 点击取消」框内部白字，避免粗暴整行/整列切毁真菱形；
    - 检测到任意单边或双边角部截断时，利用未截断轴的 45° 对称几何关系重建中心与半轴，
      并仅要求完整可见象限满足斜边支撑门槛。
    """
    del exclude_left_panel_ratio
    h_img, w_img = rgb.shape[:2]
    if h_img < 360 or w_img < 640:
        return None
    ex, ey = float(exp_frame_xy[0]), float(exp_frame_xy[1])
    x1 = max(int(round(0.06 * w_img)), int(round(ex - 300.0 * sx)))
    if ex >= 0.50 * w_img:
        x1 = max(x1, int(round(0.16 * w_img)))
    x2 = min(w_img, int(round(ex + 300.0 * sx)))
    y1 = max(0, int(round(ey - 285.0 * sy)))
    y2 = min(h_img, int(round(ey + 285.0 * sy)))
    if x2 <= x1 + int(round(60.0 * sx)) or y2 <= y1 + int(round(60.0 * sy)):
        return None

    sub = rgb[y1:y2, x1:x2]
    sh, sw = sub.shape[:2]
    white = (sub[..., 0] > 235) & (sub[..., 1] > 235) & (sub[..., 2] > 235)

    # 1. 屏蔽右下底部手牌栏（保留左侧 x < 0.36*W 延伸到底部的完整左下斜边）
    bot_card_y = min(
        int(round(0.815 * h_img)),
        int(round(float(exclude_bottom_cards_ratio) * h_img)),
    )
    hb_y = max(0, bot_card_y - y1)
    hb_x = max(0, int(round(0.36 * w_img)) - x1)
    if hb_y < sh and hb_x < sw:
        white[hb_y:, hb_x:] = False

    # 2. 屏蔽右上角未压暗普通战斗态的 1X/2X 与暂停白图标；部署压暗态时按钮灰度 < 170 不会误触
    ru_y = max(0, min(sh, int(round(0.13 * h_img)) - y1))
    ru_x = max(0, int(round(0.80 * w_img)) - x1)
    if ru_y > 0 and ru_x < sw:
        ru_patch = sub[:ru_y, ru_x:]
        if float(ru_patch.mean()) > 68.0 or not (ey < 0.28 * h_img and ex > 0.65 * w_img):
            white[:ru_y, ru_x:] = False

    # 3. 屏蔽顶栏中央 ENEMY/LIFE 白字窄条 (0.37*W..0.65*W, y < 0.072*H)
    tc_y = max(0, min(sh, int(round(0.072 * h_img)) - y1))
    tc_x1 = max(0, int(round(0.37 * w_img)) - x1)
    tc_x2 = max(0, min(sw, int(round(0.65 * w_img)) - x1))
    if tc_y > 0 and tc_x2 > tc_x1:
        white[:tc_y, tc_x1:tc_x2] = False

    # 4. 屏蔽极左端干员名称/等级/属性纯文字竖条 (x < 0.115*W)
    lx_cut = max(0, min(sw, int(round(0.115 * w_img)) - x1))
    if lx_cut > 0:
        white[:, :lx_cut] = False

    # 5. 若 ROI 内存在红色「× 点击取消」按钮，屏蔽红框内部文字避免拉偏左上边界
    sr = sub[..., 0].astype(np.int32)
    sg = sub[..., 1].astype(np.int32)
    sb = sub[..., 2].astype(np.int32)
    red_btn = (sr > 155) & (sg < 55) & (sb < 55) & ((sr - sg) > 110)
    ry_r, rx_r = np.nonzero(red_btn)
    if len(rx_r) >= int(round(120.0 * sx * sy)):
        r_x1, r_x2 = int(rx_r.min()), int(rx_r.max())
        r_y1, r_y2 = int(ry_r.min()), int(ry_r.max())
        if (r_x2 - r_x1) < int(round(200.0 * sx)) and (r_y2 - r_y1) < int(round(150.0 * sy)):
            pad = max(2, int(round(6.0 * sx)))
            cx_r = int(round(r_x1 + 0.85 * (r_x2 - r_x1)))
            cy_r = int(round(r_y1 + 0.85 * (r_y2 - r_y1)))
            if cx_r > r_x1 + pad and cy_r > r_y1 + pad:
                white[r_y1:cy_r, r_x1:cx_r] = False

    if float(white.mean()) > 0.65:
        return None
    wy, wx = np.nonzero(white)
    min_px = max(300, int(round(520.0 * sx * sy)))
    if len(wx) < min_px:
        return None

    wx_f = wx.astype(np.float64) + float(x1)
    wy_f = wy.astype(np.float64) + float(y1)
    bx1 = float(np.percentile(wx_f, 0.5))
    bx2 = float(np.percentile(wx_f, 99.5))
    by1 = float(np.percentile(wy_f, 0.5))
    by2 = float(np.percentile(wy_f, 99.5))

    left_clipped = bx1 <= float(x1) + 10.0 * sx or (
        lx_cut > 0 and bx1 <= float(x1 + lx_cut) + 10.0 * sx
    )
    right_clipped = bx2 >= float(x2) - 10.0 * sx or bx2 >= float(w_img) - 10.0 * sx
    top_clipped = by1 <= float(y1) + 10.0 * sy
    bottom_clipped = by2 >= float(y2) - 10.0 * sy or (
        ey > 0.45 * h_img and bx2 > 0.38 * w_img and by2 >= float(bot_card_y) - 10.0 * sy
    )

    min_bw = int(round(85.0 * sx)) if (left_clipped or right_clipped) else int(round(145.0 * sx))
    min_bh = int(round(85.0 * sy)) if (top_clipped or bottom_clipped) else int(round(125.0 * sy))
    if (bx2 - bx1) < min_bw or (by2 - by1) < min_bh:
        return None

    # 对称几何重建中心与半轴（单边截断优先用另一完整轴按 45° 比例反推）
    h_complete = not left_clipped and not right_clipped
    v_complete = not top_clipped and not bottom_clipped

    if h_complete:
        cx_box = 0.5 * (bx1 + bx2)
        half_w = max(1.0, 0.5 * (bx2 - bx1))
    else:
        cx_box = ex
        if right_clipped and not left_clipped:
            half_w = max(80.0 * sx, ex - bx1)
        elif left_clipped and not right_clipped:
            half_w = max(80.0 * sx, bx2 - ex)
        else:
            half_w = max(120.0 * sx, ex - bx1, bx2 - ex)

    if v_complete:
        cy_box = 0.5 * (by1 + by2)
        half_h = max(1.0, 0.5 * (by2 - by1))
    else:
        est_hh = 0.90 * half_w * (sy / max(1e-6, sx)) if h_complete else None
        if bottom_clipped and not top_clipped:
            if est_hh is not None and abs((by1 + est_hh) - ey) <= 125.0 * sy:
                cy_box = by1 + est_hh
                half_h = max(80.0 * sy, est_hh)
            else:
                cy_box = ey
                half_h = max(80.0 * sy, ey - by1)
        elif top_clipped and not bottom_clipped:
            if est_hh is not None and abs((by2 - est_hh) - ey) <= 125.0 * sy:
                cy_box = by2 - est_hh
                half_h = max(80.0 * sy, est_hh)
            else:
                cy_box = ey
                half_h = max(80.0 * sy, by2 - ey)
        else:
            cy_box = ey
            half_h = max(120.0 * sy, ey - by1, by2 - ey)

    if not h_complete and v_complete:
        half_w = max(half_w, half_h * (sx / max(1e-6, sy)))

    if abs(cx_box - ex) > 155.0 * sx or abs(cy_box - ey) > 155.0 * sy:
        return None

    aspect = (half_w / max(1e-6, sx)) / max(1e-6, (half_h / max(1e-6, sy)))
    if not (0.55 <= aspect <= 1.85):
        return None

    l1_norm = np.abs(wx_f - cx_box) / half_w + np.abs(wy_f - cy_box) / half_h
    ring_mask = (l1_norm >= 0.72) & (l1_norm <= 1.24)
    ring_ratio = float(ring_mask.mean())
    if ring_ratio < 0.42:
        return None
    inner_ratio = float((l1_norm < 0.55).mean())
    if inner_ratio > 0.35:
        return None

    # 核验未截断的完整可见象限斜边支撑（TL=0, TR=1, BL=2, BR=3）
    dx_r = wx_f[ring_mask] - cx_box
    dy_r = wy_f[ring_mask] - cy_box
    n_ring = max(1, int(ring_mask.sum()))
    q_counts = (
        int(((dx_r <= 0.0) & (dy_r <= 0.0)).sum()),
        int(((dx_r >= 0.0) & (dy_r <= 0.0)).sum()),
        int(((dx_r <= 0.0) & (dy_r >= 0.0)).sum()),
        int(((dx_r >= 0.0) & (dy_r >= 0.0)).sum()),
    )
    full_quads: list[int] = []
    if not left_clipped and not top_clipped:
        full_quads.append(0)
    if not right_clipped and not top_clipped:
        full_quads.append(1)
    if not left_clipped and not bottom_clipped:
        full_quads.append(2)
    if not right_clipped and not bottom_clipped:
        full_quads.append(3)

    if len(full_quads) == 4:
        if min(q_counts) < max(30, int(0.08 * n_ring)):
            return None
    elif len(full_quads) >= 2:
        if min(q_counts[q] for q in full_quads) < max(30, int(0.14 * n_ring)):
            return None
    elif len(full_quads) == 1:
        fq = full_quads[0]
        if q_counts[fq] < max(40, int(0.20 * n_ring)):
            return None
        other_pos = sum(
            1 for i, c in enumerate(q_counts) if i != fq and c >= max(20, int(0.04 * n_ring))
        )
        if other_pos < 2:
            return None
    else:
        if sum(1 for c in q_counts if c >= max(30, int(0.08 * n_ring))) < 3:
            return None

    cx = cx_box if not h_complete else 0.5 * (float(wx_f[ring_mask].mean()) + cx_box)
    cy = cy_box if not v_complete else 0.5 * (float(wy_f[ring_mask].mean()) + cy_box)
    return DeployDiamondResult(
        center_xy=(cx, cy),
        bbox=(int(bx1), int(by1), int(bx2), int(by2)),
        mode="pause_white_diamond",
        confidence=0.95,
        pixel_count=int(len(wx)),
    )


def detect_deploy_diamond_center(
    frame: Image.Image | np.ndarray,
    *,
    expected_xy: tuple[float, float] | None = None,
    coord_space: Literal["frame", "720p"] = "frame",
    exclude_left_panel_ratio: float = 0.34,
    exclude_bottom_cards_ratio: float = 0.835,
) -> DeployDiamondResult | None:
    """在部署面板弹出后的截图上视觉定位朝向菱形/轮盘真中心（纯 numpy，720p/1080p 自适应）。

    三级定位：
    1. Stage A（``"direction_wheel"``）：优先检出四向白箭头对称簇 + 暗圆盘中心
       （不受远距攻击范围偏向）；
    2. Stage B（``"orange_cluster"``）：若未检出完整白箭头轮盘，屏蔽左侧详情面板与
       底部手牌区后定位橙黑高亮主簇中心；
    3. Stage C（``"pause_white_diamond"``）：常规高亮菱形未检出且提供了 ``expected_xy`` 时，
       检测暂停态纯白 45° 大菱形外框中心兜底。
    """
    rgb = _to_rgb_array(frame)
    h_img, w_img = rgb.shape[:2]
    if h_img < 32 or w_img < 32:
        return None

    sx = float(w_img) / float(BASELINE_720P_WIDTH)
    sy = float(h_img) / float(BASELINE_720P_HEIGHT)

    exp_frame_xy: tuple[float, float] | None = None
    if expected_xy is not None:
        if coord_space == "720p":
            exp_frame_xy = (float(expected_xy[0]) * sx, float(expected_xy[1]) * sy)
        else:
            exp_frame_xy = (float(expected_xy[0]), float(expected_xy[1]))

    left_cut = max(0, min(w_img, int(round(exclude_left_panel_ratio * w_img))))
    bottom_cut = max(0, min(h_img, int(round(exclude_bottom_cards_ratio * h_img))))
    if left_cut >= w_img or bottom_cut <= 0:
        return None

    valid_mask = np.zeros((h_img, w_img), dtype=bool)
    valid_mask[:bottom_cut, left_cut:w_img] = True
    # 屏蔽顶栏 HUD 条（含中央橙色 ENEMY 准星徽标 y≈46@1080p）与右上角 1X/2X 倍速及暂停按钮
    top_hud_y = int(round(0.085 * h_img))
    valid_mask[:top_hud_y, :] = False
    hud_x = int(round(0.80 * w_img))
    hud_y = int(round(0.13 * h_img))
    valid_mask[:hud_y, hud_x:] = False

    search_windows: list[tuple[int, int, int, int, np.ndarray]] = []
    if exp_frame_xy is not None:
        ex, ey = exp_frame_xy
        if ex < (float(exclude_left_panel_ratio) + 0.08) * w_img:
            local_left = max(int(round(0.11 * w_img)), int(round(ex - 155.0 * sx)))
            lx1 = min(left_cut, local_left)
        elif ex > 0.86 * w_img:
            lx1 = max(left_cut, int(round(ex - 200.0 * sx)))
        else:
            lx1 = max(left_cut, int(round(ex - 140.0 * sx)))
        lx2 = min(w_img, int(round(ex + 380.0 * sx)))
        ly1 = max(top_hud_y, int(round(ey - 180.0 * sy)))
        ly2 = min(bottom_cut, int(round(ey + 180.0 * sy)))
        if lx2 > lx1 and ly2 > ly1:
            if lx1 < left_cut:
                local_valid_mask = np.zeros((h_img, w_img), dtype=bool)
                local_valid_mask[ly1:ly2, lx1:lx2] = True
                local_valid_mask[:top_hud_y, :] = False
                local_valid_mask[:hud_y, hud_x:] = False
                win_mask = local_valid_mask
            else:
                win_mask = valid_mask
            search_windows.append((lx1, ly1, lx2, ly2, win_mask))
    search_windows.append((left_cut, top_hud_y, w_img, bottom_cut, valid_mask))

    # 当提供 expected_xy 时：
    # 1. 先排查四向白箭头轮盘，严格限定紧邻目标格（防满屏白光在远处误触抢断真白菱形）；
    # 2. 次选纯白 45° 大菱形外框（带四象限空心 45° 菱形几何校验，真实客户端精度 11~28px）；
    # 3. 末选紧邻局部大面积橙黑高亮主簇（严格限制尺寸与偏距）。
    if exp_frame_xy is not None:
        ex, ey = exp_frame_xy
        for wx1, wy1, wx2, wy2, _ in search_windows:
            wheel = _detect_direction_wheel_roi(
                rgb,
                wx1,
                wy1,
                wx2,
                wy2,
                sx=sx,
                sy=sy,
                expected_xy=exp_frame_xy,
            )
            if wheel is not None:
                dx = wheel.center_xy[0] - ex
                dy = wheel.center_xy[1] - ey
                min_dx = -190.0 * sx if ex > 0.86 * w_img else -150.0 * sx
                if min_dx <= dx <= 200.0 * sx and abs(dy) <= 95.0 * sy:
                    return wheel

        pause_diamond = _detect_pause_white_diamond_roi(
            rgb,
            sx=sx,
            sy=sy,
            exp_frame_xy=exp_frame_xy,
            exclude_left_panel_ratio=exclude_left_panel_ratio,
            exclude_bottom_cards_ratio=exclude_bottom_cards_ratio,
        )
        if pause_diamond is not None:
            return pause_diamond

        if len(search_windows) > 1:
            lx1, ly1, lx2, ly2, lmask = search_windows[0]
            local_cluster = _detect_orange_cluster_roi(
                rgb,
                lmask,
                lx1,
                ly1,
                lx2,
                ly2,
                sx=sx,
                sy=sy,
                expected_xy=exp_frame_xy,
            )
            if local_cluster is not None and local_cluster.confidence >= 0.52:
                dx = local_cluster.center_xy[0] - ex
                dy = local_cluster.center_xy[1] - ey
                if -165.0 * sx <= dx <= 200.0 * sx and abs(dy) <= 140.0 * sy:
                    return local_cluster
        return None

    # 未提供 expected_xy 时：先排查四向白箭头轮盘，再回退全窗口橙黑高亮主簇中心
    for wx1, wy1, wx2, wy2, _ in search_windows:
        wheel = _detect_direction_wheel_roi(
            rgb,
            wx1,
            wy1,
            wx2,
            wy2,
            sx=sx,
            sy=sy,
            expected_xy=None,
        )
        if wheel is not None:
            return wheel

    # 未提供 expected_xy 时：回退全窗口橙黑高亮主簇中心
    for wx1, wy1, wx2, wy2, win_mask in search_windows:
        cluster = _detect_orange_cluster_roi(
            rgb,
            win_mask,
            wx1,
            wy1,
            wx2,
            wy2,
            sx=sx,
            sy=sy,
            expected_xy=None,
        )
        if cluster is not None:
            return cluster

    return None


def detect_deploy_cancel_button_720p(
    frame: Image.Image | np.ndarray,
) -> tuple[float, float] | None:
    """检测干员朝向选择弹窗顶侧实心红底白字「× 点击取消」按钮的 720p 中心坐标。

    用于在部署取消或异常残余大白菱形子弹时间卡死时精准点击红块关闭弹窗，
    避免点击空白区无法关闭朝向选择界面导致后续全盘拖拽失效。
    实心红底占比与白字占比双门限可完全免疫红门空心细框误报（耗时 <1ms）。
    """
    from ark_core.perception.hud import normalize_frame_720p  # noqa: PLC0415

    rgb = normalize_frame_720p(frame)
    arr = rgb.astype(np.int16)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    red = (r > 120) & (g < 68) & (b < 68) & ((r - g) > 80) & ((r - b) > 80)
    white = (r > 175) & (g > 175) & (b > 175)

    # 4x 降采样积分图检测 56x72px 实心红底白字按钮（720p 有效区 y∈[10,610], x∈[40,1240]）
    red_s = red[10:610:4, 40:1240:4]
    wh_s = white[10:610:4, 40:1240:4]
    h_s, w_s = red_s.shape
    kh, kw = 14, 18
    if h_s <= kh or w_s <= kw:
        return None

    def _box_sum(mask: np.ndarray) -> np.ndarray:
        ii = (
            np.pad(mask.astype(np.int32), ((1, 0), (1, 0)), mode="constant")
            .cumsum(0)
            .cumsum(1)
        )
        return ii[kh:, kw:] - ii[:-kh, kw:] - ii[kh:, :-kw] + ii[:-kh, :-kw]

    area = float(kh * kw)
    r_ratio = _box_sum(red_s) / area
    w_ratio = _box_sum(wh_s) / area
    valid = (
        (r_ratio >= 0.42)
        & (w_ratio >= 0.04)
        & (w_ratio <= 0.45)
        & ((r_ratio + w_ratio) >= 0.55)
    )
    if not np.any(valid):
        return None
    score = np.where(valid, r_ratio + 0.5 * w_ratio, -1.0)
    by, bx = np.unravel_index(int(np.argmax(score)), score.shape)
    cx = 40.0 + (float(bx) + kw * 0.5) * 4.0
    cy = 10.0 + (float(by) + kh * 0.5) * 4.0
    return (round(cx, 1), round(cy, 1))
