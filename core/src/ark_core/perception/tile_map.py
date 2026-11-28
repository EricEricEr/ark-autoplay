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

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

OriginConvention = Literal["top_left", "bottom_left"]

BASELINE_720P_WIDTH = 1280
BASELINE_720P_HEIGHT = 720
DEFAULT_HIGHLAND_ELEVATION = 0.40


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
