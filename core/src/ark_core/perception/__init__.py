"""感知层（core 侧）：720p 相机透视网格投影、HUD 轻量识别与标准状态构建。"""

from ark_core.perception.hud import (
    HUD_HEIGHT,
    HUD_WIDTH,
    DigitSegmentOCR,
    HudObservation,
    HudRecognizer,
    HudRoiConfig,
    compute_third_star_cyan_ratio,
    count_lit_settlement_stars,
    detect_top_leak_badge,
    normalize_frame_720p,
)
from ark_core.perception.state_builder import PerceptionStateBuilder
from ark_core.perception.tile_map import (
    BASELINE_720P_HEIGHT,
    BASELINE_720P_WIDTH,
    DEFAULT_HIGHLAND_ELEVATION,
    BattleCameraModel,
    CameraExtrinsics,
    CameraIntrinsics,
    HomographyTileMapper,
    TileHit,
    core_row_to_gamedata_row,
    gamedata_row_to_core_row,
)

__all__ = [
    "BASELINE_720P_HEIGHT",
    "BASELINE_720P_WIDTH",
    "DEFAULT_HIGHLAND_ELEVATION",
    "HUD_HEIGHT",
    "HUD_WIDTH",
    "BattleCameraModel",
    "CameraExtrinsics",
    "CameraIntrinsics",
    "DigitSegmentOCR",
    "HomographyTileMapper",
    "HudObservation",
    "HudRecognizer",
    "HudRoiConfig",
    "PerceptionStateBuilder",
    "TileHit",
    "compute_third_star_cyan_ratio",
    "core_row_to_gamedata_row",
    "count_lit_settlement_stars",
    "detect_top_leak_badge",
    "gamedata_row_to_core_row",
    "normalize_frame_720p",
]
