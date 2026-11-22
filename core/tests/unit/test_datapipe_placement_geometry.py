"""核对选格特征的朝向、路线和地形判定。"""

from ark_core.datapipe.placement_geometry import (
    PLACEMENT_CHANNELS,
    placement_features,
    placement_map,
)


def test_rotated_range_and_blocking_use_the_same_grid() -> None:
    """范围可覆盖飞行路线，只有地面路线能提供阻挡特征。"""
    rows, cols = 3, 4
    grid = [0, 1, 1, 0, 0] * (rows * cols)
    high_cell = 1 * cols
    grid[5 * high_cell : 5 * high_cell + 2] = [1, 2]
    stage = placement_map(
        {
            "stage_id": "main_00-01",
            "rows": rows,
            "cols": cols,
            "grid": grid,
            "routes": [
                {"mode": 0, "start": [1, 2], "end": [1, 3], "points": []},
                {"mode": 1, "start": [2, 1], "end": [2, 3], "points": []},
            ],
        }
    )
    legal, coverage, terrain = placement_features(stage, (1, 3), ((1, 0),), blocks=True)

    assert terrain.shape == (rows * cols, PLACEMENT_CHANNELS)
    assert not legal[high_cell]
    assert legal[5]
    assert coverage[5].tolist() == [1, 1, 0, 0]
    assert terrain[6, 0] == 1
    assert terrain[9, 0] == 0
