"""归一化匹配、局内漏怪监测与严格 3 星无漏结算判定单测（合成数组，零真实素材入库）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from bridge.battle_lifecycle import BattleLifecycleObserver, normalized_template_score


def test_template_matches_at_any_valid_offset():
    rng = np.random.default_rng(42)
    image = rng.uniform(0, 255, (16, 21, 3))
    assert normalized_template_score(image, image[5:11, 7:15].copy()) > 0.99999


def test_invalid_or_unrelated_template_is_not_a_match():
    rng = np.random.default_rng(7)
    image = rng.uniform(0, 255, (16, 21, 3))
    other = rng.uniform(0, 255, (8, 8, 3))
    assert normalized_template_score(image, other) < 0.9
    assert normalized_template_score(image, np.ones((30, 40, 3))) == 0


def _build_synthetic_observer(
    tmp_path: Path,
) -> tuple[BattleLifecycleObserver, dict[str, np.ndarray]]:
    """构造带可区分合成模板的临时运行库，验证局内漏怪与 2/3 星结算严格区分。"""
    tpl_dir = tmp_path / "resource/template"
    tpl_dir.mkdir(parents=True)
    rng = np.random.default_rng(20261127)

    # 3 星模板（宽 205, 高 58）：3 颗星全为青色高亮
    stars_3 = np.full((58, 205, 3), 30, dtype=np.uint8)
    stars_3[6:52, 8:58] = (35, 195, 225)
    stars_3[6:52, 76:126] = (35, 195, 225)
    stars_3[6:52, 145:195] = (35, 195, 225)

    # 2 星模板（宽 205, 高 58）：前 2 颗青色高亮，第 3 颗暗灰纹路
    stars_2 = stars_3.copy()
    stars_2[6:52, 145:195] = (55, 55, 55)
    stars_2[18:40, 158:182] = (75, 75, 75)

    templates = {
        "StageDrops-Stars-3.png": stars_3,
        "StageDrops-Stars-2.png": stars_2,
        "StageDrops-Stars-Adverse.png": rng.integers(
            140, 240, (48, 48, 3), dtype=np.uint8
        ),
        "EndOfAction.png": rng.integers(20, 200, (40, 48, 3), dtype=np.uint8),
        "SwitchTheme@ToggleSettingsMenu.png": rng.integers(
            20, 220, (40, 40, 3), dtype=np.uint8
        ),
        "BattleCostFlag.png": rng.integers(40, 230, (32, 32, 3), dtype=np.uint8),
        "BattleHpFlag.png": np.dstack(
            [
                rng.integers(120, 170, (28, 28), dtype=np.uint8),
                rng.integers(160, 210, (28, 28), dtype=np.uint8),
                rng.integers(180, 230, (28, 28), dtype=np.uint8),
            ]
        ),
        "BattleHpFlag2.png": np.dstack(
            [
                rng.integers(160, 240, (28, 28), dtype=np.uint8),
                rng.integers(0, 25, (28, 28), dtype=np.uint8),
                rng.integers(0, 25, (28, 28), dtype=np.uint8),
            ]
        ),
    }
    for name, arr in templates.items():
        Image.fromarray(arr).save(tpl_dir / name)
    return BattleLifecycleObserver(tmp_path), templates


def _battle_frame(
    templates: dict[str, np.ndarray],
    *,
    hp_leak: bool = False,
    red_badge: bool = False,
) -> Image.Image:
    canvas = np.full((720, 1280, 3), 60, dtype=np.uint8)
    # 右上暂停按钮亮块: roi=[1178, 33, 53, 39], luminance>235, pixels>200
    canvas[36:68, 1185:1225] = 250
    # 费用标志: roi=[1150, 480, 80, 80]
    cost = templates["BattleCostFlag.png"]
    canvas[490 : 490 + cost.shape[0], 1160 : 1160 + cost.shape[1]] = cost
    # 顶栏防卫点图标: roi=[400, 0, 650, 60]
    hp_tpl = templates["BattleHpFlag2.png" if hp_leak else "BattleHpFlag.png"]
    canvas[10 : 10 + hp_tpl.shape[0], 620 : 620 + hp_tpl.shape[1]] = hp_tpl
    if red_badge:
        # 顶栏红底白字扣血胶囊: roi=[680, 0, 260, 42]
        canvas[8:26, 760:805] = (210, 15, 15)
        canvas[12:20, 775:790] = (245, 245, 245)
    return Image.fromarray(canvas)


def _settlement_frame(templates: dict[str, np.ndarray], *, stars: int) -> Image.Image:
    canvas = np.full((720, 1280, 3), 30, dtype=np.uint8)
    eoa = templates["EndOfAction.png"]
    canvas[280 : 280 + eoa.shape[0], 10 : 10 + eoa.shape[1]] = eoa
    tpl_key = "StageDrops-Stars-3.png" if stars == 3 else "StageDrops-Stars-2.png"
    star_tpl = templates[tpl_key]
    # 放置在 (72, 296)，使第 3 颗星落在 [215, 295, 60, 60] 内
    canvas[296 : 296 + star_tpl.shape[0], 72 : 72 + star_tpl.shape[1]] = star_tpl
    return Image.fromarray(canvas)


def test_observer_confirms_three_star_win_and_rejects_two_star_clear(tmp_path: Path):
    obs, tpls = _build_synthetic_observer(tmp_path)

    # 正常局内无漏怪 → 3 星结算 → win (stars=3, zero_leak)
    in_battle = obs.observe(_battle_frame(tpls, hp_leak=False))
    assert in_battle.active is True
    assert in_battle.leak_detected is False
    win_obs = obs.observe(_settlement_frame(tpls, stars=3))
    assert win_obs.result == "win"
    assert win_obs.stars == 3
    assert win_obs.leak_status == "zero_leak"
    assert win_obs.three_star_confirmed is True

    # 2 星定格结算页 → 必须判为 lost + stars=2 + leaked（绝不判 win！）
    obs.reset()
    two_star_obs = obs.observe(_settlement_frame(tpls, stars=2))
    assert two_star_obs.result == "lost"
    assert two_star_obs.stars == 2
    assert two_star_obs.leak_status == "leaked"
    assert two_star_obs.three_star_confirmed is False


def test_observer_records_in_battle_leak_and_blocks_subsequent_win(tmp_path: Path):
    obs, tpls = _build_synthetic_observer(tmp_path)

    # 局内触发 BattleHpFlag2 变红
    leak_frame = obs.observe(_battle_frame(tpls, hp_leak=True))
    assert leak_frame.active is True
    assert leak_frame.leak_detected is True
    assert leak_frame.scores["leak_detected"] is True

    # 下一帧图标恢复白色，但累积 leak_detected 仍为 True
    after_leak = obs.observe(_battle_frame(tpls, hp_leak=False))
    assert after_leak.leak_detected is True
    assert after_leak.scores["leak_detected"] is True

    # 即使结算帧出现 3 星模板（防御性双保险），因局内已检出漏怪仍判 lost + leaked
    end_obs = obs.observe(_settlement_frame(tpls, stars=3))
    assert end_obs.result == "lost"
    assert end_obs.leak_status == "leaked"
    assert end_obs.three_star_confirmed is False

    # 顶栏红色扣血气泡同样能独立检出漏怪
    obs.reset()
    badge_obs = obs.observe(_battle_frame(tpls, hp_leak=False, red_badge=True))
    assert badge_obs.leak_detected is True


def test_observer_does_not_mark_mission_accomplished_banner_as_defeat(tmp_path: Path):
    """「任务完成 MISSION ACCOMPLISHED」横幅叠层帧绝不能被误判为 lost / defeat。"""
    obs, _ = _build_synthetic_observer(tmp_path)
    canvas = np.full((1080, 1920, 3), (72, 54, 46), dtype=np.uint8)
    canvas[455:545, 190:660] = (230, 230, 230)
    canvas[400:560, 1150:1620] = (230, 230, 230)
    canvas[365:665, :] = (16, 16, 18)
    canvas[430:590, 740:1060] = (242, 242, 242)
    res = obs.observe(Image.fromarray(canvas, mode="RGB"), single_frame=True)
    assert res.result is None
    assert res.leak_status != "defeat"
