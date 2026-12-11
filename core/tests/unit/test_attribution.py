"""ark_core.evaluation.attribution 单元测试。"""

from __future__ import annotations

import sys

from ark_core.evaluation.attribution import (
    STANDARD_EVIDENCE_FIELDS,
    ActionExecutionRecord,
    attribute_episode_failure,
    classify_action_failure,
)


def test_attribution_is_pure_stdlib() -> None:
    """确认 attribution 保持纯 Python 标准库，无重型依赖（静态 AST + 隔离进程双重校验）。"""
    import ast
    import subprocess
    from pathlib import Path

    mod_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ark_core"
        / "evaluation"
        / "attribution.py"
    )
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    forbidden = {"torch", "cv2", "pyarrow", "polars", "bridge", "MaaCore", "asst", "numpy"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & forbidden)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, importlib.util, pathlib; "
                f"p = pathlib.Path({str(mod_path)!r}); "
                "spec = importlib.util.spec_from_file_location('attribution_iso', p); "
                "m = importlib.util.module_from_spec(spec); "
                "sys.modules['attribution_iso'] = m; "
                "spec.loader.exec_module(m); "
                "bad = [k for k in ('torch','cv2','pyarrow','polars',"
                "'bridge','MaaCore','asst','numpy') if k in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_standard_evidence_fields_and_cost_block_not_mislabeled_as_hand() -> None:
    """核心修复：费用不足/阻挡变化致菱形未弹（即使已触控）必须归为 brain，不再错标 hand。"""
    assert len(STANDARD_EVIDENCE_FIELDS) == 7

    # 1. 拖拽已经触发触控 (touch_dispatched=True)，但因为费用不足或阻挡突变导致菱形未弹
    rec_cost_block = ActionExecutionRecord(
        action_type="Deploy",
        operator_name="银灰",
        slot_key="银灰",
        location=[5, 3],
        success=False,
        pre_action_costs=18.0,
        post_action_costs=18.0,
        blocked_by_cost_or_limit=True,
        diamond_detect_reason="cost_or_block_changed",
        touch_dispatched=True,
        touch_error=None,
        action_cooldown_suppressed=False,
    )
    cat, sub = classify_action_failure(rec_cost_block)
    assert cat == "brain"
    assert "blocked_by_cost_or_limit" in sub

    # 2. missing_aborted 且前费用不足预期费用（未标 blocked_by_cost_or_limit 也应识别为 brain）
    rec_missing_cost = ActionExecutionRecord(
        action_type="Deploy",
        operator_name="银灰",
        slot_key="银灰",
        location=[5, 3],
        success=False,
        pre_action_costs=15.0,
        post_action_costs=16.0,
        expected_cost=20.0,
        blocked_by_cost_or_limit=False,
        diamond_detect_reason="missing_aborted",
        touch_dispatched=True,
        touch_error=None,
        action_cooldown_suppressed=False,
    )
    cat2, _ = classify_action_failure(rec_missing_cost)
    assert cat2 == "brain"

    # 3. 整局归因：存在此类失败应归因至 brain，绝不归因至 hand
    ep = {
        "battle_result": "lost",
        "fail_stage": "done",
        "model_loop": {
            "terminal_cause": "out_of_battle",
            "actions_sent": 4,
            "actions_lost": 2,
        },
    }
    res = attribute_episode_failure(ep, action_records=[rec_cost_block, rec_missing_cost])
    assert res.category == "brain"
    assert res.legacy_format is False
    assert res.action_counts["hand"] == 0
    assert res.action_counts["brain"] == 2


def test_four_way_orthogonal_attribution() -> None:
    """覆盖 eye / hand / brain / strategy_deficit 四路正交失败归因。"""
    # 1. eye：导航 / 结算 / OCR / 无状态超时 / 视觉异常
    eye_ep = {
        "battle_result": "unknown",
        "fail_stage": "nav",
        "error": "nav: 未到准备界面(endpoint_check_failed)",
    }
    res_eye = attribute_episode_failure(eye_ep)
    assert res_eye.category == "eye"

    eye_vision_ep = {
        "battle_result": "lost",
        "fail_stage": "done",
        "model_loop": {"terminal_cause": "out_of_battle", "actions_sent": 3},
    }
    res_eye_vis = attribute_episode_failure(
        eye_vision_ep,
        strategy_hints={"settlement_capture_failed": True},
    )
    assert res_eye_vis.category == "eye"

    # 2. hand：仅当 touch_dispatched=True 且发生真实 touch_error 或静态坐标偏离
    hand_rec_err = ActionExecutionRecord(
        action_type="Deploy",
        operator_name="芬",
        slot_key="芬",
        location=[3, 2],
        success=False,
        pre_action_costs=20.0,
        post_action_costs=20.0,
        blocked_by_cost_or_limit=False,
        diamond_detect_reason="static_coord_drift",
        touch_dispatched=True,
        touch_error="AdbTouchError: device offline",
        action_cooldown_suppressed=False,
    )
    hand_ep = {
        "battle_result": "lost",
        "fail_stage": "done",
        "model_loop": {"terminal_cause": "out_of_battle", "actions_sent": 2, "actions_lost": 1},
    }
    res_hand = attribute_episode_failure(hand_ep, action_records=[hand_rec_err])
    assert res_hand.category == "hand"
    assert res_hand.action_counts["hand"] == 1

    # 仅静态坐标偏离（无异常堆栈字符串）且 touch_dispatched=True 同样判 hand
    hand_rec_drift = ActionExecutionRecord(
        action_type="Deploy",
        operator_name="克洛丝",
        slot_key="克洛丝",
        location=[4, 3],
        success=False,
        pre_action_costs=25.0,
        post_action_costs=25.0,
        blocked_by_cost_or_limit=False,
        diamond_detect_reason="static_coord_drift",
        touch_dispatched=True,
        touch_error=None,
        action_cooldown_suppressed=False,
    )
    assert classify_action_failure(hand_rec_drift)[0] == "hand"

    # 3. brain：冷却抑制后无替代动作 / 选格时机错误
    brain_rec_cd = ActionExecutionRecord(
        action_type="Deploy",
        operator_name="芬",
        slot_key="芬",
        location=[3, 2],
        success=False,
        pre_action_costs=15.0,
        post_action_costs=15.0,
        blocked_by_cost_or_limit=False,
        diamond_detect_reason="action_cooldown_suppressed",
        touch_dispatched=False,
        touch_error=None,
        action_cooldown_suppressed=True,
    )
    res_brain = attribute_episode_failure(hand_ep, action_records=[brain_rec_cd])
    assert res_brain.category == "brain"
    assert res_brain.action_counts["cooldown_suppressed"] == 1

    # 4. strategy_deficit：所有动作正常下发，无明显眼/手/脑故障，仍战败或练度/职能硬缺口
    ok_rec = ActionExecutionRecord(
        action_type="Deploy",
        operator_name="芬",
        slot_key="芬",
        location=[3, 2],
        success=True,
        pre_action_costs=12.0,
        post_action_costs=2.0,
        blocked_by_cost_or_limit=False,
        diamond_detect_reason="cv_ring_diamond",
        touch_dispatched=True,
        touch_error=None,
        action_cooldown_suppressed=False,
    )
    strat_ep = {
        "battle_result": "lost",
        "fail_stage": "done",
        "leak_detected": True,
        "model_loop": {"terminal_cause": "out_of_battle", "actions_sent": 8, "actions_lost": 0},
    }
    res_strat = attribute_episode_failure(
        strat_ep,
        action_records=[ok_rec],
        strategy_hints={"missing_roles": ["anti_air_sniper"]},
    )
    assert res_strat.category == "strategy_deficit"

    # 即使没有显式 strategy_hints，全部执行成功仍漏怪败局也应判为 strategy_deficit
    res_strat_implicit = attribute_episode_failure(strat_ep, action_records=[ok_rec])
    assert res_strat_implicit.category == "strategy_deficit"


def test_backward_compatibility_with_legacy_logs() -> None:
    """向后兼容不含新证据字段的旧日志，且纠正旧日志一律标 hand 的问题。"""
    # 1. 旧日志标为 hand:action_lost_or_diamond_aborted 且无真实 touch_error -> 纠正为 brain
    legacy_diamond_ep = {
        "battle_result": "lost",
        "fail_stage": "done",
        "legacy_reason": "hand:action_lost_or_diamond_aborted",
        "model_loop": {
            "terminal_cause": "out_of_battle",
            "actions_sent": 5,
            "actions_lost": 3,
            "unverified_deploys_reverted": 2,
        },
    }
    res_legacy_brain = attribute_episode_failure(legacy_diamond_ep)
    assert res_legacy_brain.legacy_format is True
    assert res_legacy_brain.category == "brain"
    assert res_legacy_brain.evidence["legacy_reclassified_from_hand"] is True

    # 2. 旧日志无丢失且无触控错误打完战败 -> strategy_deficit
    legacy_strat_ep = {
        "battle_result": "lost",
        "fail_stage": "done",
        "model_loop": {
            "terminal_cause": "out_of_battle",
            "actions_sent": 9,
            "actions_lost": 0,
        },
    }
    res_legacy_strat = attribute_episode_failure(legacy_strat_ep)
    assert res_legacy_strat.legacy_format is True
    assert res_legacy_strat.category == "strategy_deficit"

    # 3. 胜利三星局 -> category="none"
    win_ep = {
        "battle_result": "win",
        "fail_stage": "done",
        "three_star_confirmed": True,
        "leak_detected": False,
    }
    res_win = attribute_episode_failure(win_ep)
    assert res_win.category == "none"
