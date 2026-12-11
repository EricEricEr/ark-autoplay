"""ark_core.protocol.action_cooldown 单元测试。"""

from __future__ import annotations

import sys

import pytest

from ark_core.protocol.action_cooldown import (
    DEFAULT_DEPLOY_COOLDOWN_S,
    DEFAULT_RETREAT_COOLDOWN_S,
    ActionCooldownGate,
    extract_action_cooldown_key,
)


def test_action_cooldown_is_pure_stdlib() -> None:
    """确认 action_cooldown 不引入任何重型依赖或 MAA/bridge（静态 AST + 隔离进程双重校验）。"""
    import ast
    import subprocess
    from pathlib import Path

    mod_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "ark_core"
        / "protocol"
        / "action_cooldown.py"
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
                "spec = importlib.util.spec_from_file_location('action_cooldown_iso', p); "
                "m = importlib.util.module_from_spec(spec); "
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


def test_regular_operator_cooldown_1x_and_2x_speedup_scale() -> None:
    """常规干员按 (action_type, slot_key) 记账，支持 1x / 2x 缩放。"""
    now = {"t": 100.0}
    gate = ActionCooldownGate(
        min_deploy_cooldown_s=1.0,
        min_retreat_cooldown_s=1.5,
        speedup_scale=1.0,
        clock_fn=lambda: now["t"],
    )
    assert DEFAULT_DEPLOY_COOLDOWN_S == 1.0
    assert DEFAULT_RETREAT_COOLDOWN_S == 1.5

    # 未记录前不抑制
    assert not gate.is_suppressed("Deploy", "芬", cell_idx=(2, 3), is_virtual_slot=False)

    # 确认成功生效后记账（忽略常规干员的 cell_idx）
    gate.record_executed("Deploy", "芬", cell_idx=(2, 3), is_virtual_slot=False)

    # 0.4s 后：1x 仍抑制，换不同格子同样抑制，不同干员或 Retreat 不受抑制
    now["t"] = 100.4
    assert gate.is_suppressed("Deploy", "芬", cell_idx=(2, 3), is_virtual_slot=False)
    assert gate.is_suppressed("Deploy", "芬", cell_idx=(5, 6), is_virtual_slot=False)
    assert not gate.is_suppressed("Deploy", "克洛丝", cell_idx=(2, 3), is_virtual_slot=False)
    assert not gate.is_suppressed("Retreat", "芬", cell_idx=(2, 3), is_virtual_slot=False)
    assert gate.remaining_cooldown_s("Deploy", "芬") == pytest.approx(0.6)

    # 2x 倍速缩放（0.5x）：0.5s 后 1x 仍抑制，但 2x (0.5x -> 0.5s) 已解除
    now["t"] = 100.55
    assert gate.is_suppressed("Deploy", "芬", in_speedup=False)
    assert not gate.is_suppressed("Deploy", "芬", in_speedup=True)
    assert not gate.is_suppressed("Deploy", "芬", speedup_scale=0.5)

    # 1.0s 到期后 1x 解除
    now["t"] = 101.0
    assert not gate.is_suppressed("Deploy", "芬")

    # Retreat 冷却为 1.5s（2x 下 0.75s）
    gate.record_executed("Retreat", "芬")
    now["t"] = 101.6
    assert gate.is_suppressed("Retreat", "芬", in_speedup=False)
    assert gate.is_suppressed("Retreat", "芬", in_speedup=True)
    now["t"] = 101.8
    assert gate.is_suppressed("Retreat", "芬", in_speedup=False)
    assert not gate.is_suppressed("Retreat", "芬", in_speedup=True)
    now["t"] = 102.5
    assert not gate.is_suppressed("Retreat", "芬", in_speedup=False)


def test_failed_or_unconfirmed_action_does_not_record_cooldown() -> None:
    """只读检查 is_suppressed 与未确认成功（费用不足/未弹窗/触控失败）绝不记录冷却。"""
    now = {"t": 10.0}
    gate = ActionCooldownGate(clock_fn=lambda: now["t"])

    # 只读查询 is_suppressed 与 apply_cooldown_mask 不记账
    assert not gate.is_suppressed("Deploy", "棘刺")
    mask = gate.apply_cooldown_mask(["棘刺", "能天使"], action_type="Deploy")
    assert mask == [True, True]
    assert gate.snapshot() == {}

    # 模拟下发失败后清除或跳过 record_executed
    gate.record_executed("Deploy", "棘刺")
    assert gate.is_suppressed("Deploy", "棘刺")
    assert gate.clear_record("Deploy", "棘刺") is True
    assert not gate.is_suppressed("Deploy", "棘刺")


def test_virtual_slot_allows_cross_cell_and_suppresses_same_cell() -> None:
    """virtual_slot 按 (action_type, slot_key, cell_idx) 记账：跨格放箱子放行，同格连点抑制。"""
    now = {"t": 50.0}
    gate = ActionCooldownGate(min_deploy_cooldown_s=1.0, clock_fn=lambda: now["t"])

    crate_cell_1 = {"type": "DeployToken", "id": "trap_001_crate", "location": [3, 2]}
    crate_cell_2 = {"type": "DeployToken", "id": "trap_001_crate", "location": [4, 2]}

    atype, skey, cidx, is_virt = extract_action_cooldown_key(crate_cell_1)
    assert atype == "DeployToken"
    assert skey == "trap_001_crate"
    assert cidx == (2, 3)
    assert is_virt is True

    # 在 (2, 3) 成功放置箱子
    gate.record_action_executed(crate_cell_1)

    now["t"] = 50.2
    # 同格 (2, 3) 必须被抑制（防连点）
    assert gate.is_action_suppressed(crate_cell_1) is True
    # 跨格 (2, 4) 必须允许连续投放！
    assert gate.is_action_suppressed(crate_cell_2) is False

    # 在 (2, 4) 放置第二个箱子
    gate.record_action_executed(crate_cell_2)
    now["t"] = 50.4
    assert gate.is_action_suppressed(crate_cell_1) is True
    assert gate.is_action_suppressed(crate_cell_2) is True

    # 另一个格 (2, 5) 仍然可以连续投放
    crate_cell_3 = {"type": "DeployToken", "id": "trap_001_crate", "location": [5, 2]}
    assert gate.is_action_suppressed(crate_cell_3) is False


def test_apply_cooldown_mask_with_mixed_candidates_and_base_mask() -> None:
    """测试候选动作/槽位掩码同步屏蔽（保留既有 False 项）。"""
    now = {"t": 20.0}
    gate = ActionCooldownGate(
        min_deploy_cooldown_s=1.0,
        min_retreat_cooldown_s=1.5,
        clock_fn=lambda: now["t"],
    )
    gate.record_executed("Deploy", "芬")
    gate.record_executed("DeployToken", "trap_001_crate", cell_idx=(1, 4), is_virtual_slot=True)

    candidates = [
        {"type": "Deploy", "name": "芬", "location": [3, 2]},
        {"type": "Deploy", "name": "克洛丝", "location": [4, 2]},
        {"type": "DeployToken", "id": "trap_001_crate", "location": [4, 1]},
        {"type": "DeployToken", "id": "trap_001_crate", "location": [5, 1]},
        {"type": "Deploy", "name": "阿米娅", "location": [6, 2]},
    ]
    base_mask = [True, True, True, True, False]
    out_mask = gate.apply_cooldown_mask(candidates, base_mask)
    assert out_mask == [False, True, False, True, False]
    # 原掩码不被原地修改
    assert base_mask == [True, True, True, True, False]

    # 原始槽位键列表形态
    slot_mask = gate.apply_cooldown_mask(
        ["芬", "克洛丝", "阿米娅"], [True, True, False], action_type="Deploy"
    )
    assert slot_mask == [False, True, False]

    with pytest.raises(ValueError, match="不一致"):
        gate.apply_cooldown_mask(["芬"], [True, False], action_type="Deploy")
    with pytest.raises(ValueError, match="action_type"):
        gate.apply_cooldown_mask(["芬"])
