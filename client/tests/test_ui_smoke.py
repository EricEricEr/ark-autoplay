"""客户端控制器（ClientAppController）无头流程、阶段 4.5 注入与 --self-check CLI 测试。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from client.risk_notice import RiskNoticeNotAcceptedError, RiskNoticeStore
from client.ui.app import (
    BattleSessionConfig,
    ClientAppController,
    _resolve_default_bundled_onnx,
    _resolve_default_bundled_squad_onnx,
    _resolve_default_bundled_text_pack,
    main,
    run_self_check,
)


def _write_min_sources(src_dir: Path) -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "character_table.json").write_text(
        json.dumps(
            {
                "char_118_yuki": {
                    "name": "白雪",
                    "profession": "SNIPER",
                    "subProfessionId": "aoesniper",
                    "rarity": "TIER_4",
                    "position": "RANGED",
                    "phases": [
                        {
                            "attributesKeyFrames": [
                                {"data": {"maxHp": 1400, "atk": 760, "cost": 25}}
                            ]
                        }
                    ],
                    "skills": [],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (src_dir / "skill_table.json").write_text("{}", encoding="utf-8")
    (src_dir / "uniequip_table.json").write_text(
        json.dumps({"equipDict": {}, "charEquip": {}}), encoding="utf-8"
    )
    (src_dir / "battle_equip_table.json").write_text("{}", encoding="utf-8")
    (src_dir / "enemy_handbook_table.json").write_text("{}", encoding="utf-8")
    (src_dir / "enemy_database.json").write_text(
        json.dumps({"enemies": []}), encoding="utf-8"
    )
    (src_dir / "stages.jsonl").write_text(
        json.dumps(
            {
                "stage_id": "main_00-01",
                "code": "0-1",
                "name": "坍塌",
                "rows": 2,
                "cols": 2,
                "grid": [],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (src_dir / "operators.jsonl").write_text("", encoding="utf-8")
    (src_dir / "copilot.jsonl").write_text("", encoding="utf-8")


@dataclass
class _StubAction:
    kind: str
    operator_name: str
    current_prob: float
    projected_prob: float
    reason: str


@dataclass
class _StubReport:
    stage_id: str
    stage_code: str
    can_clear_now: bool
    current_best_prob: float
    target_threshold: float
    suggestions: list[_StubAction]


class _StubPackReader:
    def get_stage(self, stage_id_or_code: str) -> dict[str, str]:
        return {"stage_id": "main_00-01", "stage_code": stage_id_or_code}


class _StubAdvisor:
    def advise(
        self,
        stage_pack: Any,
        roster: Any,
        *,
        target_prob: float = 0.70,
        allow_support: int = 1,
        max_suggestions: int = 5,
    ) -> _StubReport:
        del roster, allow_support, max_suggestions
        return _StubReport(
            stage_id=stage_pack["stage_id"],
            stage_code=stage_pack["stage_code"],
            can_clear_now=False,
            current_best_prob=0.45,
            target_threshold=target_prob,
            suggestions=[
                _StubAction(
                    kind="upgrade_elite",
                    operator_name="白雪",
                    current_prob=0.45,
                    projected_prob=0.82,
                    reason="提升至精英二阶",
                )
            ],
        )


def test_controller_blocks_actions_before_risk_notice_and_runs_stage45(
    tmp_path: Path,
) -> None:
    store = RiskNoticeStore(tmp_path / "risk.json")
    src_dir = tmp_path / "public_src"
    _write_min_sources(src_dir)

    ran_stages: list[str] = []

    def _run_battle(cfg: BattleSessionConfig, log_fn: Any) -> None:
        ran_stages.append(cfg.stage_code)
        log_fn(f"executed {cfg.stage_code}")

    ctrl = ClientAppController(
        risk_store=store,
        data_dir=tmp_path / "data",
        scheduler_runner_fn=_run_battle,
        stage45_pack_reader=_StubPackReader(),
        stage45_estimator=object(),
        stage45_advisor=_StubAdvisor(),
        roster_visual_fn=lambda images, **kw: {
            "schema": "roster_state/1.0",
            "own_opers": [{"name": "白雪", "elite": 1, "level": 50, "skill_level": None}],
            "unresolved": [],
        },
    )

    assert not ctrl.is_risk_accepted()
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.start_battle(BattleSessionConfig(stage_code="0-1"))
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.initialize_data(local_source_dir=src_dir)

    ctrl.accept_risk_notice("headless_test")
    assert ctrl.is_risk_accepted()

    boot = ctrl.initialize_data(local_source_dir=src_dir)
    assert boot.stats["n_stages"] == 1

    ctrl.start_battle(BattleSessionConfig(stage_code="0-1"), background=False)
    assert ran_stages == ["0-1"]
    assert ctrl.zero_maacore_status["zero_maacore_verified"] is True

    ctrl.load_stage45_resources(tmp_path / "ref_pack")
    roster_file = tmp_path / "roster.json"
    roster_file.write_text(
        json.dumps(
            {"own_opers": [{"name": "白雪", "elite": 1, "level": 50}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ctrl.import_roster_json(roster_file)
    report = ctrl.advise_for_stage("0-1")
    assert report.current_best_prob == 0.45
    assert len(report.suggestions) == 1
    assert report.suggestions[0].operator_name == "白雪"


def test_self_check_cli_output_and_zero_maacore(capsys: pytest.CaptureFixture[str]) -> None:
    # 同一 pytest 进程可能已在前面测试导入 torch，故此处仅校验无 pyarrow/datapipe/bridge
    report = run_self_check(onnx_path=None, strict_heavy=False)
    assert report["zero_maacore_verified"] is True
    assert report["maacore_loaded"] is False
    if "bridge" not in sys.modules:
        assert report["bridge_imported"] is False

    # 独立子进程必须严格通过无任何重型模块 (pyarrow/torch/polars/datapipe) 与零 bridge 检查
    proc = subprocess.run(
        [sys.executable, "-m", "client.ui.app", "--self-check"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ},
    )
    sub_report = json.loads(proc.stdout)
    assert sub_report["zero_maacore_verified"] is True
    assert sub_report["bridge_imported"] is False
    assert sub_report["heavy_modules_loaded"] == []

    # 无 torch 时 main(["--self-check"]) 亦可在干净环境直接退出 0
    if "torch" not in sys.modules:
        rc = main(["--self-check"])
        assert rc == 0
        captured = json.loads(capsys.readouterr().out)
        assert captured["zero_maacore_verified"] is True


def test_controller_real_stage45_and_roster_visual_integration(tmp_path: Path) -> None:
    import gzip
    import hashlib
    import importlib

    s45 = importlib.import_module("ark_core.stage45")
    del s45

    pack_dir = tmp_path / "ref_pack"
    pack_dir.mkdir(parents=True)
    payload = {
        "schema": "stage_ref_pack/1.0",
        "stages": [
            {
                "stage_id": "main_00-01",
                "stage_code": "0-1",
                "name": "坍塌",
                "category": "MAIN",
                "chapter": 0,
                "character_limit": 8,
                "ap_cost": 6,
                "has_boss": False,
                "jobs": [
                    {
                        "job_id": "job_syn_1",
                        "source": "synthetic",
                        "tier_tag": "low_spec",
                        "views": 1000,
                        "like": 100,
                        "dislike": 2,
                        "rating_ratio": 0.98,
                        "lineup": [
                            {
                                "id": "char_118_yuki",
                                "name": "白雪",
                                "skill": 2,
                                "req": {"elite": 2, "level": 40, "skill_level": 7},
                            }
                        ],
                    }
                ],
            }
        ],
    }
    gz_path = pack_dir / "stages_ref_pack.json.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    (pack_dir / "manifest.json").write_text(
        json.dumps(
            {
                "pack_version": "1.0.0",
                "created_at": "2026-12-09T00:00:00Z",
                "stage_count": 1,
                "job_count": 1,
                "filename": "stages_ref_pack.json.gz",
                "sha256": sha,
            }
        ),
        encoding="utf-8",
    )

    store = RiskNoticeStore(tmp_path / "risk.json")
    ctrl = ClientAppController(risk_store=store, data_dir=tmp_path / "data")
    ctrl.accept_risk_notice("stage45_integration")
    ctrl.load_stage45_resources(pack_dir)
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(
        json.dumps(
            {
                "schema": "roster_state/1.0",
                "own_opers": [{"name": "白雪", "elite": 1, "level": 30, "skill_level": 4}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ctrl.import_roster_json(roster_path)
    report = ctrl.advise_for_stage("0-1", target_prob=0.70, allow_support=0)
    assert report.stage_id == "main_00-01"
    assert isinstance(report.suggestions, list)

    # 在全新子进程中校验加载 ark_core.stage45 与 ClientAppController 不会引入 pyarrow 或 bridge
    probe = (
        "import sys; from pathlib import Path; "
        "from client.ui.app import ClientAppController; "
        "import ark_core.stage45; "
        "assert 'pyarrow' not in sys.modules; "
        "assert 'ark_core.datapipe' not in sys.modules; "
        "assert 'bridge' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert proc.returncode == 0, proc.stderr


def test_default_battle_wiring_requires_onnx_and_stops_cleanly(tmp_path: Path) -> None:
    """未注入 scheduler_runner_fn 时走默认 TacticalScheduler 接线并响应 stop_battle 停止信号。"""
    import time

    import numpy as np

    from client.capture.base import CaptureFrame
    from client.runtime.onnx_policy import ACTION_NAMES, FACING_NAMES, PolicyDecision

    class _FakeCap:
        name = "fake_cap"

        def __init__(self) -> None:
            self.connected = False
            self.closed = False

        def is_available(self) -> bool:
            return True

        def connect(self) -> None:
            self.connected = True

        def close(self) -> None:
            self.closed = True

        def get_size(self) -> tuple[int, int]:
            return (1280, 720)

        def capture(self) -> CaptureFrame:
            return CaptureFrame(
                image=np.zeros((720, 1280, 3), dtype=np.uint8),
                width=1280,
                height=720,
                timestamp_ns=1,
                backend=self.name,
            )

    class _FakeTouch:
        name = "fake_touch"

        def __init__(self) -> None:
            self.taps: list[tuple[int, int]] = []

        def is_available(self) -> bool:
            return True

        def touch_down(self, contact: int, x: int, y: int) -> None:
            del contact, x, y

        def touch_move(self, contact: int, x: int, y: int) -> None:
            del contact, x, y

        def touch_up(self, contact: int) -> None:
            del contact

        def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
            del hold_ms
            self.taps.append((x, y))

        def swipe(
            self,
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            *,
            duration_ms: int = 240,
            steps: int = 12,
            hold_end_ms: int = 30,
        ) -> None:
            del x1, y1, x2, y2, duration_ms, steps, hold_end_ms

        def key_press(self, android_keycode: int) -> None:
            del android_keycode

    class _StubRunner:
        def __init__(self) -> None:
            self.calls = 0

        def infer(
            self,
            state_tensors: Any,
            *,
            legal_action_mask: np.ndarray | None = None,
            legal_slot_mask: np.ndarray | None = None,
            legal_cell_mask: np.ndarray | None = None,
        ) -> PolicyDecision:
            del state_tensors, legal_action_mask, legal_slot_mask, legal_cell_mask
            self.calls += 1
            return PolicyDecision(
                action_type=ACTION_NAMES[3],
                action_index=3,
                slot_index=0,
                cell_index=0,
                direction=FACING_NAMES[0],
                direction_index=0,
                trigger_type="none",
                trigger_threshold=0.0,
                latency_ms=1.0,
                action_logits=np.array([-1.0, -1.0, -1.0, 1.0], dtype=np.float32),
                operator_logits=np.zeros((12,), dtype=np.float32),
                cell_logits=np.zeros((96,), dtype=np.float32),
                direction_logits=np.zeros((4,), dtype=np.float32),
            )

    store = RiskNoticeStore(tmp_path / "risk.json")
    cap_inst = _FakeCap()
    touch_inst = _FakeTouch()
    stub_runner = _StubRunner()

    raw_onnx = os.environ.get("ARK_TEST_ONNX_V10_4", "").strip()
    real_onnx = Path(raw_onnx) if raw_onnx and Path(raw_onnx).is_file() else None
    dummy_onnx = tmp_path / "dummy.onnx"
    dummy_onnx.write_bytes(b"placeholder")
    onnx_to_use = real_onnx if real_onnx is not None else dummy_onnx

    ctrl = ClientAppController(
        risk_store=store,
        data_dir=tmp_path / "data",
        capture_factory=lambda _cfg: cap_inst,
        touch_factory=lambda _cfg: touch_inst,
        policy_runner_factory=(
            None
            if real_onnx is not None
            else (lambda _p: stub_runner)  # type: ignore[arg-type]
        ),
    )
    ctrl.accept_risk_notice("default_wiring_test")

    # 1. 未提供有效 ONNX 模型时必须显式报错，绝不假装成功
    with pytest.raises(FileNotFoundError, match="ONNX"):
        ctrl.start_battle(
            BattleSessionConfig(stage_code="0-1", onnx_path="", adb_addr="127.0.0.1:16416"),
            background=False,
        )
    assert ctrl.battle_running is False
    assert ctrl.last_battle_error is not None

    # 2. 合法 ONNX + 默认 TacticalScheduler 后台循环 + stop_battle() 干净停止
    ctrl.start_battle(
        BattleSessionConfig(
            stage_code="0-1",
            onnx_path=str(onnx_to_use),
            adb_addr="127.0.0.1:16416",
            enable_speedup=True,
            max_ticks=50,
        ),
        background=True,
    )
    deadline = time.monotonic() + 5.0
    while not ctrl.last_battle_ticks and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(ctrl.last_battle_ticks) >= 1
    assert cap_inst.connected is True
    assert len(touch_inst.taps) >= 1

    ctrl.stop_battle()
    assert ctrl.wait_battle(timeout=5.0) is True
    assert ctrl.battle_running is False
    assert cap_inst.closed is True


def _locate_m4_bundled_triplet() -> tuple[Path | None, Path | None, Path | None]:
    v11_env = os.environ.get("ARK_TEST_ONNX_V11", "").strip()
    sq_env = os.environ.get("ARK_TEST_SQUAD_ONNX", "").strip()
    tp_env = os.environ.get("ARK_TEST_TEXT_PACK", "").strip()
    v11 = Path(v11_env) if v11_env and Path(v11_env).is_file() else None
    sq = Path(sq_env) if sq_env and Path(sq_env).is_file() else None
    tp = Path(tp_env) if tp_env and Path(tp_env).is_file() else None
    dist_dir = os.environ.get("ARK_CLIENT_DIST_DIR", "").strip()
    if dist_dir:
        for sub in ("models", "dist/ArkClient/models", "_internal/models"):
            base = Path(dist_dir) / sub
            if v11 is None and (base / "v11_lite_int8.onnx").is_file():
                v11 = base / "v11_lite_int8.onnx"
            if sq is None and (base / "squad_builder_int8.onnx").is_file():
                sq = base / "squad_builder_int8.onnx"
            if tp is None and (base / "text_sem_pack.npz").is_file():
                tp = base / "text_sem_pack.npz"
    return v11, sq, tp


def test_bundled_asset_resolution_priority_and_fallback(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    v10 = models_dir / "retrain_v10_4_int8.onnx"
    v10.write_bytes(b"v10")
    assert _resolve_default_bundled_onnx(tmp_path) == v10

    v11 = models_dir / "v11_lite_int8.onnx"
    v11.write_bytes(b"v11")
    assert _resolve_default_bundled_onnx(tmp_path) == v11

    sq = models_dir / "squad_builder_int8.onnx"
    sq.write_bytes(b"sq")
    assert _resolve_default_bundled_squad_onnx(tmp_path) == sq

    tp = models_dir / "text_sem_pack.npz"
    tp.write_bytes(b"tp")
    assert _resolve_default_bundled_text_pack(tmp_path) == tp


def test_controller_headless_recommend_squad_and_self_check_triplet(tmp_path: Path) -> None:
    from ark_core.squad import SquadMemberChoice, SquadRecommendation

    store = RiskNoticeStore(tmp_path / "risk.json")
    src_dir = tmp_path / "public_src"
    _write_min_sources(src_dir)
    # 补充第二名干员与 skill_table 以丰富候选
    (src_dir / "character_table.json").write_text(
        json.dumps(
            {
                "char_118_yuki": {
                    "name": "白雪",
                    "profession": "SNIPER",
                    "subProfessionId": "aoesniper",
                    "rarity": "TIER_4",
                    "position": "RANGED",
                    "phases": [
                        {
                            "attributesKeyFrames": [
                                {"data": {"maxHp": 1400, "atk": 760, "cost": 25}}
                            ]
                        }
                    ],
                    "skills": [],
                },
                "char_002_amiya": {
                    "name": "阿米娅",
                    "profession": "CASTER",
                    "subProfessionId": "corecaster",
                    "rarity": "TIER_5",
                    "position": "RANGED",
                    "phases": [
                        {
                            "attributesKeyFrames": [
                                {"data": {"maxHp": 1680, "atk": 612, "cost": 20}}
                            ]
                        }
                    ],
                    "skills": [],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class _StubSquadRunner:
        def recommend(
            self,
            stage_profile: Any,
            candidates: Any,
            *,
            max_slots: int | None = None,
            min_slots: int = 1,
            stop_threshold: float = 0.5,
        ) -> SquadRecommendation:
            del max_slots, min_slots, stop_threshold
            picked = tuple(
                SquadMemberChoice(
                    char_id=c.char_id,
                    name=c.name,
                    skill_index=c.skill_index,
                    skill_id=c.skill_id,
                    skill_level=c.skill_level,
                    module_id=c.module_id,
                    module_stage=c.module_stage,
                    is_support=c.is_support,
                    role_score=0.9,
                    predicted_compatibility=0.88,
                )
                for c in candidates[:12]
            )
            return SquadRecommendation(
                stage_id=stage_profile.stage_id,
                selected_members=picked,
                diversity_coverage={"阻挡": 0.5, "产费": 0.0, "对空": 1.0, "法伤": 1.0},
                predicted_tolerance_score=0.85,
                candidate_count=len(candidates),
            )

    dummy_sq = tmp_path / "squad_builder_int8.onnx"
    dummy_sq.write_bytes(b"stub")
    ctrl = ClientAppController(
        risk_store=store,
        data_dir=tmp_path / "data",
        squad_runner_factory=lambda _p: _StubSquadRunner(),
    )

    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.load_squad_builder(dummy_sq)
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.recommend_squad("0-1", squad_onnx_path=dummy_sq)

    ctrl.accept_risk_notice("squad_headless_test")
    ctrl.initialize_data(local_source_dir=src_dir)

    rec = ctrl.recommend_squad("0-1", squad_onnx_path=dummy_sq)
    assert len(rec.selected_members) >= 1
    assert len(rec.selected_members) <= 12
    assert ctrl.last_squad_recommendation is rec
    assert ctrl.battle_running is False  # 11-21 裁决④：战前配队推荐绝不自动启动作战

    v11_onnx, real_sq, real_tp = _locate_m4_bundled_triplet()
    if v11_onnx is not None and real_sq is not None and real_tp is not None:
        rep = run_self_check(
            onnx_path=v11_onnx,
            squad_onnx_path=real_sq,
            text_pack_path=real_tp,
            strict_heavy=False,
        )
        assert rep["zero_maacore_verified"] is True
        assert rep["onnx_loaded"] is True
        assert rep["v11_ready"] is True
        assert rep["model_variant"] == "v11_causal"
        assert rep["squad_builder_ready"] is True
        assert rep["text_pack_ready"] is True
        assert rep["sample_latency_ms"] < 250.0
        assert rep["squad_latency_ms"] < 250.0
