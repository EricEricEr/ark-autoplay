"""阶段 4.5 与阶段 5 独立黑盒验收测试（R1 / R3 / R4 关键契约与集成边界）。

约束说明：
1. 仅从外部公开接口与可执行产物边界验证行为，不修改产品源码、不依赖内部私有实现细节；
2. 严禁启动 MuMu、操作 ADB、修改隔离本地端 2.7.91 或加载封存权重；
3. 若本机存在阶段 4.5 参考包、FP32 ONNX 产物或桌面端打包 zip/exe，则同步执行真实产物黑盒验收；
   合成图与隔离测试在全环境下均确定性运行。
"""

from __future__ import annotations

import functools
import gzip
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ark_core.perception.roster_visual import (
    DetailLayoutConfig,
    GridLayoutConfig,
    recognize_roster_from_screenshots,
)
from ark_core.stage45 import (
    PassRateEstimator,
    ReferenceJob,
    ReferencePackReader,
    StageAdvisor,
    StageReferencePack,
    normalize_roster,
)
from PIL import Image, ImageDraw, ImageFont

from client.bootstrap.data_init import (
    BootstrapConfig,
    initialize_public_game_data,
    validate_data_dir,
)
from client.capture.base import CaptureFrame
from client.input.controller import ArknightsTouchController
from client.risk_notice import (
    RISK_NOTICE_VERSION,
    RiskNoticeNotAcceptedError,
    RiskNoticeStore,
)
from client.runtime.onnx_policy import OnnxUnifiedPolicyRunner
from client.scheduler import (
    FrameToV10_4ContextEncoder,
    SchedulerConfig,
    TacticalScheduler,
)
from client.ui.app import BattleSessionConfig, ClientAppController

# ---------------------------------------------------------------------------
# 磁盘产物动态探测（禁止在仓库文本中硬编码个人用户名路径字面量）
# ---------------------------------------------------------------------------


def _locate_workspace_runs_dir() -> Path | None:
    env_dir = os.environ.get("ARK_DATA_VALIDATION_DIR")
    if env_dir:
        cand = Path(env_dir) / "runs"
        if cand.is_dir():
            return cand
    user_name = Path.home().name
    for drive in ("E:", "D:", "C:"):
        cand = (
            Path(f"{drive}\\")
            / "Users"
            / user_name
            / "Desktop"
            / "zcode工作区"
            / "有可能相关的模型？"
            / "data-validation"
            / "runs"
        )
        if cand.is_dir():
            return cand
    return None


def _locate_stage45_artifacts() -> tuple[Path | None, Path | None]:
    runs = _locate_workspace_runs_dir()
    if runs is None:
        return None, None
    pack_dir = runs / "stage45_local_20261209" / "reference_pack"
    model_dir = runs / "stage45_local_20261209" / "pass_rate_model"
    return (
        pack_dir if (pack_dir / "manifest.json").is_file() else None,
        model_dir if (model_dir / "pass_rate_model.npz").is_file() else None,
    )


def _locate_v10_4_onnx() -> Path | None:
    env_onnx = os.environ.get("ARK_V10_4_ONNX")
    if env_onnx:
        p = Path(env_onnx)
        if p.is_file():
            return p
    runs = _locate_workspace_runs_dir()
    if runs is None:
        return None
    for fname in ("retrain_v10_4_int8.onnx", "retrain_v10_4_fp32.onnx"):
        cand = runs / "phase5-onnx-v10_4-20261209" / fname
        if cand.is_file():
            return cand
    return None


def _locate_client_dist_artifacts() -> tuple[Path | None, Path | None]:
    dist_root = Path(os.environ.get("ARK_CLIENT_DIST_DIR") or r"E:\ark\_build\ark_client_dist")
    zip_path = dist_root / "ArkClient-Windows-x64.zip"
    exe_path = dist_root / "dist" / "ArkClient" / "ArkClient.exe"
    return (
        zip_path if zip_path.is_file() else None,
        exe_path if exe_path.is_file() else None,
    )


# ---------------------------------------------------------------------------
# 合成图像与离线公开数据源辅助构造器
# ---------------------------------------------------------------------------


def _load_font(size: int) -> Any:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_level_badge(
    canvas: np.ndarray,
    bbox: tuple[int, int, int, int],
    level: int,
    *,
    vertical_prefix: bool = True,
) -> None:
    bx, by, bw, bh = bbox
    canvas[by : by + bh, bx : bx + bw] = (24, 26, 32)
    patch = Image.fromarray(canvas[by : by + bh, bx : bx + bw], mode="RGB")
    draw = ImageDraw.Draw(patch)
    if vertical_prefix:
        draw.text(
            (max(4, bw // 3), 2),
            "LV",
            fill=(210, 210, 215),
            font=_load_font(max(9, bh // 5)),
        )
        draw.text(
            (max(4, bw // 5), max(10, int(bh * 0.36))),
            str(level),
            fill=(250, 252, 255),
            font=_load_font(max(16, int(bh * 0.48))),
        )
    else:
        draw.text(
            (2, max(6, bh // 2)),
            "Lv.",
            fill=(210, 210, 215),
            font=_load_font(max(9, bh // 5)),
        )
        draw.text(
            (max(18, int(bw * 0.42)), max(4, bh // 6)),
            str(level),
            fill=(250, 252, 255),
            font=_load_font(max(16, int(bh * 0.56))),
        )
    canvas[by : by + bh, bx : bx + bw] = np.asarray(patch, dtype=np.uint8)


def _draw_grid_elite_badge(
    canvas: np.ndarray,
    card_bbox: tuple[int, int, int, int],
    elite: int,
    cfg: GridLayoutConfig,
) -> None:
    cx, cy, cw, ch = card_bbox
    rx0, ry0, rx1, ry1 = cfg.elite_rel
    x1 = cx + int(round(rx0 * cw))
    y1 = cy + int(round(ry0 * ch))
    x2 = cx + int(round(rx1 * cw))
    y2 = cy + int(round(ry1 * ch))
    canvas[y1:y2, x1:x2] = (28, 32, 38)
    bw, bh = max(6, x2 - x1), max(6, y2 - y1)
    if elite == 1:
        mid_y = (y1 + y2) // 2
        canvas[mid_y - 2 : mid_y + 3, x1 + 4 : x2 - 4] = (235, 240, 246)
    elif elite >= 2:
        canvas[y1 + 4 : y1 + bh // 3, x1 + 3 : x2 - 3] = (242, 246, 250)
        canvas[y1 + (2 * bh) // 3 : y2 - 4, x1 + 3 : x2 - 3] = (242, 246, 250)
        canvas[y1 + bh // 3 : y1 + (2 * bh) // 3, x1 + bw // 3 : x2 - bw // 3] = (240, 195, 65)


def _make_synthetic_grid_720p(
    cards_spec: list[tuple[int, int, int]],
    *,
    vertical_lv: bool = True,
) -> np.ndarray:
    """构造 720p 干员列表网格图：cards_spec = [(tag_id, elite, level), ...]"""
    cfg = GridLayoutConfig()
    canvas = np.full((720, 1280, 3), (32, 36, 44), dtype=np.uint8)
    gx, gy, gw, gh = cfg.grid_roi_720p
    card_w = (gw - cfg.gap_x_720p * (cfg.cols - 1)) // cfg.cols
    card_h = (gh - cfg.gap_y_720p * (cfg.rows - 1)) // cfg.rows

    for idx, (tag_id, elite, level) in enumerate(cards_spec):
        r_idx = idx // cfg.cols
        c_idx = idx % cfg.cols
        cx = gx + c_idx * (card_w + cfg.gap_x_720p)
        cy = gy + r_idx * (card_h + cfg.gap_y_720p)
        canvas[cy : cy + card_h, cx : cx + card_w] = (58, 66, 82)
        canvas[cy + 12 : cy + card_h // 2, cx + 16 : cx + card_w - 16] = (
            80 + (idx * 29) % 110,
            110,
            150,
        )
        _draw_grid_elite_badge(canvas, (cx, cy, card_w, card_h), elite, cfg)
        lx1 = cx + int(round(cfg.level_box_rel[0] * card_w))
        ly1 = cy + int(round(cfg.level_box_rel[1] * card_h))
        lx2 = cx + int(round(cfg.level_box_rel[2] * card_w))
        ly2 = cy + int(round(cfg.level_box_rel[3] * card_h))
        _draw_level_badge(
            canvas,
            (lx1, ly1, lx2 - lx1, ly2 - ly1),
            level,
            vertical_prefix=vertical_lv,
        )
        nx1 = cx + int(round(cfg.name_rel[0] * card_w))
        ny1 = cy + int(round(cfg.name_rel[1] * card_h))
        nx2 = cx + int(round(cfg.name_rel[2] * card_w))
        ny2 = cy + int(round(cfg.name_rel[3] * card_h))
        canvas[ny1:ny2, nx1:nx2] = (20, 22, 26)
        canvas[ny1 + 4 : ny2 - 4, nx1 + 6 : nx1 + 24] = (tag_id, 200, 220)
    return canvas


def _make_synthetic_detail_720p(
    *,
    tag_id: int,
    elite: int,
    level: int,
    skill_rank: int,
    potential: int,
) -> np.ndarray:
    cfg = DetailLayoutConfig()
    canvas = np.full((720, 1280, 3), (36, 40, 48), dtype=np.uint8)
    nx, ny, nw, nh = cfg.name_roi_720p
    canvas[ny : ny + nh, nx : nx + nw] = (20, 22, 26)
    canvas[ny + 10 : ny + 40, nx + 10 : nx + 40] = (tag_id, 210, 230)

    ex, ey, ew, eh = cfg.elite_roi_720p
    canvas[ey : ey + eh, ex : ex + ew] = (28, 32, 38)
    if elite >= 2:
        canvas[ey + 8 : ey + eh // 3, ex + 10 : ex + ew - 10] = (242, 246, 250)
        canvas[ey + (2 * eh) // 3 : ey + eh - 8, ex + 10 : ex + ew - 10] = (242, 246, 250)
        canvas[
            ey + eh // 3 : ey + (2 * eh) // 3,
            ex + ew // 3 : ex + (2 * ew) // 3,
        ] = (240, 195, 65)
    elif elite == 1:
        canvas[ey + eh // 2 - 4 : ey + eh // 2 + 4, ex + 10 : ex + ew - 10] = (240, 242, 246)

    _draw_level_badge(canvas, cfg.level_roi_720p, level, vertical_prefix=False)

    sx, sy, sw, sh = cfg.skill_roi_720p
    canvas[sy : sy + sh, sx : sx + sw] = (22, 26, 32)
    canvas[sy + 10 : sy + 30, sx + 10 : sx + 30] = (skill_rank, 180, 240)

    px, py, pw, ph = cfg.potential_roi_720p
    canvas[py : py + ph, px : px + pw] = (26, 30, 36)
    for k in range(potential):
        kx = px + 14 + k * 26
        canvas[py + 35 : py + 55, kx : kx + 10] = (245, 248, 252)
    return canvas


def _write_synthetic_public_sources(src_dir: Path) -> None:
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
                                {
                                    "data": {
                                        "maxHp": 1400,
                                        "atk": 760,
                                        "def": 110,
                                        "magicResistance": 0,
                                        "cost": 25,
                                        "blockCnt": 1,
                                        "baseAttackTime": 2.8,
                                        "attackSpeed": 100,
                                        "respawnTime": 70,
                                    }
                                }
                            ]
                        }
                    ],
                    "skills": [{"skillId": "skchr_yuki_2"}],
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (src_dir / "skill_table.json").write_text(
        json.dumps(
            {"skchr_yuki_2": {"levels": [{"name": "凝雪", "description": "法伤减速"}]}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (src_dir / "uniequip_table.json").write_text(
        json.dumps(
            {
                "equipDict": {"uniequip_002_yuki": {"typeName1": "CHAOS"}},
                "charEquip": {"char_118_yuki": ["uniequip_002_yuki"]},
            }
        ),
        encoding="utf-8",
    )
    (src_dir / "battle_equip_table.json").write_text(
        json.dumps({"uniequip_002_yuki": {"phases": [{"equipLevel": 1}]}}),
        encoding="utf-8",
    )
    (src_dir / "enemy_handbook_table.json").write_text(
        json.dumps({"enemy_1007_slime": {"name": "源石虫"}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (src_dir / "enemy_database.json").write_text(
        json.dumps(
            {
                "enemies": [
                    {
                        "Key": "enemy_1007_slime",
                        "Value": [
                            {
                                "level": 0,
                                "enemyData": {
                                    "name": {"m_defined": True, "m_value": "源石虫"},
                                    "levelType": {"m_defined": True, "m_value": "NORMAL"},
                                    "motion": {"m_defined": True, "m_value": "WALK"},
                                    "attributes": {
                                        "maxHp": {"m_defined": True, "m_value": 550},
                                        "atk": {"m_defined": True, "m_value": 130},
                                    },
                                },
                            }
                        ],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (src_dir / "stages.jsonl").write_text(
        json.dumps(
            {
                "stage_id": "main_00-01",
                "code": "0-1",
                "name": "坍塌",
                "type": "MAIN",
                "difficulty": "NORMAL",
                "rows": 2,
                "cols": 2,
                "grid": [
                    [
                        {"key": "tile_road", "build": "MELEE"},
                        {"key": "tile_wall", "build": "RANGED"},
                    ],
                    [
                        {"key": "tile_start", "build": "NONE"},
                        {"key": "tile_end", "build": "NONE"},
                    ],
                ],
                "options": {
                    "characterLimit": 8,
                    "maxLifePoint": 3,
                    "initialCost": 10,
                    "maxCost": 99,
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (src_dir / "operators.jsonl").write_text(
        json.dumps(
            {"id": "char_118_yuki", "name": "白雪", "position": "RANGED"},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (src_dir / "copilot.jsonl").write_text(
        json.dumps(
            {
                "id": 9901,
                "stage_id": "main_00-01",
                "difficulty": "NORMAL",
                "views": 1000,
                "like": 95,
                "dislike": 5,
                "rating_ratio": 0.95,
                "lineup": [{"id": "char_118_yuki", "name": "白雪", "skill": 2}],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_synthetic_ref_pack(pack_dir: Path) -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "stages": [
            {
                "stage_id": "main_05-01",
                "stage_code": "5-1",
                "name": "幽暗",
                "category": "MAIN",
                "chapter": 5,
                "character_limit": 8,
                "ap_cost": 18,
                "has_boss": False,
                "jobs": [
                    {
                        "job_id": "syn-job-1",
                        "stage_id": "main_05-01",
                        "tier_tag": "standard",
                        "views": 2500,
                        "like": 240,
                        "dislike": 5,
                        "calibrated_sim_win_rate": 0.92,
                        "lineup": [
                            {
                                "id": "char_293_thorns",
                                "name": "棘刺",
                                "skill": 3,
                                "req": {"elite": 2, "level": 60, "skill_level": 9},
                            },
                            {
                                "id": "char_400_weedy",
                                "name": "温蒂",
                                "skill": 3,
                                "req": {"elite": 2, "level": 40, "skill_level": 7},
                            },
                            {
                                "id": "char_118_yuki",
                                "name": "白雪",
                                "skill": 2,
                                "req": {"elite": 1, "level": 50, "skill_level": 7},
                            },
                        ],
                    }
                ],
            }
        ]
    }
    gz_path = pack_dir / "stages_ref_pack.json.gz"
    raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    with gzip.open(gz_path, "wb") as gz:
        gz.write(raw_bytes)
    import hashlib

    sha = hashlib.sha256(gz_path.read_bytes()).hexdigest()
    (pack_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "stage_ref_pack/1.0",
                "pack_version": "1.0.0",
                "created_at": "2026-12-09T00:00:00+00:00",
                "stage_count": 1,
                "job_count": 1,
                "filename": "stages_ref_pack.json.gz",
                "sha256": sha,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return pack_dir


# ---------------------------------------------------------------------------
# 1. 阶段 4.5 端到端黑盒验收（真实磁盘产物 + 全环境合成边界）
# ---------------------------------------------------------------------------


def test_stage45_reference_pack_sha256_tamper_resistance(tmp_path: Path) -> None:
    """黑盒校验 ReferencePackReader SHA-256 抗篡改（支持合成与真实参考包）。"""
    real_pack, _ = _locate_stage45_artifacts()
    src_pack = (
        real_pack
        if real_pack is not None
        else _write_synthetic_ref_pack(tmp_path / "src_pack")
    )

    # 1) 正常加载
    reader = ReferencePackReader.load(src_pack)
    stages = reader.list_stages()
    assert len(stages) >= 1
    if real_pack is not None:
        assert reader.manifest.stage_count >= 2000
        assert reader.get_stage("0-1") is not None
        assert reader.get_stage("5-1") is not None

    # 2) 复制后篡改 manifest sha256 必报错
    tamper_manifest_dir = tmp_path / "tamper_manifest"
    shutil.copytree(src_pack, tamper_manifest_dir)
    manifest_obj = json.loads((tamper_manifest_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_obj["sha256"] = "0" * 64
    (tamper_manifest_dir / "manifest.json").write_text(
        json.dumps(manifest_obj, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256"):
        ReferencePackReader.load(tamper_manifest_dir)

    # 3) 篡改数据 gz 字节必报错
    tamper_data_dir = tmp_path / "tamper_data"
    shutil.copytree(src_pack, tamper_data_dir)
    data_file = tamper_data_dir / manifest_obj["filename"]
    data_file.write_bytes(data_file.read_bytes() + b"\x00tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        ReferencePackReader.load(tamper_data_dir)

    # 4) 缺失 manifest 必报 FileNotFoundError
    empty_dir = tmp_path / "empty_pack"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        ReferencePackReader.load(empty_dir)


def test_stage45_real_artifacts_pass_rate_and_one_change_advisor() -> None:
    """真实加载 stage45_local_20261209 参考包与模型，黑盒验证建议排序与 skill_level=None 保守性。"""
    pack_dir, model_dir = _locate_stage45_artifacts()
    if pack_dir is None or model_dir is None:
        pytest.skip("本机未检测到 stage45_local_20261209 离线参考包与模型产物")

    reader = ReferencePackReader.load(pack_dir)
    estimator = PassRateEstimator.load(model_dir)
    advisor = StageAdvisor(estimator)

    # 动态挑选一个非留出（非 main_01/main_04）且含 E2/高技能要求的关卡（如 5-1）
    target_stage: StageReferencePack | None = None
    target_job: ReferenceJob | None = None
    for cand_code in ("5-1", "5-10", "6-1"):
        st = reader.get_stage(cand_code)
        if st is None:
            continue
        for j in st.jobs:
            slots = j.resolved_slots()
            if len(slots) >= 4 and any(m.req_elite >= 2 and m.req_skill_level >= 7 for m in slots):
                target_stage = st
                target_job = j
                break
        if target_stage is not None:
            break
    if target_stage is None:
        for st in reader.list_stages():
            if st.stage_id.startswith(("main_01", "main_04", "sub_01", "sub_04")):
                continue
            for j in st.jobs:
                slots = j.resolved_slots()
                has_high = any(m.req_elite >= 2 and m.req_skill_level >= 7 for m in slots)
                if len(slots) >= 4 and has_high:
                    target_stage = st
                    target_job = j
                    break
            if target_stage is not None:
                break
    assert target_stage is not None and target_job is not None

    slots = target_job.resolved_slots()
    # A. 全员完全达标名册 -> 应判定可过关
    full_roster = {
        "schema": "roster_state/1.0",
        "own_opers": [
            {
                "name": (m.options[0].name if m.options else m.name) or m.char_id,
                "char_id": (m.options[0].char_id if m.options else m.char_id),
                "elite": max(m.req_elite, 2),
                "level": max(m.req_level, 60),
                "potential": max(1, m.req_potential),
                "skill_level": max(m.req_skill_level, 7),
                "skill_verified": True,
            }
            for m in slots
            if ((m.options[0].name if m.options else m.name) or m.char_id)
        ],
    }
    full_pred = estimator.predict_job(target_job, full_roster, allow_support=1)
    assert full_pred.prob >= 0.70
    full_report = advisor.advise(target_stage, full_roster, target_prob=0.70, allow_support=1)
    assert full_report.can_clear_now is True
    assert len(full_report.community_evidence) >= 1

    # B. skill_level=None（无专精信息）名册 -> 不得猜填，且置信度/概率保守低于满技能名册
    unknown_skill_roster = {
        "schema": "roster_state/1.0",
        "own_opers": [
            {
                **op,
                "skill_level": None,
                "skill_verified": False,
            }
            for op in full_roster["own_opers"]
        ],
    }
    norm_unk = normalize_roster(unknown_skill_roster)
    assert all(v.skill_level is None and v.skill_verified is False for v in norm_unk.values())

    unk_pred = estimator.predict_job(target_job, unknown_skill_roster, allow_support=1)
    assert unk_pred.prob < full_pred.prob
    assert unk_pred.confidence < full_pred.confidence
    assert any("skill_unknown" in d.get("reasons", []) for d in unk_pred.deficit_summary)

    # C. 构造显著练度不足与缺员的卡关名册 -> 一次改一处建议按代价与收益排序
    weak_opers = []
    for idx, op in enumerate(full_roster["own_opers"]):
        if idx == 0:
            # 缺席第 1 名 + 助战置 0 模拟严格缺员，同时第 2/3 名降低精英阶/等级
            continue
        if idx in (1, 2):
            weak_opers.append({**op, "elite": 0, "level": 1, "skill_level": 1})
        else:
            weak_opers.append(op)
    weak_roster = {"schema": "roster_state/1.0", "own_opers": weak_opers}

    weak_report = advisor.advise(
        target_stage,
        weak_roster,
        target_prob=0.70,
        allow_support=0,
        max_suggestions=5,
    )
    assert weak_report.can_clear_now is False
    assert weak_report.current_best_prob < 0.70
    assert len(weak_report.suggestions) >= 1
    # 每条建议均带来正向通关率增益
    for act in weak_report.suggestions:
        assert act.projected_prob > act.current_prob
        assert act.prob_gain > 0.0
    # 排序契约：先按达到门槛分组，再按代价升序
    above_flags = [0 if s.projected_prob >= 0.70 else 1 for s in weak_report.suggestions]
    assert above_flags == sorted(above_flags)


def test_stage45_synthetic_roster_visual_to_advisor_e2e(tmp_path: Path) -> None:
    """全环境可跑：合成网格图+详情页多图融合 -> 无OCR降级保护 -> 直连 StageAdvisor 闭环。"""
    pack_dir = _write_synthetic_ref_pack(tmp_path / "syn_pack")
    reader = ReferencePackReader.load(pack_dir)
    stage_pack = reader.get_stage("5-1")
    assert stage_pack is not None

    # 1) 无 ocr_fn 降级：必须提炼出精英/等级，且绝不产出 name="" 的 own_opers
    grid_img = _make_synthetic_grid_720p([(1, 1, 50), (2, 2, 40), (3, 1, 50)], vertical_lv=True)
    detail_img = _make_synthetic_detail_720p(
        tag_id=1, elite=2, level=60, skill_rank=9, potential=2
    )
    no_ocr_res = recognize_roster_from_screenshots(
        [(grid_img, "grid"), (detail_img, "detail")],
        ocr_fn=None,
        ocr_model_dir=None,
    )
    assert no_ocr_res["own_opers"] == []
    assert len(no_ocr_res["unresolved"]) == 4  # 3张网格卡 + 1张详情页
    assert all(u["reason"] == "name_ocr_unavailable" for u in no_ocr_res["unresolved"])
    assert no_ocr_res["unresolved"][0]["elite"] == 1
    assert no_ocr_res["unresolved"][0]["level"] == 50

    # 2) 注入 ocr_fn：列表页 + 详情页融合（详情页精2 Lv.60 专精2/skill=9 覆盖列表页精1 Lv.50）
    id_to_name = {1: "棘刺", 2: "温蒂", 3: "白雪"}
    sk_to_text = {9: "专精II"}

    def stub_ocr(crop: np.ndarray) -> tuple[str, float]:
        mask_sk = (crop[..., 1] == 180) & (crop[..., 2] == 240)
        if mask_sk.any():
            return sk_to_text.get(int(crop[..., 0][mask_sk][0]), ""), 0.96
        mask_nm = (crop[..., 1] >= 195) & (crop[..., 2] >= 215)
        if mask_nm.any():
            return id_to_name.get(int(crop[..., 0][mask_nm][0]), ""), 0.95
        return "", 0.0

    fused = recognize_roster_from_screenshots(
        [(grid_img, "grid"), (detail_img, "detail")],
        ocr_fn=stub_ocr,
        known_names=list(id_to_name.values()),
    )
    assert fused["schema"] == "roster_state/1.0"
    assert fused["provenance"] == "visual_screenshot"
    assert fused["n_own"] == 3
    assert fused["n_unresolved"] == 0
    by_name = {op["name"]: op for op in fused["own_opers"]}
    assert all(op["name"] for op in fused["own_opers"])

    # 棘刺被详情页覆盖
    assert by_name["棘刺"]["elite"] == 2
    assert by_name["棘刺"]["level"] == 60
    assert by_name["棘刺"]["skill_level"] == 9
    assert by_name["棘刺"]["skill_verified"] is True

    # 温蒂、白雪未有详情页，不猜填技能等级
    assert by_name["温蒂"]["skill_level"] is None
    assert by_name["温蒂"]["skill_verified"] is False
    assert by_name["白雪"]["skill_level"] is None
    assert by_name["白雪"]["skill_verified"] is False

    # 3) 融合名册直接喂入 StageAdvisor（含 skill_level=None 的保守建议）
    advisor = StageAdvisor(PassRateEstimator.heuristic_default())
    report = advisor.advise(stage_pack, fused, target_prob=0.80, allow_support=0)
    # 温蒂与白雪技能未知，不应被乐观放行（或至少触发 skill_unknown 核实建议）
    assert any(
        s.kind == "upgrade_skill" and s.from_state.get("skill_level") is None
        for s in report.suggestions
    ) or report.can_clear_now is False


# ---------------------------------------------------------------------------
# 2. 阶段 5 客户端黑盒契约（RiskNotice / Bootstrap / Scheduler / 零 MAA / 打包）
# ---------------------------------------------------------------------------


def test_stage5_risk_notice_cannot_be_bypassed_across_controller_actions(tmp_path: Path) -> None:
    """黑盒校验未接受风险告知（或记录遭篡改）时 ClientAppController 拒绝一切核心操作。"""
    notice_file = tmp_path / "risk_notice.json"
    store = RiskNoticeStore(notice_file)
    ctrl = ClientAppController(risk_store=store, data_dir=tmp_path / "client_data")

    assert ctrl.is_risk_accepted() is False
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.start_battle(BattleSessionConfig(stage_code="0-1"))
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.initialize_data(local_source_dir=tmp_path / "src")
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.load_stage45_resources(tmp_path / "pack")
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.import_roster_json(tmp_path / "roster.json")
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.recognize_roster_screenshots([])
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.advise_for_stage("0-1")

    # 接受后再篡改落盘 hash/version，必须重新拦截
    rec = ctrl.accept_risk_notice(method="blackbox_check")
    assert rec.version == RISK_NOTICE_VERSION
    assert ctrl.is_risk_accepted() is True

    raw = json.loads(notice_file.read_text(encoding="utf-8"))
    raw["text_sha256"] = "deadbeef" * 8
    notice_file.write_text(json.dumps(raw), encoding="utf-8")
    assert ctrl.is_risk_accepted() is False
    with pytest.raises(RiskNoticeNotAcceptedError):
        ctrl.start_battle(BattleSessionConfig(stage_code="0-1"))

    # 重新确认后跑通控制器端到端：数据引导 -> 加载参考包 -> 导入名册 -> 生成阶段 4.5 建议
    ctrl.accept_risk_notice(method="blackbox_reaccept")
    src_dir = tmp_path / "ctrl_src"
    _write_synthetic_public_sources(src_dir)
    boot_res = ctrl.initialize_data(local_source_dir=src_dir)
    assert boot_res.stats["n_stages"] == 1

    syn_pack = _write_synthetic_ref_pack(tmp_path / "ctrl_pack")
    ctrl.load_stage45_resources(syn_pack)
    roster_file = tmp_path / "ctrl_roster.json"
    roster_file.write_text(
        json.dumps(
            {
                "schema": "roster_state/1.0",
                "own_opers": [
                    {"name": "棘刺", "elite": 1, "level": 50, "skill_level": 7},
                    {"name": "温蒂", "elite": 2, "level": 40, "skill_level": 7},
                    {"name": "白雪", "elite": 1, "level": 50, "skill_level": 7},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ctrl.import_roster_json(roster_file)
    report = ctrl.advise_for_stage("5-1", target_prob=0.80, allow_support=0)
    assert report.stage_code == "5-1"
    assert report.can_clear_now is False
    assert any(s.operator_name == "棘刺" and s.kind == "upgrade_elite" for s in report.suggestions)


def test_stage5_bootstrap_path_rules_offline_cache_and_http_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """黑盒校验 BootstrapConfig 路径隔离、离线生成、幂等缓存命中与本地 HTTP 下载闭环。"""
    # 1) 拦截 C 盘硬编码目录与仓库目录
    for bad_dir in (Path(r"C:\ark-data"), Path(r"C:\ark_client_data")):
        with pytest.raises(ValueError):
            validate_data_dir(bad_dir)
    repo_root = Path(__file__).resolve().parents[2]
    with pytest.raises(ValueError, match="Git"):
        validate_data_dir(repo_root / "client" / "temp_data")

    # 2) 放行 AppData/LocalAppData 与非 C 盘（如 tmp_path）
    fake_local_appdata = tmp_path / "MockAppData" / "Local"
    fake_local_appdata.mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local_appdata))
    if os.name == "nt":
        # 若环境有标准 LOCALAPPDATA 目录，验证系统默认路径受放行
        std_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
        if std_appdata.parts:
            assert validate_data_dir(std_appdata / "ArkClientTest") == (
                std_appdata / "ArkClientTest"
            ).resolve()
    assert validate_data_dir(tmp_path / "non_c_data") == (tmp_path / "non_c_data").resolve()

    # 3) 无外网 local_source_dir 离线生成 + 幂等缓存 + 篡改重建
    src_dir = tmp_path / "public_src"
    _write_synthetic_public_sources(src_dir)
    offline_data_dir = tmp_path / "offline_out"

    res1 = initialize_public_game_data(
        BootstrapConfig(data_dir=offline_data_dir, local_source_dir=src_dir)
    )
    assert res1.cache_hit is False
    assert (offline_data_dir / "init_manifest.json").is_file()
    assert res1.stats["n_operators"] == 1
    assert res1.stats["n_enemies"] == 1
    assert res1.stats["n_stages"] == 1
    assert res1.stats["n_copilots"] == 1

    res2 = initialize_public_game_data(
        BootstrapConfig(data_dir=offline_data_dir, local_source_dir=None, use_cache=True)
    )
    assert res2.cache_hit is True
    assert res2.files_verified == res1.files_verified

    # 篡改产物后缓存失效并按 local_source_dir 重建
    (offline_data_dir / "features" / "copilot_index.jsonl").write_text(
        "corrupted", encoding="utf-8"
    )
    res3 = initialize_public_game_data(
        BootstrapConfig(data_dir=offline_data_dir, local_source_dir=src_dir, use_cache=True)
    )
    assert res3.cache_hit is False

    # 4) 本地 HTTP server mock 远程下载
    handler_cls = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(src_dir),
    )

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(src_dir), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    del handler_cls
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        http_data_dir = tmp_path / "http_out"
        res_http = initialize_public_game_data(
            BootstrapConfig(
                data_dir=http_data_dir,
                local_source_dir=None,
                remote_base_urls={"__base__": f"http://127.0.0.1:{port}"},
            )
        )
        assert res_http.cache_hit is False
        assert res_http.stats["n_operators"] == 1
        assert (http_data_dir / "features" / "operators_feat.npz").is_file()
        assert (http_data_dir / "init_manifest.json").is_file()
    finally:
        server.shutdown()
        server.server_close()


class _StubCapture:
    def __init__(self, frame_rgb: np.ndarray) -> None:
        self._frame = frame_rgb

    @property
    def name(self) -> str:
        return "stub_capture"

    def is_available(self) -> bool:
        return True

    def connect(self) -> None:
        return None

    def close(self) -> None:
        return None

    def get_size(self) -> tuple[int, int]:
        return (1280, 720)

    def capture(self) -> CaptureFrame:
        return CaptureFrame(
            image=self._frame,
            width=1280,
            height=720,
            timestamp_ns=1,
            backend="stub",
        )


class _RecordingTouchBackend:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    @property
    def name(self) -> str:
        return "recording_touch"

    def is_available(self) -> bool:
        return True

    def touch_down(self, contact: int, x: int, y: int) -> None:
        self.events.append(("down", contact, x, y))

    def touch_move(self, contact: int, x: int, y: int) -> None:
        self.events.append(("move", contact, x, y))

    def touch_up(self, contact: int) -> None:
        self.events.append(("up", contact))

    def tap(self, x: int, y: int, *, hold_ms: int = 40) -> None:
        self.events.append(("tap", x, y, hold_ms))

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
        self.events.append(("swipe", x1, y1, x2, y2, duration_ms, steps))

    def key_press(self, android_keycode: int) -> None:
        self.events.append(("key", android_keycode))


class _SequenceCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0

    @property
    def name(self) -> str:
        return "sequence_capture"

    def is_available(self) -> bool:
        return True

    def connect(self) -> None:
        return None

    def close(self) -> None:
        return None

    def get_size(self) -> tuple[int, int]:
        return (1280, 720)

    def capture(self) -> CaptureFrame:
        img = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return CaptureFrame(
            image=img,
            width=1280,
            height=720,
            timestamp_ns=self._idx,
            backend="stub",
        )


def test_stage5_real_onnx_51_input_scheduler_e2e_loop() -> None:
    """黑盒串联 TacticalScheduler + 真实视觉编码器 + 38 路因果 v10_4 ONNX 两拍闭环。"""
    onnx_path = _locate_v10_4_onnx()
    if onnx_path is None:
        pytest.skip("本机未检测到 retrain_v10_4_int8.onnx / retrain_v10_4_fp32.onnx")

    runner = OnnxUnifiedPolicyRunner(
        onnx_path,
        intra_op_num_threads=4,
        inter_op_num_threads=1,
    )
    assert runner.is_v10_4 is True
    assert runner.is_causal_v10_4 is True
    assert runner.model_variant == "v10_4_causal"
    assert len(runner.input_names) == 38
    assert len(runner.output_names) == 7

    # 帧 1：均匀底图 + 底部 2 张 720p 标准步长手牌；帧 2：新增敌方红血条与移动目标
    frame_base = np.full((720, 1280, 3), (96, 108, 98), dtype=np.uint8)
    for k in range(2):
        x2 = int(round(1280 - k * 118.67))
        x1 = int(round(1280 - (k + 1) * 118.67))
        frame_base[600:716, x1:x2] = (140, 165, 195)
        frame_base[625:675, x1 + 18 : x2 - 18] = (235, 220, 185)
        frame_base[600:716, x1 : x1 + 2] = (25, 25, 30)
    frame_enemy = frame_base.copy()
    # 在中央地面格区域绘制显著运动块与标准水平敌方红橙血条（配纯黑底框）
    frame_enemy[300:352, 585:645] = (48, 42, 62)
    frame_enemy[290:299, 592:642] = (12, 12, 12)
    frame_enemy[293:296, 594:626] = (236, 58, 32)

    touch_backend = _RecordingTouchBackend()
    controller = ArknightsTouchController(touch_backend, sleep_fn=lambda _s: None)
    scheduler = TacticalScheduler(
        capture=_SequenceCapture([frame_base, frame_enemy]),
        policy_runner=runner,
        controller=controller,
        config=SchedulerConfig(inference_budget_s=2.0, tick_interval_s=0.0, enable_speedup=True),
        sleep_fn=lambda _s: None,
    )
    assert isinstance(scheduler.state_encoder, FrameToV10_4ContextEncoder)
    try:
        tick1 = scheduler.step()
        vis1 = scheduler.state_encoder.last_visual_observation
        assert vis1 is not None
        tick2 = scheduler.step()
        vis2 = scheduler.state_encoder.last_visual_observation
        assert vis2 is not None
        assert vis2.active_cell_count > vis1.active_cell_count
        assert float(vis2.hp_bar_grid.sum()) >= 1.0
        assert scheduler.state_encoder.last_detected_hand_count >= 2
        for tick in (tick1, tick2):
            assert tick.state == "EXECUTED"
            assert tick.timed_out is False
            assert tick.retries == 0
            assert tick.decision is not None
            assert tick.action_taken in ("deploy", "skill", "retreat", "wait")
            assert tick.decision.action_logits.shape == (4,)
            assert tick.decision.cell_logits.shape == (96,)
        assert any(ev[0] == "tap" for ev in touch_backend.events)
    finally:
        scheduler.close()


def test_stage5_clean_subprocess_zero_maacore_bridge_pyarrow_torch() -> None:
    """独立干净子进程黑盒验证：导入 client/stage45/roster_visual 与 self-check 零禁用依赖。"""
    onnx_path = _locate_v10_4_onnx()
    env = os.environ.copy()
    env["TEMP"] = r"E:\ark\_tmp"
    env["TMP"] = r"E:\ark\_tmp"

    code = (
        "import json, sys\n"
        "import client\n"
        "import client.risk_notice\n"
        "import client.scheduler\n"
        "import client.perception_encoder\n"
        "import client.bootstrap.data_init\n"
        "import client.ui.app\n"
        "import ark_core.stage45\n"
        "import ark_core.perception.enemy_det\n"
        "import ark_core.perception.roster_visual\n"
        "from pathlib import Path\n"
        "from client.ui.app import run_self_check\n"
        f"onnx_arg = {repr(str(onnx_path)) if onnx_path is not None else 'None'}\n"
        "rep = run_self_check(onnx_path=Path(onnx_arg) if onnx_arg else None, strict_heavy=True)\n"
        "forbidden = (\n"
        "    'MaaCore', 'maacore', 'asst', 'bridge', 'cv2',\n"
        "    'pyarrow', 'torch', 'polars', 'ark_core.datapipe',\n"
        ")\n"
        "hits = [\n"
        "    m for m in forbidden\n"
        "    if any(k == m or k.startswith(m + '.') for k in sys.modules)\n"
        "]\n"
        "assert not hits, f'forbidden modules loaded: {hits}'\n"
        "print(json.dumps(rep, ensure_ascii=False))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    rep = json.loads(proc.stdout)
    assert rep["zero_maacore_verified"] is True
    assert rep["maacore_loaded"] is False
    assert rep["asst_imported"] is False
    assert rep["bridge_imported"] is False
    assert rep["heavy_modules_loaded"] == []
    if onnx_path is not None:
        assert rep["onnx_loaded"] is True
        assert rep["model_variant"] == "v10_4_causal"


def test_stage5_packaged_zip_size_and_exe_self_check() -> None:
    """黑盒校验桌面端打包产出：zip <= 100 MiB、无禁用模块、ArkClient.exe --self-check exit 0。"""
    zip_path, exe_path = _locate_client_dist_artifacts()
    if zip_path is None and exe_path is None:
        pytest.skip("本机未检测到桌面端打包产物 ArkClient-Windows-x64.zip / ArkClient.exe")

    if zip_path is not None:
        size_bytes = zip_path.stat().st_size
        assert size_bytes <= 100 * 1024 * 1024, (
            f"分发压缩包超限: {size_bytes / (1024 * 1024):.2f} MiB > 100 MiB"
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            names_lower = [n.lower() for n in zf.namelist()]
        assert not any("maacore.dll" in n for n in names_lower)
        assert not any("/pyarrow/" in n or "\\pyarrow\\" in n for n in names_lower)
        assert not any("/torch/" in n or "\\torch\\" in n for n in names_lower)
        assert not any("/bridge/" in n or "\\bridge\\" in n for n in names_lower)

    if exe_path is not None:
        env = os.environ.copy()
        env["TEMP"] = r"E:\ark\_tmp"
        env["TMP"] = r"E:\ark\_tmp"
        proc = subprocess.run(
            [str(exe_path), "--self-check"],
            cwd=str(exe_path.parent),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        payload = json.loads(proc.stdout)
        assert payload["zero_maacore_verified"] is True
        assert payload["maacore_loaded"] is False
        assert payload["bridge_imported"] is False
        assert payload["heavy_modules_loaded"] == []
        assert payload["onnx_loaded"] is True
        if payload.get("v11_ready"):
            assert payload["model_variant"] == "v11_causal"
        else:
            assert payload["model_variant"] in ("v11_causal", "v10_4_causal")
