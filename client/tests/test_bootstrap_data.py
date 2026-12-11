"""首次运行公开数据初始化引导器（纯 Python + NumPy，零 pyarrow / datapipe）测试。"""

from __future__ import annotations

import functools
import http.server
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from client.bootstrap.data_init import (
    BootstrapConfig,
    initialize_public_game_data,
    validate_data_dir,
)


def _create_synthetic_public_sources(src_dir: Path) -> None:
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
            {"skchr_yuki_2": {"levels": [{"name": "凝雪", "description": "攻击变为法伤并减速"}]}},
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
        json.dumps({"enemy_1007_slime": {"name": "源石虫"}}),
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
                "options": {
                    "characterLimit": 8,
                    "maxLifePoint": 3,
                    "initialCost": 10,
                    "maxCost": 99,
                },
                "grid": [
                    [
                        {"key": "tile_road", "build": "MELEE"},
                        {"key": "tile_wall", "build": "RANGED"},
                    ],
                    [
                        {"key": "tile_forbidden", "build": "NONE"},
                        {"key": "tile_end", "build": "NONE"},
                    ],
                ],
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
                "id": 1001,
                "stage_id": "main_00-01",
                "difficulty": "NORMAL",
                "views": 120,
                "like": 15,
                "dislike": 0,
                "rating_ratio": 1.0,
                "lineup": [{"id": "char_118_yuki", "name": "白雪", "skill": 2}],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def test_validate_data_dir_policy_rules(tmp_path: Path) -> None:
    # 放行外部非 C 盘（或 TEMP）临时目录
    assert validate_data_dir(tmp_path / "public_data") == (tmp_path / "public_data").resolve()

    # 拦截仓库源码树内部路径
    repo_root = Path(__file__).resolve().parents[2]
    with pytest.raises(ValueError, match="Git"):
        validate_data_dir(repo_root / "client" / "temp_data")

    if os.name == "nt":
        # 拦截 C:\ark-data 等人为非系统 C 盘目录
        with pytest.raises(ValueError, match="C 盘"):
            validate_data_dir(Path("C:/ark-data"))
        # 放行 OS 标准 AppData / LocalAppData / TEMP
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            valid = validate_data_dir(Path(local_app_data) / "ArkClient" / "test_data")
            assert valid.drive.upper() == "C:"


def test_bootstrap_local_source_idempotent_cache_and_zero_pyarrow(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_public"
    _create_synthetic_public_sources(src_dir)
    data_dir = tmp_path / "client_data"

    events: list[tuple[str, float]] = []
    res1 = initialize_public_game_data(
        BootstrapConfig(data_dir=data_dir, local_source_dir=src_dir, use_cache=True),
        progress_cb=lambda s, p: events.append((s, p)),
    )
    assert res1.cache_hit is False
    assert res1.stats == {"n_operators": 1, "n_enemies": 1, "n_stages": 1, "n_copilots": 1}
    assert (data_dir / "init_manifest.json").is_file()
    assert events[-1][1] == 1.0

    with np.load(data_dir / "features" / "operators_feat.npz") as ops_npz:
        assert ops_npz["features"].shape == (1, 205)
        assert list(ops_npz["char_ids"]) == ["char_118_yuki"]
        assert "loadout_features" in ops_npz
        assert ops_npz["loadout_features"].shape[1] == 304

    with np.load(data_dir / "features" / "stage_grids.npz") as grids_npz:
        assert "main_00-01" in grids_npz

    with np.load(data_dir / "features" / "stage_priors.npz") as priors_npz:
        assert "main_00-01__cells45" in priors_npz
        assert priors_npz["main_00-01__cells45"].shape == (4, 45)

    # 第二次调用必须命中 SHA-256 幂等缓存
    res2 = initialize_public_game_data(
        BootstrapConfig(data_dir=data_dir, local_source_dir=src_dir, use_cache=True)
    )
    assert res2.cache_hit is True
    assert res2.generated_artifacts == res1.generated_artifacts

    # 绝对禁止导入 pyarrow 或 ark_core.datapipe（使用全新隔离子进程验证，不受共享 pytest 污染）
    import subprocess

    probe_code = (
        "import sys; from pathlib import Path; "
        "from client.bootstrap.data_init import BootstrapConfig, initialize_public_game_data; "
        f"initialize_public_game_data(BootstrapConfig(data_dir=Path({str(data_dir)!r}), "
        f"local_source_dir=Path({str(src_dir)!r}), use_cache=True)); "
        "assert 'pyarrow' not in sys.modules; "
        "assert 'ark_core.datapipe' not in sys.modules; "
        "assert 'bridge' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        env={**os.environ},
    )
    assert proc.returncode == 0, proc.stderr


def test_bootstrap_remote_http_download(tmp_path: Path) -> None:
    src_dir = tmp_path / "remote_root"
    _create_synthetic_public_sources(src_dir)

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    handler = functools.partial(_QuietHandler, directory=str(src_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        data_dir = tmp_path / "http_downloaded"
        cfg_cached = BootstrapConfig(
            data_dir=data_dir,
            remote_base_urls={"__base__": f"http://127.0.0.1:{port}"},
            use_cache=True,
        )
        res = initialize_public_game_data(cfg_cached)
        assert res.cache_hit is False
        assert res.stats["n_stages"] == 1
        assert (data_dir / "raw" / "character_table.json").is_file()

        # 破坏其中一个 raw 文件：即使 raw/<fname> 仍存在，也应通过远程下载原子覆盖恢复
        corrupted = data_dir / "raw" / "character_table.json"
        corrupted.write_text("{corrupted_json", encoding="utf-8")
        res_repaired = initialize_public_game_data(cfg_cached)
        assert res_repaired.cache_hit is False
        assert res_repaired.stats["n_operators"] == 1
        assert json.loads(corrupted.read_text(encoding="utf-8"))["char_118_yuki"]["name"] == "白雪"

        # use_cache=False 时应强制从远程覆盖下载
        corrupted.write_text("{stale_before_refresh", encoding="utf-8")
        res_forced = initialize_public_game_data(
            BootstrapConfig(
                data_dir=data_dir,
                remote_base_urls={"__base__": f"http://127.0.0.1:{port}"},
                use_cache=False,
            )
        )
        assert res_forced.cache_hit is False
        assert json.loads(corrupted.read_text(encoding="utf-8"))["char_118_yuki"]["name"] == "白雪"
    finally:
        server.shutdown()
        server.server_close()


def test_bootstrap_injects_local_text_sem_pack_and_verifies_sha256(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_public"
    _create_synthetic_public_sources(src_dir)
    tp_path = src_dir / "text_sem_pack.npz"
    np.savez_compressed(
        tp_path,
        op_keys=np.asarray(["char_118_yuki#s1#mnone"], dtype=np.str_),
        op_emb=np.ones((1, 64), dtype=np.float16) * np.float16(0.125),
        meta_json=np.asarray(json.dumps({"dim": 64})),
    )
    data_dir = tmp_path / "client_data"
    res = initialize_public_game_data(
        BootstrapConfig(data_dir=data_dir, local_source_dir=src_dir, use_cache=True)
    )
    assert "features/text_sem_pack.npz" in res.generated_artifacts
    assert (data_dir / "features" / "text_sem_pack.npz").is_file()
    res_cached = initialize_public_game_data(
        BootstrapConfig(data_dir=data_dir, local_source_dir=src_dir, use_cache=True)
    )
    assert res_cached.cache_hit is True
