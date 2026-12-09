"""bootstrap.data_init：首次运行公开游戏数据引导与纯 Python + NumPy 轻量特征生成。

设计约束：
- 严禁导入 ``ark_core.datapipe``、``pyarrow``、``polars`` 或 ``bridge``；
- 不依赖仓库内 ``configs/tile_vocab.yaml``，内置自包含轻量地形词表；
- 支持 ``local_source_dir``（离线目录/本地测试）与 ``remote_base_urls``（HTTP/HTTPS 远程下载）；
- 遵循 ``AGENTS.md`` 路径合规规则：放行 OS 标准默认目录（AppData/LocalAppData/TEMP/ProgramData）
  与非 C 盘用户目录；拦截 ``C:\\ark-data`` 风格的人为 C 盘项目数据目录及 Git 仓库工作树目录。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

TARGET_PUBLIC_FILES: tuple[str, ...] = (
    "character_table.json",
    "skill_table.json",
    "battle_equip_table.json",
    "uniequip_table.json",
    "enemy_handbook_table.json",
    "enemy_database.json",
    "stages.jsonl",
    "operators.jsonl",
    "copilot.jsonl",
)

PLAY_PROFESSIONS: tuple[str, ...] = (
    "PIONEER",
    "WARRIOR",
    "TANK",
    "SNIPER",
    "CASTER",
    "MEDIC",
    "SUPPORT",
    "SPECIAL",
)

OP_STAT_KEYS: tuple[str, ...] = (
    "maxHp",
    "atk",
    "def",
    "magicResistance",
    "cost",
    "blockCnt",
    "baseAttackTime",
    "attackSpeed",
    "respawnTime",
)

DEFAULT_OP_STAT_SCALES: dict[str, float] = {
    "maxHp": 4500.0,
    "atk": 1200.0,
    "def": 900.0,
    "magicResistance": 30.0,
    "cost": 40.0,
    "blockCnt": 4.0,
    "baseAttackTime": 3.5,
    "attackSpeed": 120.0,
    "respawnTime": 80.0,
}

ENEMY_STAT_KEYS: tuple[str, ...] = (
    "maxHp",
    "atk",
    "def",
    "magicResistance",
    "moveSpeed",
    "attackSpeed",
    "baseAttackTime",
    "massLevel",
    "rangeRadius",
    "lifePointReduce",
)

DEFAULT_ENEMY_STAT_SCALES: dict[str, float] = {
    "maxHp": 100000.0,
    "atk": 3000.0,
    "def": 2000.0,
    "magicResistance": 100.0,
    "moveSpeed": 3.0,
    "attackSpeed": 150.0,
    "baseAttackTime": 5.0,
    "massLevel": 10.0,
    "rangeRadius": 6.0,
    "lifePointReduce": 5.0,
}

TILE_KEY_VOCAB: dict[str, int] = {
    "tile_forbidden": 0,
    "tile_road": 1,
    "tile_wall": 2,
    "tile_start": 3,
    "tile_end": 4,
    "tile_flystart": 5,
    "tile_floor": 6,
    "tile_grass": 7,
    "tile_healing": 8,
    "tile_telin": 9,
    "tile_telout": 10,
    "tile_hole": 11,
    "tile_deepsea": 12,
    "tile_infection": 13,
    "tile_volcano": 14,
    "tile_icestr": 15,
    "tile_reed": 16,
    "tile_fence": 17,
}

MANIFEST_VERSION = "client_bootstrap/1.0"


def _is_under_dir(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _is_inside_git_repo(path: Path) -> bool:
    cur = path.resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / ".git").exists():
            return True
    return False


def default_client_data_dir() -> Path:
    """返回符合 OS 标准习惯的默认公开数据缓存目录（优先 LOCALAPPDATA）。"""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "ArkClient" / "public_data"
    return Path.home() / ".local" / "share" / "ark_client" / "public_data"


def validate_data_dir(data_dir: str | Path) -> Path:
    """校验公开数据输出目录：遵循 ``AGENTS.md`` 规则，防止 C 盘人为硬编码目录与仓库树污染。"""
    resolved = Path(data_dir).expanduser().resolve()
    if _is_inside_git_repo(resolved):
        raise ValueError(
            f"禁止将公开数据初始化目录置于 Git 仓库树内：{resolved}；请选择独立外部数据目录。"
        )
    if os.name == "nt" and resolved.drive.upper() == "C:":
        allowed_roots: list[Path] = []
        for env_key in ("APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "PROGRAMDATA"):
            raw = os.environ.get(env_key, "").strip()
            if raw:
                allowed_roots.append(Path(raw))
        user_profile = os.environ.get("USERPROFILE", "").strip()
        if user_profile:
            allowed_roots.append(Path(user_profile) / "AppData")
        if not any(_is_under_dir(resolved, root) for root in allowed_roots):
            raise ValueError(
                f"禁止在 C 盘非系统默认位置创建项目数据目录（如 C:\\ark-data）：{resolved}；"
                "请改用非 C 盘目录（如 D:\\ 或 E:\\）或标准 AppData/LocalAppData/TEMP 目录。"
            )
    return resolved


@dataclass(frozen=True)
class BootstrapConfig:
    """首次运行公开数据初始化引导器配置。"""

    data_dir: Path
    remote_base_urls: Mapping[str, str] = field(default_factory=dict)
    local_source_dir: Path | None = None
    use_cache: bool = True
    request_timeout_s: float = 30.0


@dataclass(frozen=True)
class BootstrapResult:
    """公开数据初始化与本机轻量特征生成结果。"""

    data_dir: Path
    manifest_path: Path
    cache_hit: bool
    files_verified: dict[str, str]
    generated_artifacts: dict[str, str]
    stats: dict[str, int]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_remote_url(fname: str, remote_base_urls: Mapping[str, str]) -> str | None:
    if fname in remote_base_urls and remote_base_urls[fname].strip():
        return remote_base_urls[fname].strip()
    for base_key in ("__base__", "base", "base_url"):
        base_val = remote_base_urls.get(base_key, "").strip()
        if base_val:
            return base_val.rstrip("/") + "/" + fname
    return None


def _download_file(url: str, dst: Path, timeout_s: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ark-client-bootstrap/1.0"})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=max(1.0, float(timeout_s))) as resp:
        data = resp.read()
    tmp.write_bytes(data)
    tmp.replace(dst)


def _raw_file_matches_manifest(data_dir: Path, fname: str, dst: Path) -> bool:
    if not dst.is_file():
        return False
    manifest_path = data_dir / "init_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != MANIFEST_VERSION:
        return False
    files_verified = manifest.get("files_verified")
    if not isinstance(files_verified, dict):
        return False
    expected = files_verified.get(f"raw/{fname}")
    return isinstance(expected, str) and bool(expected) and _sha256_file(dst) == expected


def _check_existing_manifest(data_dir: Path) -> dict[str, Any] | None:
    manifest_path = data_dir / "init_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != MANIFEST_VERSION:
        return None

    files_verified = manifest.get("files_verified")
    generated_artifacts = manifest.get("generated_artifacts")
    if not isinstance(files_verified, dict) or not isinstance(generated_artifacts, dict):
        return None
    for fname in TARGET_PUBLIC_FILES:
        rel_key = f"raw/{fname}"
        expected_sha = files_verified.get(rel_key)
        fpath = data_dir / "raw" / fname
        if not expected_sha or not fpath.is_file() or _sha256_file(fpath) != expected_sha:
            return None
    for rel_key, expected_sha in generated_artifacts.items():
        fpath = data_dir / rel_key
        if not expected_sha or not fpath.is_file() or _sha256_file(fpath) != expected_sha:
            return None
    return manifest


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _m_val(node: Any) -> Any:
    if isinstance(node, dict) and ("m_value" in node or "m_defined" in node):
        return node.get("m_value")
    return node


def _is_m_defined(node: Any) -> bool:
    if not isinstance(node, dict):
        return node is not None
    if "m_defined" in node:
        return bool(node["m_defined"])
    return node.get("m_value") is not None


def _build_operator_features(raw_dir: Path, feat_dir: Path) -> int:
    char_table = _load_json(raw_dir / "character_table.json")
    if (
        isinstance(char_table, dict)
        and "data" in char_table
        and isinstance(char_table["data"], dict)
    ):
        char_table = char_table["data"]
    if not isinstance(char_table, dict):
        char_table = {}

    skill_table = _load_json(raw_dir / "skill_table.json")
    if not isinstance(skill_table, dict):
        skill_table = {}
    uniequip_table = _load_json(raw_dir / "uniequip_table.json")
    if not isinstance(uniequip_table, dict):
        uniequip_table = {}
    battle_equip_table = _load_json(raw_dir / "battle_equip_table.json")
    if not isinstance(battle_equip_table, dict):
        battle_equip_table = {}

    equip_dict = uniequip_table.get("equipDict") or {}
    char_equip = uniequip_table.get("charEquip") or {}
    ops_extra = {str(op.get("id") or ""): op for op in _iter_jsonl(raw_dir / "operators.jsonl")}

    prof_map = {p: idx for idx, p in enumerate(PLAY_PROFESSIONS)}
    # 特征维度：8(职业) + 3(站位) + 1(稀有度) + 9(属性) + 1(模组标志) + 1(技能数) = 23
    feat_rows: list[list[float]] = []
    char_ids: list[str] = []
    index_map: dict[str, dict[str, Any]] = {}

    for cid, cdata in char_table.items():
        if not isinstance(cdata, dict):
            continue
        prof = str(cdata.get("profession") or "")
        if prof not in prof_map:
            continue
        rarity_str = str(cdata.get("rarity") or "")
        if rarity_str.startswith("TIER_"):
            try:
                tier = int(rarity_str.split("_", 1)[1])
            except ValueError:
                tier = 1
        else:
            tier = int(cdata.get("rarity") or 1) if isinstance(cdata.get("rarity"), int) else 1

        phases = cdata.get("phases") or []
        stats_data: dict[str, Any] = {}
        if phases and isinstance(phases[-1], dict):
            frames = phases[-1].get("attributesKeyFrames") or []
            if frames and isinstance(frames[-1], dict):
                stats_data = frames[-1].get("data") or {}
        if not stats_data and cid in ops_extra:
            stats_data = ops_extra[cid].get("stats") or {}

        vec = [0.0] * (len(PLAY_PROFESSIONS) + 3 + 1 + len(OP_STAT_KEYS) + 2)
        vec[prof_map[prof]] = 1.0
        pos = str(
            cdata.get("position") or ops_extra.get(cid, {}).get("position") or "MELEE"
        ).upper()
        pos_offset = len(PLAY_PROFESSIONS)
        if pos == "MELEE":
            vec[pos_offset] = 1.0
        elif pos == "RANGED":
            vec[pos_offset + 1] = 1.0
        else:
            vec[pos_offset + 2] = 1.0
        vec[pos_offset + 3] = float(tier) / 6.0

        stat_offset = pos_offset + 4
        for idx, k in enumerate(OP_STAT_KEYS):
            scale = DEFAULT_OP_STAT_SCALES[k]
            raw_v = float(stats_data.get(k, 0.0) or 0.0)
            vec[stat_offset + idx] = float(np.clip(raw_v / scale, 0.0, 4.0))

        eids = char_equip.get(cid) or []
        has_non_original_mod = any(
            str((equip_dict.get(eid) or {}).get("typeName1", "")).upper() != "ORIGINAL"
            and eid in battle_equip_table
            for eid in eids
        )
        skills = cdata.get("skills") or []
        skill_names: list[str] = []
        for sk in skills:
            sid = str(sk.get("skillId") or "") if isinstance(sk, dict) else ""
            entry = skill_table.get(sid)
            if isinstance(entry, dict):
                levels = entry.get("levels") or []
                if levels and isinstance(levels[-1], dict):
                    skill_names.append(str(levels[-1].get("name") or sid))

        vec[stat_offset + len(OP_STAT_KEYS)] = 1.0 if has_non_original_mod else 0.0
        vec[stat_offset + len(OP_STAT_KEYS) + 1] = float(len(skills)) / 3.0

        feat_rows.append(vec)
        char_ids.append(str(cid))
        index_map[str(cid)] = {
            "char_id": str(cid),
            "name": str(cdata.get("name") or ops_extra.get(cid, {}).get("name") or cid),
            "profession": prof,
            "sub_profession": str(cdata.get("subProfessionId") or ""),
            "rarity": tier,
            "position": pos,
            "has_module": has_non_original_mod,
            "skills": skill_names,
            "row_index": len(char_ids) - 1,
        }

    feat_mat = (
        np.asarray(feat_rows, dtype=np.float32)
        if feat_rows
        else np.zeros((0, len(PLAY_PROFESSIONS) + 6 + len(OP_STAT_KEYS)), dtype=np.float32)
    )
    np.savez_compressed(
        feat_dir / "operators_feat.npz",
        char_ids=np.asarray(char_ids, dtype=np.str_),
        features=feat_mat,
    )
    (feat_dir / "operators_index.json").write_text(
        json.dumps(index_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(char_ids)


def _build_enemy_features(raw_dir: Path, feat_dir: Path) -> int:
    enemy_db = _load_json(raw_dir / "enemy_database.json")
    handbook = _load_json(raw_dir / "enemy_handbook_table.json")
    if isinstance(enemy_db, dict):
        enemies = enemy_db.get("enemies")
        if enemies is None:
            enemies = [{"Key": k, "Value": v} for k, v in enemy_db.items()]
    elif isinstance(enemy_db, list):
        enemies = enemy_db
    else:
        enemies = []

    if (
        isinstance(handbook, dict)
        and "enemyData" in handbook
        and isinstance(handbook["enemyData"], dict)
    ):
        hb_map = handbook["enemyData"]
    elif isinstance(handbook, dict):
        hb_map = handbook
    else:
        hb_map = {}

    lvl_map = {"NORMAL": 0, "ELITE": 1, "BOSS": 2}
    motion_map = {"WALK": 0, "FLY": 1}
    feat_rows: list[list[float]] = []
    enemy_keys: list[str] = []
    index_map: dict[str, dict[str, Any]] = {}

    for entry in enemies:
        if not isinstance(entry, dict):
            continue
        eid = str(entry.get("Key") or entry.get("enemyId") or "")
        variants = entry.get("Value") or []
        if not eid or not isinstance(variants, list):
            continue
        cur_top: dict[str, Any] = {}
        cur_attrs: dict[str, Any] = {}
        for variant in sorted(variants, key=lambda v: int(v.get("level") or 0)):
            lvl = int(variant.get("level") or 0)
            d = variant.get("enemyData") or {}
            attrs = d.get("attributes") or {}
            for k, node in d.items():
                if k != "attributes" and (_is_m_defined(node) or k not in cur_top):
                    cur_top[k] = _m_val(node)
            for k, node in attrs.items():
                if _is_m_defined(node) or k not in cur_attrs:
                    cur_attrs[k] = _m_val(node)

            vec = [0.0] * (3 + 2 + len(ENEMY_STAT_KEYS))
            lvl_type = str(cur_top.get("levelType") or "NORMAL").upper()
            if lvl_type in lvl_map:
                vec[lvl_map[lvl_type]] = 1.0
            motion = str(cur_top.get("motion") or "WALK").upper()
            vec[3 + motion_map.get(motion, 0)] = 1.0
            for idx, k in enumerate(ENEMY_STAT_KEYS):
                raw_v = float(cur_attrs.get(k) or 0.0)
                vec[5 + idx] = float(np.clip(raw_v / DEFAULT_ENEMY_STAT_SCALES[k], 0.0, 10.0))

            key = f"{eid}#L{lvl}"
            feat_rows.append(vec)
            enemy_keys.append(key)
            raw_hb = hb_map.get(eid)
            hb_entry = raw_hb if isinstance(raw_hb, dict) else {}
            index_map[key] = {
                "enemy_id": eid,
                "level": lvl,
                "name": str(cur_top.get("name") or hb_entry.get("name") or eid),
                "level_type": lvl_type,
                "motion": motion,
                "row_index": len(enemy_keys) - 1,
            }

    feat_mat = (
        np.asarray(feat_rows, dtype=np.float32)
        if feat_rows
        else np.zeros((0, 5 + len(ENEMY_STAT_KEYS)), dtype=np.float32)
    )
    np.savez_compressed(
        feat_dir / "enemies_feat.npz",
        enemy_keys=np.asarray(enemy_keys, dtype=np.str_),
        features=feat_mat,
    )
    (feat_dir / "enemies_index.json").write_text(
        json.dumps(index_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(enemy_keys)


def _build_stage_features(raw_dir: Path, feat_dir: Path) -> int:
    stages = _iter_jsonl(raw_dir / "stages.jsonl")
    stages_index: dict[str, dict[str, Any]] = {}
    grids_npz: dict[str, np.ndarray] = {}
    for s in stages:
        sid = str(s.get("stage_id") or "")
        if not sid:
            continue
        grid = s.get("grid") or []
        rows = int(s.get("rows") or len(grid) or 0)
        cols = int(s.get("cols") or (len(grid[0]) if grid else 0))
        melee_cnt = 0
        ranged_cnt = 0
        grid_arr = np.zeros((max(1, rows), max(1, cols)), dtype=np.int16)
        for r_idx, row in enumerate(grid):
            if r_idx >= grid_arr.shape[0] or not isinstance(row, list):
                continue
            for c_idx, cell in enumerate(row):
                if c_idx >= grid_arr.shape[1] or not isinstance(cell, dict):
                    continue
                tkey = str(cell.get("key") or "tile_forbidden")
                grid_arr[r_idx, c_idx] = TILE_KEY_VOCAB.get(tkey, len(TILE_KEY_VOCAB))
                build = str(cell.get("build") or "").upper()
                if build == "MELEE":
                    melee_cnt += 1
                elif build == "RANGED":
                    ranged_cnt += 1
        safe_key = sid.replace("/", "_").replace("#", "_")
        grids_npz[safe_key] = grid_arr
        options = s.get("options") or {}
        stages_index[sid] = {
            "stage_id": sid,
            "code": str(s.get("code") or sid),
            "name": str(s.get("name") or ""),
            "type": str(s.get("type") or ""),
            "difficulty": str(s.get("difficulty") or "NORMAL"),
            "rows": rows,
            "cols": cols,
            "melee_tiles": melee_cnt,
            "ranged_tiles": ranged_cnt,
            "character_limit": int(options.get("characterLimit") or 8),
            "max_life": int(options.get("maxLifePoint") or 3),
            "initial_cost": int(options.get("initialCost") or 10),
            "max_cost": int(options.get("maxCost") or 99),
            "grid_key": safe_key,
        }

    np.savez_compressed(feat_dir / "stage_grids.npz", **dict[str, Any](grids_npz))
    (feat_dir / "stages_index.json").write_text(
        json.dumps(stages_index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return len(stages_index)


def _build_copilot_index(raw_dir: Path, feat_dir: Path) -> int:
    copilots = _iter_jsonl(raw_dir / "copilot.jsonl")
    out_path = feat_dir / "copilot_index.jsonl"
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for job in copilots:
            lineup = [
                {
                    "id": str(m.get("id") or ""),
                    "name": str(m.get("name") or ""),
                    "skill": int(m.get("skill") or 1),
                }
                for m in (job.get("lineup") or ())
                if isinstance(m, dict)
            ]
            summary = {
                "id": job.get("id"),
                "stage_id": str(job.get("stage_id") or ""),
                "difficulty": str(job.get("difficulty") or "NORMAL"),
                "views": int(job.get("views") or 0),
                "like": int(job.get("like") or 0),
                "dislike": int(job.get("dislike") or 0),
                "rating_ratio": float(job.get("rating_ratio") or 0.0),
                "lineup": lineup,
            }
            fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
            count += 1
    return count


def initialize_public_game_data(
    cfg: BootstrapConfig,
    *,
    progress_cb: Callable[[str, float], None] | None = None,
) -> BootstrapResult:
    """首次运行公开游戏数据初始化入口：下载/复制、SHA-256 校验与纯 Python+NumPy 特征生成。"""
    data_dir = validate_data_dir(cfg.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = data_dir / "raw"
    feat_dir = data_dir / "features"
    raw_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)

    def _emit(step: str, progress: float) -> None:
        if progress_cb is not None:
            progress_cb(step, float(progress))

    _emit("检查本地缓存清单", 0.05)
    if cfg.use_cache:
        cached = _check_existing_manifest(data_dir)
        if cached is not None:
            _emit("命中本地 SHA-256 缓存，跳过重建", 1.0)
            return BootstrapResult(
                data_dir=data_dir,
                manifest_path=data_dir / "init_manifest.json",
                cache_hit=True,
                files_verified=dict(cached["files_verified"]),
                generated_artifacts=dict(cached["generated_artifacts"]),
                stats=dict(cached.get("stats") or {}),
            )

    files_verified: dict[str, str] = {}
    missing: list[str] = []
    total_files = len(TARGET_PUBLIC_FILES)

    for idx, fname in enumerate(TARGET_PUBLIC_FILES):
        dst = raw_dir / fname
        local_cand = (cfg.local_source_dir / fname) if cfg.local_source_dir is not None else None
        if local_cand is not None and local_cand.is_file():
            shutil.copy2(local_cand, dst)
        else:
            url = _resolve_remote_url(fname, cfg.remote_base_urls)
            if url is not None:
                need_download = (
                    (not dst.is_file())
                    or (not cfg.use_cache)
                    or (not _raw_file_matches_manifest(data_dir, fname, dst))
                )
                if need_download:
                    _download_file(url, dst, timeout_s=cfg.request_timeout_s)

        if not dst.is_file():
            missing.append(fname)
        else:
            files_verified[f"raw/{fname}"] = _sha256_file(dst)
        _emit(f"校验公开数据 {fname}", 0.1 + 0.4 * ((idx + 1) / total_files))

    if missing:
        raise FileNotFoundError(
            "公开数据文件缺失，无法完成初始化"
            f"（请配置 local_source_dir 或 remote_base_urls）：{missing}"
        )

    _emit("生成本机干员轻量特征向量", 0.55)
    n_ops = _build_operator_features(raw_dir, feat_dir)
    _emit("生成本机敌人轻量特征向量", 0.70)
    n_enemies = _build_enemy_features(raw_dir, feat_dir)
    _emit("生成本机关卡地形索引", 0.85)
    n_stages = _build_stage_features(raw_dir, feat_dir)
    _emit("生成本机作业轻量索引", 0.92)
    n_copilots = _build_copilot_index(raw_dir, feat_dir)

    artifact_rel_paths = (
        "features/operators_feat.npz",
        "features/operators_index.json",
        "features/enemies_feat.npz",
        "features/enemies_index.json",
        "features/stage_grids.npz",
        "features/stages_index.json",
        "features/copilot_index.jsonl",
    )
    generated_artifacts = {
        rel: _sha256_file(data_dir / rel) for rel in artifact_rel_paths
    }
    stats = {
        "n_operators": n_ops,
        "n_enemies": n_enemies,
        "n_stages": n_stages,
        "n_copilots": n_copilots,
    }
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "files_verified": files_verified,
        "generated_artifacts": generated_artifacts,
        "stats": stats,
    }
    manifest_path = data_dir / "init_manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_manifest.replace(manifest_path)

    _emit("本机公开数据特征初始化完成", 1.0)
    return BootstrapResult(
        data_dir=data_dir,
        manifest_path=manifest_path,
        cache_hit=False,
        files_verified=files_verified,
        generated_artifacts=generated_artifacts,
        stats=stats,
    )
