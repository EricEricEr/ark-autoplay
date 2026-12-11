"""bootstrap.data_init：首次运行公开游戏数据引导与纯 Python + NumPy 统一特征生成。

设计约束：
- 严禁导入 ``ark_core.datapipe``、``pyarrow``、``polars``、``torch``、
  ``transformers``、``cv2`` 或 ``bridge``；
- 统一复用 ``ark_core.features`` 单一真源（消灭旧版 23 维与 4500 缩放偏差），
  生成 205/269/368 维对齐特征；
- 支持 ``local_source_dir``（离线目录/本地测试，含 ``text_sem_pack.npz`` 注入）
  与 ``remote_base_urls``（HTTP/HTTPS 远程下载）；
- 遵循 ``AGENTS.md`` 路径合规规则：放行 OS 标准默认目录（AppData/LocalAppData/TEMP/ProgramData）
  与非 C 盘用户目录；拦截 ``C:\\ark-data`` 风格的人为 C 盘项目数据目录及 Git 仓库工作树目录。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from ark_core.features.mechanics_registry import (
    MechanicsRegistry,
    encode_cell_mech_extras_32,
    parse_enemy_mechanics_flags,
    parse_runes_and_blackboard,
)
from ark_core.features.operator_stats import (
    DEFAULT_OP_STAT_SCALES,
    OP_STAT_KEYS,
    PLAY_PROFESSIONS,
    RANGE_COORDS,
    compute_operator_loadout_stats,
)
from ark_core.features.stage_geometry import compute_stage_geometry_priors
from ark_core.features.unified_builder import (
    DEFAULT_ENEMY_STAT_SCALES,
    ENEMY_STAT_KEYS,
)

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

OPTIONAL_PUBLIC_FILES: tuple[str, ...] = (
    "range_table.json",
    "gamedata_const.json",
    "stage_table.json",
    "stages_enriched.jsonl",
)

OPTIONAL_PACK_FILES: tuple[str, ...] = (
    "text_sem_pack.npz",
    "m1_contrastive_pack.npz",
)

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

MANIFEST_VERSION = "client_bootstrap/2.0"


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
    text_pack_path: Path | None = None
    contrastive_pack_path: Path | None = None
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
    req = urllib.request.Request(url, headers={"User-Agent": "ark-client-bootstrap/2.0"})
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
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fh:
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
    rt_path = raw_dir / "range_table.json"
    range_table = _load_json(rt_path) if rt_path.is_file() else {}
    if not isinstance(range_table, dict):
        range_table = {}
    gc_path = raw_dir / "gamedata_const.json"
    gamedata_const = _load_json(gc_path) if gc_path.is_file() else {}
    if not isinstance(gamedata_const, dict):
        gamedata_const = {}

    equip_dict = uniequip_table.get("equipDict") or {}
    char_equip = uniequip_table.get("charEquip") or {}
    ops_extra = {str(op.get("id") or ""): op for op in _iter_jsonl(raw_dir / "operators.jsonl")}

    prof_set = set(PLAY_PROFESSIONS)
    feat_rows_205: list[np.ndarray] = []
    char_ids: list[str] = []
    index_map: dict[str, dict[str, Any]] = {}

    # 同步导出配置级特征（265 + 28 + 11 = 304 维，外加 16 维职能真值与范围 ID）
    loadout_keys: list[str] = []
    loadout_vecs: list[np.ndarray] = []
    loadout_roles_16: list[np.ndarray] = []
    loadout_combat_flags_6: list[np.ndarray] = []
    loadout_penetration_6: list[list[float]] = []
    sorted_rids = sorted(str(k) for k in range_table)
    rid_to_idx = {rid: i + 1 for i, rid in enumerate(sorted_rids)}
    range_masks_70: list[list[int]] = [[0] * len(RANGE_COORDS)]
    for rid in sorted_rids:
        entry_r = range_table.get(rid) or {}
        pts_r = {
            (int(g["row"]), int(g["col"]))
            for g in (entry_r.get("grids") or ())
            if isinstance(g, dict) and "row" in g and "col" in g
        }
        range_masks_70.append([1 if rc in pts_r else 0 for rc in RANGE_COORDS])
    loadout_range_ids: list[tuple[int, int]] = []

    for cid, cdata in char_table.items():
        if not isinstance(cdata, dict):
            continue
        prof = str(cdata.get("profession") or "")
        if prof not in prof_set:
            continue
        phases = cdata.get("phases") or ()
        max_el = max(0, len(phases) - 1)
        skills = cdata.get("skills") or ()

        op_default = compute_operator_loadout_stats(
            str(cid),
            elite=max_el,
            level=90,
            skill_index=1 if skills else 0,
            skill_level=10,
            module_id="",
            module_stage=0,
            trust=100.0,
            potential=1,
            char_data=cdata,
            skill_table=skill_table,
            uniequip_table=uniequip_table,
            battle_equip_table=battle_equip_table,
            range_table=range_table,
            gamedata_const=gamedata_const,
        )
        feat_rows_205.append(op_default.roster_vec_205)
        char_ids.append(str(cid))

        eids = char_equip.get(cid) or []
        has_non_original_mod = any(
            str((equip_dict.get(eid) or {}).get("typeName1", "")).upper() != "ORIGINAL"
            and eid in battle_equip_table
            for eid in eids
        )
        skill_names: list[str] = []
        for sk in skills:
            sid = str(sk.get("skillId") or "") if isinstance(sk, dict) else ""
            entry = skill_table.get(sid)
            if isinstance(entry, dict):
                levels = entry.get("levels") or []
                if levels and isinstance(levels[-1], dict):
                    skill_names.append(str(levels[-1].get("name") or sid))

        index_map[str(cid)] = {
            "char_id": str(cid),
            "name": str(cdata.get("name") or ops_extra.get(cid, {}).get("name") or cid),
            "profession": prof,
            "sub_profession": op_default.sub_profession,
            "rarity": op_default.rarity_tier,
            "position": op_default.position,
            "has_module": has_non_original_mod,
            "skills": skill_names,
            "base_range_id": op_default.base_range_id or "",
            "row_index": len(char_ids) - 1,
        }

        sk_indices = list(range(1, len(skills) + 1)) if skills else [0]
        mod_combos: list[tuple[str, int]] = [("", 0)]
        for eid in eids:
            etype = str((equip_dict.get(eid) or {}).get("typeName1", "")).upper()
            if etype != "ORIGINAL" and eid in battle_equip_table:
                m_phases = (battle_equip_table.get(eid) or {}).get("phases") or ()
                if m_phases:
                    lv = int(m_phases[-1].get("equipLevel") or len(m_phases))
                    mod_combos.append((str(eid), lv))

        for s_idx in sk_indices:
            for mid, mst in mod_combos:
                op_l = compute_operator_loadout_stats(
                    str(cid),
                    elite=max_el,
                    level=90,
                    skill_index=s_idx,
                    skill_level=10,
                    module_id=mid,
                    module_stage=mst,
                    trust=100.0,
                    potential=1,
                    char_data=cdata,
                    skill_table=skill_table,
                    uniequip_table=uniequip_table,
                    battle_equip_table=battle_equip_table,
                    range_table=range_table,
                    gamedata_const=gamedata_const,
                )
                l_key = f"{cid}#s{s_idx}#m{mid or 'none'}#lv{mst}"
                loadout_keys.append(l_key)
                loadout_vecs.append(
                    np.concatenate(
                        (op_l.loadout_base_265, op_l.combat_attrs_28, op_l.cycle_damage_11)
                    ).astype(np.float32)
                )
                loadout_roles_16.append(op_l.tactical_role_labels_16)
                loadout_combat_flags_6.append(op_l.combat_flags_6)
                loadout_penetration_6.append(
                    [*op_l.penetration_curve_def, *op_l.penetration_curve_res]
                )
                b_rid = rid_to_idx.get(op_l.base_range_id or "", 0)
                s_rid = rid_to_idx.get(op_l.skill_range_id or "", b_rid)
                loadout_range_ids.append((b_rid, s_rid))

    feat_mat = (
        np.stack(feat_rows_205, axis=0).astype(np.float32)
        if feat_rows_205
        else np.zeros((0, 205), dtype=np.float32)
    )
    np.savez_compressed(
        feat_dir / "operators_feat.npz",
        char_ids=np.asarray(char_ids, dtype=np.str_),
        features=feat_mat,
        loadout_keys=np.asarray(loadout_keys, dtype=np.str_),
        loadout_features=np.stack(loadout_vecs, axis=0).astype(np.float32)
        if loadout_vecs
        else np.zeros((0, 304), dtype=np.float32),
        loadout_roles_16=np.stack(loadout_roles_16, axis=0).astype(np.float32)
        if loadout_roles_16
        else np.zeros((0, 16), dtype=np.float32),
        loadout_combat_flags_6=np.stack(loadout_combat_flags_6, axis=0).astype(np.float32)
        if loadout_combat_flags_6
        else np.zeros((0, 6), dtype=np.float32),
        loadout_penetration_6=np.asarray(loadout_penetration_6, dtype=np.float32)
        if loadout_penetration_6
        else np.zeros((0, 6), dtype=np.float32),
        loadout_range_ids=np.asarray(loadout_range_ids, dtype=np.int64)
        if loadout_range_ids
        else np.zeros((0, 2), dtype=np.int64),
        range_ids=np.asarray(["", *sorted_rids], dtype=np.str_),
        range_masks_70=np.asarray(range_masks_70, dtype=np.uint8),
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


def _extract_enemy_lookup(
    raw_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], set[str], set[str]]:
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

    base_by_id: dict[str, dict[str, Any]] = {}
    elite_ids: set[str] = set()
    ranged_ids: set[str] = set()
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
            d = variant.get("enemyData") or {}
            attrs = d.get("attributes") or {}
            for k, node in d.items():
                if k != "attributes" and (_is_m_defined(node) or k not in cur_top):
                    cur_top[k] = _m_val(node)
            for k, node in attrs.items():
                if _is_m_defined(node) or k not in cur_attrs:
                    cur_attrs[k] = _m_val(node)
            if int(variant.get("level") or 0) == 0 or eid not in base_by_id:
                merged = dict(cur_top)
                merged["attributes"] = dict(cur_attrs)
                base_by_id[eid] = merged
        ltype = str(base_by_id.get(eid, {}).get("levelType") or "").upper()
        if ltype in ("ELITE", "BOSS"):
            elite_ids.add(eid)
        away = str(base_by_id.get(eid, {}).get("applyWay") or "").upper()
        if away in ("RANGED", "ALL"):
            ranged_ids.add(eid)
    return base_by_id, hb_map, elite_ids, ranged_ids


def _build_stage_features(raw_dir: Path, feat_dir: Path) -> int:
    enriched_path = raw_dir / "stages_enriched.jsonl"
    stages_path = enriched_path if enriched_path.is_file() else (raw_dir / "stages.jsonl")
    stages = _iter_jsonl(stages_path)
    st_tbl_path = raw_dir / "stage_table.json"
    st_tbl_raw = _load_json(st_tbl_path) if st_tbl_path.is_file() else {}
    raw_st_stages = st_tbl_raw.get("stages") if isinstance(st_tbl_raw, dict) else None
    stage_table: dict[str, Any] = (
        raw_st_stages
        if isinstance(raw_st_stages, dict)
        else (st_tbl_raw if isinstance(st_tbl_raw, dict) else {})
    )
    ct_raw = _load_json(raw_dir / "character_table.json")
    char_table = (
        ct_raw["data"]
        if isinstance(ct_raw, dict) and isinstance(ct_raw.get("data"), dict)
        else (ct_raw if isinstance(ct_raw, dict) else {})
    )
    sk_raw = _load_json(raw_dir / "skill_table.json")
    skill_table = sk_raw if isinstance(sk_raw, dict) else {}
    rt_path = raw_dir / "range_table.json"
    rt_raw = _load_json(rt_path) if rt_path.is_file() else {}
    range_table = rt_raw if isinstance(rt_raw, dict) else {}
    mech_reg = MechanicsRegistry.from_tables(char_table, skill_table, range_table)
    enemy_base_by_id, hb_map, elite_ids, ranged_ids = _extract_enemy_lookup(raw_dir)
    parsed_enemy_mech = {
        eid: parse_enemy_mechanics_flags(
            eid, eobj, hb_map.get(eid) if isinstance(hb_map.get(eid), Mapping) else None
        )
        for eid, eobj in enemy_base_by_id.items()
    }

    stages_index: dict[str, dict[str, Any]] = {}
    grids_npz: dict[str, np.ndarray] = {}
    priors_npz: dict[str, np.ndarray] = {}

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

        # 统一 M1 几何先验与 45 维格级静态张量（对齐 elite/ranged 与 difficulty 口径）
        st_tbl_entry = stage_table.get(sid) or {}
        is_chal = ("#" in sid) or sid.lower().startswith(("tough_", "hard_"))
        st_diff = str(s.get("difficulty") or st_tbl_entry.get("difficulty") or "NORMAL").upper()
        is_easy_st = sid.lower().startswith("easy_") or st_diff == "EASY"
        runes_info = parse_runes_and_blackboard(
            s.get("runes"),
            is_challenge=is_chal,
            difficulty="EASY" if is_easy_st else st_diff,
            is_easy=is_easy_st,
            rows=max(1, rows),
            cols=max(1, cols),
            extra_condition=s.get("extraCondition") or st_tbl_entry.get("extraCondition"),
        )
        devices = s.get("passive_stage_devices") or s.get("devices") or ()
        geom = compute_stage_geometry_priors(
            s,
            devices=devices,
            forbid_rc=runes_info["forbid_rc"],
            elite_enemy_ids=elite_ids,
            ranged_enemy_ids=ranged_ids,
            routes_bottom_up=True,
        )
        c_len_s = geom.rows * geom.cols
        v8_cell_20 = np.zeros((c_len_s, 20), dtype=np.float32)
        v8_cell_20[:, 18] = np.clip(geom.route_must_pass * 2.0, 0.0, 1.0)
        v9_cell_14 = np.zeros((c_len_s, 14), dtype=np.float32)
        v9_cell_14[:, 6] = geom.critical_chokepoint_score
        cell_mech_32 = encode_cell_mech_extras_32(
            rows=geom.rows,
            cols=geom.cols,
            tile_keys_grid=geom.tile_keys_grid,
            forbid_rc=runes_info["forbid_rc"],
            devices=devices,
            route_must_pass=geom.route_must_pass,
            chokepoint_score=geom.critical_chokepoint_score,
            highland_coverage=geom.highland_coverage_prior,
            v8_cell_extras_20=v8_cell_20,
            v9_cell_extras_14=v9_cell_14,
        )
        has_crates = bool(
            any(mech_reg.is_route_obstacle(d) for d in devices if isinstance(d, Mapping))
            or any(
                mech_reg.is_route_obstacle({"id": str(t)}) for t in (s.get("stage_tokens") or ())
            )
        )

        spawns = s.get("spawns") or ()
        eids = [
            str(sp.get("enemy_id") or sp.get("enemy") or "")
            for sp in spawns
            if isinstance(sp, Mapping)
        ]
        eids = [e for e in eids if e]
        matched_pairs: list[tuple[str, dict[str, Any]]] = []
        for e in eids:
            if e in enemy_base_by_id:
                matched_pairs.append((e, enemy_base_by_id[e]))
            else:
                parts = e.split("_")
                if len(parts) >= 3 and "_".join(parts[:3]) in enemy_base_by_id:
                    base_e = "_".join(parts[:3])
                    matched_pairs.append((base_e, enemy_base_by_id[base_e]))
        if not matched_pairs and enemy_base_by_id:
            matched_pairs = list(enemy_base_by_id.items())[:64]
        matched_en = [obj for _, obj in matched_pairs]
        if matched_en:
            hp_mul = float(runes_info["hp_mul"])
            atk_mul = float(runes_info["atk_mul"])
            def_mul = float(runes_info["def_mul"])
            res_add = float(runes_info["res_add"])
            normal_list = [
                e for e in matched_en if str(e.get("levelType") or "NORMAL") == "NORMAL"
            ] or matched_en
            elite_list = [
                e for e in matched_en if str(e.get("levelType") or "") in ("ELITE", "BOSS")
            ] or matched_en

            def _e_attr(e: Mapping[str, Any], k: str) -> float:
                v = (e.get("attributes") or {}).get(k)
                if v is None:
                    v = e.get(k)
                return float(v) if isinstance(v, (int, float)) else 0.0

            m_def = sum(_e_attr(e, "def") for e in normal_list) / len(normal_list) * def_mul
            m_res = min(
                100.0,
                sum(_e_attr(e, "magicResistance") for e in normal_list) / len(normal_list)
                + res_add,
            )
            e_hp = max(_e_attr(e, "maxHp") for e in elite_list) * hp_mul
            e_atk = max(_e_attr(e, "atk") for e in elite_list) * atk_mul
            e_def = max(_e_attr(e, "def") for e in elite_list) * def_mul
            e_res = min(100.0, max(_e_attr(e, "magicResistance") for e in elite_list) + res_add)

            flags_rows = [
                parsed_enemy_mech[eid_m]["flags_9"]
                for eid_m, _ in matched_pairs
                if eid_m in parsed_enemy_mech
            ]
            flags_mat = (
                np.stack(flags_rows, axis=0)
                if flags_rows
                else np.zeros((1, 9), dtype=np.float32)
            )
            has_unblk = bool((flags_mat[:, 0] > 0.5).any())
            has_stl = bool((flags_mat[:, 1] > 0.5).any())
            has_reb = bool((flags_mat[:, 2] > 0.5).any())
            has_cold_stun = bool(((flags_mat[:, 3] > 0.5) | (flags_mat[:, 4] > 0.5)).any())
            has_exp_elem = bool(((flags_mat[:, 5] > 0.5) | (flags_mat[:, 7] > 0.5)).any())
            has_air = bool((flags_mat[:, 8] > 0.5).any())
            has_predef = bool(
                s.get("passive_stage_devices")
                or s.get("predefines")
                or st_tbl_entry.get("extraCondition")
            )

            v8_stage_18 = np.asarray(
                [
                    1.0 if is_chal else 0.0,
                    float(np.clip(atk_mul - 1.0, -0.5, 2.0)),
                    float(np.clip(def_mul - 1.0, -0.5, 2.0)),
                    float(np.clip(hp_mul - 1.0, -0.5, 2.0)),
                    float(runes_info.get("ally_penalty", 0.0)),
                    1.0 if (runes_info.get("has_env") or has_predef) else 0.0,
                    math.log1p(m_def / 100.0),
                    math.log1p(e_def / 100.0),
                    min(1.0, m_res / 100.0),
                    min(1.0, e_res / 100.0),
                    math.log1p(e_atk / 100.0),
                    math.log1p(e_hp / 1000.0),
                    float(has_unblk),
                    float(has_stl),
                    float(has_reb),
                    float(has_cold_stun),
                    float(has_exp_elem),
                    float(has_air),
                ],
                dtype=np.float32,
            )
            s15 = np.zeros((15,), dtype=np.float32)
            for i_e, e_obj in enumerate(matched_en):
                ltype = str(e_obj.get("levelType") or "NORMAL").upper()
                mot = str(e_obj.get("motion") or "WALK").upper()
                if ltype == "NORMAL":
                    s15[0] += 1.0
                elif ltype == "ELITE":
                    s15[1] += 1.0
                elif ltype == "BOSS":
                    s15[2] += 1.0
                s15[3 if mot == "WALK" else 4] += 1.0
                for j, ek in enumerate(ENEMY_STAT_KEYS):
                    sc = DEFAULT_ENEMY_STAT_SCALES.get(ek, 1.0)
                    s15[5 + j] += float(np.clip(_e_attr(e_obj, ek) / sc, 0.0, 10.0))
                if i_e == len(matched_en) - 1:
                    s15 /= float(len(matched_en))
            full_texts = " ".join(
                parsed_enemy_mech[eid_m]["clean_text"]
                for eid_m, _ in matched_pairs
                if eid_m in parsed_enemy_mech
            )
            has_group_syn = float("聚集" in full_texts or "周围每有" in full_texts)
            has_refract = float("折射" in full_texts or "法术抗性提高" in full_texts)
            has_hover = float("悬浮" in full_texts or "低空" in full_texts)
            has_silence = float("特殊能力" in full_texts or has_exp_elem or has_stl)
            v9_stage_12 = np.asarray(
                [*s15[:8], has_group_syn, has_refract, has_hover, has_silence],
                dtype=np.float32,
            )
        else:
            m_def = 0.0
            e_def = 0.0
            v8_stage_18 = np.zeros((18,), dtype=np.float32)
            v9_stage_12 = np.zeros((12,), dtype=np.float32)

        priors_npz[f"{safe_key}__cells45"] = geom.static_cells_45
        priors_npz[f"{safe_key}__legal"] = geom.legal_cells
        priors_npz[f"{safe_key}__opts6"] = geom.stage_opts_6
        priors_npz[f"{safe_key}__global16"] = geom.stage_global_prior_16
        priors_npz[f"{safe_key}__must_pass"] = geom.route_must_pass
        priors_npz[f"{safe_key}__chokepoint"] = geom.critical_chokepoint_score
        priors_npz[f"{safe_key}__highland_cov"] = geom.highland_coverage_prior
        priors_npz[f"{safe_key}__walkable"] = geom.walkable_grid.astype(np.uint8)
        priors_npz[f"{safe_key}__cell_mech32"] = cell_mech_32
        priors_npz[f"{safe_key}__has_crates"] = np.asarray([1 if has_crates else 0], dtype=np.int8)
        priors_npz[f"{safe_key}__v8_stage18"] = v8_stage_18
        priors_npz[f"{safe_key}__v9_stage12"] = v9_stage_12
        priors_npz[f"{safe_key}__def_anchors"] = np.asarray([m_def, e_def], dtype=np.float32)

        options = s.get("options") or {}
        spawns = s.get("spawns") or ()
        enemy_keys = sorted(
            {
                str(sp.get("enemy_id") or sp.get("enemy") or "")
                for sp in spawns
                if isinstance(sp, dict)
            }
            - {""}
        )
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
            "enemy_keys": enemy_keys,
        }

    np.savez_compressed(feat_dir / "stage_grids.npz", **dict[str, Any](grids_npz))
    np.savez_compressed(feat_dir / "stage_priors.npz", **dict[str, Any](priors_npz))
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


def _sync_optional_pack(
    pack_name: str,
    explicit_path: Path | None,
    cfg: BootstrapConfig,
    feat_dir: Path,
) -> Path | None:
    dst = feat_dir / pack_name
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    if cfg.local_source_dir is not None:
        candidates.append(cfg.local_source_dir / pack_name)
    # 检查客户端内置 assets/
    assets_cand = Path(__file__).resolve().parents[2] / "assets" / pack_name
    candidates.append(assets_cand)
    for cand in candidates:
        if cand.is_file():
            if cand.resolve() != dst.resolve():
                shutil.copy2(cand, dst)
            return dst
    url = _resolve_remote_url(pack_name, cfg.remote_base_urls)
    if url is not None:
        try:
            _download_file(url, dst, timeout_s=cfg.request_timeout_s)
            if dst.is_file():
                return dst
        except OSError:
            pass
    return dst if dst.is_file() else None


def initialize_public_game_data(
    cfg: BootstrapConfig,
    *,
    progress_cb: Callable[[str, float], None] | None = None,
) -> BootstrapResult:
    """首次运行公开游戏数据初始化入口：下载/复制、SHA-256 校验与纯 Python+NumPy 统一特征生成。"""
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
        _emit(f"校验公开数据 {fname}", 0.1 + 0.35 * ((idx + 1) / total_files))

    if missing:
        raise FileNotFoundError(
            "公开数据文件缺失，无法完成初始化"
            f"（请配置 local_source_dir 或 remote_base_urls）：{missing}"
        )

    for opt_fname in OPTIONAL_PUBLIC_FILES:
        dst = raw_dir / opt_fname
        local_cand = (
            (cfg.local_source_dir / opt_fname) if cfg.local_source_dir is not None else None
        )
        if local_cand is not None and local_cand.is_file():
            shutil.copy2(local_cand, dst)
            files_verified[f"raw/{opt_fname}"] = _sha256_file(dst)
        elif dst.is_file():
            files_verified[f"raw/{opt_fname}"] = _sha256_file(dst)

    _emit("同步离线语义与对比学习包", 0.50)
    synced_packs: list[str] = []
    tp_dst = _sync_optional_pack("text_sem_pack.npz", cfg.text_pack_path, cfg, feat_dir)
    if tp_dst is not None:
        synced_packs.append("features/text_sem_pack.npz")
    cp_dst = _sync_optional_pack(
        "m1_contrastive_pack.npz", cfg.contrastive_pack_path, cfg, feat_dir
    )
    if cp_dst is not None:
        synced_packs.append("features/m1_contrastive_pack.npz")

    _emit("生成本机干员统一特征向量 (205/304)", 0.60)
    n_ops = _build_operator_features(raw_dir, feat_dir)
    _emit("生成本机敌人轻量特征向量", 0.72)
    n_enemies = _build_enemy_features(raw_dir, feat_dir)
    _emit("生成本机关卡地形与几何先验", 0.85)
    n_stages = _build_stage_features(raw_dir, feat_dir)
    _emit("生成本机作业轻量索引", 0.92)
    n_copilots = _build_copilot_index(raw_dir, feat_dir)

    artifact_rel_paths = [
        "features/operators_feat.npz",
        "features/operators_index.json",
        "features/enemies_feat.npz",
        "features/enemies_index.json",
        "features/stage_grids.npz",
        "features/stage_priors.npz",
        "features/stages_index.json",
        "features/copilot_index.jsonl",
        *synced_packs,
    ]
    generated_artifacts = {rel: _sha256_file(data_dir / rel) for rel in artifact_rel_paths}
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


__all__ = [
    "BootstrapConfig",
    "BootstrapResult",
    "DEFAULT_ENEMY_STAT_SCALES",
    "DEFAULT_OP_STAT_SCALES",
    "ENEMY_STAT_KEYS",
    "MANIFEST_VERSION",
    "OP_STAT_KEYS",
    "PLAY_PROFESSIONS",
    "TARGET_PUBLIC_FILES",
    "TILE_KEY_VOCAB",
    "default_client_data_dir",
    "initialize_public_game_data",
    "validate_data_dir",
]
