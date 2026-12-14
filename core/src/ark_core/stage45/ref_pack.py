"""阶段 4.5 每关参考作业包读取与名册/作业 Schema 统一适配（零 pyarrow / 零 bridge）。"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


@dataclass
class NormalizedRosterOp:
    """统一名册干员记录（兼容 roster_state/1.0 与 Dict 映射）。"""

    name: str
    char_id: str = ""
    elite: int = 0
    level: int = 1
    potential: int = 1
    skill_level: int | None = None
    skill_verified: bool = False
    provenance: str = ""

    def clone(self) -> NormalizedRosterOp:
        return NormalizedRosterOp(
            name=self.name,
            char_id=self.char_id,
            elite=self.elite,
            level=self.level,
            potential=self.potential,
            skill_level=self.skill_level,
            skill_verified=self.skill_verified,
            provenance=self.provenance,
        )


def normalize_roster(
    roster: Mapping[str, Any] | Iterable[Mapping[str, Any]],
) -> dict[str, NormalizedRosterOp]:
    """将 roster_state/1.0 字典、映射字典或干员列表规整为按 name 索引的统一字典。

    诚实边界：若原始记录中 `skill_level is None` 或不存在，保持 `skill_level=None`
    与 `skill_verified=False`，绝不猜测或填充专精等级。
    """
    out: dict[str, NormalizedRosterOp] = {}

    def _ingest_entry(raw: Mapping[str, Any], key_hint: str = "") -> None:
        name = str(raw.get("name") or "").strip()
        char_id = str(
            raw.get("char_id") or raw.get("id") or raw.get("opId") or ""
        ).strip()
        if not name and key_hint:
            if key_hint.startswith("char_"):
                char_id = char_id or key_hint
            else:
                name = key_hint
        primary_key = name or char_id
        if not primary_key:
            return

        pot_raw = raw.get("potential")
        if pot_raw is None:
            pot_raw = raw.get("potentiality")
        skill_lvl = _safe_opt_int(raw.get("skill_level"))
        if skill_lvl is not None and skill_lvl <= 0:
            skill_lvl = None
        skill_verified = bool(raw.get("skill_verified")) if skill_lvl is not None else False
        if skill_lvl is not None and "skill_verified" not in raw:
            skill_verified = True

        out[primary_key] = NormalizedRosterOp(
            name=primary_key,
            char_id=char_id,
            elite=max(0, _safe_int(raw.get("elite"), 0)),
            level=max(1, _safe_int(raw.get("level"), 1)),
            potential=max(0, _safe_int(pot_raw, 1)),
            skill_level=skill_lvl,
            skill_verified=skill_verified,
            provenance=str(raw.get("provenance") or ""),
        )

    if isinstance(roster, Mapping):
        if "own_opers" in roster or "ops" in roster:
            entries = roster.get("own_opers")
            if entries is None:
                entries = roster.get("ops")
            if isinstance(entries, Mapping):
                for key_hint, item in entries.items():
                    if isinstance(item, Mapping):
                        _ingest_entry(item, key_hint=str(key_hint))
            elif isinstance(entries, Iterable):
                for item in entries:
                    if isinstance(item, Mapping) and item.get("own", True):
                        _ingest_entry(item)
            return out

        for key_hint, item in roster.items():
            if isinstance(item, NormalizedRosterOp):
                cloned = item.clone()
                norm_key = cloned.name or cloned.char_id or str(key_hint)
                out[norm_key] = cloned
            elif isinstance(item, Mapping):
                _ingest_entry(item, key_hint=str(key_hint))
        return out

    for item in roster:
        if isinstance(item, NormalizedRosterOp):
            out[item.name] = item.clone()
        elif isinstance(item, Mapping):
            _ingest_entry(item)
    return out


def build_char_id_index(
    roster_map: Mapping[str, NormalizedRosterOp],
) -> dict[str, NormalizedRosterOp]:
    """构建 char_id -> NormalizedRosterOp 辅助索引。"""
    by_id: dict[str, NormalizedRosterOp] = {}
    for op in roster_map.values():
        if op.char_id:
            by_id[op.char_id] = op
    return by_id


def lookup_operator(
    roster_map: Mapping[str, NormalizedRosterOp],
    *,
    name: str = "",
    char_id: str = "",
    by_id: Mapping[str, NormalizedRosterOp] | None = None,
) -> NormalizedRosterOp | None:
    """优先按中文名、其次按 char_id 在名册中检索干员。"""
    if name and name in roster_map:
        return roster_map[name]
    if char_id:
        if char_id in roster_map:
            return roster_map[char_id]
        if by_id is not None and char_id in by_id:
            return by_id[char_id]
        for op in roster_map.values():
            if op.char_id == char_id:
                return op
    return None


@dataclass
class ReferenceLineupMember:
    """参考作业阵容单个成员要求。"""

    char_id: str = ""
    name: str = ""
    skill: int = 1
    skill_usage: int = 0
    req_elite: int = 0
    req_level: int = 0
    req_skill_level: int = 0
    req_module: int = 0
    req_potential: int = 0
    group_name: str | None = None
    options: list[ReferenceLineupMember] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReferenceLineupMember:
        req = data.get("req") if isinstance(data.get("req"), Mapping) else {}
        pot_raw = req.get("potential")
        if pot_raw is None:
            pot_raw = req.get("potentiality")
        if pot_raw is None:
            pot_raw = data.get("req_potential")
        opts_raw = data.get("options") or ()
        options = [cls.from_dict(opt) for opt in opts_raw if isinstance(opt, Mapping)]
        return cls(
            char_id=str(data.get("char_id") or data.get("id") or "").strip(),
            name=str(data.get("name") or "").strip(),
            skill=max(1, _safe_int(data.get("skill"), 1)),
            skill_usage=max(0, _safe_int(data.get("skill_usage"), 0)),
            req_elite=max(0, _safe_int(req.get("elite", data.get("req_elite")), 0)),
            req_level=max(0, _safe_int(req.get("level", data.get("req_level")), 0)),
            req_skill_level=max(
                0,
                _safe_int(req.get("skill_level", data.get("req_skill_level")), 0),
            ),
            req_module=max(0, _safe_int(req.get("module", data.get("req_module")), 0)),
            req_potential=max(0, _safe_int(pot_raw, 0)),
            group_name=(
                str(data["group_name"]).strip()
                if data.get("group_name")
                else None
            ),
            options=options,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.char_id,
            "name": self.name,
            "skill": self.skill,
            "skill_usage": self.skill_usage,
            "req": {
                "elite": self.req_elite,
                "level": self.req_level,
                "skill_level": self.req_skill_level,
                "module": self.req_module,
                "potentiality": self.req_potential,
            },
        }
        if self.group_name:
            out["group_name"] = self.group_name
        if self.options:
            out["options"] = [opt.to_dict() for opt in self.options]
        return out


@dataclass
class ReferenceGroup:
    """参考作业中的可替换干员备选组（copilot.jsonl `groups`）。"""

    name: str
    options: list[ReferenceLineupMember] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReferenceGroup:
        gname = str(data.get("name") or "").strip()
        opts = [
            ReferenceLineupMember.from_dict(opt)
            for opt in (data.get("options") or ())
            if isinstance(opt, Mapping)
        ]
        return cls(name=gname, options=opts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "options": [opt.to_dict() for opt in self.options],
        }


@dataclass
class ReferenceJob:
    """单条关卡参考作业。"""

    job_id: str | int
    stage_id: str = ""
    source: str = "copilot"
    tier_tag: str = "standard"
    views: int = 0
    like: int = 0
    dislike: int = 0
    rating_ratio: float = 0.0
    lineup: list[ReferenceLineupMember] = field(default_factory=list)
    groups: list[ReferenceGroup] = field(default_factory=list)
    calibrated_sim_win_rate: float | None = None
    title: str = ""
    upload_time: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, stage_id: str = "") -> ReferenceJob:
        raw_id = data.get("job_id")
        if raw_id is None:
            raw_id = data.get("id", "")
        lineup = [
            ReferenceLineupMember.from_dict(m)
            for m in (data.get("lineup") or ())
            if isinstance(m, Mapping)
        ]
        groups = [
            ReferenceGroup.from_dict(g)
            for g in (data.get("groups") or ())
            if isinstance(g, Mapping)
        ]
        cal = data.get("calibrated_sim_win_rate")
        cal_val = _safe_float(cal) if cal is not None else None
        views = max(0, _safe_int(data.get("views"), 0))
        like = max(0, _safe_int(data.get("like"), 0))
        dislike = max(0, _safe_int(data.get("dislike"), 0))
        rating_raw = data.get("rating_ratio")
        if rating_raw is None:
            total_votes = like + dislike
            rating_ratio = float(like / total_votes) if total_votes > 0 else 0.5
        else:
            rating_ratio = _safe_float(rating_raw, 0.0)
        return cls(
            job_id=raw_id,
            stage_id=str(data.get("stage_id") or stage_id),
            source=str(data.get("source") or "copilot"),
            tier_tag=str(data.get("tier_tag") or "standard"),
            views=views,
            like=like,
            dislike=dislike,
            rating_ratio=rating_ratio,
            lineup=lineup,
            groups=groups,
            calibrated_sim_win_rate=cal_val,
            title=str(data.get("title") or ""),
            upload_time=str(data.get("upload_time") or ""),
        )

    def resolved_slots(self) -> list[ReferenceLineupMember]:
        """展开作业有效槽位（将同名的 group 绑定到占位槽，其余 group 补充为可选槽）。"""
        group_by_name = {g.name: g for g in self.groups if g.name and g.options}
        used_groups: set[str] = set()
        slots: list[ReferenceLineupMember] = []
        for m in self.lineup:
            if m.options:
                slots.append(m)
                continue
            gname = m.group_name or (m.name if not m.char_id and m.name in group_by_name else None)
            if gname and gname in group_by_name:
                used_groups.add(gname)
                grp = group_by_name[gname]
                # 若外层 slot 带有 req，向下补齐选项的默认 req
                merged_opts: list[ReferenceLineupMember] = []
                for opt in grp.options:
                    merged_opts.append(
                        ReferenceLineupMember(
                            char_id=opt.char_id,
                            name=opt.name,
                            skill=opt.skill or m.skill,
                            skill_usage=opt.skill_usage or m.skill_usage,
                            req_elite=max(opt.req_elite, m.req_elite),
                            req_level=max(opt.req_level, m.req_level),
                            req_skill_level=max(opt.req_skill_level, m.req_skill_level),
                            req_module=max(opt.req_module, m.req_module),
                            req_potential=max(opt.req_potential, m.req_potential),
                            group_name=gname,
                        )
                    )
                slots.append(
                    ReferenceLineupMember(
                        char_id=m.char_id,
                        name=m.name or gname,
                        skill=m.skill,
                        skill_usage=m.skill_usage,
                        req_elite=m.req_elite,
                        req_level=m.req_level,
                        req_skill_level=m.req_skill_level,
                        req_module=m.req_module,
                        req_potential=m.req_potential,
                        group_name=gname,
                        options=merged_opts,
                    )
                )
            else:
                slots.append(m)

        for g in self.groups:
            if g.name not in used_groups and g.options:
                slots.append(
                    ReferenceLineupMember(
                        char_id="",
                        name=g.name or g.options[0].name,
                        group_name=g.name,
                        options=list(g.options),
                    )
                )
        return slots

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "stage_id": self.stage_id,
            "source": self.source,
            "tier_tag": self.tier_tag,
            "views": self.views,
            "like": self.like,
            "dislike": self.dislike,
            "rating_ratio": self.rating_ratio,
            "lineup": [m.to_dict() for m in self.lineup],
            "groups": [g.to_dict() for g in self.groups],
            "calibrated_sim_win_rate": self.calibrated_sim_win_rate,
            "title": self.title,
            "upload_time": self.upload_time,
        }


@dataclass
class StageReferencePack:
    """单个关卡的参考作业包与基础元数据。"""

    stage_id: str
    stage_code: str
    name: str = ""
    category: str = ""
    chapter: int | None = None
    character_limit: int = 8
    ap_cost: int = 0
    has_boss: bool = False
    difficulty: str = "NORMAL"
    jobs: list[ReferenceJob] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StageReferencePack:
        sid = str(data.get("stage_id") or "").strip()
        code = str(data.get("stage_code") or data.get("code") or sid).strip()
        jobs = [
            ReferenceJob.from_dict(j, stage_id=sid)
            for j in (data.get("jobs") or ())
            if isinstance(j, Mapping)
        ]
        chapter_val = _safe_opt_int(data.get("chapter"))
        return cls(
            stage_id=sid,
            stage_code=code,
            name=str(data.get("name") or ""),
            category=str(data.get("category") or data.get("type") or ""),
            chapter=chapter_val,
            character_limit=max(1, _safe_int(data.get("character_limit"), 8)),
            ap_cost=max(0, _safe_int(data.get("ap_cost"), 0)),
            has_boss=bool(data.get("has_boss", False)),
            difficulty=str(data.get("difficulty") or "NORMAL"),
            jobs=jobs,
            metadata=dict(data.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "stage_code": self.stage_code,
            "name": self.name,
            "category": self.category,
            "chapter": self.chapter,
            "character_limit": self.character_limit,
            "ap_cost": self.ap_cost,
            "has_boss": self.has_boss,
            "difficulty": self.difficulty,
            "jobs": [j.to_dict() for j in self.jobs],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PackManifest:
    """参考包清单与 SHA-256 完整性凭证。"""

    pack_version: str
    created_at: str
    stage_count: int
    job_count: int
    sha256: str
    filename: str = "stages_ref_pack.json.gz"
    schema: str = "stage_ref_pack/1.0"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackManifest:
        return cls(
            pack_version=str(data.get("pack_version") or "1.0.0"),
            created_at=str(data.get("created_at") or ""),
            stage_count=_safe_int(data.get("stage_count"), 0),
            job_count=_safe_int(data.get("job_count"), 0),
            sha256=str(data.get("sha256") or "").strip().lower(),
            filename=str(data.get("filename") or "stages_ref_pack.json.gz"),
            schema=str(data.get("schema") or "stage_ref_pack/1.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: Path) -> str:
    """流式计算文件 SHA-256 十六进制摘要。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


class ReferencePackReader:
    """每关参考作业包读取器（带 SHA-256 完整性校验）。"""

    def __init__(
        self,
        stages: Iterable[StageReferencePack],
        manifest: PackManifest | None = None,
    ) -> None:
        self._stages_list: list[StageReferencePack] = list(stages)
        self._by_id: dict[str, StageReferencePack] = {}
        self._by_code: dict[str, StageReferencePack] = {}
        for st in self._stages_list:
            if st.stage_id:
                self._by_id[st.stage_id] = st
                self._by_id[st.stage_id.lower()] = st
            if st.stage_code:
                self._by_code[st.stage_code] = st
                self._by_code[st.stage_code.lower()] = st
        self.manifest = manifest or PackManifest(
            pack_version="memory",
            created_at="",
            stage_count=len(self._stages_list),
            job_count=sum(len(s.jobs) for s in self._stages_list),
            sha256="",
        )

    @classmethod
    def from_stages(
        cls,
        stages: Iterable[StageReferencePack],
        manifest: PackManifest | None = None,
    ) -> ReferencePackReader:
        return cls(stages, manifest=manifest)

    @classmethod
    def load(cls, pack_dir: Path | str) -> ReferencePackReader:
        """从本地参考包目录校验 `manifest.json` SHA-256 并加载压缩参考包。"""
        root = Path(pack_dir)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"缺少参考包清单文件: {manifest_path}")
        manifest = PackManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        data_path = root / manifest.filename
        if not data_path.is_file():
            raise FileNotFoundError(f"缺少参考包数据文件: {data_path}")
        actual_sha = compute_file_sha256(data_path)
        if manifest.sha256 and actual_sha != manifest.sha256:
            raise ValueError(
                f"参考包 SHA-256 校验失败: expected={manifest.sha256}, actual={actual_sha}"
            )

        with gzip.open(data_path, "rt", encoding="utf-8") as gz:
            first_char = gz.read(1)
            gz.seek(0)
            if first_char == "{" or first_char == "[":
                payload = json.load(gz)
                if isinstance(payload, Mapping) and "stages" in payload:
                    raw_stages = payload["stages"]
                elif isinstance(payload, list):
                    raw_stages = payload
                else:
                    raw_stages = []
                stages = [
                    StageReferencePack.from_dict(item)
                    for item in raw_stages
                    if isinstance(item, Mapping)
                ]
            else:
                stages = []
                for line in gz:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, Mapping):
                        stages.append(StageReferencePack.from_dict(obj))
        return cls(stages, manifest=manifest)

    def get_stage(self, stage_id_or_code: str) -> StageReferencePack | None:
        key = str(stage_id_or_code or "").strip()
        if not key:
            return None
        return (
            self._by_id.get(key)
            or self._by_code.get(key)
            or self._by_id.get(key.lower())
            or self._by_code.get(key.lower())
        )

    def list_stages(self) -> list[StageReferencePack]:
        return list(self._stages_list)


@dataclass
class Stage45BundleManifest:
    """阶段 4.5 分版本资产包总清单（供本地校验与后续只读托管分发，不含游戏原数据）。"""

    bundle_version: str
    created_at: str
    model_subdir: str = "pass_rate_model"
    reference_pack_subdir: str = "reference_pack"
    files_sha256: dict[str, str] = field(default_factory=dict)
    contains_game_raw_assets: bool = False
    roster_upload_enabled: bool = False
    schema: str = "stage45_bundle_manifest/1.0"
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Stage45BundleManifest:
        raw_files = data.get("files_sha256")
        files_map = (
            {str(k): str(v).strip().lower() for k, v in raw_files.items()}
            if isinstance(raw_files, Mapping)
            else {}
        )
        return cls(
            bundle_version=str(data.get("bundle_version") or "1.0.0"),
            created_at=str(data.get("created_at") or ""),
            model_subdir=str(data.get("model_subdir") or "pass_rate_model"),
            reference_pack_subdir=str(data.get("reference_pack_subdir") or "reference_pack"),
            files_sha256=files_map,
            contains_game_raw_assets=bool(data.get("contains_game_raw_assets", False)),
            roster_upload_enabled=bool(data.get("roster_upload_enabled", False)),
            schema=str(data.get("schema") or "stage45_bundle_manifest/1.0"),
            notes=str(data.get("notes") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_stage45_bundle_manifest(
    bundle_dir: Path | str,
    *,
    bundle_version: str,
    created_at: str,
    model_subdir: str = "pass_rate_model",
    reference_pack_subdir: str = "reference_pack",
    notes: str = "",
) -> Stage45BundleManifest:
    """为本地阶段 4.5 目录生成含全文件 SHA-256 校验与合规声明的版本清单。"""
    root = Path(bundle_dir)
    rel_targets = [
        f"{model_subdir}/pass_rate_model.npz",
        f"{model_subdir}/pass_rate_schema.json",
        f"{reference_pack_subdir}/manifest.json",
        f"{reference_pack_subdir}/stages_ref_pack.json.gz",
    ]
    files_sha256: dict[str, str] = {}
    for rel in rel_targets:
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"缺少阶段 4.5 资产文件: {fp}")
        files_sha256[rel] = compute_file_sha256(fp)
    return Stage45BundleManifest(
        bundle_version=bundle_version,
        created_at=created_at,
        model_subdir=model_subdir,
        reference_pack_subdir=reference_pack_subdir,
        files_sha256=files_sha256,
        contains_game_raw_assets=False,
        roster_upload_enabled=False,
        notes=notes,
    )


def verify_stage45_bundle_dir(bundle_dir: Path | str) -> Stage45BundleManifest:
    """校验阶段 4.5 分版本目录完整性；若无 `bundle_manifest.json` 则回退子目录校验。"""
    root = Path(bundle_dir)
    manifest_path = root / "bundle_manifest.json"
    if manifest_path.is_file():
        manifest = Stage45BundleManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        if manifest.contains_game_raw_assets:
            raise ValueError("阶段 4.5 资产包违规声明含游戏原始数据")
        if manifest.roster_upload_enabled:
            raise ValueError("阶段 4.5 资产包违规开启名册上传（名册须严守本机计算）")
        for rel, expected in manifest.files_sha256.items():
            fp = root / rel
            if not fp.is_file():
                raise FileNotFoundError(f"阶段 4.5 资产包缺少文件: {fp}")
            actual = compute_file_sha256(fp)
            if expected and actual != expected:
                raise ValueError(
                    f"阶段 4.5 资产校验失败 ({rel}): expected={expected}, actual={actual}"
                )
        return manifest

    return build_stage45_bundle_manifest(
        root,
        bundle_version="local-unversioned",
        created_at="",
    )
