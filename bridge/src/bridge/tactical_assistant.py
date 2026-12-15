"""bridge 战术助手：统一接入 M2 自适应配队（SquadBuilder v1）与阶段 4.5 战败诊断。

职责边界：
- 纯本地计算（严禁上传名册、严禁读取内存、严禁导入 ``torch`` / ``MaaCore``）；
- 打通 ``bridge.roster_state.RosterState``（森空岛扫码 / OperBox / user_overrides）
  至 ``ark_core.squad.SquadBuilderRunner``（11 槽默认换队）与
  ``ark_core.stage45.StageAdvisor``（两类证据确认做不到 + 一次改一处最小代价建议）；
- 可由 ``bridge.loop_runner`` 在战前推荐编队或在严格 3★0 漏失败局后自动触发诊断。
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ark_core.squad import (
    SquadBuilderRunner,
    SquadMemberChoice,
    SquadRecommendation,
    StageSquadProfile,
    build_stage_squad_profile,
    expand_roster_to_candidates,
)
from ark_core.stage45 import (
    AdviceReport,
    NormalizedRosterOp,
    PassRateEstimator,
    ReferencePackReader,
    Stage45BundleManifest,
    Stage45MirrorSpec,
    StageAdvisor,
    normalize_roster,
    sync_stage45_bundle,
    verify_stage45_bundle_dir,
)

from bridge.roster_state import RosterState


@dataclass
class BridgeSquadPlan:
    """bridge 战前 M2 自适应编队计划（可直出 copilot ``opers`` 列表）。"""

    stage_id: str
    stage_code: str
    members: list[SquadMemberChoice]
    squad_names: list[str]
    diversity_coverage: dict[str, float]
    stopped_by_model: bool
    predicted_tolerance_score: float = 0.0
    pre_battle_pass_prob: float | None = None
    best_reference_job_id: str | int | None = None
    support_used: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_copilot_opers(self) -> list[dict[str, Any]]:
        """转换为 bridge / copilot 通用编队项格式。"""
        out: list[dict[str, Any]] = []
        for m in self.members:
            item: dict[str, Any] = {
                "name": m.name or m.char_id,
                "char_id": m.char_id,
                "skill": int(m.skill_index) + 1,
                "skill_index": int(m.skill_index),
                "is_support": bool(m.is_support),
            }
            if m.module_id:
                item["module_id"] = m.module_id
                item["module_stage"] = int(m.module_stage)
            out.append(item)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "bridge_squad_plan/1.0",
            "stage_id": self.stage_id,
            "stage_code": self.stage_code,
            "squad_names": list(self.squad_names),
            "members": [asdict(m) for m in self.members],
            "copilot_opers": self.to_copilot_opers(),
            "diversity_coverage": dict(self.diversity_coverage),
            "stopped_by_model": bool(self.stopped_by_model),
            "predicted_tolerance_score": round(
                float(self.predicted_tolerance_score), 6
            ),
            "pre_battle_pass_prob": (
                round(float(self.pre_battle_pass_prob), 6)
                if self.pre_battle_pass_prob is not None
                else None
            ),
            "best_reference_job_id": self.best_reference_job_id,
            "support_used": self.support_used,
            "notes": list(self.notes),
        }


def extract_available_modules_from_roster(
    roster: RosterState | Mapping[str, Any] | Iterable[Mapping[str, Any]] | Path | str,
) -> dict[str, dict[str, int]]:
    """从名册（含 skland ``extra.equip`` 或 JSON 文件）提取已解锁模组等级映射。"""
    raw_ops: Iterable[Mapping[str, Any]] = ()
    if isinstance(roster, (str, Path)):
        p = Path(roster)
        if not p.is_file():
            return {}
        data = json.loads(p.read_text(encoding="utf-8"))
        return extract_available_modules_from_roster(data)
    if isinstance(roster, RosterState):
        modules: dict[str, dict[str, int]] = {}
        for op in roster.ops.values():
            cid = str(op.extra.get("opId") or op.extra.get("char_id") or "").strip()
            eq = op.extra.get("equip")
            if not cid or not isinstance(eq, Mapping):
                continue
            m_map: dict[str, int] = {}
            for mid, md in eq.items():
                if isinstance(md, Mapping) and not int(md.get("locked") or 0):
                    m_map[str(mid)] = max(1, min(3, int(md.get("level") or 1)))
            if m_map:
                modules[cid] = m_map
        return modules
    if isinstance(roster, Mapping):
        if "own_opers" in roster and isinstance(roster["own_opers"], list):
            raw_ops = roster["own_opers"]
        elif "ops" in roster and isinstance(roster["ops"], list):
            raw_ops = roster["ops"]
        else:
            raw_ops = [v for v in roster.values() if isinstance(v, Mapping)]
    else:
        raw_ops = [v for v in roster if isinstance(v, Mapping)]

    out: dict[str, dict[str, int]] = {}
    for item in raw_ops:
        extra = item.get("extra") if isinstance(item.get("extra"), Mapping) else {}
        cid = str(
            item.get("char_id")
            or item.get("opId")
            or extra.get("opId")
            or extra.get("char_id")
            or ""
        ).strip()
        eq = (
            item.get("equip")
            if isinstance(item.get("equip"), Mapping)
            else extra.get("equip")
        )
        if not cid or not isinstance(eq, Mapping):
            continue
        m_map = {}
        for mid, md in eq.items():
            if isinstance(md, Mapping) and not int(md.get("locked") or 0):
                m_map[str(mid)] = max(1, min(3, int(md.get("level") or 1)))
        if m_map:
            out[cid] = m_map
    return out


def roster_to_normalized(
    roster: RosterState | Mapping[str, Any] | Iterable[Mapping[str, Any]] | Path | str,
    *,
    name_to_char_id: Mapping[str, str] | None = None,
) -> dict[str, NormalizedRosterOp]:
    """将 ``RosterState`` / JSON 路径 / 字典规整为 ``NormalizedRosterOp`` 映射。"""
    if isinstance(roster, (str, Path)):
        p = Path(roster)
        data = json.loads(p.read_text(encoding="utf-8"))
        return roster_to_normalized(data, name_to_char_id=name_to_char_id)

    if isinstance(roster, RosterState):
        entries: list[dict[str, Any]] = []
        for op in roster.ops.values():
            cid = str(op.extra.get("opId") or op.extra.get("char_id") or "").strip()
            if not cid and name_to_char_id:
                cid = str(name_to_char_id.get(op.name) or "").strip()
            entries.append(
                {
                    "name": op.name,
                    "char_id": cid,
                    "elite": op.elite,
                    "level": max(1, op.level) if op.level > 0 else 1,
                    "potential": max(1, op.potential) if op.potential > 0 else 1,
                    "skill_level": op.skill_level,
                    "skill_verified": op.skill_verified,
                    "provenance": op.provenance,
                }
            )
        return normalize_roster(entries)

    norm = normalize_roster(roster)
    if name_to_char_id:
        for op in norm.values():
            if not op.char_id and op.name in name_to_char_id:
                op.char_id = str(name_to_char_id[op.name])
    return norm


class BridgeTacticalAssistant:
    """bridge 侧统一封装：战前 M2 自适应编队与战后阶段 4.5 卡关建议（纯本机）。"""

    def __init__(
        self,
        *,
        squad_runner: SquadBuilderRunner | None = None,
        feature_builder: Any | None = None,
        estimator: PassRateEstimator | None = None,
        pack_reader: ReferencePackReader | None = None,
        bundle_manifest: Stage45BundleManifest | None = None,
    ) -> None:
        self.squad_runner = squad_runner
        self.feature_builder = feature_builder
        self.estimator = estimator
        self.pack_reader = pack_reader
        self.bundle_manifest = bundle_manifest
        self.advisor = StageAdvisor(estimator) if estimator is not None else None

    @classmethod
    def from_paths(
        cls,
        *,
        stage45_bundle_dir: Path | str | None = None,
        squad_onnx_path: Path | str | None = None,
        feature_builder: Any | None = None,
        intra_op_num_threads: int = 4,
    ) -> BridgeTacticalAssistant:
        """从本地路径加载已校验的阶段 4.5 资产包与（可选）M2 配队器 ONNX。"""
        estimator: PassRateEstimator | None = None
        pack_reader: ReferencePackReader | None = None
        bundle_manifest: Stage45BundleManifest | None = None

        if stage45_bundle_dir is not None:
            bdir = Path(stage45_bundle_dir)
            bundle_manifest = verify_stage45_bundle_dir(bdir)
            estimator = PassRateEstimator.load(bdir / bundle_manifest.model_subdir)
            pack_reader = ReferencePackReader.load(
                bdir / bundle_manifest.reference_pack_subdir
            )

        squad_runner: SquadBuilderRunner | None = None
        if squad_onnx_path is not None:
            squad_runner = SquadBuilderRunner(
                squad_onnx_path,
                intra_op_num_threads=intra_op_num_threads,
                inter_op_num_threads=1,
            )

        return cls(
            squad_runner=squad_runner,
            feature_builder=feature_builder,
            estimator=estimator,
            pack_reader=pack_reader,
            bundle_manifest=bundle_manifest,
        )

    @classmethod
    def from_synced_cache(
        cls,
        *,
        cache_dir: Path | str | None = None,
        mirrors: Sequence[Stage45MirrorSpec | str] = (),
        include_public_defaults: bool = True,
        allow_offline_cache: bool = True,
        squad_onnx_path: Path | str | None = None,
        feature_builder: Any | None = None,
        intra_op_num_threads: int = 4,
        fetcher: Any | None = None,
    ) -> BridgeTacticalAssistant:
        """自动检查并同步远端只读阶段 4.5 资产包，通过 SHA-256 验签后构建助手。"""
        sync_res = sync_stage45_bundle(
            cache_dir=cache_dir,
            mirrors=mirrors,
            include_public_defaults=include_public_defaults,
            allow_offline_cache=allow_offline_cache,
            fetcher=fetcher,
        )
        return cls.from_paths(
            stage45_bundle_dir=sync_res.bundle_dir,
            squad_onnx_path=squad_onnx_path,
            feature_builder=feature_builder,
            intra_op_num_threads=intra_op_num_threads,
        )

    def _name_to_char_id_map(self) -> dict[str, str]:
        if self.feature_builder is None:
            return {}
        ct = getattr(self.feature_builder, "character_table", None)
        if not isinstance(ct, Mapping):
            return {}
        out: dict[str, str] = {}
        for cid, rec in ct.items():
            if isinstance(rec, Mapping):
                nm = str(rec.get("name") or "").strip()
                if nm and nm not in out:
                    out[nm] = str(cid)
        return out

    def recommend_squad(
        self,
        stage_id_or_code: str,
        roster: RosterState
        | Mapping[str, Any]
        | Iterable[Mapping[str, Any]]
        | Path
        | str,
        *,
        support_roster: RosterState
        | Mapping[str, Any]
        | Iterable[Mapping[str, Any]]
        | None = None,
        available_modules: Mapping[str, Mapping[str, int]] | None = None,
        min_slots: int = 11,
        max_slots: int = 12,
        stop_threshold: float = 0.85,
        stage_profile: StageSquadProfile | None = None,
        excluded_char_ids: Sequence[str] = (),
        allow_support: int = 1,
    ) -> BridgeSquadPlan:
        """基于本机名册运行 M2 11 槽自适应换队，并附带阶段 4.5 战前通关率预估。"""
        if self.squad_runner is None:
            raise RuntimeError("未配置 squad_onnx_path，无法执行 M2 配队推荐")
        if stage_profile is None and self.feature_builder is None:
            raise RuntimeError("需要 feature_builder 或显式传入 stage_profile")

        name_map = self._name_to_char_id_map()
        norm_roster = roster_to_normalized(roster, name_to_char_id=name_map)
        norm_support = (
            roster_to_normalized(support_roster, name_to_char_id=name_map)
            if support_roster is not None
            else None
        )
        avail_mods = (
            dict(available_modules)
            if available_modules is not None
            else extract_available_modules_from_roster(roster)
        )

        profile = stage_profile or build_stage_squad_profile(
            self.feature_builder,
            stage_id_or_code,
            excluded_char_ids=excluded_char_ids,
        )
        candidates = expand_roster_to_candidates(
            norm_roster,
            self.feature_builder,
            support_roster=norm_support,
            stage_profile=profile,
            available_modules=avail_mods,
            include_no_module=True,
            expand_all_modules=True,
        )
        rec: SquadRecommendation = self.squad_runner.recommend(
            profile,
            candidates,
            max_slots=max_slots,
            min_slots=min_slots,
            stop_threshold=stop_threshold,
        )
        squad_names = [m.name or m.char_id for m in rec.selected_members]

        pre_prob: float | None = None
        best_job_id: str | int | None = None
        sup_used: str | None = None
        notes: list[str] = []
        if self.pack_reader is not None and self.estimator is not None:
            st_pack = self.pack_reader.get_stage(
                profile.stage_id
            ) or self.pack_reader.get_stage(stage_id_or_code)
            if st_pack is not None:
                pred = self.estimator.predict_stage(
                    st_pack, norm_roster, allow_support=allow_support
                )
                pre_prob = float(pred.prob)
                best_job_id = pred.best_job_id
                sup_used = pred.support_used
            else:
                notes.append(f"stage45_pack_missing_stage:{stage_id_or_code}")

        return BridgeSquadPlan(
            stage_id=profile.stage_id,
            stage_code=profile.stage_code or stage_id_or_code,
            members=list(rec.selected_members),
            squad_names=squad_names,
            diversity_coverage=dict(rec.diversity_coverage),
            stopped_by_model=bool(rec.stopped_by_model),
            predicted_tolerance_score=float(rec.predicted_tolerance_score),
            pre_battle_pass_prob=pre_prob,
            best_reference_job_id=best_job_id,
            support_used=sup_used,
            notes=notes,
        )

    def diagnose_failure(
        self,
        stage_id_or_code: str,
        roster: RosterState
        | Mapping[str, Any]
        | Iterable[Mapping[str, Any]]
        | Path
        | str,
        *,
        active_squad: Iterable[str] | None = None,
        observed_failure: bool = True,
        observed_attempts: int = 1,
        allow_support: int = 1,
        target_prob: float = 0.70,
        impossible_threshold: float = 0.35,
        max_suggestions: int = 5,
        failure_attribution: Mapping[str, Any] | None = None,
        out_path: Path | str | None = None,
    ) -> AdviceReport | None:
        """基于本机名册与实打失败证据生成阶段 4.5 练度/换人/助战/获取干员建议。"""
        if self.pack_reader is None or self.advisor is None:
            raise RuntimeError("未加载阶段 4.5 资产包，无法执行卡关诊断")
        st_pack = self.pack_reader.get_stage(stage_id_or_code)
        if st_pack is None:
            return None

        norm_roster = roster_to_normalized(
            roster, name_to_char_id=self._name_to_char_id_map()
        )
        report = self.advisor.advise(
            st_pack,
            norm_roster,
            target_prob=target_prob,
            impossible_threshold=impossible_threshold,
            allow_support=allow_support,
            max_suggestions=max_suggestions,
            observed_failure=observed_failure,
            observed_attempts=observed_attempts,
            active_squad=active_squad,
            failure_attribution=failure_attribution,
        )

        if out_path is not None:
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema": "bridge_stage45_advice/1.0",
                "bundle_version": (
                    self.bundle_manifest.bundle_version
                    if self.bundle_manifest
                    else "local"
                ),
                "privacy_guarantee": "local_only_no_roster_upload",
                "report": report.to_dict(),
            }
            dest.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8"
            )
        return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="bridge 战术助手：阶段 4.5 卡关本地诊断入口"
    )
    ap.add_argument(
        "--stage", required=True, help="关卡 ID 或代号（如 main_05-06 / 5-6）"
    )
    ap.add_argument(
        "--stage45-bundle", type=Path, required=True, help="阶段 4.5 资产包目录"
    )
    ap.add_argument(
        "--roster", type=Path, required=True, help="本机名册 JSON（不上传）"
    )
    ap.add_argument(
        "--active-squad",
        type=str,
        default="",
        help="逗号分隔的本次实打失败阵容名（可选）",
    )
    ap.add_argument("--observed-failure", action="store_true", help="标记已实打失败")
    ap.add_argument("--attempts", type=int, default=1, help="实打尝试次数")
    ap.add_argument("--allow-support", type=int, default=1, help="允许助战人数")
    ap.add_argument("--out", type=Path, default=None, help="诊断报告输出 JSON 路径")
    args = ap.parse_args(argv)

    assistant = BridgeTacticalAssistant.from_paths(
        stage45_bundle_dir=args.stage45_bundle
    )
    active = [x.strip() for x in args.active_squad.split(",") if x.strip()] or None
    rep = assistant.diagnose_failure(
        args.stage,
        args.roster,
        active_squad=active,
        observed_failure=bool(args.observed_failure),
        observed_attempts=max(1, int(args.attempts)) if args.observed_failure else 0,
        allow_support=int(args.allow_support),
        out_path=args.out,
    )
    if rep is None:
        print(f"[stage45] 参考包中未找到关卡: {args.stage}")
        return 2
    print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
