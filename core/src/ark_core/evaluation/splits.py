"""splits：三档关卡家族划分与零泄漏检查器（纯标准库，零重型数据依赖）。

依据设计文档 §12 与 ADR-0002：
1. 必须按关卡家族（章节 / 活动家族）划分训练 / 评测集，严禁按对局随机拆分；
2. ``PERMANENT_HOLDOUT_FAMILIES = ("main_01", "main_04")``（含 ``sub_01/04-*``、
   ``tough_01/04*``、``hard_01/04*``、关卡代号 ``1-*`` / ``4-*`` / ``S1-*`` / ``S4-*`` /
   ``H1-*`` / ``H4-*`` / ``TR-8..TR-10`` 及共享 ``level_id``）永久禁止进入训练集；
3. 三档评测划分：
   - ``train``：训练关内样本；
   - ``seen_stage``：与训练集同关的独立留出对局（仅检验关内泛化/种子鲁棒性，绝不代替零样本指标）；
   - ``unseen_stage_same_family``：同家族内未见关卡（检验同章节/同活动内泛化）；
   - ``unseen_family``：整族留出的未见关卡家族（含永久留出家族，真·零样本）。
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_MAIN_RE = re.compile(r"^(main|tough|hard|sub)_(\d+)")
_ACT_RE = re.compile(r"^act[0-9a-z]+")
_TOKEN_RE = re.compile(r"^(camp|wk|sub|pro|tr|a|rogue)")
_CODE_MAIN_RE = re.compile(r"^(?:[SH])?(\d+)-\d+", re.IGNORECASE)
_CODE_TR_HOLDOUT_RE = re.compile(r"^tr-(?:0?8|0?9|10)$", re.IGNORECASE)
_TR_HOLDOUT_RE = re.compile(r"^tr_0?(?:8|9|10)(?:$|[-_#])")
_LEVEL_TRAINING_HOLDOUT_RE = re.compile(r"^training_0?(?:8|9|10)(?:$|[-_#])")
_LEVEL_HOLDOUT_RE = re.compile(
    r"(?:^|/)(?:level_)?(?:(?:main|sub|hard|tough)_(?:01|04|[14](?!\d))|training_0?(?:8|9|10))(?:[-_#]|$)"
)

PERMANENT_HOLDOUT_FAMILIES: frozenset[str] = frozenset({"main_01", "main_04"})
_PERMANENT_HOLDOUT_TR_IDS: frozenset[str] = frozenset({"tr_08", "tr_09", "tr_10"})
# 官方 stage_table.json 中 zoneId in {"main_1", "main_4"} 挂接活动关（含 #f# 变体）
ZONE_MAIN_1_4_STAGE_IDS: frozenset[str] = frozenset(
    {
        "act4d0_01",
        "act4d0_01#f#",
        "act4d0_04",
        "act4d0_04#f#",
        "act6d5_03",
        "act6d5_03#f#",
        "act6d5_04",
        "act6d5_04#f#",
        "act7d5_03",
        "act7d5_03#f#",
    }
)
_ZONE_MAIN_1_4_STAGE_CODES: frozenset[str] = frozenset(
    {"sw-ev-1", "sw-ev-4", "af-3", "af-4", "sa-3"}
)
_ZONE_MAIN_1_4_LEVEL_IDS: frozenset[str] = frozenset(
    {
        "activities/act4d0/level_act4d0_01",
        "activities/act4d0/level_act4d0_04",
        "activities/act6d5/level_act6d5_03",
        "activities/act6d5/level_act6d5_04",
        "activities/act7d5/level_act7d5_03",
    }
)


def _strip_variant_suffix(raw: str) -> str:
    s = raw.strip().lower()
    for suf in ("_challenge_mode", "#f#", "#s#", "#s"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    if s.startswith("code_"):
        s = s[5:]
    return s


def family_of(stage_id: str) -> str:
    """将 ``stage_id`` 归一化为关卡家族名（与 ``ark_core.datapipe.stages_meta`` 口径一致）。"""
    sid = str(stage_id or "").strip().lower()
    if not sid:
        return ""
    m = _MAIN_RE.match(sid)
    if m:
        return f"main_{m.group(2).zfill(2)}"
    m = _ACT_RE.match(sid)
    if m:
        return m.group(0)
    m = _TOKEN_RE.match(sid)
    if m:
        return m.group(1)
    return sid.split("_", 1)[0]


def is_permanent_holdout(
    stage_id: str = "",
    *,
    stage_code: str = "",
    level_id: str = "",
    holdout_families: Iterable[str] = PERMANENT_HOLDOUT_FAMILIES,
    holdout_levels: Iterable[str] = (),
) -> bool:
    """判定指定关卡（含突袭/绝境/支线变体、关卡代号与共享 ``level_id``）是否属永久留出。"""
    guarded_fams = {str(f).strip().lower() for f in holdout_families if str(f).strip()}
    guarded_lvls = {str(lv).strip().lower() for lv in holdout_levels if str(lv).strip()}

    has_main_1_4 = bool({"main_01", "main_04"} & guarded_fams)

    sid = str(stage_id or "").strip().lower()
    if sid:
        sid_base = _strip_variant_suffix(sid)
        if has_main_1_4 and (
            sid in _PERMANENT_HOLDOUT_TR_IDS
            or sid_base in _PERMANENT_HOLDOUT_TR_IDS
            or bool(_TR_HOLDOUT_RE.match(sid_base))
            or sid in ZONE_MAIN_1_4_STAGE_IDS
            or sid_base in ZONE_MAIN_1_4_STAGE_IDS
            or sid_base in _ZONE_MAIN_1_4_STAGE_CODES
        ):
            return True
        if family_of(sid) in guarded_fams or (
            sid_base != sid and family_of(sid_base) in guarded_fams
        ):
            return True

    code = str(stage_code or "").strip()
    if code:
        code_base = _strip_variant_suffix(code)
        if has_main_1_4 and (
            _CODE_TR_HOLDOUT_RE.match(code)
            or code_base in _ZONE_MAIN_1_4_STAGE_CODES
            or code_base in ZONE_MAIN_1_4_STAGE_IDS
        ):
            return True
        mc = _CODE_MAIN_RE.match(code)
        if mc and f"main_{mc.group(1).zfill(2)}" in guarded_fams:
            return True

    lvl = str(level_id or "").strip().lower().replace("\\", "/")
    if lvl:
        if lvl in guarded_lvls:
            return True
        if has_main_1_4 and lvl in _ZONE_MAIN_1_4_LEVEL_IDS:
            return True
        base = lvl.rsplit("/", 1)[-1]
        if base.startswith("level_"):
            base = base[len("level_") :]
        base_clean = _strip_variant_suffix(base)
        if has_main_1_4 and (
            base in ZONE_MAIN_1_4_STAGE_IDS
            or base_clean in ZONE_MAIN_1_4_STAGE_IDS
            or base_clean in _PERMANENT_HOLDOUT_TR_IDS
            or bool(_TR_HOLDOUT_RE.match(base_clean))
            or bool(_LEVEL_TRAINING_HOLDOUT_RE.match(base_clean))
        ):
            return True
        if family_of(base) in guarded_fams or (
            base_clean != base and family_of(base_clean) in guarded_fams
        ):
            return True
        if has_main_1_4 and _LEVEL_HOLDOUT_RE.search(lvl):
            return True
    return False


def _extract_record_fields(record: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    sid = str(record.get("stage_id") or "").strip()
    code = str(record.get("stage_code") or record.get("code") or "").strip()
    lvl = str(record.get("level_id") or "").strip()
    ep_id = str(record.get("episode_id") or record.get("id") or "").strip()
    fam = family_of(sid) if sid else str(record.get("family") or "").strip().lower()
    return ep_id, sid, code, lvl, fam


def _stable_unit_float(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{int(seed)}::{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


@dataclass(frozen=True)
class StageSplitConfig:
    """三档关卡划分确定性配置。"""

    seed: int = 20261209
    unseen_family_ratio: float = 0.20
    unseen_stage_ratio: float = 0.15
    seen_stage_ratio: float = 0.0
    permanent_holdout_families: frozenset[str] = PERMANENT_HOLDOUT_FAMILIES
    forced_unseen_families: frozenset[str] = field(default_factory=frozenset)
    holdout_levels: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ThreeTierSplit:
    """三档关卡家族划分结果。"""

    train: tuple[dict[str, Any], ...]
    seen_stage: tuple[dict[str, Any], ...]
    unseen_stage_same_family: tuple[dict[str, Any], ...]
    unseen_family: tuple[dict[str, Any], ...]

    @property
    def total_count(self) -> int:
        return (
            len(self.train)
            + len(self.seen_stage)
            + len(self.unseen_stage_same_family)
            + len(self.unseen_family)
        )


@dataclass(frozen=True)
class ThreeTierLeakReport:
    """泄漏检查审计报告。"""

    passed: bool
    permanent_holdout_in_train: tuple[str, ...] = ()
    shared_families_train_vs_unseen_family: tuple[str, ...] = ()
    shared_stages_train_vs_unseen_stage: tuple[str, ...] = ()
    shared_level_ids_train_vs_unseen: tuple[str, ...] = ()
    shared_episode_ids: tuple[str, ...] = ()
    family_field_mismatches: tuple[str, ...] = ()


def split_by_family(
    episodes: Sequence[Mapping[str, Any]],
    test_families: str | Iterable[str],
    *,
    permanent_holdout_families: Iterable[str] = PERMANENT_HOLDOUT_FAMILIES,
    holdout_levels: Iterable[str] = (),
    include_permanent_holdout_in_test: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按关卡家族留出拆分，确保同一家族及其永久留出变体绝不进入训练集。"""
    if isinstance(test_families, str):
        target_fams = {test_families.strip().lower()}
    else:
        target_fams = {str(f).strip().lower() for f in test_families if str(f).strip()}
    perm_fams = {str(f).strip().lower() for f in permanent_holdout_families if str(f).strip()}
    hold_lvls = {str(lv).strip().lower() for lv in holdout_levels if str(lv).strip()}

    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for raw in episodes:
        rec = dict(raw)
        _, sid, code, lvl, fam = _extract_record_fields(rec)
        is_perm = is_permanent_holdout(
            sid,
            stage_code=code,
            level_id=lvl,
            holdout_families=perm_fams,
            holdout_levels=hold_lvls,
        )
        if is_perm:
            if include_permanent_holdout_in_test:
                test.append(rec)
            continue
        if fam in target_fams:
            test.append(rec)
        else:
            train.append(rec)
    return train, test


def build_three_tier_split(
    episodes: Sequence[Mapping[str, Any]],
    config: StageSplitConfig | None = None,
) -> ThreeTierSplit:
    """构造确定性三档关卡划分：训练 / 关内留出 / 同家族未见关 / 未见家族（含永久留出）。"""
    cfg = config or StageSplitConfig()
    if not (0.0 <= cfg.unseen_family_ratio < 1.0):
        raise ValueError(f"unseen_family_ratio 必须位于 [0, 1)，收到 {cfg.unseen_family_ratio}")
    if not (0.0 <= cfg.unseen_stage_ratio < 1.0):
        raise ValueError(f"unseen_stage_ratio 必须位于 [0, 1)，收到 {cfg.unseen_stage_ratio}")
    if not (0.0 <= cfg.seen_stage_ratio < 1.0):
        raise ValueError(f"seen_stage_ratio 必须位于 [0, 1)，收到 {cfg.seen_stage_ratio}")

    forced = {str(f).strip().lower() for f in cfg.forced_unseen_families if str(f).strip()}
    perm = {str(f).strip().lower() for f in cfg.permanent_holdout_families if str(f).strip()}
    hold_lvls = {str(lv).strip().lower() for lv in cfg.holdout_levels if str(lv).strip()}

    # 先收集非永久留出、非强制留出家族，按确定性哈希切出 unseen_family；
    # 同一 level_id（如普通关与 #f# 突袭变体）必须绑定为同一地图单元，防止跨集共享 level_id 泄漏
    def _unit_key(sid_val: str, lvl_val: str) -> str:
        nl = str(lvl_val or "").strip().lower().replace("\\", "/")
        if nl:
            return f"lvl:{nl}"
        ns = _strip_variant_suffix(str(sid_val or ""))
        return f"sid:{ns}" if ns else ""

    candidate_fams: set[str] = set()
    by_family_units: dict[str, set[str]] = {}
    raw_items: list[tuple[dict[str, Any], str, str, str, str, str, bool]] = []
    for idx, raw in enumerate(episodes):
        rec = dict(raw)
        ep_id, sid, code, lvl, fam = _extract_record_fields(rec)
        rec.setdefault("episode_id", ep_id or f"row_{idx}")
        is_perm = is_permanent_holdout(
            sid,
            stage_code=code,
            level_id=lvl,
            holdout_families=perm,
            holdout_levels=hold_lvls,
        )
        ukey = _unit_key(sid, lvl)
        raw_items.append((rec, ep_id, sid, code, lvl, fam, is_perm))
        if is_perm:
            continue
        if fam and fam not in forced:
            candidate_fams.add(fam)
        if fam and ukey:
            by_family_units.setdefault(fam, set()).add(ukey)

    ranked_fams = sorted(
        candidate_fams,
        key=lambda f: (_stable_unit_float(f"fam:{f}", cfg.seed), f),
    )
    n_unseen_fams = (
        max(1, int(round(len(ranked_fams) * cfg.unseen_family_ratio)))
        if cfg.unseen_family_ratio > 0.0 and len(ranked_fams) >= 2
        else 0
    )
    unseen_fams = set(ranked_fams[:n_unseen_fams]) | forced | perm

    unseen_family_units: set[str] = set()
    for _, _, sid, _, lvl, fam, is_perm in raw_items:
        if is_perm or fam in unseen_fams:
            ukey = _unit_key(sid, lvl)
            if ukey:
                unseen_family_units.add(ukey)

    # 在剩余训练家族内，若家族含 >=2 个独立地图单元（按 level_id 聚合），
    # 确定性抽出一部分单元进 unseen_stage_same_family
    unseen_units: set[str] = set()
    if cfg.unseen_stage_ratio > 0.0:
        for fam, unit_set in sorted(by_family_units.items()):
            if fam in unseen_fams:
                continue
            avail_units = [u for u in unit_set if u not in unseen_family_units]
            if len(avail_units) < 2:
                continue
            ranked_st = sorted(
                avail_units, key=lambda u: (_stable_unit_float(f"stg:{u}", cfg.seed), u)
            )
            n_hold = max(1, int(round(len(ranked_st) * cfg.unseen_stage_ratio)))
            n_hold = min(n_hold, len(ranked_st) - 1)
            unseen_units.update(ranked_st[:n_hold])

    train_list: list[dict[str, Any]] = []
    seen_stage_list: list[dict[str, Any]] = []
    unseen_stage_list: list[dict[str, Any]] = []
    unseen_family_list: list[dict[str, Any]] = []
    train_stage_buckets: dict[str, list[dict[str, Any]]] = {}

    for idx, (rec, _ep_id, sid, _code, lvl, fam, is_perm) in enumerate(raw_items):
        ukey = _unit_key(sid, lvl)
        if is_perm or fam in unseen_fams or (ukey and ukey in unseen_family_units):
            unseen_family_list.append(rec)
            continue
        if ukey and ukey in unseen_units:
            unseen_stage_list.append(rec)
            continue
        key_sid = sid or f"__row_{idx}"
        train_stage_buckets.setdefault(key_sid, []).append(rec)

    for sid, bucket in sorted(train_stage_buckets.items()):
        if cfg.seen_stage_ratio > 0.0 and len(bucket) >= 2:
            ranked_ep = sorted(
                bucket,
                key=lambda r: (
                    _stable_unit_float(f"ep:{sid}:{r.get('episode_id', '')}", cfg.seed),
                    str(r.get("episode_id", "")),
                ),
            )
            n_seen = max(1, int(round(len(ranked_ep) * cfg.seen_stage_ratio)))
            n_seen = min(n_seen, len(ranked_ep) - 1)
            seen_stage_list.extend(ranked_ep[:n_seen])
            train_list.extend(ranked_ep[n_seen:])
        else:
            train_list.extend(bucket)

    return ThreeTierSplit(
        train=tuple(train_list),
        seen_stage=tuple(seen_stage_list),
        unseen_stage_same_family=tuple(unseen_stage_list),
        unseen_family=tuple(unseen_family_list),
    )


def check_split_leakage(
    train: Iterable[Mapping[str, Any]],
    unseen_family: Iterable[Mapping[str, Any]],
    *,
    unseen_stage_same_family: Iterable[Mapping[str, Any]] = (),
    seen_stage: Iterable[Mapping[str, Any]] = (),
    permanent_holdout_families: Iterable[str] = PERMANENT_HOLDOUT_FAMILIES,
    holdout_levels: Iterable[str] = (),
) -> ThreeTierLeakReport:
    """全面核查永久留出、家族跨集、关卡跨集、共享 ``level_id``、重复 ``episode_id`` 与标签篡改。"""
    perm = {str(f).strip().lower() for f in permanent_holdout_families if str(f).strip()}
    hold_lvls = {str(lv).strip().lower() for lv in holdout_levels if str(lv).strip()}

    perm_hits: set[str] = set()
    train_fams: set[str] = set()
    train_stages: set[str] = set()
    train_levels: set[str] = set()
    mismatches: set[str] = set()
    ep_buckets: dict[str, set[str]] = {}

    def _scan(
        split_name: str,
        rows: Iterable[Mapping[str, Any]],
    ) -> tuple[set[str], set[str], set[str]]:
        fams: set[str] = set()
        stages: set[str] = set()
        levels: set[str] = set()
        for rec in rows:
            ep_id, sid, code, lvl, fam = _extract_record_fields(rec)
            declared_fam = str(rec.get("family") or "").strip().lower()
            if sid and declared_fam and declared_fam != fam:
                mismatches.add(f"{sid}:declared={declared_fam}!=actual={fam}")
            if fam:
                # 单个挂接在 main_1/main_4 的活动子关与 TR-8..10 属单关级永久留出，
                # 不代表其所属家族（如 act4d0 / tr）整族留出，避免误伤同族非挂接训练关
                is_sub_perm_in_uf = (
                    split_name == "unseen_family"
                    and fam not in perm
                    and is_permanent_holdout(
                        sid,
                        stage_code=code,
                        level_id=lvl,
                        holdout_families=perm,
                        holdout_levels=hold_lvls,
                    )
                )
                if not is_sub_perm_in_uf:
                    fams.add(fam)
            if sid:
                stages.add(sid.lower())
            if lvl:
                levels.add(lvl.lower().replace("\\", "/"))
            if ep_id:
                ep_buckets.setdefault(ep_id, set()).add(split_name)
            if split_name == "train" and is_permanent_holdout(
                sid,
                stage_code=code,
                level_id=lvl,
                holdout_families=perm,
                holdout_levels=hold_lvls,
            ):
                perm_hits.add(sid or code or lvl)
        return fams, stages, levels

    train_fams, train_stages, train_levels = _scan("train", train)
    uf_fams, uf_stages, uf_levels = _scan("unseen_family", unseen_family)
    _, us_stages, us_levels = _scan("unseen_stage_same_family", unseen_stage_same_family)
    _scan("seen_stage", seen_stage)

    shared_fams = sorted(train_fams & uf_fams)
    shared_stages = sorted(train_stages & (us_stages | uf_stages))
    shared_levels = sorted(train_levels & (uf_levels | us_levels))
    shared_eps = sorted(ep for ep, buckets in ep_buckets.items() if len(buckets) > 1)
    passed = not (
        perm_hits or shared_fams or shared_stages or shared_levels or shared_eps or mismatches
    )
    return ThreeTierLeakReport(
        passed=passed,
        permanent_holdout_in_train=tuple(sorted(perm_hits)),
        shared_families_train_vs_unseen_family=tuple(shared_fams),
        shared_stages_train_vs_unseen_stage=tuple(shared_stages),
        shared_level_ids_train_vs_unseen=tuple(shared_levels),
        shared_episode_ids=tuple(shared_eps),
        family_field_mismatches=tuple(sorted(mismatches)),
    )


def assert_leak_free(
    train: Iterable[Mapping[str, Any]],
    test: Iterable[Mapping[str, Any]],
    *,
    unseen_stage_same_family: Iterable[Mapping[str, Any]] = (),
    seen_stage: Iterable[Mapping[str, Any]] = (),
    permanent_holdout_families: Iterable[str] = PERMANENT_HOLDOUT_FAMILIES,
    holdout_levels: Iterable[str] = (),
) -> ThreeTierLeakReport:
    """泄漏检查断言：发现任一跨集泄漏、永久留出混入或伪造家族标签即抛出 ``AssertionError``。"""
    report = check_split_leakage(
        train,
        test,
        unseen_stage_same_family=unseen_stage_same_family,
        seen_stage=seen_stage,
        permanent_holdout_families=permanent_holdout_families,
        holdout_levels=holdout_levels,
    )
    if not report.passed:
        reasons: list[str] = []
        if report.permanent_holdout_in_train:
            reasons.append(f"永久留出关卡泄漏进训练集={list(report.permanent_holdout_in_train)}")
        if report.shared_families_train_vs_unseen_family:
            reasons.append(f"关卡家族泄漏={list(report.shared_families_train_vs_unseen_family)}")
        if report.shared_stages_train_vs_unseen_stage:
            reasons.append(f"同关卡泄漏={list(report.shared_stages_train_vs_unseen_stage)}")
        if report.shared_level_ids_train_vs_unseen:
            reasons.append(f"共享 level_id 泄漏={list(report.shared_level_ids_train_vs_unseen)}")
        if report.shared_episode_ids:
            reasons.append(f"重复 episode_id 泄漏={list(report.shared_episode_ids)}")
        if report.family_field_mismatches:
            reasons.append(f"家族字段与 stage_id 不一致={list(report.family_field_mismatches)}")
        raise AssertionError("数据集划分泄漏检查失败：" + "；".join(reasons))
    return report


def assert_no_permanent_holdout_leak(
    stage_ids: Iterable[str],
    *,
    stage_codes: Iterable[str] = (),
    level_ids: Iterable[str] = (),
    holdout_levels: Iterable[str] = (),
) -> None:
    """快捷断言：候选训练列表中绝不包含第 1 / 4 章永久留出关卡及其变体。"""
    rows: list[dict[str, str]] = [{"stage_id": s} for s in stage_ids]
    rows.extend({"stage_code": c} for c in stage_codes)
    rows.extend({"level_id": lv} for lv in level_ids)
    assert_leak_free(rows, (), holdout_levels=holdout_levels)


__all__ = [
    "PERMANENT_HOLDOUT_FAMILIES",
    "ZONE_MAIN_1_4_STAGE_IDS",
    "StageSplitConfig",
    "ThreeTierLeakReport",
    "ThreeTierSplit",
    "assert_leak_free",
    "assert_no_permanent_holdout_leak",
    "build_three_tier_split",
    "check_split_leakage",
    "family_of",
    "is_permanent_holdout",
    "split_by_family",
]
