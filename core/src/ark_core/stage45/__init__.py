"""阶段 4.5 卡关通关率估计、参考作业包读取与本地练度建议模块（零 pyarrow / 零 bridge）。"""

from ark_core.stage45.advisor import AdviceAction, AdviceKind, AdviceReport, StageAdvisor
from ark_core.stage45.pass_rate import (
    FEATURE_NAMES,
    JobFeatureReport,
    PassRateEstimator,
    PassRatePrediction,
    extract_job_features,
    pick_best_group_candidate,
)
from ark_core.stage45.ref_pack import (
    NormalizedRosterOp,
    PackManifest,
    ReferenceGroup,
    ReferenceJob,
    ReferenceLineupMember,
    ReferencePackReader,
    Stage45BundleManifest,
    StageReferencePack,
    build_stage45_bundle_manifest,
    compute_file_sha256,
    normalize_roster,
    verify_stage45_bundle_dir,
)

__all__ = [
    "FEATURE_NAMES",
    "AdviceAction",
    "AdviceKind",
    "AdviceReport",
    "JobFeatureReport",
    "NormalizedRosterOp",
    "PackManifest",
    "PassRateEstimator",
    "PassRatePrediction",
    "ReferenceGroup",
    "ReferenceJob",
    "ReferenceLineupMember",
    "ReferencePackReader",
    "Stage45BundleManifest",
    "StageAdvisor",
    "StageReferencePack",
    "build_stage45_bundle_manifest",
    "compute_file_sha256",
    "extract_job_features",
    "normalize_roster",
    "pick_best_group_candidate",
    "verify_stage45_bundle_dir",
]
