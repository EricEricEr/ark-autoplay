"""ark_core.squad：M2 关卡自适应配队器 ``SquadBuilder v1`` 公共契约与纯 NumPy/ORT 推理接口。"""

from __future__ import annotations

from ark_core.squad.onnx_runner import (
    SquadBuilderRunner,
    build_squad_ort_feed,
    create_squad_ort_session,
)
from ark_core.squad.schema import (
    CANDIDATE_LOADOUT_DIM,
    DIVERSITY_ROLE_NAMES,
    MAX_SQUAD_SLOTS,
    PROFESSION_BITS,
    SQUAD_SCHEMA_VERSION,
    STAGE_PROFILE_DIM,
    SquadCandidateLoadout,
    SquadMemberChoice,
    SquadRecommendation,
    StageSquadProfile,
    build_candidate_feature_vector,
    build_stage_squad_profile,
    compute_diversity_coverage,
    default_fallback_skill_level,
    expand_roster_to_candidates,
    resolve_effective_skill_level,
)

__all__ = [
    "CANDIDATE_LOADOUT_DIM",
    "DIVERSITY_ROLE_NAMES",
    "MAX_SQUAD_SLOTS",
    "PROFESSION_BITS",
    "SQUAD_SCHEMA_VERSION",
    "STAGE_PROFILE_DIM",
    "SquadBuilderRunner",
    "SquadCandidateLoadout",
    "SquadMemberChoice",
    "SquadRecommendation",
    "StageSquadProfile",
    "build_candidate_feature_vector",
    "build_squad_ort_feed",
    "build_stage_squad_profile",
    "compute_diversity_coverage",
    "create_squad_ort_session",
    "default_fallback_skill_level",
    "expand_roster_to_candidates",
    "resolve_effective_skill_level",
]
