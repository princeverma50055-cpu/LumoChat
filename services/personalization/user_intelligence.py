from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:  # dual-import-guard
    from .interaction_analyzer import TurnInteractionSignals
except ImportError:
    from interaction_analyzer import TurnInteractionSignals


@dataclass
class DomainCompetencyState:
    domain_or_skill: str
    mastery_probability: float = 0.65  # Bayesian Knowledge Tracing P(L_t)
    p_transit: float = 0.12            # Probability of learning/advancing per turn P(T)
    p_slip: float = 0.08               # Probability of advanced user asking a basic question P(S)
    p_guess: float = 0.20              # Probability of beginner using advanced keyword P(G)
    interaction_count: int = 0
    last_observed_ts: float = field(default_factory=time.time)


@dataclass
class UserIntelligenceProfile:
    tenant_id: str
    user_id: str
    global_expertise_tier: str = "advanced"
    preferred_code_depth: str = "production_complete"  # "concise_snippet", "production_complete"
    domain_competencies: Dict[str, DomainCompetencyState] = field(default_factory=dict)
    established_tech_stack: List[str] = field(default_factory=list)
    total_turns_observed: int = 0
    updated_at_ts: float = field(default_factory=time.time)


class UserIntelligenceEngine:
    """
    Maintains a longitudinal cognitive & technical competency model for each user
    using Corbett & Anderson Bayesian Knowledge Tracing (BKT) updates.
    """

    def __init__(self) -> None:
        self._profiles: Dict[tuple[str, str], UserIntelligenceProfile] = {}

    def get_or_create_profile(
        self,
        tenant_id: str,
        user_id: str,
        seed_tech_stack: Optional[List[str]] = None,
    ) -> UserIntelligenceProfile:
        key = (tenant_id, user_id)
        if key not in self._profiles:
            prof = UserIntelligenceProfile(
                tenant_id=tenant_id,
                user_id=user_id,
                established_tech_stack=list(seed_tech_stack or []),
            )
            for skill in prof.established_tech_stack:
                prof.domain_competencies[skill.lower()] = DomainCompetencyState(
                    domain_or_skill=skill.lower(), mastery_probability=0.85
                )
            self._profiles[key] = prof
        return self._profiles[key]

    def update_from_interaction(
        self,
        tenant_id: str,
        user_id: str,
        signals: TurnInteractionSignals,
        domain: str = "software_engineering",
    ) -> UserIntelligenceProfile:
        prof = self.get_or_create_profile(tenant_id, user_id)
        prof.total_turns_observed += 1
        prof.updated_at_ts = time.time()

        high_mastery_obs = signals.technical_density_score >= 0.30 or signals.inferred_expertise_level in (
            "advanced",
            "principal_architect",
        )

        # Update primary domain BKT mastery probability
        self._bkt_update_skill(prof, domain, high_mastery_obs)

        # Update specific detected technology skills
        for kw in signals.detected_tech_keywords:
            self._bkt_update_skill(prof, kw, True)
            if kw not in [s.lower() for s in prof.established_tech_stack]:
                prof.established_tech_stack.append(kw)

        if signals.requests_step_by_step:
            prof.preferred_code_depth = "production_complete"
        elif signals.requests_concise_brevity:
            prof.preferred_code_depth = "concise_snippet"

        # Recompute global expertise tier from average top-3 domain masteries
        if prof.domain_competencies:
            top_probs = sorted(
                (c.mastery_probability for c in prof.domain_competencies.values()),
                reverse=True,
            )[:3]
            mean_mastery = sum(top_probs) / float(len(top_probs))
            if mean_mastery >= 0.85:
                prof.global_expertise_tier = "principal_architect"
            elif mean_mastery >= 0.68:
                prof.global_expertise_tier = "advanced"
            elif mean_mastery >= 0.45:
                prof.global_expertise_tier = "intermediate"
            else:
                prof.global_expertise_tier = "beginner"

        return prof

    @staticmethod
    def _bkt_update_skill(
        prof: UserIntelligenceProfile, skill_key: str, demonstrated_mastery: bool
    ) -> None:
        state = prof.domain_competencies.setdefault(
            skill_key, DomainCompetencyState(domain_or_skill=skill_key)
        )
        p_l = state.mastery_probability
        p_s = state.p_slip
        p_g = state.p_guess
        p_t = state.p_transit

        if demonstrated_mastery:
            denom = (p_l * (1.0 - p_s)) + ((1.0 - p_l) * p_g)
            p_l_given_obs = (p_l * (1.0 - p_s)) / max(1e-9, denom)
        else:
            denom = (p_l * p_s) + ((1.0 - p_l) * (1.0 - p_g))
            p_l_given_obs = (p_l * p_s) / max(1e-9, denom)

        # BKT learning transition update: P(L_t) = P(L_{t-1}|obs) + (1 - P(L_{t-1}|obs)) * P(T)
        new_p = p_l_given_obs + (1.0 - p_l_given_obs) * p_t
        state.mastery_probability = round(min(0.99, max(0.10, new_p)), 4)
        state.interaction_count += 1
        state.last_observed_ts = time.time()
