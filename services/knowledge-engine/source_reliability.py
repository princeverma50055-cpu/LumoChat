from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from urllib.parse import urlparse


@dataclass
class KnowledgeSourceProfile:
    source_id: str
    domain_or_origin: str
    source_tier: str = "standard"  # "primary_verified", "peer_reviewed", "official_docs", "web_general", "unverified"
    alpha_corroborated: float = 4.0
    beta_contradicted: float = 1.0
    authority_prior: float = 0.80
    last_evaluated_ts: float = field(default_factory=time.time)

    @property
    def bayesian_trust_score(self) -> float:
        posterior = self.alpha_corroborated / (self.alpha_corroborated + self.beta_contradicted)
        return round(0.65 * posterior + 0.35 * self.authority_prior, 4)

    @property
    def variance(self) -> float:
        a, b = self.alpha_corroborated, self.beta_contradicted
        return round((a * b) / (((a + b) ** 2) * (a + b + 1.0)), 6)


class SourceReliabilityEvaluator:
    """
    Evaluates and updates the epistemic trustworthiness of knowledge sources
    using Beta-Bernoulli posteriors and Yin et al. TruthFinder co-estimation.
    """

    TIER_PRIORS: Dict[str, Tuple[float, float, float]] = {
        "primary_verified": (12.0, 1.0, 0.96),
        "official_docs": (9.0, 1.0, 0.92),
        "peer_reviewed": (8.0, 1.0, 0.90),
        "web_general": (4.0, 2.0, 0.70),
        "unverified": (2.0, 2.0, 0.50),
    }

    TRUSTED_DOMAINS = {
        "projectxhub.in": "primary_verified",
        "docs.projectxhub.in": "official_docs",
        "postgresql.org": "official_docs",
        "fastapi.tiangolo.com": "official_docs",
        "nextjs.org": "official_docs",
        "arxiv.org": "peer_reviewed",
    }

    def __init__(self) -> None:
        self._sources: Dict[str, KnowledgeSourceProfile] = {}

    def register_or_get_source(
        self,
        source_id: str,
        url_or_origin: Optional[str] = None,
        explicit_tier: Optional[str] = None,
    ) -> KnowledgeSourceProfile:
        if source_id in self._sources:
            return self._sources[source_id]

        origin = url_or_origin or source_id
        tier = explicit_tier or self._infer_tier_from_origin(origin)
        alpha, beta, prior = self.TIER_PRIORS.get(tier, self.TIER_PRIORS["web_general"])

        profile = KnowledgeSourceProfile(
            source_id=source_id,
            domain_or_origin=origin,
            source_tier=tier,
            alpha_corroborated=alpha,
            beta_contradicted=beta,
            authority_prior=prior,
        )
        self._sources[source_id] = profile
        return profile

    def record_verification_outcome(
        self, source_id: str, corroborated: bool, weight: float = 1.0
    ) -> KnowledgeSourceProfile:
        profile = self.register_or_get_source(source_id)
        if corroborated:
            profile.alpha_corroborated += max(0.1, weight)
        else:
            profile.beta_contradicted += max(0.1, weight * 1.5)  # Penalize falsehoods more sharply
        profile.last_evaluated_ts = time.time()
        return profile

    def compute_truthfinder_claim_probability(
        self, supporting_source_ids: List[str], contradicting_source_ids: List[str], dampening_gamma: float = 0.35
    ) -> float:
        """
        Computes TruthFinder multi-source belief probability:
        sigma(claim) = 1 / (1 + exp(-gamma * (sum_{s in S+} -ln(1 - t_s) - sum_{s in S-} -ln(1 - t_s))))
        """
        pos_implication = 0.0
        for sid in set(supporting_source_ids):
            t_s = min(0.99, self.register_or_get_source(sid).bayesian_trust_score)
            pos_implication += -math.log(1.0 - t_s)

        neg_implication = 0.0
        for sid in set(contradicting_source_ids):
            t_s = min(0.99, self.register_or_get_source(sid).bayesian_trust_score)
            neg_implication += -math.log(1.0 - t_s)

        net_score = dampening_gamma * (pos_implication - neg_implication)
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, net_score))))
        return round(prob, 4)

    def _infer_tier_from_origin(self, origin: str) -> str:
        low = origin.lower().strip()
        if low.startswith(("http://", "https://")):
            host = (urlparse(low).hostname or "").lstrip("www.")
            if host in self.TRUSTED_DOMAINS:
                return self.TRUSTED_DOMAINS[host]
            if host.endswith((".gov", ".edu", ".ac.in")):
                return "peer_reviewed"
            return "web_general"
        if low in self.TRUSTED_DOMAINS:
            return self.TRUSTED_DOMAINS[low]
        return "official_docs" if "system" in low or "lumo" in low else "web_general"
