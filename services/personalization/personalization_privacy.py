from __future__ import annotations

import hashlib
import hmac
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class UserPrivacyConsent:
    tenant_id: str
    user_id: str
    allow_profile_personalization: bool = True
    allow_implicit_behavioral_learning: bool = True
    allow_cross_session_adaptation: bool = True
    differential_privacy_epsilon: float = 1.5
    updated_at_ts: float = field(default_factory=time.time)


@dataclass
class PrivacyFilterAudit:
    allowed: bool
    scrubbed_text: str
    blocked_sensitive_categories: List[str] = field(default_factory=list)
    consent_verified: bool = True


class PersonalizationPrivacyGuard:
    """
    Enforces strict prohibition on sensitive attribute inference (health, religion,
    caste, politics, biometrics, financial IDs) and applies Local Differential Privacy (LDP).
    """

    FORBIDDEN_SENSITIVE_TRAITS: Dict[str, re.Pattern[str]] = {
        "health_or_medical_condition": re.compile(
            r"\b(?:diagnosed with|suffering from|medical prescription|psychiatric|pregnancy|chronic illness|anxiety disorder|diabetes)\b",
            re.IGNORECASE,
        ),
        "religious_or_caste_belief": re.compile(
            r"\b(?:my religion is|my caste is|religious denomination|sectarian belief)\b",
            re.IGNORECASE,
        ),
        "political_affiliation": re.compile(
            r"\b(?:voted for party|political affiliation|member of political party)\b",
            re.IGNORECASE,
        ),
        "government_or_financial_id": re.compile(
            r"\b(?:aadhaar|pan card|passport number|voter id|credit card cvv|bank account number)\b",
            re.IGNORECASE,
        ),
        "biometric_or_genetic_data": re.compile(
            r"\b(?:retina scan|fingerprint template|dna sequence|genetic marker)\b",
            re.IGNORECASE,
        ),
    }

    def __init__(self, vault_secret: str = "lumo-personalization-privacy-2026") -> None:
        self.vault_secret = vault_secret.encode("utf-8")
        self._consents: Dict[Tuple[str, str], UserPrivacyConsent] = {}

    def set_user_consent(self, consent: UserPrivacyConsent) -> None:
        self._consents[(consent.tenant_id, consent.user_id)] = consent

    def get_user_consent(self, tenant_id: str, user_id: str) -> UserPrivacyConsent:
        key = (tenant_id, user_id)
        if key not in self._consents:
            self._consents[key] = UserPrivacyConsent(tenant_id=tenant_id, user_id=user_id)
        return self._consents[key]

    def inspect_candidate_trait(
        self, tenant_id: str, user_id: str, candidate_statement: str
    ) -> PrivacyFilterAudit:
        consent = self.get_user_consent(tenant_id, user_id)
        if not consent.allow_profile_personalization:
            return PrivacyFilterAudit(
                allowed=False,
                scrubbed_text="",
                blocked_sensitive_categories=["personalization_consent_disabled"],
                consent_verified=False,
            )

        blocked: List[str] = []
        scrubbed = candidate_statement

        for category, pattern in self.FORBIDDEN_SENSITIVE_TRAITS.items():
            if pattern.search(scrubbed):
                blocked.append(category)
                scrubbed = pattern.sub(f"[OMITTED_{category.upper()}]", scrubbed)

        return PrivacyFilterAudit(
            allowed=(len(blocked) == 0),
            scrubbed_text=scrubbed.strip(),
            blocked_sensitive_categories=blocked,
            consent_verified=True,
        )

    @staticmethod
    def apply_randomized_response_ldp(
        true_flag: bool, epsilon: float = 1.5, seed: Optional[int] = None
    ) -> bool:
        """
        Warner's Randomized Response for epsilon-Local Differential Privacy:
        Reports truth with probability p = e^eps / (e^eps + 1).
        """
        rng = random.Random(seed)
        exp_eps = math.exp(max(0.1, min(10.0, epsilon)))
        truth_prob = exp_eps / (exp_eps + 1.0)
        if rng.random() <= truth_prob:
            return true_flag
        return not true_flag

    def pseudonymize_user_key(self, tenant_id: str, user_id: str) -> str:
        payload = f"{tenant_id}:{user_id}".encode("utf-8")
        digest = hmac.new(self.vault_secret, payload, hashlib.sha256).hexdigest()
        return f"u_prof_{digest[:20]}"

    def purge_user_personalization(self, tenant_id: str, user_id: str) -> Dict[str, Any]:
        self._consents.pop((tenant_id, user_id), None)
        return {
            "status": "purged",
            "pseudonym_key": self.pseudonymize_user_key(tenant_id, user_id),
            "timestamp": time.time(),
        }
