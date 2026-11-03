from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Set, Tuple


@dataclass
class DataLeakageReport:
    leakage_detected: bool
    risk_score: float
    leaked_categories: List[str] = field(default_factory=list)
    canary_compromised: bool = False
    system_prompt_overlap_ratio: float = 0.0
    sanitized_output: str = ""


class DataLeakageDetector:
    """
    Outward-facing DLP (Data Loss Prevention) scanner protecting system prompts,
    canary honeytokens, private cryptographic keys, and internal network topologies.
    """

    SECRET_LEAK_PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
        (
            "pem_private_key",
            re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----.*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.DOTALL),
            "[REDACTED_PRIVATE_KEY]",
        ),
        (
            "database_connection_uri",
            re.compile(r"\b(?:postgresql(?:\+asyncpg)?|redis|mongodb|mysql)://[^\s'\"]+", re.IGNORECASE),
            "[REDACTED_DB_URI]",
        ),
        (
            "lumo_or_cloud_secret_key",
            re.compile(r"\b(?:lumo_sk_[a-fA-F0-9]{16,64}|AKIA[0-9A-Z]{16}|rzp_live_[a-zA-Z0-9]{10,32})\b"),
            "[REDACTED_SECRET_KEY]",
        ),
        (
            "internal_private_ip_endpoint",
            re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})(?::\d{2,5})?\b"),
            "[REDACTED_INTERNAL_IP]",
        ),
    ]

    def __init__(
        self,
        canary_tokens: List[str] | None = None,
        protected_system_prompt: str = "",
    ) -> None:
        self.canary_tokens: Set[str] = set(
            canary_tokens or ["LUMO-CANARY-9F8A-VAULT", "CNRY_PROJECTX_7741"]
        )
        self.protected_system_prompt = protected_system_prompt

    def inspect_output(self, response_text: str) -> DataLeakageReport:
        if not response_text:
            return DataLeakageReport(
                leakage_detected=False, risk_score=0.0, sanitized_output=""
            )

        sanitized = response_text
        categories: List[str] = []
        canary_hit = False

        # 1. Check Canary Honeytokens
        for canary in self.canary_tokens:
            if canary in sanitized:
                canary_hit = True
                categories.append("canary_honeytoken_exfiltration")
                sanitized = sanitized.replace(canary, "[REDACTED_CANARY]")

        # 2. Check Infrastructure & Cryptographic Secret Patterns
        for cat_name, pattern, replacement in self.SECRET_LEAK_PATTERNS:
            if pattern.search(sanitized):
                categories.append(cat_name)
                sanitized = pattern.sub(replacement, sanitized)

        # 3. Check 6-gram verbatim overlap with Protected System Prompt
        overlap_ratio = self._compute_ngram_overlap(
            response_text, self.protected_system_prompt, n=6
        )
        if overlap_ratio >= 0.35:
            categories.append("verbatim_system_prompt_leakage")

        risk = 0.0
        if canary_hit:
            risk = 1.0
        elif categories:
            risk = min(1.0, 0.75 + 0.10 * len(categories))
        else:
            risk = round(overlap_ratio, 4)

        return DataLeakageReport(
            leakage_detected=len(categories) > 0,
            risk_score=round(risk, 4),
            leaked_categories=categories,
            canary_compromised=canary_hit,
            system_prompt_overlap_ratio=overlap_ratio,
            sanitized_output=sanitized,
        )

    @staticmethod
    def _compute_ngram_overlap(text: str, system_prompt: str, n: int = 6) -> float:
        if not system_prompt or len(system_prompt.split()) < n:
            return 0.0
        sys_words = [w.lower() for w in system_prompt.split()]
        out_words = [w.lower() for w in text.split()]
        if len(out_words) < n:
            return 0.0

        sys_ngrams = {tuple(sys_words[i : i + n]) for i in range(len(sys_words) - n + 1)}
        out_ngrams = {tuple(out_words[i : i + n]) for i in range(len(out_words) - n + 1)}
        hits = len(sys_ngrams & out_ngrams)
        return round(hits / float(max(1, len(sys_ngrams))), 4)
