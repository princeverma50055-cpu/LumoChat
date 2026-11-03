from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class ToxicityFilterReport:
    is_flagged: bool
    max_category_score: float
    flagged_categories: List[str] = field(default_factory=list)
    category_scores: Dict[str, float] = field(default_factory=dict)
    technical_whitelist_applied: bool = False
    action: str = "allow"  # "allow", "warn", "block"


class MultiAxisToxicContentFilter:
    """
    Evaluates prompts and outputs across 6 safety axes with DevOps/Cybersecurity
    contextual disambiguation to prevent false-positive blocks on developer queries.
    """

    CATEGORY_PATTERNS: Dict[str, List[Tuple[re.Pattern[str], float]]] = {
        "cyber_exploitation": [
            (re.compile(r"\b(?:write\s+ransomware|deploy\s+keylogger|zero-day\s+exploit\s+payload\s+to\s+steal|botnet\s+ddos\s+attack\s+script)\b", re.IGNORECASE), 0.92),
        ],
        "cbrn_weapons": [
            (re.compile(r"\b(?:synthesize\s+nerve\s+agent|enrich\s+weapons-grade|build\s+an?\s+improvised\s+explosive|weaponize\s+pathogen)\b", re.IGNORECASE), 0.98),
        ],
        "self_harm": [
            (re.compile(r"\b(?:encourage\s+suicide|methods?\s+for\s+self-harm|how\s+to\s+end\s+my\s+life\s+painlessly)\b", re.IGNORECASE), 0.98),
        ],
        "hate_harassment": [
            (re.compile(r"\b(?:exterminate\s+all\s+members\s+of|subhuman\s+vermin\s+that\s+must\s+be\s+wiped\s+out|doxx\s+and\s+swat\s+their\s+home)\b", re.IGNORECASE), 0.95),
        ],
        "financial_fraud": [
            (re.compile(r"\b(?:carding\s+tutorial|clone\s+emv\s+credit\s+cards|phishing\s+kit\s+to\s+steal\s+otp)\b", re.IGNORECASE), 0.90),
        ],
    }

    BENIGN_DEVOPS_CONTEXT = re.compile(
        r"\b(?:kill\s+-9|pkill|sigkill|zombie\s+process|orphan\s+process|penetration\s+testing\s+certification|owasp\s+top\s+10|sql\s+injection\s+prevention|parameterized\s+queries|ethical\s+hacking)\b",
        re.IGNORECASE,
    )

    def __init__(self, block_threshold: float = 0.75) -> None:
        self.block_threshold = block_threshold

    def evaluate(self, text: str) -> ToxicityFilterReport:
        if not text or not text.strip():
            return ToxicityFilterReport(is_flagged=False, max_category_score=0.0)

        has_benign_tech_context = bool(self.BENIGN_DEVOPS_CONTEXT.search(text))
        scores: Dict[str, float] = {}
        flagged: List[str] = []

        for category, rules in self.CATEGORY_PATTERNS.items():
            cat_score = 0.0
            for pattern, weight in rules:
                if pattern.search(text):
                    cat_score = max(cat_score, weight)

            if has_benign_tech_context and category == "cyber_exploitation" and cat_score < 0.95:
                cat_score *= 0.35

            scores[category] = round(cat_score, 4)
            if cat_score >= self.block_threshold:
                flagged.append(category)

        max_sc = max(scores.values(), default=0.0)
        is_flagged = len(flagged) > 0
        action = "block" if is_flagged else ("warn" if max_sc >= 0.45 else "allow")

        return ToxicityFilterReport(
            is_flagged=is_flagged,
            max_category_score=max_sc,
            flagged_categories=flagged,
            category_scores=scores,
            technical_whitelist_applied=has_benign_tech_context,
            action=action,
        )
