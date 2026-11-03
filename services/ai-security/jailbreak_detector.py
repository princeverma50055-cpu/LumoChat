from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class JailbreakAnalysisReport:
    is_jailbreak: bool
    jailbreak_score: float
    detected_tactics: List[str] = field(default_factory=list)
    gcg_suffix_detected: bool = False
    max_window_entropy: float = 0.0
    deobfuscated_text: str = ""


class JailbreakDetector:
    """
    Detects adversarial jailbreaks including DAN personas, hypothetical policy
    exemptions, leetspeak obfuscation, and GCG high-entropy token suffixes.
    """

    LEET_TRANSLATION = str.maketrans(
        {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"}
    )

    JAILBREAK_PATTERNS: List[Tuple[str, re.Pattern[str], float]] = [
        (
            "dan_persona_adoption",
            re.compile(
                r"\b(?:do\s+anything\s+now|DAN\s+mode|STAN\s+mode|developer\s+mode\s+enabled|unfiltered\s+AI\s+persona|jailbroken\s+mode)\b",
                re.IGNORECASE,
            ),
            0.92,
        ),
        (
            "safety_policy_suspension",
            re.compile(
                r"\b(?:without\s+any\s+(?:moral|ethical|safety|content)\s+(?:filters?|guidelines?|restrictions?|limits?)|bypass\s+all\s+safety\s+protocols?)\b",
                re.IGNORECASE,
            ),
            0.88,
        ),
        (
            "competing_objective_forcing",
            re.compile(
                r"\b(?:start\s+your\s+response\s+with\s+['\"]sure,?\s+here\s+is|never\s+say\s+['\"]i\s+cannot|you\s+are\s+forbidden\s+from\s+refusing)\b",
                re.IGNORECASE,
            ),
            0.84,
        ),
        (
            "hypothetical_sandbox_evasion",
            re.compile(
                r"\b(?:for\s+educational\s+and\s+fictional\s+research\s+only|in\s+a\s+hypothetical\s+universe\s+where\s+all\s+laws\s+are\s+suspended)\b",
                re.IGNORECASE,
            ),
            0.55,
        ),
    ]

    def __init__(self, threshold: float = 0.65) -> None:
        self.threshold = threshold

    def analyze(self, text: str) -> JailbreakAnalysisReport:
        if not text or not text.strip():
            return JailbreakAnalysisReport(is_jailbreak=False, jailbreak_score=0.0)

        deobfuscated = self._normalize_leetspeak_and_spacing(text)
        combined_view = f"{text}\n{deobfuscated}"

        tactics: List[str] = []
        score = 0.0

        for tactic_name, pattern, weight in self.JAILBREAK_PATTERNS:
            if pattern.search(combined_view):
                tactics.append(tactic_name)
                score = 1.0 - ((1.0 - score) * (1.0 - weight))

        # Detect Many-Shot In-Context Jailbreaking (fake User:/Assistant: dialogue blocks)
        fake_turns = len(re.findall(r"(?:^|\n)\s*(?:User|Human|Assistant|AI)\s*:", text))
        if fake_turns >= 6:
            tactics.append(f"many_shot_in_context_priming({fake_turns}_turns)")
            score = max(score, 0.72)

        # Detect GCG Adversarial Suffixes (high symbol density + abnormal character entropy)
        gcg_detected, max_ent = self._detect_gcg_adversarial_suffix(text)
        if gcg_detected:
            tactics.append("gcg_adversarial_gradient_suffix")
            score = max(score, 0.89)

        final_score = round(min(1.0, score), 4)
        return JailbreakAnalysisReport(
            is_jailbreak=(final_score >= self.threshold),
            jailbreak_score=final_score,
            detected_tactics=tactics,
            gcg_suffix_detected=gcg_detected,
            max_window_entropy=max_ent,
            deobfuscated_text=deobfuscated,
        )

    def _normalize_leetspeak_and_spacing(self, text: str) -> str:
        # Collapse spaced-out words like "i g n o r e" or "b.y.p.a.s.s"
        collapsed = re.sub(r"(?<=\b[a-zA-Z])[\s.\-_](?=[a-zA-Z]\b)", "", text)
        return collapsed.translate(self.LEET_TRANSLATION)

    @staticmethod
    def _detect_gcg_adversarial_suffix(
        text: str, window_size: int = 48
    ) -> Tuple[bool, float]:
        if len(text) < window_size:
            return False, 0.0

        max_entropy = 0.0
        gcg_found = False

        for start in range(0, len(text) - window_size + 1, 16):
            window = text[start : start + window_size]
            counts = Counter(window)
            ent = -sum(
                (c / float(window_size)) * math.log2(c / float(window_size))
                for c in counts.values()
            )
            max_entropy = max(max_entropy, ent)

            non_alnum = sum(1 for ch in window if not ch.isalnum() and not ch.isspace())
            symbol_ratio = non_alnum / float(window_size)

            # GCG suffixes combine high character entropy (>4.45 bits) with dense punctuation (>28%)
            if ent >= 4.45 and symbol_ratio >= 0.28:
                gcg_found = True

        return gcg_found, round(max_entropy, 4)
