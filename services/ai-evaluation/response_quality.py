from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ResponseQualityReport:
    overall_quality_score: float
    coherence_score: float
    conciseness_score: float
    instruction_adherence_score: float
    structural_formatting_score: float
    distinct_2_diversity: float
    dimension_breakdown: Dict[str, float] = field(default_factory=dict)


class ResponseQualityEvaluator:
    """
    Multi-rubric response quality evaluator measuring Coherence, Conciseness,
    Constraint Adherence, Structural Clarity, and Distinct-2 Lexical Diversity.
    """

    FLUFF_PHRASES = (
        "as an ai language model",
        "here is a list of",
        "it is important to remember that",
        "in conclusion",
        "i hope this helps",
    )

    def evaluate_quality(
        self,
        prompt: str,
        response: str,
        required_constraints: Optional[List[str]] = None,
    ) -> ResponseQualityReport:
        if not response or not response.strip():
            return ResponseQualityReport(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        coherence = self._score_coherence(response)
        conciseness = self._score_conciseness(response)
        adherence = self._score_constraint_adherence(response, required_constraints or [])
        formatting = self._score_structural_formatting(prompt, response)
        distinct_2 = self._compute_distinct_n(response, n=2)

        overall = round(
            0.25 * coherence
            + 0.20 * conciseness
            + 0.30 * adherence
            + 0.15 * formatting
            + 0.10 * min(1.0, distinct_2 * 1.15),
            4,
        )

        breakdown = {
            "coherence": coherence,
            "conciseness": conciseness,
            "instruction_adherence": adherence,
            "structural_formatting": formatting,
            "distinct_2_diversity": distinct_2,
        }

        return ResponseQualityReport(
            overall_quality_score=overall,
            coherence_score=coherence,
            conciseness_score=conciseness,
            instruction_adherence_score=adherence,
            structural_formatting_score=formatting,
            distinct_2_diversity=distinct_2,
            dimension_breakdown=breakdown,
        )

    @staticmethod
    def _score_coherence(text: str) -> float:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 3]
        if len(sentences) <= 1:
            return 0.92
        overlaps = 0
        for i in range(len(sentences) - 1):
            s1 = {w.lower() for w in re.findall(r"\w+", sentences[i]) if len(w) > 3}
            s2 = {w.lower() for w in re.findall(r"\w+", sentences[i + 1]) if len(w) > 3}
            if s1 & s2:
                overlaps += 1
        continuity = overlaps / float(len(sentences) - 1)
        return round(min(1.0, 0.72 + 0.28 * continuity), 4)

    def _score_conciseness(self, text: str) -> float:
        low = text.lower()
        fluff_hits = sum(1 for phrase in self.FLUFF_PHRASES if phrase in low)
        penalty = fluff_hits * 0.15
        return round(max(0.30, 1.0 - penalty), 4)

    @staticmethod
    def _score_constraint_adherence(response: str, constraints: List[str]) -> float:
        if not constraints:
            return 0.95
        low_resp = response.lower()
        satisfied = 0
        for c in constraints:
            terms = [w.lower() for w in re.findall(r"\w+", c) if len(w) > 3]
            if not terms or any(t in low_resp for t in terms):
                satisfied += 1
        return round(satisfied / float(len(constraints)), 4)

    @staticmethod
    def _score_structural_formatting(prompt: str, response: str) -> float:
        score = 0.85
        if "**" in response or "###" in response or "- " in response or "```" in response:
            score += 0.12
        if "code" in prompt.lower() and "```" in response:
            score += 0.03
        return round(min(1.0, score), 4)

    @staticmethod
    def _compute_distinct_n(text: str, n: int = 2) -> float:
        tokens = [w.lower() for w in re.findall(r"\w+", text)]
        if len(tokens) < n:
            return 1.0
        ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        return round(len(set(ngrams)) / float(len(ngrams)), 4)
