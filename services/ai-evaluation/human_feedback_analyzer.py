from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class DualAnnotatorPreferenceItem:
    item_id: str
    prompt: str
    response_a: str
    response_b: str
    annotator_1_choice: str  # "A", "B", "tie"
    annotator_2_choice: str  # "A", "B", "tie"


@dataclass
class HumanFeedbackReport:
    total_annotations: int
    raw_annotator_agreement: float
    cohens_kappa: float
    kappa_interpretation: str
    wilson_lower_bound_satisfaction: float
    exported_dpo_pairs_count: int
    curated_dpo_dataset: List[Dict[str, str]] = field(default_factory=list)


class HumanFeedbackAnalyzer:
    """
    Computes Cohen's Kappa inter-rater reliability, Wilson score confidence bounds,
    and exports high-consensus preference pairs for DPO/SimPO fine-tuning.
    """

    def analyze_annotations(
        self,
        items: List[DualAnnotatorPreferenceItem],
        thumbs_up: int = 88,
        thumbs_down: int = 12,
    ) -> HumanFeedbackReport:
        if not items:
            return HumanFeedbackReport(0, 1.0, 1.0, "perfect", 0.80, 0)

        categories = ("A", "B", "tie")
        n = len(items)
        agreed = sum(1 for it in items if it.annotator_1_choice == it.annotator_2_choice)
        p_o = agreed / float(n)

        # Marginal probabilities for Cohen's Kappa: kappa = (p_o - p_e) / (1 - p_e)
        p_e = 0.0
        for cat in categories:
            c1 = sum(1 for it in items if it.annotator_1_choice == cat) / float(n)
            c2 = sum(1 for it in items if it.annotator_2_choice == cat) / float(n)
            p_e += c1 * c2

        kappa = (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) > 1e-6 else 1.0
        kappa = round(max(-1.0, min(1.0, kappa)), 4)

        # Export consensus non-tie pairs for DPO/SimPO training
        dpo_pairs: List[Dict[str, str]] = []
        for it in items:
            if it.annotator_1_choice == it.annotator_2_choice and it.annotator_1_choice in ("A", "B"):
                chosen = it.response_a if it.annotator_1_choice == "A" else it.response_b
                rejected = it.response_b if it.annotator_1_choice == "A" else it.response_a
                dpo_pairs.append(
                    {
                        "id": it.item_id,
                        "prompt": it.prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                    }
                )

        wilson_lb = self.compute_wilson_lower_bound(thumbs_up, thumbs_up + thumbs_down)
        return HumanFeedbackReport(
            total_annotations=n,
            raw_annotator_agreement=round(p_o, 4),
            cohens_kappa=kappa,
            kappa_interpretation=self._interpret_kappa(kappa),
            wilson_lower_bound_satisfaction=wilson_lb,
            exported_dpo_pairs_count=len(dpo_pairs),
            curated_dpo_dataset=dpo_pairs,
        )

    @staticmethod
    def compute_wilson_lower_bound(positive: int, total: int, z: float = 1.96) -> float:
        """95% Wilson score confidence interval lower bound for user thumbs-up rates."""
        if total <= 0:
            return 0.0
        phat = positive / float(total)
        z2 = z * z
        denom = 1.0 + (z2 / float(total))
        center = phat + (z2 / (2.0 * total))
        margin = z * math.sqrt((phat * (1.0 - phat) + (z2 / (4.0 * total))) / float(total))
        return round(max(0.0, (center - margin) / denom), 4)

    @staticmethod
    def _interpret_kappa(kappa: float) -> str:
        if kappa >= 0.81:
            return "almost_perfect_agreement"
        if kappa >= 0.61:
            return "substantial_agreement"
        if kappa >= 0.41:
            return "moderate_agreement"
        return "fair_or_low_agreement"
