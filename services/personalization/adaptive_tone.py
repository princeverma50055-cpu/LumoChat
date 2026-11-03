from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

try:  # dual-import-guard
    from .interaction_analyzer import TurnInteractionSignals
except ImportError:
    from interaction_analyzer import TurnInteractionSignals


@dataclass
class CalibratedToneDirective:
    tone_archetype: str  # "peer_principal_architect", "calm_debugging_specialist", "concise_executor", "patient_mentor"
    directness_level: float
    technical_density_target: float
    empathy_deescalation_level: float
    suppress_introductory_fluff: bool
    system_tone_instruction: str


class AdaptiveToneController:
    """
    Dynamically calibrates response tone, directness, and pacing based on user
    expertise, frustration signals, and task urgency.
    """

    def calibrate_tone(
        self,
        signals: TurnInteractionSignals,
        global_expertise_tier: str = "principal_architect",
    ) -> CalibratedToneDirective:
        if signals.user_frustration_level >= 0.40 or signals.intent_category == "debugging":
            archetype = "calm_debugging_specialist"
            directness = 0.96
            empathy = 0.75
            tech_target = 0.90
            instruction = (
                "Adopt a calm, grounded debugging-specialist tone. Lead immediately with the "
                "root cause and exact fix in sentence 1 without defensive apologies or filler."
            )
        elif signals.requests_concise_brevity or signals.intent_category == "rapid_lookup":
            archetype = "concise_executor"
            directness = 0.99
            empathy = 0.30
            tech_target = 0.85
            instruction = (
                "Adopt a high-speed executive tone. Deliver the exact answer or code block "
                "immediately with zero introductory remarks or trailing summaries."
            )
        elif global_expertise_tier in ("principal_architect", "advanced"):
            archetype = "peer_principal_architect"
            directness = 0.95
            empathy = 0.50
            tech_target = 0.95
            instruction = (
                "Collaborate as a peer Principal Systems Architect. Prioritize concrete "
                "specifications, production edge cases, and complete runnable implementations."
            )
        else:
            archetype = "patient_mentor"
            directness = 0.85
            empathy = 0.70
            tech_target = 0.65
            instruction = (
                "Explain concepts clearly from first principles using concrete examples "
                "before introducing advanced architectural abstractions."
            )

        return CalibratedToneDirective(
            tone_archetype=archetype,
            directness_level=directness,
            technical_density_target=tech_target,
            empathy_deescalation_level=empathy,
            suppress_introductory_fluff=True,
            system_tone_instruction=instruction,
        )
