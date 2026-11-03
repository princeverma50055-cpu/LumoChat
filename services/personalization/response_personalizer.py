from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

try:  # dual-import-guard
    from .adaptive_tone import CalibratedToneDirective
except ImportError:
    from adaptive_tone import CalibratedToneDirective
try:  # dual-import-guard
    from .language_adaptation import LanguageAdaptationProfile
except ImportError:
    from language_adaptation import LanguageAdaptationProfile
try:  # dual-import-guard
    from .preference_learning import LearnedPreferenceVector
except ImportError:
    from preference_learning import LearnedPreferenceVector
try:  # dual-import-guard
    from .user_intelligence import UserIntelligenceProfile
except ImportError:
    from user_intelligence import UserIntelligenceProfile


@dataclass
class PersonalizedPromptInjection:
    system_directive_block: str
    target_temperature: float
    target_max_tokens: int
    applied_traits: List[str] = field(default_factory=list)


class ResponsePersonalizer:
    """
    Compiles user competency, learned preference weights, tone directives, and
    language registers into LLM generation parameters and post-processes outputs.
    """

    BANNED_META_PREFACES = re.compile(
        r"^(?:Since you|Based on your|Given your|According to your profile|As you mentioned earlier)[^.\n]*[.,]\s*",
        re.IGNORECASE,
    )

    BANNED_CHEERLEADING_OPENERS = re.compile(
        r"^(?:Certainly!|Sure thing!|Great question!|Absolutely!|Here is a list of[^:\n]*:)\s*",
        re.IGNORECASE,
    )

    def build_generation_conditioning(
        self,
        profile: UserIntelligenceProfile,
        preferences: LearnedPreferenceVector,
        tone: CalibratedToneDirective,
        lang: LanguageAdaptationProfile,
    ) -> PersonalizedPromptInjection:
        w = preferences.weights
        traits: List[str] = [
            f"expertise={profile.global_expertise_tier}",
            f"tone={tone.tone_archetype}",
            f"lang={lang.primary_language}",
        ]

        directives: List[str] = [
            tone.system_tone_instruction,
            lang.response_language_directive,
            "Never preface personal context with 'Since you', 'Based on your', or 'Given your'.",
            "Start sentence 1 directly with substantive technical content or the deliverable.",
        ]

        if w.get("code_completeness", 0.8) >= 0.75:
            directives.append(
                "Deliver complete, fully implemented, runnable production code without placeholder comments or TODOs."
            )
            traits.append("full_production_code")

        if w.get("architectural_rigor", 0.8) >= 0.75:
            directives.append(
                "Include type annotations, error handling, and brief architectural summary tables where applicable."
            )
            traits.append("high_architectural_rigor")

        if profile.established_tech_stack:
            stack_str = ", ".join(profile.established_tech_stack[:8])
            directives.append(
                f"When selecting default frameworks or examples, align naturally with: {stack_str}."
            )

        # Tune sampling temperature & token budget to task/preference profile
        temp = 0.20 if w.get("code_completeness", 0.8) >= 0.80 else 0.45
        max_toks = 8192 if w.get("verbosity_level", 0.8) >= 0.65 else 2048

        block = "### LUMO Personalized Generation Contract\n" + "\n".join(
            f"- {d}" for d in directives
        )

        return PersonalizedPromptInjection(
            system_directive_block=block,
            target_temperature=temp,
            target_max_tokens=max_toks,
            applied_traits=traits,
        )

    def post_process_response(self, raw_response: str) -> str:
        """Strips robotic cheerleading openers and forbidden meta-personalization prefaces."""
        cleaned = raw_response.strip()
        cleaned = self.BANNED_CHEERLEADING_OPENERS.sub("", cleaned)
        cleaned = self.BANNED_META_PREFACES.sub("", cleaned)
        return cleaned.strip()
