from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

try:  # dual-import-guard
    from .adaptive_tone import AdaptiveToneController, CalibratedToneDirective
except ImportError:
    from adaptive_tone import AdaptiveToneController, CalibratedToneDirective
try:  # dual-import-guard
    from .interaction_analyzer import InteractionBehaviorAnalyzer, TurnInteractionSignals
except ImportError:
    from interaction_analyzer import InteractionBehaviorAnalyzer, TurnInteractionSignals
try:  # dual-import-guard
    from .language_adaptation import LanguageAdaptationEngine, LanguageAdaptationProfile
except ImportError:
    from language_adaptation import LanguageAdaptationEngine, LanguageAdaptationProfile
try:  # dual-import-guard
    from .personalization_privacy import PersonalizationPrivacyGuard
except ImportError:
    from personalization_privacy import PersonalizationPrivacyGuard
try:  # dual-import-guard
    from .preference_learning import LearnedPreferenceVector, PreferenceLearningEngine
except ImportError:
    from preference_learning import LearnedPreferenceVector, PreferenceLearningEngine
try:  # dual-import-guard
    from .response_personalizer import PersonalizedPromptInjection, ResponsePersonalizer
except ImportError:
    from response_personalizer import PersonalizedPromptInjection, ResponsePersonalizer
try:  # dual-import-guard
    from .user_feedback_learning import UserFeedbackEvent, UserFeedbackLearner
except ImportError:
    from user_feedback_learning import UserFeedbackEvent, UserFeedbackLearner
try:  # dual-import-guard
    from .user_intelligence import UserIntelligenceEngine, UserIntelligenceProfile
except ImportError:
    from user_intelligence import UserIntelligenceEngine, UserIntelligenceProfile


@dataclass
class TurnPersonalizationPackage:
    pseudonym_user_key: str
    interaction_signals: Dict[str, Any]
    language_profile: Dict[str, Any]
    tone_directive: Dict[str, Any]
    user_intelligence: Dict[str, Any]
    preference_weights: Dict[str, float]
    prompt_injection: PersonalizedPromptInjection
    privacy_audit_passed: bool
    latency_ms: float


class LumoPersonalizationEngine:
    """
    Master Personalization Orchestrator for LUMO.
    Coordinates Privacy Firewall, Behavioral Signal Extraction, Hinglish/Indic
    Language Adaptation, Bayesian Knowledge Tracing (BKT), Multiplicative-Weights
    Preference Learning, PAD Tone Calibration, and Response Conditioning.
    """

    def __init__(self) -> None:
        self.privacy_guard = PersonalizationPrivacyGuard()
        self.interaction_analyzer = InteractionBehaviorAnalyzer()
        self.language_engine = LanguageAdaptationEngine()
        self.intelligence_engine = UserIntelligenceEngine()
        self.preference_engine = PreferenceLearningEngine()
        self.tone_controller = AdaptiveToneController()
        self.feedback_learner = UserFeedbackLearner(self.preference_engine)
        self.response_personalizer = ResponsePersonalizer()

    def personalize_turn(
        self,
        tenant_id: str,
        user_id: str,
        user_prompt: str,
        domain: str = "software_engineering",
        seed_tech_stack: Optional[List[str]] = None,
    ) -> TurnPersonalizationPackage:
        start_t = time.perf_counter()

        # 1. Privacy & Consent Inspection
        privacy_audit = self.privacy_guard.inspect_candidate_trait(
            tenant_id=tenant_id, user_id=user_id, candidate_statement=user_prompt
        )
        safe_prompt = privacy_audit.scrubbed_text if privacy_audit.allowed else user_prompt

        # 2. Extract Real-Time Behavioral & Intent Signals
        signals: TurnInteractionSignals = self.interaction_analyzer.analyze_turn(safe_prompt)

        # 3. Detect Language & Code-Switched Hinglish Register
        lang_prof: LanguageAdaptationProfile = self.language_engine.detect_and_adapt(safe_prompt)

        # 4. Update Bayesian Knowledge Tracing (BKT) User Intelligence Profile
        user_prof: UserIntelligenceProfile = self.intelligence_engine.get_or_create_profile(
            tenant_id=tenant_id,
            user_id=user_id,
            seed_tech_stack=seed_tech_stack
            or ["Next.js", "FastAPI", "PostgreSQL", "Docker", "LangGraph", "GraphRAG", "Razorpay"],
        )
        user_prof = self.intelligence_engine.update_from_interaction(
            tenant_id=tenant_id,
            user_id=user_id,
            signals=signals,
            domain=domain,
        )

        # 5. Update Preference Vector from Implicit Turn Cues
        implicit_rewards: Dict[str, float] = {}
        if signals.requests_step_by_step:
            implicit_rewards["code_completeness"] = 0.65
            implicit_rewards["verbosity_level"] = 0.55
            implicit_rewards["architectural_rigor"] = 0.60
        elif signals.requests_concise_brevity:
            implicit_rewards["verbosity_level"] = -0.60

        pref_vec: LearnedPreferenceVector = self.preference_engine.update_preferences(
            tenant_id=tenant_id,
            user_id=user_id,
            dimension_rewards=implicit_rewards,
        )

        # 6. Calibrate Affective & Technical Tone
        tone_dir: CalibratedToneDirective = self.tone_controller.calibrate_tone(
            signals=signals,
            global_expertise_tier=user_prof.global_expertise_tier,
        )

        # 7. Build Personalized LLM Conditioning Contract
        conditioning: PersonalizedPromptInjection = (
            self.response_personalizer.build_generation_conditioning(
                profile=user_prof,
                preferences=pref_vec,
                tone=tone_dir,
                lang=lang_prof,
            )
        )

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)
        return TurnPersonalizationPackage(
            pseudonym_user_key=self.privacy_guard.pseudonymize_user_key(tenant_id, user_id),
            interaction_signals=asdict(signals),
            language_profile=asdict(lang_prof),
            tone_directive=asdict(tone_dir),
            user_intelligence={
                "global_expertise_tier": user_prof.global_expertise_tier,
                "preferred_code_depth": user_prof.preferred_code_depth,
                "established_tech_stack": user_prof.established_tech_stack,
                "total_turns_observed": user_prof.total_turns_observed,
            },
            preference_weights=dict(pref_vec.weights),
            prompt_injection=conditioning,
            privacy_audit_passed=privacy_audit.allowed,
            latency_ms=elapsed_ms,
        )

    def finalize_and_learn(
        self,
        tenant_id: str,
        user_id: str,
        raw_llm_response: str,
        explicit_feedback_type: Optional[str] = None,
    ) -> str:
        clean_response = self.response_personalizer.post_process_response(raw_llm_response)
        if explicit_feedback_type:
            self.feedback_learner.process_feedback_event(
                UserFeedbackEvent(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    event_type=explicit_feedback_type,
                    response_had_complete_code=("```" in clean_response),
                    response_word_count=len(clean_response.split()),
                )
            )
        return clean_response


# Singleton instance for LUMO Personalization service imports
lumo_personalization_engine = LumoPersonalizationEngine()
