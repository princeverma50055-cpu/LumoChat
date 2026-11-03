from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

try:  # dual-import-guard
    from .preference_learning import LearnedPreferenceVector, PreferenceLearningEngine
except ImportError:
    from preference_learning import LearnedPreferenceVector, PreferenceLearningEngine


@dataclass
class UserFeedbackEvent:
    tenant_id: str
    user_id: str
    event_type: str  # "thumbs_up", "thumbs_down", "copied_code", "requested_more_detail", "requested_shorter", "regenerated"
    response_had_complete_code: bool = True
    response_word_count: int = 400
    custom_note: Optional[str] = None


class UserFeedbackLearner:
    """
    Translates explicit and implicit user feedback events into multi-dimensional
    preference reward signals and updates the user's preference vector.
    """

    def __init__(self, preference_engine: Optional[PreferenceLearningEngine] = None) -> None:
        self.preference_engine = preference_engine or PreferenceLearningEngine()

    def process_feedback_event(
        self, event: UserFeedbackEvent
    ) -> LearnedPreferenceVector:
        rewards: Dict[str, float] = {}

        if event.event_type == "copied_code":
            rewards["code_completeness"] = 0.85
            rewards["architectural_rigor"] = 0.50

        elif event.event_type == "requested_more_detail":
            rewards["code_completeness"] = 0.95
            rewards["verbosity_level"] = 0.80
            rewards["architectural_rigor"] = 0.85

        elif event.event_type == "requested_shorter":
            rewards["verbosity_level"] = -0.85

        elif event.event_type == "thumbs_up":
            rewards["code_completeness"] = 0.50 if event.response_had_complete_code else 0.10
            rewards["structured_formatting"] = 0.45
            rewards["architectural_rigor"] = 0.45

        elif event.event_type in ("thumbs_down", "regenerated"):
            if not event.response_had_complete_code:
                rewards["code_completeness"] = 0.75
            if event.response_word_count < 100:
                rewards["verbosity_level"] = 0.60

        return self.preference_engine.update_preferences(
            tenant_id=event.tenant_id,
            user_id=event.user_id,
            dimension_rewards=rewards,
        )
