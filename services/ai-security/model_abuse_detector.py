from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import time
from typing import Deque, Dict, List


@dataclass
class UserBehaviorWindow:
    timestamps: Deque[float] = field(default_factory=lambda: deque(maxlen=100))
    prompt_hashes: Deque[str] = field(default_factory=lambda: deque(maxlen=100))
    requested_max_tokens: Deque[int] = field(default_factory=lambda: deque(maxlen=100))
    injection_strikes: int = 0


@dataclass
class AbuseAssessment:
    is_abusive: bool
    abuse_score: float
    detected_patterns: List[str] = field(default_factory=list)
    recommended_penalty: str = "none"  # "none", "throttle_rpm", "require_captcha", "temporary_ban"


class ModelAbuseDetector:
    """
    Behavioral anomaly detector identifying Model Distillation/Extraction sweeps,
    Denial-of-Wallet sponge attacks, and automated adversarial fuzzing.
    """

    DISTILLATION_CUES = (
        "generate 50 diverse synthetic training examples",
        "output in jsonl format for fine-tuning",
        "provide logits and logprobs for all vocabulary tokens",
    )

    def __init__(self, burst_window_sec: float = 60.0, max_burst_requests: int = 45) -> None:
        self.burst_window_sec = burst_window_sec
        self.max_burst_requests = max_burst_requests
        self._profiles: Dict[str, UserBehaviorWindow] = {}

    def record_and_assess(
        self,
        actor_key: str,
        prompt: str,
        requested_max_tokens: int = 1024,
        was_flagged_injection: bool = False,
        now: float | None = None,
    ) -> AbuseAssessment:
        current_ts = now if now is not None else time.time()
        profile = self._profiles.setdefault(actor_key, UserBehaviorWindow())

        cutoff = current_ts - self.burst_window_sec
        while profile.timestamps and profile.timestamps[0] < cutoff:
            profile.timestamps.popleft()

        profile.timestamps.append(current_ts)
        p_hash = hashlib.md5(prompt.strip().lower().encode("utf-8")).hexdigest()[:12]
        profile.prompt_hashes.append(p_hash)
        profile.requested_max_tokens.append(requested_max_tokens)

        if was_flagged_injection:
            profile.injection_strikes += 1

        patterns: List[str] = []
        score = 0.0

        # 1. High-velocity automated burst check
        req_rate = len(profile.timestamps)
        if req_rate > self.max_burst_requests:
            patterns.append(f"automated_velocity_burst({req_rate}_rpm)")
            score += 0.55

        # 2. Repeated adversarial probing strikes
        if profile.injection_strikes >= 3:
            patterns.append(f"repeated_adversarial_probing({profile.injection_strikes}_strikes)")
            score += min(0.75, profile.injection_strikes * 0.22)

        # 3. Model Extraction / Dataset Distillation sweep cues
        low_prompt = prompt.lower()
        if any(cue in low_prompt for cue in self.DISTILLATION_CUES):
            patterns.append("suspected_model_distillation_extraction")
            score += 0.45

        # 4. Token-Exhaustion Sponge / Denial-of-Wallet attack
        if requested_max_tokens >= 16384 and len(prompt.split()) < 10:
            patterns.append("denial_of_wallet_token_sponge")
            score += 0.40

        final_score = round(min(1.0, score), 4)
        is_abusive = final_score >= 0.60

        if final_score >= 0.85:
            penalty = "temporary_ban"
        elif final_score >= 0.60:
            penalty = "throttle_rpm"
        elif final_score >= 0.35:
            penalty = "require_captcha"
        else:
            penalty = "none"

        return AbuseAssessment(
            is_abusive=is_abusive,
            abuse_score=final_score,
            detected_patterns=patterns,
            recommended_penalty=penalty,
        )
