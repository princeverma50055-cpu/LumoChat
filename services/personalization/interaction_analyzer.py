from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TurnInteractionSignals:
    intent_category: str  # "code_generation", "debugging", "architecture_design", "rapid_lookup", "deep_learning"
    technical_density_score: float  # [0.0, 1.0]
    inferred_expertise_level: str   # "beginner", "intermediate", "advanced", "principal_architect"
    requests_code_examples: bool
    requests_step_by_step: bool
    requests_concise_brevity: bool
    user_frustration_level: float   # [0.0, 1.0]
    detected_tech_keywords: List[str] = field(default_factory=list)
    word_count: int = 0
    timestamp: float = field(default_factory=time.time)


class InteractionBehaviorAnalyzer:
    """
    Analyzes user prompts and multi-turn patterns to extract implicit behavioral
    signals, technical depth, frustration indicators, and formatting preferences.
    """

    ADVANCED_TECH_LEXICON = {
        "fastapi", "nextjs", "react", "nodejs", "docker", "postgresql", "pgvector",
        "vllm", "ollama", "langgraph", "graphrag", "razorpay", "supabase", "vercel",
        "asyncpg", "sqlalchemy", "pydantic", "typescript", "kubernetes", "nginx",
        "qlora", "dpo", "simpo", "rope", "gqa", "swiglu", "rmsnorm", "hnsw", "minhash",
    }

    FRUSTRATION_PATTERNS = re.compile(
        r"\b(?:still not working|wrong|broken|you missed|i already said|no that is incorrect|fix this error|why did you)\b",
        re.IGNORECASE,
    )

    BREVITY_PATTERNS = re.compile(
        r"\b(?:tldr|briefly|in short|concise|just the code|no explanation|one sentence|quick answer)\b",
        re.IGNORECASE,
    )

    STEP_BY_STEP_PATTERNS = re.compile(
        r"\b(?:step by step|in detail|comprehensive|complete code|explain how|walk me through|detailed)\b",
        re.IGNORECASE,
    )

    def analyze_turn(self, user_prompt: str, prior_turns_count: int = 0) -> TurnInteractionSignals:
        clean = user_prompt.strip()
        words = [w.strip(".,?!:;()[]\"'`") for w in clean.split() if w.strip()]
        word_count = len(words)
        lower_words = [w.lower() for w in words]

        matched_tech = sorted({w for w in lower_words if w in self.ADVANCED_TECH_LEXICON})
        has_code_block = ("```" in clean) or ("def " in clean) or ("function " in clean) or ("import " in clean)

        # Compute technical density
        tech_ratio = len(matched_tech) / float(max(1, min(word_count, 35)))
        structural_bonus = 0.25 if has_code_block or "/" in clean or ".py" in clean or ".tsx" in clean else 0.0
        tech_density = round(min(1.0, tech_ratio * 2.4 + structural_bonus), 4)

        if tech_density >= 0.65 or len(matched_tech) >= 4:
            expertise = "principal_architect"
        elif tech_density >= 0.35 or len(matched_tech) >= 2:
            expertise = "advanced"
        elif tech_density >= 0.15:
            expertise = "intermediate"
        else:
            expertise = "beginner"

        intent = self._classify_intent(clean.lower(), has_code_block)
        wants_code = intent in ("code_generation", "debugging") or "code" in lower_words or "implement" in lower_words
        wants_steps = bool(self.STEP_BY_STEP_PATTERNS.search(clean))
        wants_brevity = bool(self.BREVITY_PATTERNS.search(clean)) and not wants_steps

        frustration_hits = len(self.FRUSTRATION_PATTERNS.findall(clean))
        frustration = round(min(1.0, frustration_hits * 0.42), 4)

        return TurnInteractionSignals(
            intent_category=intent,
            technical_density_score=tech_density,
            inferred_expertise_level=expertise,
            requests_code_examples=wants_code,
            requests_step_by_step=wants_steps,
            requests_concise_brevity=wants_brevity,
            user_frustration_level=frustration,
            detected_tech_keywords=matched_tech,
            word_count=word_count,
        )

    @staticmethod
    def _classify_intent(low_text: str, has_code: bool) -> str:
        if any(k in low_text for k in ("traceback", "exception", "error", "bug", "fix", "failing")):
            return "debugging"
        if any(k in low_text for k in ("write", "implement", "create", "generate", "code", "file")) or has_code:
            return "code_generation"
        if any(k in low_text for k in ("architect", "design", "scale", "pipeline", "schema", "structure")):
            return "architecture_design"
        if len(low_text.split()) <= 8 and low_text.endswith("?"):
            return "rapid_lookup"
        return "deep_learning"
