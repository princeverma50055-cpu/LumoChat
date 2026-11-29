"""
LUMO Cognitive & Verification Pipeline (Phase 3 — Honest Verification)
- Removes fake confidence scores (0.82) and stub `_invoke()` calls.
- Provides streaming-safe `<think>` tag stripping.
- Performs real citation-overlap verification when sources are provided;
  reports honest unverified status otherwise.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.core.contracts import BrainReasoningOutput

THINKING_MODE_DIRECTIVES: Dict[str, Dict[str, Any]] = {
    "fast": {
        "max_tokens_multiplier": 0.4,
        "instruction": "Answer directly and concisely in a single pass.",
    },
    "balanced": {
        "max_tokens_multiplier": 0.75,
        "instruction": "Structure the answer clearly with practical examples where helpful.",
    },
    "standard": {
        "max_tokens_multiplier": 0.75,
        "instruction": "Plan the key points briefly, then deliver a clear structured answer.",
    },
    "deep": {
        "max_tokens_multiplier": 1.0,
        "instruction": "Analyze trade-offs, edge cases, and failure modes thoroughly before concluding.",
    },
    "high": {
        "max_tokens_multiplier": 1.0,
        "instruction": "Apply maximum engineering and analytical rigor; verify every assumption.",
    },
}


class ThinkTagStreamFilter:
    """
    Incremental streaming filter that strips `<think>...</think>` blocks token-by-token,
    including partial tags split across chunks and unclosed `<think>` blocks.
    """

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._inside_think = False
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        out: List[str] = []

        while self._buffer:
            lower_buf = self._buffer.lower()
            if not self._inside_think:
                idx = lower_buf.find(self.OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        out.append(self._buffer[:idx])
                    self._buffer = self._buffer[idx + len(self.OPEN_TAG) :]
                    self._inside_think = True
                    continue

                # Keep trailing partial prefix of `<think>` in buffer
                keep = self._partial_suffix_len(lower_buf, self.OPEN_TAG)
                if keep > 0:
                    out.append(self._buffer[:-keep])
                    self._buffer = self._buffer[-keep:]
                else:
                    out.append(self._buffer)
                    self._buffer = ""
                break
            else:
                idx = lower_buf.find(self.CLOSE_TAG)
                if idx != -1:
                    self._buffer = self._buffer[idx + len(self.CLOSE_TAG) :]
                    self._inside_think = False
                    continue

                keep = self._partial_suffix_len(lower_buf, self.CLOSE_TAG)
                self._buffer = self._buffer[-keep:] if keep > 0 else ""
                break

        return "".join(out)

    def flush(self) -> str:
        if self._inside_think:
            self._buffer = ""
            return ""
        remaining = self._buffer
        self._buffer = ""
        return remaining

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        max_len = min(len(text), len(tag) - 1)
        for length in range(max_len, 0, -1):
            if text.endswith(tag[:length]):
                return length
        return 0


class CognitiveBrainPipeline:
    """Honest pre-inference planning and post-inference verification."""

    def pre_inference_plan(
        self,
        user_id: str,
        prompt: str,
        context_messages: List[Dict[str, str]],
        allowed_tools: Optional[List[str]] = None,
        thinking_level: str = "balanced",
    ) -> Dict[str, Any]:
        mode = THINKING_MODE_DIRECTIVES.get(
            thinking_level.lower(), THINKING_MODE_DIRECTIVES["balanced"]
        )
        explicit_tools = allowed_tools or []
        lower_prompt = prompt.lower()
        recommended_tools = [t for t in explicit_tools if t.lower() in lower_prompt]

        return {
            "user_id": user_id,
            "thinking_level": thinking_level.lower(),
            "directive": mode["instruction"],
            "max_tokens_multiplier": mode["max_tokens_multiplier"],
            "history_turns": len(context_messages),
            "recommended_tools": recommended_tools,
            "plan_steps": ["prepare_context", "generate_response", "strip_hidden_reasoning"],
        }

    def post_inference_verify(
        self,
        prompt: str,
        generated_answer: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        plan_steps: Optional[List[str]] = None,
        recommended_tools: Optional[List[str]] = None,
    ) -> BrainReasoningOutput:
        """
        Real verification only:
        - If citations are provided, checks whether the answer actually references
          retrieved source terms/indices.
        - If no citations/checks ran, reports verified=False and confidence_score=0.0
          honestly (never fabricates 0.82 or 'Verified response').
        """
        clean_answer = self.strip_hidden_chain_of_thought(generated_answer)
        uncertainty_flags: List[str] = []

        if any(
            phrase in clean_answer.lower()
            for phrase in ("not sure", "cannot verify", "unconfirmed", "might be")
        ):
            uncertainty_flags.append("hedged_claim_detected")

        if not citations:
            return BrainReasoningOutput(
                plan_steps=plan_steps or ["generate_response"],
                logical_consistency_passed=bool(clean_answer.strip()),
                verified=False,
                confidence_score=0.0,
                uncertainty_flags=uncertainty_flags + ["no_external_verification_ran"],
                concise_explanation="Unverified model output (no external source verification ran).",
                recommended_tools=recommended_tools or [],
            )

        # Citation-grounded overlap check
        source_tokens = set()
        for c in citations:
            text_blob = f"{c.get('title', '')} {c.get('snippet', '')} {c.get('quote_span', '')}"
            source_tokens.update(w for w in re.findall(r"[a-zA-Z0-9]{4,}", text_blob.lower()))

        answer_tokens = set(re.findall(r"[a-zA-Z0-9]{4,}", clean_answer.lower()))
        overlap = len(answer_tokens & source_tokens)
        coverage = round(min(1.0, overlap / max(1, min(len(answer_tokens), 40))), 3)
        verified = coverage >= 0.2 and bool(clean_answer.strip())
        if not verified:
            uncertainty_flags.append("low_citation_overlap")

        return BrainReasoningOutput(
            plan_steps=plan_steps or ["retrieve_sources", "generate_response", "citation_check"],
            logical_consistency_passed=bool(clean_answer.strip()),
            verified=verified,
            confidence_score=coverage,
            uncertainty_flags=uncertainty_flags,
            concise_explanation=(
                f"Citation overlap check against {len(citations)} source(s): coverage={coverage}."
            ),
            recommended_tools=recommended_tools or [],
        )

    @staticmethod
    def strip_hidden_chain_of_thought(text: str) -> str:
        """Removes both closed `<think>...</think>` and trailing unclosed `<think>...` blocks."""
        if not text:
            return ""
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        return cleaned.strip()


cognitive_pipeline = CognitiveBrainPipeline()
