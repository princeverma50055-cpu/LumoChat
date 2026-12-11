"""
LUMO Long-Form & Argon Ultra Controlled Continuation Engine (Phase 2)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
import re
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

LengthUnit = Literal["lines", "words", "characters", "tokens"]
FENCED_CODE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
DEFAULT_CONTEXT_WINDOW_TOKENS = 131072
HARD_MAX_CONTINUATIONS = 16


def _shingles(text: str, k: int = 4) -> Set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def has_unclosed_code_fence(text: str) -> bool:
    """Returns True if the accumulated Markdown currently has an open ``` code block."""
    count = 0
    for line in (text or "").splitlines():
        if line.lstrip().startswith("```"):
            count += 1
    return (count % 2) == 1


def trim_continuation_overlap(accumulated: str, next_chunk: str, max_overlap: int = 400) -> str:
    """
    Removes duplicate prefix text when a continuation repeats the tail of the prior turn.
    Also strips an accidental repeated opening ```lang fence if already inside an open code block.
    """
    if not accumulated or not next_chunk:
        return next_chunk

    candidate = next_chunk
    if has_unclosed_code_fence(accumulated):
        stripped_lead = candidate.lstrip()
        if stripped_lead.startswith("```"):
            first_nl = stripped_lead.find("\n")
            if first_nl != -1:
                candidate = stripped_lead[first_nl + 1 :]

    tail = accumulated[-max_overlap:]
    max_k = min(len(tail), len(candidate))
    for k in range(max_k, 11, -1):
        if tail.endswith(candidate[:k]):
            return candidate[k:]

    acc_lines = accumulated.splitlines()
    cand_lines = candidate.splitlines()
    if acc_lines and cand_lines:
        max_lines = min(len(acc_lines), len(cand_lines), 8)
        for n in range(max_lines, 0, -1):
            if acc_lines[-n:] == cand_lines[:n]:
                remainder = "\n".join(cand_lines[n:])
                return ("\n" + remainder) if remainder else ""

    return candidate


def deduplicate_continuation_prose(accumulated: str, new_chunk: str) -> str:
    """
    Removes exact/near-duplicate prose paragraphs (>= 12 words) already present in accumulated
    while preserving code blocks, headings, lists, and tables verbatim.
    """
    if not accumulated or not new_chunk:
        return new_chunk
    if has_unclosed_code_fence(accumulated):
        return new_chunk

    seen_shingles: List[Set[str]] = []
    for seg in FENCED_CODE_RE.split(accumulated):
        if not seg or (seg.startswith("```") and seg.endswith("```")):
            continue
        for para in re.split(r"\n{2,}", seg):
            st = para.strip()
            if len(st.split()) >= 12 and not st.startswith(("|", "#", "-", "*")):
                seen_shingles.append(_shingles(st))
    seen_shingles = seen_shingles[-40:]
    if not seen_shingles:
        return new_chunk

    out_segments: List[str] = []
    for seg in FENCED_CODE_RE.split(new_chunk):
        if not seg:
            continue
        if seg.startswith("```") and seg.endswith("```"):
            out_segments.append(seg)
            continue
        kept_paras: List[str] = []
        for para in re.split(r"\n{2,}", seg):
            st = para.strip()
            if not st or st.startswith(("|", "#", "-", "*")) or len(st.split()) < 12:
                kept_paras.append(para)
                continue
            cand = _shingles(st)
            if any(_jaccard(cand, prev) >= 0.85 for prev in seen_shingles):
                continue
            seen_shingles.append(cand)
            kept_paras.append(para)
        if kept_paras:
            out_segments.append("\n\n".join(kept_paras))

    return "".join(out_segments)


class ArgonContinuationController:
    """
    Controls safe multi-turn continuation when the provider terminates with
    finish_reason == "length" OR leaves a Markdown code fence structurally unclosed.
    """

    def __init__(
        self,
        context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS,
        max_continuations: Optional[int] = None,
        anchor_tail_chars: int = 3200,
    ) -> None:
        env_max = int(os.getenv("NVIDIA_ARGON_MAX_CONTINUATIONS", "12") or "12")
        raw_max = env_max if max_continuations is None else int(max_continuations)
        self.max_continuations = max(0, min(raw_max, HARD_MAX_CONTINUATIONS))
        self.context_window_tokens = max(8192, int(context_window_tokens))
        self.max_context_chars = int(self.context_window_tokens * 2.4)
        self.anchor_tail_chars = max(600, anchor_tail_chars)

    def should_continue(
        self,
        finish_reason: str,
        continuation_index: int,
        last_part_chars: int,
        cancelled: bool = False,
        accumulated_text: str = "",
    ) -> Tuple[bool, str]:
        if cancelled:
            return False, "cancelled"
        if continuation_index >= self.max_continuations:
            return False, "continuation_limit"
        if last_part_chars <= 0:
            return False, "no_progress"

        reason_norm = (finish_reason or "").strip().lower()
        if reason_norm in ("length", "stalled"):
            return True, "continue"
        if accumulated_text and has_unclosed_code_fence(accumulated_text):
            return True, "continue"
        return False, finish_reason or "stop"

    def build_continuation_messages(
        self,
        base_messages: List[Dict[str, str]],
        accumulated_text: str,
        part_number: int,
    ) -> List[Dict[str, str]]:
        in_code = has_unclosed_code_fence(accumulated_text)
        base_chars = sum(len(m.get("content") or "") for m in base_messages)
        remaining_budget = max(self.anchor_tail_chars, self.max_context_chars - base_chars - 1200)

        if len(accumulated_text) <= remaining_budget:
            assistant_anchor = accumulated_text
        else:
            head_len = min(800, remaining_budget // 4)
            tail_len = max(self.anchor_tail_chars, remaining_budget - head_len - 80)
            assistant_anchor = (
                accumulated_text[:head_len]
                + "\n\n[... earlier output preserved verbatim ...]\n\n"
                + accumulated_text[-tail_len:]
            )

        fence_note = (
            "You are currently INSIDE an open Markdown code fence (```). "
            "Do NOT output a new opening ``` fence and do NOT repeat previous lines; "
            "continue directly from the next line of code and close ``` when finished."
            if in_code
            else "Do NOT repeat any previously written paragraphs, headings, or code blocks."
        )

        continue_instruction = (
            f"[SEAMLESS CONTINUATION PART {part_number}] "
            f"Continue IMMEDIATELY from the EXACT last character of your previous assistant message above. "
            f"{fence_note} "
            f"STRICT RULES: 1) Do NOT greet (no Hello/Hi/Sure). "
            f"2) Do NOT apologize, mention token limits, or suggest chapter-by-chapter mode. "
            f"3) Do NOT restart or repeat already-written text. "
            f"4) Output ONLY the next continuation characters/words directly until genuinely complete."
        )

        msgs = [dict(m) for m in base_messages]
        msgs.append({"role": "assistant", "content": assistant_anchor})
        msgs.append({"role": "user", "content": continue_instruction})
        return msgs

    def sanitize_next_part(self, accumulated_text: str, raw_part: str) -> str:
        trimmed = trim_continuation_overlap(accumulated_text, raw_part)
        return deduplicate_continuation_prose(accumulated_text, trimmed)


@dataclass
class LongFormGenerationState:
    session_id: str
    title: str
    topic: str
    unit: LengthUnit
    target_count: int
    outline: List[str] = field(default_factory=list)
    rolling_summary: str = ""
    completed_count: int = 0
    last_completed_line: int = 0
    current_part: int = 1
    seen_prose_paragraphs: List[str] = field(default_factory=list)
    is_complete: bool = False

    def record_chunk(self, chunk_text: str) -> Dict[str, Any]:
        segments = FENCED_CODE_RE.split(chunk_text)
        kept_segments: List[str] = []
        dups_removed = 0

        for seg in segments:
            if not seg:
                continue
            if seg.startswith("```") and seg.endswith("```"):
                kept_segments.append(seg)
                continue

            paragraphs = re.split(r"\n{2,}", seg)
            kept_paras: List[str] = []
            for para in paragraphs:
                stripped = para.strip()
                if not stripped:
                    continue
                if stripped.startswith(("|", "#", "-", "*")):
                    kept_paras.append(para)
                    continue

                cand_shingles = _shingles(stripped)
                is_dup = False
                if len(stripped.split()) >= 12:
                    for prev in self.seen_prose_paragraphs[-40:]:
                        if _jaccard(cand_shingles, _shingles(prev)) >= 0.82:
                            is_dup = True
                            break
                if is_dup:
                    dups_removed += 1
                    continue

                if len(stripped.split()) >= 12:
                    self.seen_prose_paragraphs.append(stripped)
                kept_paras.append(para)

            if kept_paras:
                kept_segments.append("\n\n".join(kept_paras))

        clean_text = "\n\n".join(kept_segments).strip()
        new_lines = len(clean_text.splitlines())
        self.last_completed_line += new_lines

        if self.unit == "lines":
            self.completed_count = self.last_completed_line
        elif self.unit == "words":
            self.completed_count += len(clean_text.split())
        elif self.unit == "characters":
            self.completed_count += len(clean_text)
        else:
            self.completed_count += max(1, len(clean_text) // 4)

        if clean_text:
            tail = clean_text.splitlines()[-3:]
            self.rolling_summary = " ".join(tail)[:400]

        self.is_complete = self.completed_count >= self.target_count
        part_done = self.current_part
        if not self.is_complete:
            self.current_part += 1

        return {
            "part_number": part_done,
            "clean_text": clean_text,
            "completed_count": self.completed_count,
            "target_count": self.target_count,
            "unit": self.unit,
            "last_completed_line": self.last_completed_line,
            "duplicates_removed": dups_removed,
            "is_complete": self.is_complete,
            "next_part": None if self.is_complete else self.current_part,
        }


def parse_length_request(prompt: str) -> Optional[Dict[str, Any]]:
    q = prompt.lower().replace(",", "")
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*(k|thousand|hazar)?\s*(?:plus\s*|\+\s*)?(words?|lines?|line|characters?|chars?|tokens?)\b",
        q,
    )
    if not m:
        return None
    val = float(m.group(1)) * (1000.0 if m.group(2) else 1.0)
    u = m.group(3)
    unit: LengthUnit = (
        "words"
        if u.startswith("word")
        else ("characters" if u.startswith("char") else ("tokens" if u.startswith("token") else "lines"))
    )
    return {"target_count": int(round(val)), "unit": unit}


def detect_continuation_action(prompt: str) -> Literal["continue", "restart", "correct", "new"]:
    q = prompt.strip().lower()
    if any(k in q for k in ("restart", "start over", "shuru se", "from line 1")):
        return "restart"
    if any(k in q for k in ("correct", "fix part", "fix", "galat", "change the previous")):
        return "correct"
    if q in ("continue", "next", "next part", "go on", "aage likho", "aur likho", "keep going") or "continue from" in q:
        return "continue"
    return "new"


class LongFormSessionManager:
    def __init__(self) -> None:
        self._memory_store: Dict[str, LongFormGenerationState] = {}
        self._redis_url = os.getenv("REDIS_URL", "").strip()

    def _redis_key(self, session_id: str) -> str:
        return f"lumo:longform:{session_id}"

    def _save(self, state: LongFormGenerationState) -> None:
        self._memory_store[state.session_id] = state
        if self._redis_url:
            try:
                import redis
                r = redis.from_url(self._redis_url, decode_responses=True)
                r.setex(self._redis_key(state.session_id), 86400, json.dumps(asdict(state)))
            except Exception:
                pass

    def get_session(self, session_id: str) -> Optional[LongFormGenerationState]:
        if session_id in self._memory_store:
            return self._memory_store[session_id]
        if self._redis_url:
            try:
                import redis
                r = redis.from_url(self._redis_url, decode_responses=True)
                raw = r.get(self._redis_key(session_id))
                if raw:
                    st = LongFormGenerationState(**json.loads(raw))
                    self._memory_store[st.session_id] = st
                    return st
            except Exception:
                pass
        return None

    def start_or_update(self, session_id: str, prompt: str) -> LongFormGenerationState:
        action = detect_continuation_action(prompt)
        existing = self.get_session(session_id)
        if action == "continue" and existing is not None:
            return existing
        parsed = parse_length_request(prompt) or {"target_count": 200, "unit": "lines"}
        clean_topic = prompt.strip()[:160]
        state = LongFormGenerationState(
            session_id=session_id,
            title=clean_topic[:80] or "Long-Form Document",
            topic=clean_topic,
            unit=parsed["unit"],
            target_count=parsed["target_count"],
        )
        self._save(state)
        return state


long_form_manager = LongFormSessionManager()
