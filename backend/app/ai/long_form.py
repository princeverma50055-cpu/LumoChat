"""
LUMO Long-Form Generation Manager (Phase 3 — P1-9)
- Preserves fenced code blocks and tables verbatim (never renumbers or deletes lines like `}`).
- Deduplicates only near-duplicate prose paragraphs using 4-word shingle Jaccard similarity.
- Removes hardcoded farmer-story defaults.
- Supports Redis-backed persistence across workers with in-memory fallback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
import re
from typing import Any, Dict, List, Literal, Optional, Set

LengthUnit = Literal["lines", "words", "characters", "tokens"]
FENCED_CODE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)


def _shingles(text: str, k: int = 4) -> Set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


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
        """
        Records a generated chunk:
        - Fenced code blocks (` ```...``` `) are preserved 100% untouched.
        - Prose paragraphs are checked for near-duplicate repetition (Jaccard >= 0.82).
        """
        segments = FENCED_CODE_RE.split(chunk_text)
        kept_segments: List[str] = []
        dups_removed = 0

        for seg in segments:
            if not seg:
                continue
            # Never touch fenced code blocks
            if seg.startswith("```") and seg.endswith("```"):
                kept_segments.append(seg)
                continue

            paragraphs = re.split(r"\n{2,}", seg)
            kept_paras: List[str] = []
            for para in paragraphs:
                stripped = para.strip()
                if not stripped:
                    continue
                # Preserve Markdown tables and headings untouched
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
                    self._memory_store[session_id] = st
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
