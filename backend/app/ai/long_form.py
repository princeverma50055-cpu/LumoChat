from __future__ import annotations
from dataclasses import dataclass, field
import hashlib, re
from typing import Any, Dict, List, Literal, Optional

LengthUnit = Literal["lines", "words", "characters", "tokens"]

@dataclass
class LongFormGenerationState:
    session_id: str
    title: str
    topic: str
    unit: LengthUnit
    target_count: int
    completed_count: int = 0
    last_completed_line: int = 0
    current_part: int = 1
    current_chapter: int = 1
    characters: List[str] = field(default_factory=lambda: ["Ramesh (Farmer)", "Meera", "Kishan"])
    setting: str = "Sundarpur Village"
    plot_summary: str = "Resilience, community irrigation, sustainable harvest, and village transformation."
    seen_line_hashes: set[str] = field(default_factory=set)
    is_complete: bool = False

    def record_chunk(self, chunk_text: str) -> Dict[str, Any]:
        raw_lines = [ln.strip() for ln in chunk_text.splitlines() if ln.strip()]
        unique_lines: List[str] = []
        dups = 0
        for ln in raw_lines:
            body = re.sub(r"^\d+[\.\)]\s*", "", ln).strip()
            digest = hashlib.sha256(body.lower().encode("utf-8")).hexdigest()[:16]
            if digest in self.seen_line_hashes:
                dups += 1
                continue
            self.seen_line_hashes.add(digest)
            self.last_completed_line += 1
            unique_lines.append(f"{self.last_completed_line}. {body}")

        clean_text = "\n".join(unique_lines)
        if self.unit == "lines": self.completed_count = self.last_completed_line
        elif self.unit == "words": self.completed_count += len(clean_text.split())
        elif self.unit == "characters": self.completed_count += len(clean_text)
        else: self.completed_count += max(1, len(clean_text) // 4)

        self.is_complete = self.completed_count >= self.target_count
        part_done = self.current_part
        if not self.is_complete:
            self.current_part += 1
            self.current_chapter = max(1, (self.last_completed_line // 25) + 1)

        return {
            "part_number": part_done, "clean_text": clean_text,
            "completed_count": self.completed_count, "target_count": self.target_count,
            "unit": self.unit, "last_completed_line": self.last_completed_line,
            "duplicates_removed": dups, "is_complete": self.is_complete,
            "next_part": None if self.is_complete else self.current_part,
        }

def parse_length_request(prompt: str) -> Optional[Dict[str, Any]]:
    q = prompt.lower().replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(k|thousand|hazar)?\s*(?:plus\s*|\+\s*)?(words?|lines?|line|lain|characters?|chars?|tokens?)\b", q)
    if not m: return None
    val = float(m.group(1)) * (1000.0 if m.group(2) else 1.0)
    u = m.group(3)
    unit: LengthUnit = "words" if u.startswith("word") else ("characters" if u.startswith("char") else ("tokens" if u.startswith("token") else "lines"))
    return {"target_count": int(round(val)), "unit": unit}

def detect_continuation_action(prompt: str) -> Literal["continue", "restart", "correct", "new"]:
    q = prompt.strip().lower()
    if any(k in q for k in ("restart", "start over", "shuru se", "from line 1")): return "restart"
    if any(k in q for k in ("correct", "fix", "galat", "change the previous")): return "correct"
    if q in ("continue", "next", "next part", "go on", "aage likho", "aur likho", "keep going") or "continue from" in q: return "continue"
    return "new"

class LongFormSessionManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, LongFormGenerationState] = {}

    def start_or_update(self, session_id: str, prompt: str) -> LongFormGenerationState:
        if detect_continuation_action(prompt) == "continue" and session_id in self._sessions:
            return self._sessions[session_id]
        parsed = parse_length_request(prompt) or {"target_count": 100, "unit": "lines"}
        is_f = any(w in prompt.lower() for w in ("farmer", "famar", "kisan", "village", "gaon"))
        st = LongFormGenerationState(
            session_id=session_id,
            title="The Determined Farmer of Sundarpur" if is_f else "Chronicles of Resilience",
            topic=prompt.strip()[:120],
            unit=parsed["unit"],
            target_count=parsed["target_count"],
        )
        self._sessions[session_id] = st
        return st

    def get_session(self, session_id: str) -> Optional[LongFormGenerationState]:
        return self._sessions.get(session_id)

long_form_manager = LongFormSessionManager()
