from __future__ import annotations

import logging
import re
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple

from app.ai.client import LumoAIClient, ai_client
from app.ai.registry import NVIDIA_PROVIDER_CONTEXT_WINDOW, TierRoutingPolicy

logger = logging.getLogger("lumo.ai.long_form")

# Conservative character budget (~3.5 chars/token, leaving wide headroom inside 1M context)
MAX_CONTEXT_CHARS = int(NVIDIA_PROVIDER_CONTEXT_WINDOW * 2.5)
OVERLAP_BUFFER_CHARS = 280
ANCHOR_TAIL_CHARS = 1800

_FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})([A-Za-z0-9_+\-.]*)\s*$")


def detect_open_code_fence(text: str) -> Optional[Tuple[str, str]]:
    """
    Scans Markdown fenced code blocks across `text`.
    Returns `(fence_chars, language)` if a code block is currently unclosed at the end, else `None`.
    """
    open_fence: Optional[Tuple[str, str]] = None
    for line in (text or "").splitlines():
        m = _FENCE_LINE_RE.match(line)
        if not m:
            continue
        fence_chars, lang = m.group(1), (m.group(2) or "").strip()
        if open_fence is None:
            open_fence = (fence_chars, lang)
        elif fence_chars[0] == open_fence[0][0] and len(fence_chars) >= len(open_fence[0]) and not lang:
            open_fence = None
    return open_fence


def deduplicate_continuation_prefix(
    previous_text: str,
    incoming_chunk: str,
    inside_code_fence: bool = False,
) -> str:
    """
    Prevents duplicate paragraphs, repeated trailing lines, or redundant opening code fences
    when stitching continuation segments together.
    """
    if not previous_text or not incoming_chunk:
        return incoming_chunk

    candidate = incoming_chunk

    # If previous segment ended inside an open code block and model repeated the opening fence, strip it
    if inside_code_fence:
        lines = candidate.splitlines(keepends=True)
        if lines and _FENCE_LINE_RE.match(lines[0].strip()):
            candidate = "".join(lines[1:])

    # 1. Exact character-suffix / prefix overlap check (12..260 chars)
    tail = previous_text[-OVERLAP_BUFFER_CHARS:]
    max_k = min(len(tail), len(candidate))
    best_overlap = 0
    for k in range(max_k, 11, -1):
        if tail.endswith(candidate[:k]):
            best_overlap = k
            break
    if best_overlap > 0:
        return candidate[best_overlap:]

    # 2. Trailing line-by-line duplicate check (handles minor leading whitespace variance)
    prev_lines = [ln.strip() for ln in previous_text.splitlines()[-6:] if ln.strip()]
    cand_lines = candidate.splitlines(keepends=True)
    drop_count = 0
    while drop_count < len(cand_lines) and drop_count < 4:
        stripped = cand_lines[drop_count].strip()
        if stripped and stripped in prev_lines:
            drop_count += 1
        else:
            break
    if drop_count > 0:
        return "".join(cand_lines[drop_count:])

    return candidate


def trim_messages_to_context_budget(
    messages: List[Dict[str, Any]],
    max_chars: int = MAX_CONTEXT_CHARS,
) -> List[Dict[str, Any]]:
    """Preserves system instructions and most recent turns inside the provider context window."""
    if not messages:
        return []
    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]

    used = sum(len(str(m.get("content") or "")) for m in system_msgs)
    kept_reversed: List[Dict[str, Any]] = []
    for m in reversed(non_system):
        c_len = len(str(m.get("content") or ""))
        if used + c_len > max_chars and kept_reversed:
            break
        kept_reversed.append(m)
        used += c_len

    kept = list(reversed(kept_reversed))
    return system_msgs + kept


class ControlledContinuationEngine:
    """
    Production Controlled Continuation System for LUMO Argon Ultra.

    - Streams segment 1 using NVIDIA's full per-call token budget (32,768 tokens).
    - Automatically detects truncation via `finish_reason == "length"`.
    - Continues seamlessly from the exact last completed point without duplicating code/paragraphs.
    - Preserves open Markdown code blocks across segment boundaries.
    - Enforces strict cost & runaway guardrails (`max_continuations`, `max_total_output_tokens`, `max_wall_time_s`).
    - Never claims infinite generation or attempts to bypass NVIDIA's actual API limits.
    """

    def __init__(self, client: Optional[LumoAIClient] = None) -> None:
        self.client = client or ai_client

    async def stream_with_continuation(
        self,
        messages: List[Dict[str, Any]],
        policy: TierRoutingPolicy,
        tools: Optional[List[Dict[str, Any]]] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        is_disconnected: Optional[Callable[[], Any]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        t_start = time.perf_counter()
        accumulated_content: List[str] = []
        accumulated_reasoning: List[str] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        last_finish_reason = "stop"
        provider_name = ""
        upstream_model = ""
        segments_completed = 0
        continuation_limit_reached = False

        max_segments = 1 + (policy.max_continuations if policy.allow_controlled_continuation else 0)
        working_messages = trim_messages_to_context_budget(messages)

        for seg_idx in range(1, max_segments + 1):
            if is_disconnected is not None:
                disconnected = is_disconnected()
                if hasattr(disconnected, "__await__"):
                    disconnected = await disconnected
                if disconnected:
                    break

            elapsed_wall = time.perf_counter() - t_start
            if seg_idx > 1 and elapsed_wall >= policy.max_wall_time_s:
                continuation_limit_reached = True
                break

            remaining_total_budget = policy.max_total_output_tokens - total_completion_tokens
            if seg_idx > 1 and remaining_total_budget < 256:
                continuation_limit_reached = True
                break

            seg_max_tokens = (
                min(policy.max_output_tokens, remaining_total_budget)
                if seg_idx > 1
                else policy.max_output_tokens
            )

            if seg_idx > 1:
                full_so_far = "".join(accumulated_content)
                open_fence = detect_open_code_fence(full_so_far)
                fence_instruction = (
                    f"You are currently INSIDE an open `{open_fence[1] or 'code'}` fenced code block. "
                    "Do NOT emit an opening ``` fence — continue the code directly and close the fence only when the code block finishes."
                    if open_fence
                    else "Continue cleanly in Markdown from the exact last sentence or block."
                )
                tail_anchor = full_so_far[-ANCHOR_TAIL_CHARS:]
                continuation_prompt = (
                    "Your previous response reached the single-response token limit and was truncated. "
                    "Continue seamlessly from the EXACT character where you stopped. "
                    "Do NOT repeat, summarize, or apologize for previous content. "
                    f"{fence_instruction}\n\n"
                    f"--- LAST GENERATED CONTEXT (DO NOT REPEAT) ---\n{tail_anchor}\n--- CONTINUE IMMEDIATELY AFTER THIS ---"
                )
                working_messages = trim_messages_to_context_budget(
                    [
                        *messages,
                        {"role": "assistant", "content": full_so_far[-32000:]},
                        {"role": "user", "content": continuation_prompt},
                    ]
                )
                yield {
                    "type": "continuation_started",
                    "segment": seg_idx,
                    "max_segments": max_segments,
                    "accumulated_tokens": total_completion_tokens,
                    "inside_code_fence": open_fence is not None,
                }

            seg_done: Optional[Dict[str, Any]] = None
            seg_had_error = False
            pending_prefix_buf = ""
            prefix_flushed = seg_idx == 1
            prior_text_snapshot = "".join(accumulated_content) if seg_idx > 1 else ""
            prior_open_fence = detect_open_code_fence(prior_text_snapshot) is not None if seg_idx > 1 else False

            async for evt in self.client.stream_chat(
                messages=working_messages,
                model_slug=policy.canonical_slug,
                max_tokens=seg_max_tokens,
                tier_policy=policy,
                tools=tools if seg_idx == 1 else None,
                extra_body=extra_body,
            ):
                if is_disconnected is not None:
                    disconnected = is_disconnected()
                    if hasattr(disconnected, "__await__"):
                        disconnected = await disconnected
                    if disconnected:
                        return

                etype = evt.get("type")
                if etype == "provider_selected":
                    provider_name = str(evt.get("provider") or provider_name)
                    upstream_model = str(evt.get("upstream_model") or upstream_model)
                    if seg_idx == 1:
                        yield evt
                elif etype == "reasoning":
                    delta = str(evt.get("delta") or "")
                    if delta:
                        accumulated_reasoning.append(delta)
                        yield {"type": "reasoning", "delta": delta, "segment": seg_idx}
                elif etype == "token":
                    delta = str(evt.get("delta") or "")
                    if not delta:
                        continue
                    if not prefix_flushed:
                        pending_prefix_buf += delta
                        if len(pending_prefix_buf) >= OVERLAP_BUFFER_CHARS:
                            cleaned = deduplicate_continuation_prefix(
                                prior_text_snapshot,
                                pending_prefix_buf,
                                inside_code_fence=prior_open_fence,
                            )
                            prefix_flushed = True
                            pending_prefix_buf = ""
                            if cleaned:
                                accumulated_content.append(cleaned)
                                yield {"type": "token", "delta": cleaned, "segment": seg_idx}
                    else:
                        accumulated_content.append(delta)
                        yield {"type": "token", "delta": delta, "segment": seg_idx}
                elif etype == "done":
                    # Flush any remaining short continuation buffer
                    if not prefix_flushed and pending_prefix_buf:
                        cleaned = deduplicate_continuation_prefix(
                            prior_text_snapshot,
                            pending_prefix_buf,
                            inside_code_fence=prior_open_fence,
                        )
                        prefix_flushed = True
                        pending_prefix_buf = ""
                        if cleaned:
                            accumulated_content.append(cleaned)
                            yield {"type": "token", "delta": cleaned, "segment": seg_idx}
                    seg_done = evt
                elif etype == "error":
                    seg_had_error = True
                    # If we already generated valid content in segment 1, stop gracefully instead of losing output
                    if seg_idx == 1 or not accumulated_content:
                        yield evt
                        return
                    logger.warning("Continuation segment %d failed cleanly: %s", seg_idx, evt.get("error"))
                    break

            if seg_had_error or seg_done is None:
                break

            segments_completed = seg_idx
            last_finish_reason = str(seg_done.get("finish_reason") or "stop")
            seg_usage = seg_done.get("usage") or {}
            total_prompt_tokens += int(seg_usage.get("prompt_tokens") or 0)
            total_completion_tokens += int(seg_usage.get("completion_tokens") or 0)

            if seg_idx > 1:
                self.client.record_usage(tier_slug=policy.canonical_slug, continuations=1)

            # Stop as soon as the model completes naturally
            if last_finish_reason != "length":
                break

            # If we hit max_segments while still truncated, mark honestly
            if seg_idx >= max_segments:
                continuation_limit_reached = True
                break

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        final_text = "".join(accumulated_content)
        final_reasoning = "".join(accumulated_reasoning)

        yield {
            "type": "done",
            "provider": provider_name,
            "upstream_model": upstream_model,
            "canonical_model": policy.canonical_slug,
            "finish_reason": last_finish_reason,
            "segments": segments_completed,
            "truncated": last_finish_reason == "length",
            "continuation_limit_reached": continuation_limit_reached,
            "latency_ms": total_latency_ms,
            "text": final_text,
            "reasoning_text": final_reasoning,
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
            },
        }


controlled_continuation_engine = ControlledContinuationEngine()

from dataclasses import asdict, dataclass, field
import json
import os
from typing import Literal, Set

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
