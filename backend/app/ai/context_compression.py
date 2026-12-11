from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import re
import time
from typing import Any, Dict, List, Literal, Optional

from app.ai.client import ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry

logger = logging.getLogger("lumo.ai.context_compression")

CompressionStrategy = Literal["balanced", "aggressive", "preserve_code"]

_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_DECISION_KEYWORDS = (
    "decided",
    "must",
    "requirement",
    "architecture",
    "error",
    "bug",
    "fixed",
    "api",
    "database",
    "schema",
    "endpoint",
    "deploy",
    "vercel",
    "render",
    "neon",
    "pgvector",
    "security",
)


def estimate_tokens(text: str) -> int:
    """
    Fast, zero-dependency token estimator calibrated for English, Hinglish, and code.
    Code tends to have ~3.2 chars/token; natural prose ~4.0 chars/token.
    """
    if not text:
        return 0
    code_chars = sum(len(m.group(0)) for m in _CODE_BLOCK_RE.finditer(text))
    prose_chars = max(0, len(text) - code_chars)
    return max(1, math.ceil((prose_chars / 4.0) + (code_chars / 3.2)))


def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        # ~4 tokens overhead per chat message frame
        total += 4 + estimate_tokens(str(msg.get("content") or ""))
    return total


def extract_code_artifacts(messages: List[Dict[str, Any]], max_blocks: int = 4) -> List[str]:
    """Extracts the most recent fenced code blocks from older messages so code isn't lost."""
    blocks: List[str] = []
    for msg in reversed(messages):
        content = str(msg.get("content") or "")
        for match in _CODE_BLOCK_RE.finditer(content):
            block = match.group(0).strip()
            if block and block not in blocks:
                blocks.append(block[:1200])
            if len(blocks) >= max_blocks:
                return list(reversed(blocks))
    return list(reversed(blocks))


def _score_sentence_salience(sentence: str) -> float:
    low = sentence.lower()
    score = 0.2
    for kw in _DECISION_KEYWORDS:
        if kw in low:
            score += 0.18
    if any(ch in sentence for ch in ("/", "`", ":", "=")):
        score += 0.15
    words = len(sentence.split())
    if 6 <= words <= 35:
        score += 0.15
    return min(1.0, score)


def deterministic_compress_messages(
    older_messages: List[Dict[str, Any]],
    strategy: CompressionStrategy = "balanced",
    max_summary_chars: int = 1800,
) -> str:
    """
    Zero-dependency extractive compressor that builds a structured memory digest
    from older conversation turns when no LLM runtime is connected.
    """
    if not older_messages:
        return ""

    scored_facts: List[tuple[float, str, str]] = []
    for idx, msg in enumerate(older_messages):
        role = str(msg.get("role") or "user").upper()
        raw = str(msg.get("content") or "")
        # Strip code blocks from prose scoring (handled separately in preserve_code)
        prose = _CODE_BLOCK_RE.sub(" [code block] ", raw).strip()
        for sent in _SENTENCE_SPLIT_RE.split(prose):
            clean = re.sub(r"\s+", " ", sent).strip()
            if len(clean) < 12:
                continue
            salience = _score_sentence_salience(clean)
            # Slight recency boost
            recency = (idx + 1) / max(1, len(older_messages))
            scored_facts.append((salience + 0.2 * recency, role, clean[:220]))

    scored_facts.sort(key=lambda item: item[0], reverse=True)
    limit = 6 if strategy == "aggressive" else 12
    selected = scored_facts[:limit]

    lines = ["[COMPRESSED CONVERSATION HISTORY SUMMARY]"]
    seen = set()
    for _, role, text in selected:
        key = text.lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- ({role}) {text}")

    summary = "\n".join(lines)[:max_summary_chars]

    if strategy == "preserve_code":
        code_blocks = extract_code_artifacts(older_messages, max_blocks=3)
        if code_blocks:
            summary += "\n\n[PRESERVED CODE ARTIFACTS]\n" + "\n\n".join(code_blocks)

    return summary.strip()


@dataclass
class CompressionResult:
    compressed_messages: List[Dict[str, Any]]
    summary_text: str
    engine_used: str
    strategy: str
    original_message_count: int
    compressed_message_count: int
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    savings_percent: float
    compression_ratio: float
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compressed_messages": self.compressed_messages,
            "summary_text": self.summary_text,
            "engine_used": self.engine_used,
            "strategy": self.strategy,
            "original_message_count": self.original_message_count,
            "compressed_message_count": self.compressed_message_count,
            "original_tokens": self.original_tokens,
            "compressed_tokens": self.compressed_tokens,
            "tokens_saved": self.tokens_saved,
            "savings_percent": self.savings_percent,
            "compression_ratio": self.compression_ratio,
            "latency_ms": self.latency_ms,
        }


class SmartContextCompressor:
    """
    Smart Context Compression Engine for LUMO AI.
    Monitors token budget, preserves system + pinned + recent sliding window messages,
    and compresses older turns using self-hosted LLM or deterministic extractive fallback.
    """

    def analyze(
        self,
        messages: List[Dict[str, Any]],
        max_context_tokens: int = 8192,
        trigger_threshold: float = 0.72,
    ) -> Dict[str, Any]:
        total_tokens = estimate_messages_tokens(messages)
        budget = max(512, int(max_context_tokens))
        utilization = round(min(9.99, total_tokens / budget), 4)
        needs_compression = utilization >= trigger_threshold and len(messages) > 4

        code_block_count = sum(
            len(_CODE_BLOCK_RE.findall(str(m.get("content") or ""))) for m in messages
        )
        return {
            "message_count": len(messages),
            "estimated_tokens": total_tokens,
            "max_context_tokens": budget,
            "utilization_percent": round(utilization * 100.0, 2),
            "trigger_threshold_percent": round(trigger_threshold * 100.0, 1),
            "needs_compression": needs_compression,
            "code_block_count": code_block_count,
            "recommended_strategy": (
                "preserve_code"
                if code_block_count >= 2
                else ("aggressive" if utilization >= 0.90 else "balanced")
            ),
        }

    async def _summarize_with_llm(
        self,
        older_messages: List[Dict[str, Any]],
        strategy: CompressionStrategy,
        model_slug: str,
    ) -> Optional[str]:
        if not ai_client.is_configured():
            return None
        try:
            model = model_registry.get_model(model_slug)
            backend = ai_client.resolve_backend_type()
            url = ai_client._resolve_chat_completions_url(backend)
            http_client = ai_client._get_async_http()

            transcript = "\n\n".join(
                f"{str(m.get('role', 'user')).upper()}: {str(m.get('content', ''))[:1500]}"
                for m in older_messages
            )[:14000]

            directive = {
                "aggressive": "Compress into a ultra-dense bullet list (max 8 bullets) keeping only critical facts, decisions, and numbers.",
                "preserve_code": "Summarize the conversation while preserving exact file paths, function names, API routes, and critical code logic.",
                "balanced": "Summarize the conversation into a structured, lossless-as-possible context digest covering goals, decisions, constraints, and progress.",
            }.get(strategy, "Summarize the conversation concisely.")

            payload = {
                "model": model.resolve_upstream_model(),
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are LUMO's Context Compression Engine. "
                            f"{directive} Output ONLY the compressed summary."
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
                "temperature": 0.15,
                "max_tokens": 700 if strategy == "aggressive" else 1200,
                "stream": False,
            }
            resp = await http_client.post(url, json=payload, timeout=30.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True))
            if resp.status_code >= 400:
                return None
            raw = str(
                ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            )
            flt = ThinkTagStreamFilter()
            cleaned = (flt.feed(raw) + flt.flush()).strip()
            return cleaned or None
        except Exception as exc:
            logger.warning("LLM context compression fell back to deterministic: %s", exc)
            return None

    async def compress(
        self,
        messages: List[Dict[str, Any]],
        strategy: CompressionStrategy = "balanced",
        keep_recent_turns: int = 4,
        model_slug: str = "lumo-lite",
        prefer_llm: bool = True,
    ) -> CompressionResult:
        t0 = time.perf_counter()
        original_tokens = estimate_messages_tokens(messages)
        original_count = len(messages)

        # Partition: system/pinned messages vs compressible history vs recent sliding window
        system_msgs: List[Dict[str, Any]] = []
        non_system: List[Dict[str, Any]] = []
        for m in messages:
            role = str(m.get("role") or "user").lower()
            if role == "system" or bool(m.get("pinned")):
                system_msgs.append({"role": role, "content": str(m.get("content") or "")})
            else:
                non_system.append({"role": role, "content": str(m.get("content") or "")})

        safe_recent = max(1, min(keep_recent_turns, 16))
        if len(non_system) <= safe_recent:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return CompressionResult(
                compressed_messages=system_msgs + non_system,
                summary_text="",
                engine_used="noop_within_budget",
                strategy=strategy,
                original_message_count=original_count,
                compressed_message_count=original_count,
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                tokens_saved=0,
                savings_percent=0.0,
                compression_ratio=1.0,
                latency_ms=latency_ms,
            )

        older_msgs = non_system[:-safe_recent]
        recent_msgs = non_system[-safe_recent:]

        engine_used = "deterministic"
        summary_text: Optional[str] = None
        if prefer_llm:
            summary_text = await self._summarize_with_llm(older_msgs, strategy, model_slug)
            if summary_text:
                engine_used = "self_hosted_llm"

        if not summary_text:
            max_chars = 900 if strategy == "aggressive" else 1800
            summary_text = deterministic_compress_messages(
                older_msgs, strategy=strategy, max_summary_chars=max_chars
            )

        summary_msg = {
            "role": "system",
            "content": (
                f"<compressed_context turns_summarized=\"{len(older_msgs)}\" strategy=\"{strategy}\">\n"
                f"{summary_text}\n"
                "</compressed_context>"
            ),
        }

        final_messages = system_msgs + [summary_msg] + recent_msgs
        compressed_tokens = estimate_messages_tokens(final_messages)
        tokens_saved = max(0, original_tokens - compressed_tokens)
        savings_pct = round((tokens_saved / max(1, original_tokens)) * 100.0, 2)
        ratio = round(original_tokens / max(1, compressed_tokens), 2)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return CompressionResult(
            compressed_messages=final_messages,
            summary_text=summary_text,
            engine_used=engine_used,
            strategy=strategy,
            original_message_count=original_count,
            compressed_message_count=len(final_messages),
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            tokens_saved=tokens_saved,
            savings_percent=savings_pct,
            compression_ratio=ratio,
            latency_ms=latency_ms,
        )


context_compressor = SmartContextCompressor()
