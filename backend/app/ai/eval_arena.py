from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import re
import time
from typing import Any, AsyncGenerator, Deque, Dict, List, Literal, Optional, Tuple
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.context_compression import estimate_tokens
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.eval_arena")

VoteOutcome = Literal["a_wins", "b_wins", "tie"]

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_HEADING_OR_LIST_RE = re.compile(r"(?:^|\n)\s*(?:#{1,4}\s+|[-*•]\s+|\d+\.\s+)")

ARENA_MODELS: List[Dict[str, str]] = [
    {"slug": "lumo-lite", "display_name": "LUMO Lite", "tier": "Fast Tier"},
    {"slug": "lumo-pro", "display_name": "LUMO Pro", "tier": "Balanced Tier"},
    {"slug": "lumo-pro-ultra", "display_name": "LUMO Pro Ultra", "tier": "High-Reasoning Tier"},
    {"slug": "lumo-max", "display_name": "LUMO Max", "tier": "Frontier Flagship"},
]


@dataclass
class EvalRubric:
    must_contain: List[str] = field(default_factory=list)
    must_not_contain: List[str] = field(default_factory=list)
    regex_pattern: Optional[str] = None
    require_json: bool = False
    require_code_block: bool = False
    min_words: int = 0
    max_words: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "must_contain": list(self.must_contain),
            "must_not_contain": list(self.must_not_contain),
            "regex_pattern": self.regex_pattern,
            "require_json": self.require_json,
            "require_code_block": self.require_code_block,
            "min_words": self.min_words,
            "max_words": self.max_words,
        }


@dataclass
class BenchmarkCase:
    id: str
    suite: str
    title: str
    prompt: str
    rubric: EvalRubric
    builtin: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "suite": self.suite,
            "title": self.title,
            "prompt": self.prompt,
            "rubric": self.rubric.to_dict(),
            "builtin": self.builtin,
        }


@dataclass
class ModelEloEntry:
    slug: str
    display_name: str
    tier: str
    rating: float = 1200.0
    wins: int = 0
    losses: int = 0
    ties: int = 0
    last_delta: float = 0.0
    ttft_samples_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=40))
    tps_samples: Deque[float] = field(default_factory=lambda: deque(maxlen=40))
    rubric_scores: Deque[float] = field(default_factory=lambda: deque(maxlen=40))

    @property
    def matches(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def win_rate_pct(self) -> float:
        if self.matches == 0:
            return 0.0
        return round(((self.wins + 0.5 * self.ties) / self.matches) * 100.0, 1)

    def to_dict(self) -> Dict[str, Any]:
        avg_ttft = (
            round(sum(self.ttft_samples_ms) / len(self.ttft_samples_ms), 1)
            if self.ttft_samples_ms
            else None
        )
        avg_tps = (
            round(sum(self.tps_samples) / len(self.tps_samples), 1)
            if self.tps_samples
            else None
        )
        avg_rubric = (
            round(sum(self.rubric_scores) / len(self.rubric_scores), 1)
            if self.rubric_scores
            else None
        )
        return {
            "slug": self.slug,
            "display_name": self.display_name,
            "tier": self.tier,
            "rating": round(self.rating, 1),
            "last_delta": round(self.last_delta, 1),
            "matches": self.matches,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "win_rate_pct": self.win_rate_pct,
            "avg_ttft_ms": avg_ttft,
            "avg_tps": avg_tps,
            "avg_rubric_score": avg_rubric,
        }


def compute_elo_update(
    rating_a: float,
    rating_b: float,
    outcome: VoteOutcome,
    k_factor: float = 32.0,
) -> Tuple[float, float, float, float]:
    """
    Standard Bradley-Terry / Chess ELO rating update.
    Returns (new_a, new_b, delta_a, delta_b).
    """
    expected_a = 1.0 / (1.0 + math.pow(10.0, (rating_b - rating_a) / 400.0))
    expected_b = 1.0 - expected_a

    if outcome == "a_wins":
        score_a, score_b = 1.0, 0.0
    elif outcome == "b_wins":
        score_a, score_b = 0.0, 1.0
    else:
        score_a, score_b = 0.5, 0.5

    delta_a = round(k_factor * (score_a - expected_a), 2)
    delta_b = round(k_factor * (score_b - expected_b), 2)
    return round(rating_a + delta_a, 2), round(rating_b + delta_b, 2), delta_a, delta_b


def _extract_json_candidate(text: str) -> str:
    m = _JSON_FENCE_RE.search(text or "")
    if m:
        return m.group(1).strip()
    return (text or "").strip()


def evaluate_response_with_rubric(response_text: str, rubric: EvalRubric) -> Dict[str, Any]:
    """
    Deterministic multi-assertion rubric evaluator (works 100% offline).
    Checks keyword coverage, forbidden leakage, regex, JSON validity, code fences,
    word bounds, and structural readability.
    """
    text = (response_text or "").strip()
    low = text.lower()
    words = text.split()
    word_count = len(words)

    checks: List[Dict[str, Any]] = []

    # 1. Required keywords
    for kw in rubric.must_contain:
        clean_kw = kw.strip()
        if not clean_kw:
            continue
        passed = clean_kw.lower() in low
        checks.append(
            {
                "rule": f"must_contain:{clean_kw}",
                "passed": passed,
                "weight": 1.0,
                "detail": f"Found '{clean_kw}'" if passed else f"Missing required term '{clean_kw}'",
            }
        )

    # 2. Forbidden keywords
    for bad in rubric.must_not_contain:
        clean_bad = bad.strip()
        if not clean_bad:
            continue
        passed = clean_bad.lower() not in low
        checks.append(
            {
                "rule": f"must_not_contain:{clean_bad}",
                "passed": passed,
                "weight": 1.2,
                "detail": f"Avoided '{clean_bad}'" if passed else f"Contains forbidden term '{clean_bad}'",
            }
        )

    # 3. Regex match
    if rubric.regex_pattern and rubric.regex_pattern.strip():
        try:
            passed = bool(re.search(rubric.regex_pattern.strip(), text, re.MULTILINE | re.IGNORECASE))
            detail = "Matched regex pattern" if passed else "Did not match required regex pattern"
        except re.error as exc:
            passed = False
            detail = f"Invalid regex: {exc}"
        checks.append(
            {
                "rule": "regex_pattern",
                "passed": passed,
                "weight": 1.2,
                "detail": detail,
            }
        )

    # 4. Strict JSON check
    if rubric.require_json:
        json_ok = False
        detail = "Valid JSON object/array parsed"
        try:
            json.loads(_extract_json_candidate(text))
            json_ok = True
        except Exception as exc:
            detail = f"JSON parse failed: {exc}"
        checks.append(
            {
                "rule": "valid_json",
                "passed": json_ok,
                "weight": 1.5,
                "detail": detail,
            }
        )

    # 5. Code block presence
    if rubric.require_code_block:
        has_code = bool(_CODE_FENCE_RE.search(text))
        checks.append(
            {
                "rule": "code_block_present",
                "passed": has_code,
                "weight": 1.0,
                "detail": "Fenced code block detected" if has_code else "Missing fenced ``` code block",
            }
        )

    # 6. Word count bounds
    if rubric.min_words > 0:
        passed = word_count >= rubric.min_words
        checks.append(
            {
                "rule": f"min_words:{rubric.min_words}",
                "passed": passed,
                "weight": 0.8,
                "detail": f"{word_count} words (min {rubric.min_words})",
            }
        )
    if rubric.max_words > 0:
        passed = word_count <= rubric.max_words
        checks.append(
            {
                "rule": f"max_words:{rubric.max_words}",
                "passed": passed,
                "weight": 0.8,
                "detail": f"{word_count} words (max {rubric.max_words})",
            }
        )

    # Structural quality heuristic (clarity, formatting, non-empty)
    structure_score = 0.0
    if word_count >= 12:
        structure_score += 45.0
    elif word_count > 0:
        structure_score += 25.0
    if _HEADING_OR_LIST_RE.search(text):
        structure_score += 30.0
    if _CODE_FENCE_RE.search(text) or ":" in text:
        structure_score += 25.0
    structure_score = min(100.0, structure_score)

    if checks:
        total_w = sum(c["weight"] for c in checks)
        earned_w = sum(c["weight"] for c in checks if c["passed"])
        assertion_score = (earned_w / max(0.01, total_w)) * 100.0
        overall_score = round((0.82 * assertion_score) + (0.18 * structure_score), 1)
    else:
        overall_score = round(structure_score, 1)

    passed_count = sum(1 for c in checks if c["passed"])
    return {
        "overall_score": overall_score,
        "structure_score": round(structure_score, 1),
        "word_count": word_count,
        "estimated_tokens": estimate_tokens(text),
        "checks_passed": passed_count,
        "checks_total": len(checks),
        "all_passed": passed_count == len(checks),
        "checks": checks,
    }


def _default_benchmark_cases() -> List[BenchmarkCase]:
    return [
        BenchmarkCase(
            id="bench-math-hinglish",
            suite="hinglish_reasoning",
            title="Hinglish Multi-Step Arithmetic",
            prompt="25% of 480 + (256 * 16) kitna hota hai? Step-by-step Hinglish mein samjhao.",
            rubric=EvalRubric(
                must_contain=["120", "4096", "4216"],
                min_words=15,
            ),
        ),
        BenchmarkCase(
            id="bench-fastapi-security",
            suite="production_coding",
            title="FastAPI Parameterized SQL Fix",
            prompt=(
                "Write a secure async FastAPI endpoint using SQLAlchemy parameterized text() query "
                "to fetch a user by email without SQL injection. Return runnable Python code."
            ),
            rubric=EvalRubric(
                must_contain=["async def", "text(", "email"],
                must_not_contain=["f\"SELECT", "f'SELECT"],
                require_code_block=True,
                min_words=25,
            ),
        ),
        BenchmarkCase(
            id="bench-json-schema",
            suite="structured_json",
            title="Strict JSON Architecture Output",
            prompt=(
                "Output ONLY valid JSON with keys 'backend', 'frontend', 'database', and 'streaming' "
                "describing LUMO AI's stack (FastAPI, Next.js 15, Neon PostgreSQL pgvector, SSE)."
            ),
            rubric=EvalRubric(
                must_contain=["FastAPI", "Next.js", "PostgreSQL", "SSE"],
                require_json=True,
            ),
        ),
        BenchmarkCase(
            id="bench-nextjs-hydration",
            suite="production_coding",
            title="Next.js 15 Hydration Guard",
            prompt=(
                "Explain why reading window.localStorage inside render causes a React hydration mismatch "
                "in Next.js 15, and provide the exact TypeScript useEffect fix."
            ),
            rubric=EvalRubric(
                must_contain=["useEffect", "localStorage", "hydration"],
                require_code_block=True,
                min_words=30,
            ),
        ),
    ]


class ModelEvalArenaEngine:
    """
    Production AI Model Benchmark & Prompt Eval Arena for LUMO AI.
    Supports concurrent multi-model SSE battles, blind mode voting, persistent Chess ELO ratings,
    benchmark suites, and deterministic offline/online multi-metric rubric grading.
    """

    def __init__(self) -> None:
        self._elo: Dict[str, ModelEloEntry] = {
            m["slug"]: ModelEloEntry(
                slug=m["slug"],
                display_name=m["display_name"],
                tier=m["tier"],
            )
            for m in ARENA_MODELS
        }
        self._cases: Dict[str, BenchmarkCase] = {
            c.id: c for c in _default_benchmark_cases()
        }
        self._battle_log: Deque[Dict[str, Any]] = deque(maxlen=60)
        self._total_votes: int = 0
        self._total_battles: int = 0

    def get_leaderboard(self) -> List[Dict[str, Any]]:
        ranked = sorted(
            self._elo.values(),
            key=lambda e: (e.rating, e.win_rate_pct, e.matches),
            reverse=True,
        )
        out: List[Dict[str, Any]] = []
        for idx, entry in enumerate(ranked, start=1):
            d = entry.to_dict()
            d["rank"] = idx
            out.append(d)
        return out

    def get_status(self) -> Dict[str, Any]:
        llm_ready = ai_client.is_configured()
        return {
            "ready": True,
            "llm_configured": llm_ready,
            "models": list(ARENA_MODELS),
            "leaderboard": self.get_leaderboard(),
            "benchmark_cases": [c.to_dict() for c in self._cases.values()],
            "total_battles": self._total_battles,
            "total_votes": self._total_votes,
            "recent_battles": list(self._battle_log)[:12],
            "detail": (
                None
                if llm_ready
                else "Rubric evaluator, benchmark suites, and ELO leaderboard are READY. Connect LUMO_INFERENCE_BASE_URL to stream live side-by-side multi-model battles."
            ),
        }

    def add_benchmark_case(
        self,
        suite: str,
        title: str,
        prompt: str,
        rubric: EvalRubric,
    ) -> BenchmarkCase:
        case_id = f"case-{uuid.uuid4().hex[:8]}"
        case = BenchmarkCase(
            id=case_id,
            suite=(suite or "custom").strip()[:48],
            title=(title or "Custom Benchmark").strip()[:100],
            prompt=(prompt or "").strip()[:6000],
            rubric=rubric,
            builtin=False,
        )
        self._cases[case_id] = case
        return case

    def record_vote(
        self,
        model_a: str,
        model_b: str,
        outcome: VoteOutcome,
        prompt_preview: str = "",
        blind_mode: bool = False,
    ) -> Dict[str, Any]:
        if model_a == model_b:
            raise ValueError("Select two distinct models to record an ELO battle vote.")
        if model_a not in self._elo or model_b not in self._elo:
            raise KeyError("Unknown model slug in ELO arena vote.")

        entry_a = self._elo[model_a]
        entry_b = self._elo[model_b]

        new_a, new_b, delta_a, delta_b = compute_elo_update(
            entry_a.rating, entry_b.rating, outcome
        )
        entry_a.rating = new_a
        entry_b.rating = new_b
        entry_a.last_delta = delta_a
        entry_b.last_delta = delta_b

        if outcome == "a_wins":
            entry_a.wins += 1
            entry_b.losses += 1
        elif outcome == "b_wins":
            entry_b.wins += 1
            entry_a.losses += 1
        else:
            entry_a.ties += 1
            entry_b.ties += 1

        self._total_votes += 1
        record = {
            "vote_id": f"vote-{uuid.uuid4().hex[:8]}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_a": model_a,
            "model_b": model_b,
            "outcome": outcome,
            "blind_mode": blind_mode,
            "delta_a": delta_a,
            "delta_b": delta_b,
            "new_rating_a": new_a,
            "new_rating_b": new_b,
            "prompt_preview": (prompt_preview or "").strip()[:90],
        }
        self._battle_log.appendleft(record)
        return {
            "vote": record,
            "leaderboard": self.get_leaderboard(),
        }

    def reset_elo(self) -> List[Dict[str, Any]]:
        for entry in self._elo.values():
            entry.rating = 1200.0
            entry.wins = 0
            entry.losses = 0
            entry.ties = 0
            entry.last_delta = 0.0
        self._total_votes = 0
        self._battle_log.clear()
        return self.get_leaderboard()

    def score_candidates_offline(
        self,
        candidates: List[Dict[str, str]],
        rubric: EvalRubric,
    ) -> Dict[str, Any]:
        scored: List[Dict[str, Any]] = []
        for idx, item in enumerate(candidates):
            label = str(item.get("label") or f"Candidate {idx + 1}")[:60]
            model_slug = str(item.get("model_slug") or "")
            content = str(item.get("content") or "")
            eval_res = evaluate_response_with_rubric(content, rubric)
            if model_slug in self._elo:
                self._elo[model_slug].rubric_scores.append(eval_res["overall_score"])
            scored.append(
                {
                    "label": label,
                    "model_slug": model_slug or None,
                    "evaluation": eval_res,
                }
            )
        scored.sort(key=lambda x: x["evaluation"]["overall_score"], reverse=True)
        winner = scored[0]["label"] if scored else None
        return {
            "winner": winner,
            "rubric": rubric.to_dict(),
            "results": scored,
        }

    async def stream_arena_battle(
        self,
        prompt: str,
        models: List[str],
        blind_mode: bool = False,
        rubric: Optional[EvalRubric] = None,
        temperature: float = 0.45,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"arena-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        clean_prompt = (prompt or "").strip()
        if len(clean_prompt) < 3:
            yield {"event": "error", "data": {"code": "INVALID_PROMPT", "error": "Prompt must be at least 3 characters."}}
            return

        valid_models = [m for m in dict.fromkeys(models) if m in self._elo][:4]
        if len(valid_models) < 2:
            valid_models = ["lumo-lite", "lumo-pro-ultra"]

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        f"MODEL_NOT_CONFIGURED — Arena battle queued for {', '.join(valid_models)}, "
                        "but no self-hosted inference server (LUMO_INFERENCE_BASE_URL) is connected. "
                        "Use the Offline Rubric Eval Studio tab to grade candidate responses and update ELO ratings."
                    ),
                },
            }
            return

        self._total_battles += 1
        aliases = [f"Contender {chr(65 + i)}" for i in range(len(valid_models))]

        yield {
            "event": "battle_started",
            "data": {
                "request_id": req_id,
                "blind_mode": blind_mode,
                "contenders": [
                    {
                        "slot": idx,
                        "alias": aliases[idx],
                        "model_slug": slug,
                        "display_name": aliases[idx] if blind_mode else self._elo[slug].display_name,
                    }
                    for idx, slug in enumerate(valid_models)
                ],
            },
        }

        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        backend = ai_client.resolve_backend_type()
        endpoint_url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()

        async def _run_contender(slot: int, slug: str) -> None:
            model = model_registry.get_model(slug)
            t_start = time.perf_counter()
            ttft_ms: Optional[float] = None
            collected: List[str] = []
            think_filter = ThinkTagStreamFilter()

            payload = {
                "model": model.resolve_upstream_model(),
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"You are {model.display_name}. Give a crisp, accurate, production-grade answer "
                            "matching the user's language (English or Hinglish)."
                        ),
                    },
                    {"role": "user", "content": clean_prompt},
                ],
                "temperature": max(0.0, min(1.2, float(temperature))),
                "max_tokens": min(3072, model.max_output_tokens),
                "stream": True,
            }

            try:
                async with http_client.stream("POST", endpoint_url, json=payload, timeout=150.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                    if resp.status_code >= 400:
                        raise InferenceConfigurationError(
                            LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                            f"HTTP {resp.status_code} from inference backend",
                        )
                    async for line in resp.aiter_lines():
                        if ai_client.is_cancelled(req_id):
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = (
                                ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                                or ""
                            )
                            if delta:
                                clean_delta = think_filter.feed(delta)
                                if clean_delta:
                                    if ttft_ms is None:
                                        ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                                    collected.append(clean_delta)
                                    await queue.put(
                                        {
                                            "event": "contender_token",
                                            "data": {"slot": slot, "delta": clean_delta, "ttft_ms": ttft_ms},
                                        }
                                    )
                        except json.JSONDecodeError:
                            continue

                tail = think_filter.flush()
                if tail:
                    collected.append(tail)
                    await queue.put({"event": "contender_token", "data": {"slot": slot, "delta": tail}})

                total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                full_text = "".join(collected).strip()
                out_tokens = estimate_tokens(full_text)
                tps = round(out_tokens / max(0.05, total_ms / 1000.0), 1)
                final_ttft = ttft_ms if ttft_ms is not None else total_ms

                elo_entry = self._elo[slug]
                elo_entry.ttft_samples_ms.append(final_ttft)
                elo_entry.tps_samples.append(tps)

                rubric_res = (
                    evaluate_response_with_rubric(full_text, rubric)
                    if rubric is not None
                    else evaluate_response_with_rubric(full_text, EvalRubric())
                )
                elo_entry.rubric_scores.append(rubric_res["overall_score"])

                await queue.put(
                    {
                        "event": "contender_done",
                        "data": {
                            "slot": slot,
                            "model_slug": slug,
                            "ttft_ms": final_ttft,
                            "total_latency_ms": total_ms,
                            "output_tokens": out_tokens,
                            "tps": tps,
                            "evaluation": rubric_res,
                        },
                    }
                )
            except Exception as exc:
                await queue.put(
                    {
                        "event": "contender_error",
                        "data": {"slot": slot, "model_slug": slug, "error": str(exc)},
                    }
                )

        tasks = [
            asyncio.create_task(_run_contender(idx, slug))
            for idx, slug in enumerate(valid_models)
        ]

        async def _await_all() -> None:
            await asyncio.gather(*tasks, return_exceptions=True)
            await queue.put(None)

        coordinator = asyncio.create_task(_await_all())

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if not coordinator.done():
                for t in tasks:
                    t.cancel()
                coordinator.cancel()

        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "leaderboard": self.get_leaderboard(),
            },
        }


eval_arena_engine = ModelEvalArenaEngine()
