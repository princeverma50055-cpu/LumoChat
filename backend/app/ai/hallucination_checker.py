from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Deque, Dict, List, Literal, Optional, Tuple
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.long_term_memory import compute_local_embedding, cosine_similarity
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.hallucination_checker")

ClaimVerdict = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "CONTRADICTED", "UNVERIFIED"]
ClaimCategory = Literal[
    "numeric_stat",
    "date_temporal",
    "citation_ref",
    "technical_spec",
    "entity_fact",
    "general_assertion",
]

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"\'(\[]|[-*•])|\n+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_+#.-]{2,}")
_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])(?:₹|\$|€|£)?\d+(?:,\d{3})*(?:\.\d+)?%?(?![a-zA-Z0-9_])")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_CITATION_BRACKET_RE = re.compile(r"\[(\d{1,3})\]")
_URL_RE = re.compile(r"https?://[^\s)\]>\"\']+")
_NEGATION_RE = re.compile(
    r"\b(not|never|no|none|neither|without|cannot|can't|won't|doesn't|don't|didn't|isn't|aren't|wasn't|weren't|false|nahi|nahin)\b",
    re.IGNORECASE,
)
_TECH_SPEC_RE = re.compile(
    r"\b(FastAPI|Next\.js|PostgreSQL|pgvector|Docker|Kubernetes|vLLM|llama\.cpp|OAuth|JWT|SSE|TLS|HTTP|REST|GraphQL|Python|TypeScript|React|Neon|Vercel|Render|CUDA|GPU)\b",
    re.IGNORECASE,
)
_CAPITALIZED_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b")
_HEDGING_OR_FILLER_RE = re.compile(
    r"^(?:sure|certainly|here is|here are|hope this helps|let me know|in summary|to summarize|hello|hi|namaste)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "was", "were",
    "are", "been", "being", "into", "onto", "over", "under", "about", "above", "below",
    "their", "there", "these", "those", "which", "while", "where", "when", "what", "will",
    "would", "should", "could", "also", "than", "then", "them", "they", "your", "ours",
    "such", "only", "very", "more", "most", "some", "each", "both", "much", "many",
}


def _normalize_number(raw: str) -> Optional[float]:
    cleaned = re.sub(r"[₹$€£,\s%]", "", raw or "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _extract_numbers(text: str) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    for m in _NUMBER_RE.finditer(text or ""):
        raw = m.group(0)
        val = _normalize_number(raw)
        if val is not None:
            out.append((raw, val))
    return out


def _content_tokens(text: str) -> set[str]:
    return {
        t.lower()
        for t in _TOKEN_RE.findall(text or "")
        if t.lower() not in _STOPWORDS and len(t) >= 2
    }


def _classify_claim_category(sentence: str) -> ClaimCategory:
    if _CITATION_BRACKET_RE.search(sentence) or _URL_RE.search(sentence):
        return "citation_ref"
    if _YEAR_RE.search(sentence):
        return "date_temporal"
    if _NUMBER_RE.search(sentence):
        return "numeric_stat"
    if _TECH_SPEC_RE.search(sentence):
        return "technical_spec"
    if len(_CAPITALIZED_ENTITY_RE.findall(sentence)) >= 2:
        return "entity_fact"
    return "general_assertion"


@dataclass
class AtomicClaim:
    id: str
    index: int
    text: str
    category: ClaimCategory
    numbers: List[str] = field(default_factory=list)
    years: List[str] = field(default_factory=list)
    citations: List[int] = field(default_factory=list)
    has_negation: bool = False


@dataclass
class VerifiedClaimResult:
    claim_id: str
    index: int
    text: str
    category: ClaimCategory
    verdict: ClaimVerdict
    confidence: float  # 0.0 - 1.0
    similarity_score: float
    evidence_snippet: Optional[str] = None
    source_index: Optional[int] = None
    explanation: str = ""
    suggested_fix: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "index": self.index,
            "text": self.text,
            "category": self.category,
            "verdict": self.verdict,
            "confidence": round(self.confidence, 3),
            "similarity_score": round(self.similarity_score, 3),
            "evidence_snippet": self.evidence_snippet,
            "source_index": self.source_index,
            "explanation": self.explanation,
            "suggested_fix": self.suggested_fix,
        }


def extract_atomic_claims(response_text: str, max_claims: int = 35) -> List[AtomicClaim]:
    """
    Decomposes an AI response into discrete verifiable atomic claims,
    stripping code fences and skipping conversational filler or questions.
    """
    prose = _CODE_FENCE_RE.sub(" ", response_text or "").strip()
    if not prose:
        return []

    raw_segments = _SENTENCE_SPLIT_RE.split(prose)
    claims: List[AtomicClaim] = []

    for seg in raw_segments:
        clean = re.sub(r"^[\s\-*•#>]+", "", seg).strip()
        clean = re.sub(r"\s+", " ", clean)
        if len(clean) < 16 or clean.endswith("?"):
            continue
        if _HEDGING_OR_FILLER_RE.match(clean) and len(clean) < 75:
            continue

        nums = [raw for raw, _ in _extract_numbers(clean)]
        years = _YEAR_RE.findall(clean)
        cites = [int(c) for c in _CITATION_BRACKET_RE.findall(clean)]
        has_neg = bool(_NEGATION_RE.search(clean))
        cat = _classify_claim_category(clean)

        claims.append(
            AtomicClaim(
                id=f"clm-{len(claims) + 1}",
                index=len(claims) + 1,
                text=clean[:500],
                category=cat,
                numbers=nums,
                years=years,
                citations=cites,
                has_negation=has_neg,
            )
        )
        if len(claims) >= max_claims:
            break

    return claims


def split_source_evidence_units(sources: List[str]) -> List[Dict[str, Any]]:
    """Breaks provided ground-truth sources into indexed searchable evidence sentences."""
    units: List[Dict[str, Any]] = []
    for src_idx, src_text in enumerate(sources, start=1):
        cleaned_src = (src_text or "").strip()
        if not cleaned_src:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(cleaned_src):
            s = re.sub(r"\s+", " ", sent).strip()
            if len(s) < 10:
                continue
            units.append(
                {
                    "source_index": src_idx,
                    "text": s[:600],
                    "embedding": compute_local_embedding(s),
                    "tokens": _content_tokens(s),
                    "numbers": _extract_numbers(s),
                    "years": set(_YEAR_RE.findall(s)),
                    "has_negation": bool(_NEGATION_RE.search(s)),
                }
            )
    return units


def audit_inline_citations(response_text: str, source_count: int) -> Dict[str, Any]:
    """Audits [1]..[N] citation markers and embedded URLs for orphan or suspicious links."""
    cited_nums = sorted({int(m) for m in _CITATION_BRACKET_RE.findall(response_text or "")})
    orphan_citations = [n for n in cited_nums if n < 1 or n > source_count] if source_count > 0 else cited_nums
    urls = list(dict.fromkeys(_URL_RE.findall(response_text or "")))

    suspicious_urls = [
        u
        for u in urls
        if any(
            marker in u.lower()
            for marker in ("example.com", "placeholder", "fake", "localhost", "127.0.0.1", "xxx")
        )
    ]

    total_refs = len(cited_nums) + len(urls)
    bad_refs = len(orphan_citations) + len(suspicious_urls)
    integrity_pct = (
        100.0 if total_refs == 0 else round(max(0.0, ((total_refs - bad_refs) / total_refs) * 100.0), 1)
    )

    return {
        "cited_indices": cited_nums,
        "source_count": source_count,
        "orphan_citations": orphan_citations,
        "urls_found": urls[:20],
        "suspicious_urls": suspicious_urls,
        "citation_integrity_pct": integrity_pct,
    }


def _verify_claim_against_evidence(
    claim: AtomicClaim,
    evidence_units: List[Dict[str, Any]],
) -> VerifiedClaimResult:
    """
    Deterministic NLI-style claim verifier:
    Combines 384-dim cosine similarity, content-token overlap, numeric/year exact comparison,
    and negation polarity mismatch detection.
    """
    if not evidence_units:
        # No ground-truth sources provided: run self-consistency / risk heuristics
        risk_notes: List[str] = []
        if claim.category == "numeric_stat":
            risk_notes.append("Contains specific numeric figure without attached source context")
        if claim.category == "date_temporal":
            risk_notes.append("Contains date/year assertion without verifiable reference")
        if claim.citations:
            risk_notes.append(f"References citation(s) {claim.citations} but no source documents were supplied")

        return VerifiedClaimResult(
            claim_id=claim.id,
            index=claim.index,
            text=claim.text,
            category=claim.category,
            verdict="UNVERIFIED",
            confidence=0.62 if risk_notes else 0.50,
            similarity_score=0.0,
            evidence_snippet=None,
            source_index=None,
            explanation="; ".join(risk_notes) if risk_notes else "No ground-truth source provided to verify this claim.",
            suggested_fix="Attach source context or run Deep Research to ground this claim.",
        )

    c_emb = compute_local_embedding(claim.text)
    c_tokens = _content_tokens(claim.text)
    c_nums = _extract_numbers(claim.text)
    c_years = set(claim.years)

    best_unit: Optional[Dict[str, Any]] = None
    best_combined = -1.0
    best_overlap = 0.0

    for unit in evidence_units:
        sem = max(0.0, cosine_similarity(c_emb, unit["embedding"]))
        u_tokens = unit["tokens"]
        overlap = len(c_tokens & u_tokens) / max(1, len(c_tokens)) if c_tokens else 0.0
        combined = (0.55 * sem) + (0.45 * overlap)
        if combined > best_combined:
            best_combined = combined
            best_overlap = overlap
            best_unit = unit

    if not best_unit or best_combined < 0.22:
        return VerifiedClaimResult(
            claim_id=claim.id,
            index=claim.index,
            text=claim.text,
            category=claim.category,
            verdict="UNVERIFIED",
            confidence=0.76,
            similarity_score=max(0.0, best_combined),
            evidence_snippet=best_unit["text"] if best_unit and best_combined > 0.10 else None,
            source_index=best_unit["source_index"] if best_unit and best_combined > 0.10 else None,
            explanation="No sufficiently matching evidence found in provided source documents.",
            suggested_fix="Remove unsupported claim or cite a verified source.",
        )

    # Check 1: Year / temporal contradiction
    u_years: set[str] = best_unit["years"]
    if c_years and u_years and not (c_years & u_years):
        return VerifiedClaimResult(
            claim_id=claim.id,
            index=claim.index,
            text=claim.text,
            category=claim.category,
            verdict="CONTRADICTED",
            confidence=0.91,
            similarity_score=best_combined,
            evidence_snippet=best_unit["text"],
            source_index=best_unit["source_index"],
            explanation=f"Year mismatch: claim cites {sorted(c_years)} while source states {sorted(u_years)}.",
            suggested_fix=f"Update year reference to match source ({', '.join(sorted(u_years))}).",
        )

    # Check 2: Numeric value contradiction (ignoring years already checked)
    c_non_year_nums = [(raw, val) for raw, val in c_nums if raw not in c_years]
    u_non_year_nums = [(raw, val) for raw, val in best_unit["numbers"] if raw not in u_years]

    if c_non_year_nums and u_non_year_nums:
        u_vals = [v for _, v in u_non_year_nums]
        mismatched: List[str] = []
        matched_any = False
        for raw_c, val_c in c_non_year_nums:
            # Allow tiny rounding tolerance (<= 1%)
            if any(abs(val_c - uv) <= max(0.01, abs(uv) * 0.01) for uv in u_vals):
                matched_any = True
            else:
                mismatched.append(raw_c)

        if mismatched and not matched_any:
            src_nums_str = ", ".join(r for r, _ in u_non_year_nums[:4])
            return VerifiedClaimResult(
                claim_id=claim.id,
                index=claim.index,
                text=claim.text,
                category=claim.category,
                verdict="CONTRADICTED",
                confidence=0.92,
                similarity_score=best_combined,
                evidence_snippet=best_unit["text"],
                source_index=best_unit["source_index"],
                explanation=(
                    f"Numeric mismatch: claim states {', '.join(mismatched)} "
                    f"but matching source states {src_nums_str}."
                ),
                suggested_fix=f"Correct numeric figure(s) to match source: {src_nums_str}.",
            )

    # Check 3: Negation polarity flip on closely matching sentences
    if best_combined >= 0.44 and claim.has_negation != best_unit["has_negation"]:
        return VerifiedClaimResult(
            claim_id=claim.id,
            index=claim.index,
            text=claim.text,
            category=claim.category,
            verdict="CONTRADICTED",
            confidence=0.86,
            similarity_score=best_combined,
            evidence_snippet=best_unit["text"],
            source_index=best_unit["source_index"],
            explanation="Polarity contradiction: claim reverses the negation/affirmation present in the source.",
            suggested_fix="Align statement polarity with the source evidence.",
        )

    # Check 4: Supported vs Partially Supported thresholds
    if best_combined >= 0.48 or (best_overlap >= 0.55 and best_combined >= 0.38):
        return VerifiedClaimResult(
            claim_id=claim.id,
            index=claim.index,
            text=claim.text,
            category=claim.category,
            verdict="SUPPORTED",
            confidence=min(0.97, 0.68 + best_combined * 0.35),
            similarity_score=best_combined,
            evidence_snippet=best_unit["text"],
            source_index=best_unit["source_index"],
            explanation=f"Directly grounded in Source #{best_unit['source_index']} (match {int(best_combined * 100)}%).",
        )

    return VerifiedClaimResult(
        claim_id=claim.id,
        index=claim.index,
        text=claim.text,
        category=claim.category,
        verdict="PARTIALLY_SUPPORTED",
        confidence=0.71,
        similarity_score=best_combined,
        evidence_snippet=best_unit["text"],
        source_index=best_unit["source_index"],
        explanation=f"Partially overlaps with Source #{best_unit['source_index']} (match {int(best_combined * 100)}%), but contains extra unverified details.",
        suggested_fix="Trim extra details not explicitly backed by the source.",
    )


def _detect_internal_contradictions(claims: List[AtomicClaim]) -> List[Dict[str, Any]]:
    """Detects claims inside the same AI response that contradict each other."""
    conflicts: List[Dict[str, Any]] = []
    embeddings = [compute_local_embedding(c.text) for c in claims]
    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            if sim >= 0.52 and claims[i].has_negation != claims[j].has_negation:
                conflicts.append(
                    {
                        "claim_a_id": claims[i].id,
                        "claim_b_id": claims[j].id,
                        "reason": "Internal polarity conflict between two claims in the same response.",
                    }
                )
    return conflicts[:5]


def _compute_trust_summary(
    verified: List[VerifiedClaimResult],
    citation_audit: Dict[str, Any],
    internal_conflicts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    total = len(verified)
    counts = {
        "SUPPORTED": sum(1 for v in verified if v.verdict == "SUPPORTED"),
        "PARTIALLY_SUPPORTED": sum(1 for v in verified if v.verdict == "PARTIALLY_SUPPORTED"),
        "CONTRADICTED": sum(1 for v in verified if v.verdict == "CONTRADICTED"),
        "UNVERIFIED": sum(1 for v in verified if v.verdict == "UNVERIFIED"),
    }

    if total == 0:
        trust_score = 100.0
    else:
        raw_points = (
            counts["SUPPORTED"] * 1.0
            + counts["PARTIALLY_SUPPORTED"] * 0.62
            + counts["UNVERIFIED"] * 0.30
            - counts["CONTRADICTED"] * 0.85
        )
        base_score = max(0.0, min(100.0, (raw_points / total) * 100.0))
        orphan_penalty = min(20.0, len(citation_audit.get("orphan_citations") or []) * 7.5)
        conflict_penalty = min(15.0, len(internal_conflicts) * 7.5)
        trust_score = round(max(0.0, base_score - orphan_penalty - conflict_penalty), 1)

    hallucination_risk_pct = round(100.0 - trust_score, 1)
    if trust_score >= 85.0 and counts["CONTRADICTED"] == 0:
        grade = "A+ VERIFIED"
    elif trust_score >= 68.0 and counts["CONTRADICTED"] == 0:
        grade = "B MOSTLY GROUNDED"
    elif trust_score >= 45.0:
        grade = "C NEEDS REVIEW"
    else:
        grade = "D HIGH HALLUCINATION RISK"

    return {
        "total_claims": total,
        "counts": counts,
        "trust_score": trust_score,
        "hallucination_risk_pct": hallucination_risk_pct,
        "grade": grade,
        "citation_audit": citation_audit,
        "internal_conflicts": internal_conflicts,
    }


class HallucinationCheckerEngine:
    """
    Production Inline Hallucination Checker & Claim Verifier for LUMO AI.
    Performs atomic claim decomposition, deterministic semantic + numeric + polarity NLI,
    citation integrity auditing, optional LLM verification/grounded rewrite, and live SSE streaming.
    """

    def __init__(self) -> None:
        self._audit_history: Deque[Dict[str, Any]] = deque(maxlen=50)
        self._total_audits: int = 0
        self._total_contradictions_caught: int = 0

    def get_readiness(self) -> Dict[str, Any]:
        llm_ready = ai_client.is_configured()
        avg_trust = (
            round(
                sum(a["trust_score"] for a in self._audit_history) / len(self._audit_history), 1
            )
            if self._audit_history
            else 0.0
        )
        return {
            "ready": True,
            "deterministic_verifier_ready": True,
            "llm_rewrite_configured": llm_ready,
            "total_audits": self._total_audits,
            "total_contradictions_caught": self._total_contradictions_caught,
            "avg_trust_score": avg_trust,
            "recent_audits": list(self._audit_history)[:10],
            "detail": (
                None
                if llm_ready
                else "Deterministic claim verifier, numeric/polarity contradiction detector, and citation auditor are READY. Connect LUMO_INFERENCE_BASE_URL for AI auto-rewriting."
            ),
        }

    def verify_response_sync(
        self,
        response_text: str,
        sources: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        source_list = [s.strip() for s in (sources or []) if (s or "").strip()]
        claims = extract_atomic_claims(response_text)
        evidence_units = split_source_evidence_units(source_list)
        citation_audit = audit_inline_citations(response_text, len(source_list))
        internal_conflicts = _detect_internal_contradictions(claims)

        verified = [_verify_claim_against_evidence(c, evidence_units) for c in claims]
        summary = _compute_trust_summary(verified, citation_audit, internal_conflicts)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        audit_id = f"hc-{uuid.uuid4().hex[:8]}"
        self._total_audits += 1
        self._total_contradictions_caught += summary["counts"]["CONTRADICTED"]
        self._audit_history.appendleft(
            {
                "audit_id": audit_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trust_score": summary["trust_score"],
                "grade": summary["grade"],
                "total_claims": summary["total_claims"],
                "contradicted": summary["counts"]["CONTRADICTED"],
                "latency_ms": latency_ms,
            }
        )

        return {
            "audit_id": audit_id,
            "engine": "deterministic_hybrid_nli",
            "summary": summary,
            "claims": [v.to_dict() for v in verified],
            "latency_ms": latency_ms,
        }

    async def verify_and_rewrite_stream(
        self,
        response_text: str,
        sources: Optional[List[str]] = None,
        auto_rewrite: bool = False,
        model_slug: str = "lumo-pro-ultra",
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"verify-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        clean_text = (response_text or "").strip()
        if len(clean_text) < 10:
            yield {
                "event": "error",
                "data": {"code": "INVALID_INPUT", "error": "Provide at least 10 characters of AI output to verify."},
            }
            return

        source_list = [s.strip() for s in (sources or []) if (s or "").strip()]
        claims = extract_atomic_claims(clean_text)
        evidence_units = split_source_evidence_units(source_list)
        citation_audit = audit_inline_citations(clean_text, len(source_list))
        internal_conflicts = _detect_internal_contradictions(claims)

        yield {
            "event": "claims_extracted",
            "data": {
                "request_id": req_id,
                "claim_count": len(claims),
                "source_count": len(source_list),
                "citation_audit": citation_audit,
            },
        }

        verified: List[VerifiedClaimResult] = []
        for clm in claims:
            res = _verify_claim_against_evidence(clm, evidence_units)
            verified.append(res)
            yield {"event": "claim_verified", "data": res.to_dict()}

        summary = _compute_trust_summary(verified, citation_audit, internal_conflicts)
        self._total_audits += 1
        self._total_contradictions_caught += summary["counts"]["CONTRADICTED"]
        self._audit_history.appendleft(
            {
                "audit_id": req_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "trust_score": summary["trust_score"],
                "grade": summary["grade"],
                "total_claims": summary["total_claims"],
                "contradicted": summary["counts"]["CONTRADICTED"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        yield {
            "event": "audit_summary",
            "data": {"audit_id": req_id, "summary": summary, "latency_ms": latency_ms},
        }
        if auto_rewrite:
            from app.ai.client import ai_client
            from app.ai.registry import model_registry
            from app.core.contracts import LumoErrorCode

            if not ai_client.is_configured():
                yield {
                    "event": "error",
                    "data": {
                        "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                        "error": (
                            "MODEL_NOT_CONFIGURED — Claim verification finished offline, "
                            "but AI auto-rewrite requires NVIDIA_API_KEY or LUMO_INFERENCE_BASE_URL."
                        ),
                        "audit_id": req_id,
                    },
                }
                return

            model = model_registry.get_model(model_slug)
            rewrite_prompt = (
                "Rewrite the following draft so every claim strictly aligns with the provided sources "
                "and removes contradicted or unsupported statements.\n\n"
                f"DRAFT:\n{response_text[:8000]}\n\n"
                f"SOURCES:\n{chr(10).join(source_list)[:8000]}"
            )
            rewritten_chunks = []
            async for evt in ai_client.stream_chat_events(
                model_config=model,
                messages=[
                    {"role": "system", "content": "You are LUMO Fact-Check Rewriter. Output only the corrected grounded answer."},
                    {"role": "user", "content": rewrite_prompt},
                ],
                temperature=0.2,
                max_tokens=min(4096, model.max_output_tokens),
                enable_thinking=False,
                request_id=req_id,
            ):
                if evt.get("type") == "content" and evt.get("delta"):
                    d = str(evt["delta"])
                    rewritten_chunks.append(d)
                    yield {"event": "rewrite_token", "data": {"delta": d, "audit_id": req_id}}
            yield {
                "event": "rewrite_complete",
                "data": {"audit_id": req_id, "rewritten_text": "".join(rewritten_chunks).strip()},
            }
        yield {
            "event": "done",
            "data": {"audit_id": req_id, "latency_ms": latency_ms},
        }


hallucination_checker = HallucinationCheckerEngine()
