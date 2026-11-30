from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.context_compression import estimate_messages_tokens
from app.ai.hybrid_router import DEFAULT_TIER_PROFILES, RoutingPolicy, hybrid_router
from app.ai.long_term_memory import long_term_memory
from app.ai.prompt_firewall import FirewallPolicy, prompt_firewall
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.chat_pipeline")


def normalize_thinking_level(raw: Optional[str], fallback: str = "standard") -> str:
    val = (raw or "").strip().lower()
    if val in ("fast", "low", "instant"):
        return "fast"
    if val in ("high", "deep", "max", "reasoning"):
        return "high"
    if val in ("standard", "balanced", "medium"):
        return "standard"
    return fallback


class UnifiedChatPipeline:
    """
    End-to-End LUMO /chat Orchestrator uniting:
      1. Feature #19: Zero-Trust Prompt Firewall, DPDP/Global PII Redactor & Reversible Vault
      2. Feature #6:  Cross-Chat Long-Term Memory Recall & Background Auto-Extraction
      3. Feature #16: Smart Hybrid Auto-Router, Semantic Cache & Circuit-Breaker Failover
    """

    async def _background_extract_memories(
        self, user_id: str, sanitized_user_text: str
    ) -> None:
        try:
            await long_term_memory.extract_from_text(
                user_id=user_id,
                text=sanitized_user_text,
                model_slug="lumo-lite",
            )
        except Exception as exc:
            logger.debug("Background memory extraction skipped: %s", exc)

    async def stream_chat_turn(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        user_id: str = "default",
        model_slug: str = "auto",
        thinking_level: Optional[str] = None,
        auto_route: bool = True,
        routing_policy: Optional[RoutingPolicy] = None,
        firewall_enabled: bool = True,
        firewall_policy: Optional[FirewallPolicy] = None,
        rehydrate_pii: bool = True,
        memory_enabled: bool = True,
        auto_extract_memory: bool = True,
        memory_top_k: int = 6,
        temperature: Optional[float] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"chat-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        raw_prompt = (prompt or "").strip()
        if not raw_prompt:
            yield {
                "event": "error",
                "data": {"code": "INVALID_REQUEST", "error": "Message prompt cannot be empty."},
            }
            return

        uid = (user_id or "default").strip() or "default"
        safe_history = [
            {
                "role": str(m.get("role") or "user"),
                "content": str(m.get("content") or "").strip()[:12000],
            }
            for m in (history or [])[-16:]
            if str(m.get("role") or "") in ("user", "assistant")
            and str(m.get("content") or "").strip()
        ]

        # =====================================================================
        # STAGE 1: FEATURE #19 — ZERO-TRUST PROMPT FIREWALL & PII VAULT
        # =====================================================================
        sanitized_prompt = raw_prompt
        vault_session_id: Optional[str] = None
        vault_token_count = 0

        if firewall_enabled:
            fw_res = prompt_firewall.inspect_and_protect(
                text=raw_prompt,
                policy=firewall_policy,
                record_audit=True,
            )
            sanitized_prompt = fw_res["sanitized_text"]
            vault_session_id = fw_res["vault_session_id"]
            vault_token_count = int(fw_res["vault_token_count"] or 0)

            yield {
                "event": "pipeline_firewall",
                "data": {
                    "enabled": True,
                    "audit_id": fw_res["audit_id"],
                    "policy": fw_res["policy"],
                    "decision": fw_res["decision"],
                    "blocked": fw_res["blocked"],
                    "risk_score": fw_res["risk_score"],
                    "vault_session_id": vault_session_id,
                    "vault_token_count": vault_token_count,
                    "sanitized_preview": sanitized_prompt[:300],
                    "findings": fw_res["findings"],
                    "latency_ms": fw_res["latency_ms"],
                },
            }

            if fw_res["blocked"]:
                yield {
                    "event": "error",
                    "data": {
                        "code": "FIREWALL_BLOCKED",
                        "error": fw_res["block_reason"]
                        or "Blocked by LUMO Zero-Trust Prompt Firewall.",
                    },
                }
                return
        else:
            yield {
                "event": "pipeline_firewall",
                "data": {
                    "enabled": False,
                    "decision": "BYPASSED",
                    "risk_score": 0,
                    "vault_token_count": 0,
                    "findings": [],
                },
            }

        # =====================================================================
        # STAGE 2: FEATURE #6 — CROSS-CHAT LONG-TERM MEMORY RECALL & EXTRACTION
        # =====================================================================
        recalled_memories: List[Dict[str, Any]] = []
        memory_prompt_block = ""

        if memory_enabled:
            recalled_memories = long_term_memory.recall(
                user_id=uid,
                query=sanitized_prompt,
                top_k=max(1, min(int(memory_top_k), 12)),
            )
            if recalled_memories:
                lines = [
                    f"- [{m['category'].upper()}{' | PINNED' if m['pinned'] else ''}] {m['content']}"
                    for m in recalled_memories
                ]
                memory_prompt_block = (
                    "<user_long_term_memory>\n"
                    + "\n".join(lines)
                    + "\n</user_long_term_memory>"
                )

            if auto_extract_memory and len(sanitized_prompt) >= 12:
                # Extract only from sanitized_prompt so vaulted PII is never persisted
                asyncio.create_task(
                    self._background_extract_memories(uid, sanitized_prompt)
                )

        yield {
            "event": "pipeline_memory",
            "data": {
                "enabled": memory_enabled,
                "user_id": uid,
                "recalled_count": len(recalled_memories),
                "recalled_items": recalled_memories,
                "auto_extract_scheduled": bool(memory_enabled and auto_extract_memory),
            },
        }

        # =====================================================================
        # STAGE 3: FEATURE #16 — SMART HYBRID AUTO-ROUTER & CACHE / FAILOVER
        # =====================================================================
        ctx_tokens = estimate_messages_tokens(safe_history)
        use_auto = auto_route or (model_slug or "").strip().lower() == "auto"

        if use_auto:
            decision = hybrid_router.decide_route(
                prompt=sanitized_prompt,
                policy=routing_policy,
                context_tokens=ctx_tokens,
                record_telemetry=True,
            )
            chosen_slug = decision.selected_model
            chosen_thinking = (
                normalize_thinking_level(thinking_level)
                if thinking_level
                else decision.thinking_mode
            )
            fallback_chain = list(decision.fallback_chain)

            yield {
                "event": "pipeline_routing",
                "data": {
                    "auto_routed": True,
                    "decision_id": decision.decision_id,
                    "policy": decision.policy,
                    "complexity_score": decision.complexity_score,
                    "complexity_tier": decision.complexity_tier,
                    "intent_domain": decision.intent_domain,
                    "primary_model": decision.primary_model,
                    "selected_model": chosen_slug,
                    "thinking_mode": chosen_thinking,
                    "fallback_chain": fallback_chain,
                    "failover_triggered": decision.failover_triggered,
                    "cache_hit": decision.cache_hit,
                    "cache_similarity": decision.cache_similarity,
                    "est_cost_savings_pct": decision.est_cost_savings_pct,
                    "reasons": decision.reasons,
                },
            }

            # Instant Semantic Cache Hit (only if no user-specific PII was redacted)
            if decision.cache_hit and vault_token_count == 0:
                cached = hybrid_router.lookup_semantic_cache(
                    sanitized_prompt, decision.policy
                )
                if cached:
                    entry, sim = cached
                    entry.hit_count += 1
                    yield {
                        "event": "token",
                        "data": {
                            "delta": entry.response_text,
                            "model": entry.model_slug,
                            "cached": True,
                        },
                    }
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    yield {
                        "event": "pipeline_complete",
                        "data": {
                            "request_id": req_id,
                            "selected_model": entry.model_slug,
                            "thinking_mode": chosen_thinking,
                            "cached": True,
                            "cache_similarity": sim,
                            "tokens_restored": 0,
                            "final_text": entry.response_text,
                            "total_latency_ms": total_ms,
                        },
                    }
                    yield {
                        "event": "done",
                        "data": {
                            "request_id": req_id,
                            "selected_model": entry.model_slug,
                            "total_latency_ms": total_ms,
                        },
                    }
                    return
        else:
            model_spec = model_registry.get_model(model_slug or "lumo-pro")
            chosen_slug = model_spec.slug
            default_t = (
                DEFAULT_TIER_PROFILES[chosen_slug].recommended_thinking
                if chosen_slug in DEFAULT_TIER_PROFILES
                else "standard"
            )
            chosen_thinking = normalize_thinking_level(thinking_level, fallback=default_t)
            fallback_chain = [chosen_slug]

            yield {
                "event": "pipeline_routing",
                "data": {
                    "auto_routed": False,
                    "policy": "manual_override",
                    "selected_model": chosen_slug,
                    "thinking_mode": chosen_thinking,
                    "fallback_chain": fallback_chain,
                    "failover_triggered": False,
                    "cache_hit": False,
                    "est_cost_savings_pct": 0.0,
                    "reasons": [f"Manual model selection: {model_spec.display_name}"],
                },
            }

        # Honest Inference Readiness Gate (after Firewall + Memory + Router telemetry)
        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        f"MODEL_NOT_CONFIGURED — Pipeline verified prompt ({vault_token_count} PII redacted), "
                        f"recalled {len(recalled_memories)} memory item(s), and routed to '{chosen_slug}' "
                        f"({chosen_thinking}), but no self-hosted LLM (LUMO_INFERENCE_BASE_URL) is connected."
                    ),
                },
            }
            return

        # =====================================================================
        # STAGE 4: STREAMING LLM EXECUTION + CIRCUIT FAILOVER + PII REHYDRATION
        # =====================================================================
        backend = ai_client.resolve_backend_type()
        endpoint_url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()

        candidates_to_try = [chosen_slug] + [
            m for m in fallback_chain if m != chosen_slug
        ]
        last_err: Optional[str] = None

        for attempt_idx, candidate_slug in enumerate(candidates_to_try):
            cb = hybrid_router._circuits.get(candidate_slug)
            if cb and not cb.is_available() and attempt_idx > 0:
                continue

            if attempt_idx > 0:
                yield {
                    "event": "pipeline_failover",
                    "data": {
                        "from_model": candidates_to_try[attempt_idx - 1],
                        "to_model": candidate_slug,
                        "reason": last_err or "Upstream failure",
                    },
                }

            model = model_registry.get_model(candidate_slug)
            sys_parts = [
                f"You are LUMO AI ({model.display_name}, Founder: Prince Verma, ProjectX Hub).",
                f"Thinking Mode: {chosen_thinking.upper()}.",
                "Match the user's language (English or Hinglish) and deliver accurate, structured responses.",
            ]
            if vault_token_count > 0:
                sys_parts.append(
                    "Privacy Notice: Placeholders such as <PII_EMAIL_1> or <PII_AADHAAR_1> represent redacted user data. "
                    "Preserve those exact placeholder tokens verbatim whenever referring to those fields."
                )
            if memory_prompt_block:
                sys_parts.append(
                    "Use the following recalled cross-chat user memories when relevant without awkwardly announcing them:\n"
                    + memory_prompt_block
                )

            messages: List[Dict[str, str]] = [
                {"role": "system", "content": "\n\n".join(sys_parts)}
            ]
            messages.extend(safe_history)
            messages.append({"role": "user", "content": sanitized_prompt})

            resolved_temp = (
                float(temperature)
                if temperature is not None
                else (0.25 if chosen_thinking == "high" else (0.45 if chosen_thinking == "standard" else 0.6))
            )

            payload = {
                "model": model.slug,
                "messages": messages,
                "temperature": max(0.0, min(1.5, resolved_temp)),
                "max_tokens": min(8192, model.max_output_tokens),
                "stream": True,
            }

            think_filter = ThinkTagStreamFilter()
            collected: List[str] = []
            t_attempt = time.perf_counter()

            try:
                async with http_client.stream(
                    "POST", endpoint_url, json=payload, timeout=180.0
                ) as resp:
                    if resp.status_code >= 400:
                        raise InferenceConfigurationError(
                            LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                            f"Model '{model.slug}' upstream HTTP {resp.status_code}",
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
                                ((chunk.get("choices") or [{}])[0].get("delta") or {}).get(
                                    "content"
                                )
                                or ""
                            )
                            if delta:
                                clean_delta = think_filter.feed(delta)
                                if clean_delta:
                                    collected.append(clean_delta)
                                    yield {
                                        "event": "token",
                                        "data": {
                                            "delta": clean_delta,
                                            "model": model.slug,
                                        },
                                    }
                        except json.JSONDecodeError:
                            continue

                tail = think_filter.flush()
                if tail:
                    collected.append(tail)
                    yield {
                        "event": "token",
                        "data": {"delta": tail, "model": model.slug},
                    }

                attempt_ms = round((time.perf_counter() - t_attempt) * 1000.0, 2)
                if cb:
                    cb.record_success(attempt_ms)

                raw_assistant_text = "".join(collected).strip()
                final_text = raw_assistant_text
                tokens_restored = 0

                if (
                    rehydrate_pii
                    and vault_session_id
                    and vault_token_count > 0
                    and raw_assistant_text
                ):
                    try:
                        deanon = prompt_firewall.deanonymize_text(
                            vault_session_id=vault_session_id,
                            text=raw_assistant_text,
                        )
                        final_text = deanon["restored_text"]
                        tokens_restored = int(deanon["tokens_restored"] or 0)
                    except KeyError:
                        pass

                # Store in semantic cache ONLY if zero PII tokens were vaulted
                if use_auto and vault_token_count == 0 and raw_assistant_text:
                    active_pol = routing_policy or hybrid_router.default_policy
                    hybrid_router.store_semantic_cache(
                        sanitized_prompt, active_pol, model.slug, raw_assistant_text
                    )

                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                yield {
                    "event": "pipeline_complete",
                    "data": {
                        "request_id": req_id,
                        "selected_model": model.slug,
                        "thinking_mode": chosen_thinking,
                        "cached": False,
                        "failover_used": attempt_idx > 0,
                        "tokens_restored": tokens_restored,
                        "final_text": final_text,
                        "total_latency_ms": total_ms,
                    },
                }
                yield {
                    "event": "done",
                    "data": {
                        "request_id": req_id,
                        "selected_model": model.slug,
                        "total_latency_ms": total_ms,
                    },
                }
                return

            except Exception as exc:
                last_err = str(exc)
                if cb:
                    cb.record_failure(last_err)
                logger.warning(
                    "Unified chat pipeline failed on '%s': %s", candidate_slug, last_err
                )
                continue

        yield {
            "event": "error",
            "data": {
                "code": "ALL_MODELS_UNAVAILABLE",
                "error": f"All candidate models failed. Last error: {last_err}",
            },
        }


unified_chat_pipeline = UnifiedChatPipeline()
