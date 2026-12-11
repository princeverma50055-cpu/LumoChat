from __future__ import annotations
import re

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
from app.ai.long_form import ArgonContinuationController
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
        attachments: Optional[List[Dict[str, Any]]] = None,
        web_search: bool = False,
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
            if decision.cache_hit and vault_token_count == 0 and not attachments:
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
                        f"({chosen_thinking}), but neither NVIDIA_API_KEY nor LUMO_INFERENCE_BASE_URL is configured."
                    ),
                },
            }
            return

        # =====================================================================
        # STAGE 4: SHARED NVIDIA NEMOTRON STREAMING + THINKING + CONTINUATION
        # =====================================================================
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
                "Keep internal reasoning separate from the final answer. Match the user's language (English or Hinglish).",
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

            # --- ATTACHMENTS (VISION IMAGES & TEXT FILES) + LIVE WEB SEARCH ---
            image_data_urls: List[str] = []
            text_attachment_blocks: List[str] = []
            for att in (attachments or [])[:5]:
                if not isinstance(att, dict):
                    continue
                att_name = str(att.get("name") or "attachment")
                data_url = str(att.get("dataUrl") or att.get("data_url") or "")
                att_text = str(att.get("content") or att.get("text") or "")
                if data_url.startswith("data:image/"):
                    image_data_urls.append(data_url)
                elif att_text.strip():
                    text_attachment_blocks.append(f"[Attached File: {att_name}]\n{att_text[:8000]}")

            if text_attachment_blocks:
                sanitized_prompt = sanitized_prompt + "\n\n" + "\n\n".join(text_attachment_blocks)

            # Live Web Search when toggled ON or prompt explicitly asks for live/latest/current info
            _auto_web = bool(
                web_search
                or re.search(r"\b(today|latest|current price|live score|news|2026|weather|stock price)\b", sanitized_prompt, re.I)
            )
            if _auto_web and ai_client.is_configured():
                try:
                    from app.search.engine import search_engine

                    _web_results = await asyncio.wait_for(
                        search_engine.search(sanitized_prompt[:240], max_results=4),
                        timeout=4.5,
                    )
                    if _web_results:
                        _src_lines = []
                        _src_payload = []
                        for idx_w, r_w in enumerate(_web_results, 1):
                            title_w = getattr(r_w, "title", None) or (r_w.get("title") if isinstance(r_w, dict) else "Source")
                            url_w = getattr(r_w, "url", None) or (r_w.get("url") if isinstance(r_w, dict) else "")
                            snip_w = getattr(r_w, "snippet", None) or (r_w.get("snippet") if isinstance(r_w, dict) else "")
                            _src_lines.append(f"[{idx_w}] {title_w} ({url_w}): {snip_w}")
                            _src_payload.append({"title": title_w, "url": url_w, "snippet": snip_w})
                        sys_parts.append("LIVE WEB SEARCH RESULTS (use these up-to-date facts and cite [1], [2]):\n" + "\n".join(_src_lines))
                        yield {"event": "sources", "data": {"sources": _src_payload, "request_id": req_id}}
                except Exception:
                    pass

            # Multimodal Vision Route when user attached screenshot(s)/image(s)
            if image_data_urls and ai_client._nvidia_enabled():
                import os as _os
                _vlm_model = _os.getenv("NVIDIA_VISION_MODEL_ID", "nvidia/nemotron-3.5-super-vl-120b-a12b").strip()
                _vlm_url = ai_client._resolve_chat_completions_url(ai_client.resolve_backend_type())
                _vlm_headers = ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)
                _vlm_content: List[Dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": (
                            f"User Request: {sanitized_prompt}\n\n"
                            "Carefully inspect the attached image(s). Transcribe exact visible text, numbers, UI labels, "
                            "and answer the user's exact question in the user's language (English or Hinglish). "
                            "Ignore unrelated earlier coding conversation."
                        ),
                    }
                ]
                for _img_u in image_data_urls[:3]:
                    _vlm_content.append({"type": "image_url", "image_url": {"url": _img_u}})
                _vlm_payload = {
                    "model": _vlm_model,
                    "messages": [
                        {"role": "system", "content": "You are LUMO Vision AI. Read images with 100% accuracy and explain clearly."},
                        {"role": "user", "content": _vlm_content},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 2048,
                    "stream": True,
                }
                _vlm_collected: List[str] = []
                _t_vlm = time.perf_counter()
                try:
                    _hc = ai_client._get_async_http()
                    async with _hc.stream("POST", _vlm_url, json=_vlm_payload, headers=_vlm_headers, timeout=90.0) as _vresp:
                        if _vresp.status_code < 400:
                            async for _vline in _vresp.aiter_lines():
                                if not _vline or not _vline.startswith("data:"):
                                    continue
                                _vds = _vline[5:].strip()
                                if _vds == "[DONE]":
                                    break
                                try:
                                    _vobj = json.loads(_vds)
                                    _vd = (((_vobj.get("choices") or [{}])[0].get("delta") or {}).get("content") or "")
                                    if _vd:
                                        _vlm_collected.append(_vd)
                                        yield {"event": "token", "data": {"delta": _vd, "model": _vlm_model, "request_id": req_id, "part": 1}}
                                except Exception:
                                    continue
                    _v_final = "".join(_vlm_collected).strip()
                    if _v_final:
                        yield {
                            "event": "pipeline_complete",
                            "data": {
                                "request_id": req_id,
                                "selected_model": model.slug,
                                "upstream_model": _vlm_model,
                                "final_text": _v_final,
                                "reasoning_chars": 0,
                                "continuation_count": 0,
                                "finish_reason": "stop",
                                "total_latency_ms": round((time.perf_counter() - _t_vlm) * 1000.0, 2),
                                "cached": False,
                            },
                        }
                        return
                except Exception:
                    pass

            base_messages: List[Dict[str, str]] = [
                {"role": "system", "content": "\n\n".join(sys_parts)}
            ]
            _lumo_policy = (
                "\n\nLUMO RESPONSE POLICY: Always deliver complete, full-length responses directly. "
                "NEVER claim you lack tools, internet access, image generation, or cannot write long code/stories due to token limits. "
                "or telling the user to ask chapter-by-chapter unless they explicitly request it. "
                "Write the full content immediately; the LUMO platform automatically handles seamless multi-part continuation."
            )
            if chosen_thinking == "fast":
                _lumo_policy += " FAST MODE: Reply immediately, clearly, and directly with zero preamble."
            if base_messages and base_messages[0].get("role") == "system":
                base_messages[0]["content"] = base_messages[0].get("content", "") + _lumo_policy
            base_messages.extend(safe_history)
            base_messages.append({"role": "user", "content": sanitized_prompt})

            resolved_temp = (
                float(temperature)
                if temperature is not None
                else float(getattr(model, "default_temperature", 1.0))
            )
            resolved_top_p = float(getattr(model, "default_top_p", 0.95))
            enable_thinking = False if chosen_thinking == "fast" else bool(getattr(model, "enable_thinking", True))
            token_budget = model.resolve_max_tokens(None)
            supports_argon_cont = bool(getattr(model, "supports_chunk_continuation", False))
            _tier_cont_map = {"lumo-lite": 2, "lumo-pro": 4, "lumo-pro-ultra": 6, "lumo-argon-ultra": 12}
            cont_ctrl = ArgonContinuationController(
                context_window_tokens=model.context_window,
                max_continuations=_tier_cont_map.get(getattr(model, "slug", ""), 6),
            )

            collected: List[str] = []
            reasoning_collected: List[str] = []
            t_attempt = time.perf_counter()
            continuation_count = 0
            finish_reason = "stop"
            upstream_model = model.resolve_upstream_model()

            try:
                current_messages = base_messages
                part_idx = 0
                while True:
                    think_filter = ThinkTagStreamFilter()
                    part_buf: List[str] = []
                    part_finish = "stop"

                    async for evt in ai_client.stream_chat_events(
                        model_config=model,
                        messages=current_messages,
                        temperature=resolved_temp,
                        top_p=resolved_top_p,
                        max_tokens=token_budget,
                        enable_thinking=(enable_thinking if continuation_count == 0 else False),
                        request_id=req_id,
                    ):
                        etype = evt.get("type")
                        if etype == "reasoning":
                            r_delta = str(evt.get("delta") or "")
                            if r_delta:
                                reasoning_collected.append(r_delta)
                                yield {
                                    "event": "reasoning",
                                    "data": {
                                        "delta": r_delta,
                                        "model": model.slug,
                                        "request_id": req_id,
                                        "part": part_idx + 1,
                                    },
                                }
                        elif etype == "content":
                            raw_delta = str(evt.get("delta") or "")
                            if raw_delta:
                                clean_delta = think_filter.feed(raw_delta)
                                if clean_delta:
                                    part_buf.append(clean_delta)
                                    if part_idx == 0:
                                        collected.append(clean_delta)
                                        yield {
                                            "event": "token",
                                            "data": {
                                                "delta": clean_delta,
                                                "model": model.slug,
                                                "request_id": req_id,
                                                "part": part_idx + 1,
                                            },
                                        }
                        elif etype == "finish":
                            part_finish = str(evt.get("finish_reason") or "stop")
                            upstream_model = str(evt.get("upstream_model") or upstream_model)

                    tail = think_filter.flush()
                    if tail:
                        part_buf.append(tail)
                        if part_idx == 0:
                            collected.append(tail)
                            yield {
                                "event": "token",
                                "data": {
                                    "delta": tail,
                                    "model": model.slug,
                                    "request_id": req_id,
                                    "part": part_idx + 1,
                                },
                            }

                    finish_reason = part_finish
                    if part_idx == 0:
                        part_text = "".join(part_buf)
                    else:
                        part_text = cont_ctrl.sanitize_next_part("".join(collected), "".join(part_buf))
                        if part_text:
                            collected.append(part_text)
                            yield {
                                "event": "token",
                                "data": {
                                    "delta": part_text,
                                    "model": model.slug,
                                    "request_id": req_id,
                                    "part": part_idx + 1,
                                },
                            }

                    if not supports_argon_cont:
                        break
                    should_cont, next_status = cont_ctrl.should_continue(
                        finish_reason=finish_reason,
                        continuation_index=continuation_count,
                        last_part_chars=len(part_text.strip()),
                        cancelled=ai_client.is_cancelled(req_id),
                    )
                    if not should_cont:
                        if next_status in ("continuation_limit", "cancelled"):
                            finish_reason = next_status
                        break

                    continuation_count += 1
                    part_idx += 1
                    yield {
                        "event": "continuation",
                        "data": {
                            "request_id": req_id,
                            "model": model.slug,
                            "part": part_idx + 1,
                            "max_parts": cont_ctrl.max_continuations + 1,
                            "reason": "length_truncated",
                        },
                    }
                    current_messages = cont_ctrl.build_continuation_messages(
                        base_messages=base_messages,
                        accumulated_text="".join(collected),
                        part_number=part_idx + 1,
                    )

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
                        "upstream_model": upstream_model,
                        "thinking_mode": chosen_thinking,
                        "cached": False,
                        "failover_used": attempt_idx > 0,
                        "tokens_restored": tokens_restored,
                        "reasoning_chars": len("".join(reasoning_collected)),
                        "continuation_count": continuation_count,
                        "finish_reason": finish_reason,
                        "final_text": final_text,
                        "total_latency_ms": total_ms,
                    },
                }
                yield {
                    "event": "done",
                    "data": {
                        "request_id": req_id,
                        "selected_model": model.slug,
                        "upstream_model": upstream_model,
                        "finish_reason": finish_reason,
                        "continuation_count": continuation_count,
                        "total_latency_ms": total_ms,
                    },
                }
                return

            except asyncio.CancelledError:
                ai_client.cancel_request(req_id)
                raise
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
