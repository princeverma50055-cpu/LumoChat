from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from app.ai.client import ai_client, redact_secrets
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.context_compression import estimate_messages_tokens
from app.ai.hybrid_router import DEFAULT_TIER_PROFILES, RoutingPolicy, hybrid_router
from app.ai.long_form import ArgonContinuationController, has_unclosed_code_fence
from app.ai.long_term_memory import long_term_memory
from app.ai.prompt_firewall import FirewallPolicy, prompt_firewall
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.chat_pipeline")

DEFAULT_NVIDIA_VISION_MODEL_ID = "nvidia/nemotron-3.5-super-vl-120b-a12b"
STREAM_TIMEOUT = httpx.Timeout(connect=15.0, read=None, write=30.0, pool=15.0)
_CONT_OVERLAP_BUFFER_CHARS = 220


def normalize_thinking_level(raw: Optional[str], fallback: str = "standard") -> str:
    val = (raw or "").strip().lower()
    if val in ("fast", "low", "instant"):
        return "fast"
    if val in ("high", "deep", "max", "reasoning"):
        return "high"
    if val in ("standard", "balanced", "medium"):
        return "standard"
    return fallback


def normalize_response_length(raw: Optional[str]) -> str:
    val = (raw or "balanced").strip().lower()
    if val in ("short", "concise", "brief"):
        return "short"
    if val in ("detailed", "long", "comprehensive", "exhaustive"):
        return "detailed"
    return "balanced"


class UnifiedChatPipeline:
    """
    End-to-End LUMO /chat Orchestrator uniting:
      1. Feature #19: Zero-Trust Prompt Firewall, DPDP/Global PII Redactor & Reversible Vault
      2. Feature #6:  Cross-Chat Long-Term Memory Recall & Background Auto-Extraction
      3. Feature #16: Smart Hybrid Auto-Router, Semantic Cache & Circuit-Breaker Failover
      4. Shared NVIDIA Nemotron 3 Ultra Streaming + Multimodal Vision + Live Search + Auto-Continuation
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

    async def _run_live_web_search(
        self, query: str, max_results: int = 4
    ) -> tuple[List[Dict[str, str]], str]:
        """Executes live web search through lumo_search_engine with honest status reporting."""
        from app.search.engine import lumo_search_engine

        try:
            results = await asyncio.wait_for(
                lumo_search_engine.search_and_extract(
                    query=query[:240],
                    max_results=max_results,
                    fetch_pages=False,
                ),
                timeout=8.0,
            )
        except asyncio.TimeoutError:
            logger.warning("Live web search timed out for query: %s", query[:80])
            return [], "SEARCH_TIMEOUT"
        except Exception as exc:
            logger.warning("Live web search failed: %s", exc)
            return [], "SEARCH_ERROR"

        if not results:
            status_str = "READY_EMPTY" if lumo_search_engine.searxng_url else "FALLBACK_EMPTY"
            return [], status_str

        formatted: List[Dict[str, str]] = []
        for item in results[:max_results]:
            title = str(getattr(item, "title", None) or (item.get("title") if isinstance(item, dict) else "Source"))
            url = str(getattr(item, "url", None) or (item.get("url") if isinstance(item, dict) else ""))
            snippet = str(
                getattr(item, "snippet", None)
                or getattr(item, "extracted_text", None)
                or (item.get("snippet") if isinstance(item, dict) else "")
                or ""
            )[:500]
            if url or snippet:
                formatted.append({"title": title, "url": url, "snippet": snippet})

        return formatted, "READY"

    async def _stream_vision_turn(
        self,
        req_id: str,
        model_slug: str,
        sanitized_prompt: str,
        image_data_urls: List[str],
        sys_parts: List[str],
        safe_history: List[Dict[str, str]],
        max_tokens: int,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Dedicated multimodal VLM stream with transient 429/502/503/504 retries.
        Never silently drops images to a text-only fallback.
        """
        vlm_model = (
            os.getenv("NVIDIA_VISION_MODEL_ID", DEFAULT_NVIDIA_VISION_MODEL_ID).strip()
            or DEFAULT_NVIDIA_VISION_MODEL_ID
        )
        backend_type = ai_client.resolve_backend_type()
        vlm_url = ai_client._resolve_chat_completions_url(backend_type)
        vlm_headers = ai_client._build_request_headers(backend_type, stream=True)
        api_key_secret = ai_client._get_nvidia_api_key()

        vlm_content: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"User Request: {sanitized_prompt}\n\n"
                    "Carefully inspect every attached image. Read and transcribe exact visible text, "
                    "error messages, numbers, UI elements, and code accurately. "
                    "Answer the user's exact question directly in the user's language (English or Hinglish)."
                ),
            }
        ]
        for img_u in image_data_urls[:3]:
            vlm_content.append({"type": "image_url", "image_url": {"url": img_u}})

        vlm_messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are LUMO Vision AI. Inspect attached images and screenshots with 100% accuracy. "
                    "Never claim you cannot see the image when image_url data is provided.\n\n"
                    + "\n\n".join(sys_parts)
                ),
            }
        ]
        # Include at most 2 recent text turns for continuity without distracting from the new image
        for h in safe_history[-2:]:
            vlm_messages.append({"role": h["role"], "content": h["content"][:1500]})
        vlm_messages.append({"role": "user", "content": vlm_content})

        vlm_payload = {
            "model": vlm_model,
            "messages": vlm_messages,
            "temperature": 0.2,
            "max_tokens": min(max(max_tokens, 1024), 4096),
            "stream": True,
        }

        t_vlm = time.perf_counter()
        last_err = "Vision model returned empty output."
        hc = ai_client._get_async_http()

        for attempt in range(3):
            collected: List[str] = []
            think_filter = ThinkTagStreamFilter()
            finish_reason = "stop"
            try:
                async with hc.stream(
                    "POST",
                    vlm_url,
                    json=vlm_payload,
                    headers=vlm_headers,
                    timeout=STREAM_TIMEOUT,
                ) as vresp:
                    if vresp.status_code in (429, 502, 503, 504):
                        body_txt = (await vresp.aread()).decode("utf-8", "ignore")[:240]
                        last_err = redact_secrets(
                            f"Vision model HTTP {vresp.status_code}: {body_txt}",
                            [api_key_secret],
                        )
                        if attempt < 2:
                            await asyncio.sleep(1.2 * (attempt + 1))
                            continue
                        break

                    if vresp.status_code >= 400:
                        body_txt = (await vresp.aread()).decode("utf-8", "ignore")[:240]
                        last_err = redact_secrets(
                            f"Vision model HTTP {vresp.status_code}: {body_txt}",
                            [api_key_secret],
                        )
                        break

                    async for vline in vresp.aiter_lines():
                        if ai_client.is_cancelled(req_id):
                            finish_reason = "cancelled"
                            break
                        if not vline or not vline.startswith("data:"):
                            continue
                        vds = vline[5:].strip()
                        if vds == "[DONE]":
                            break
                        try:
                            vobj = json.loads(vds)
                            choices = vobj.get("choices") or []
                            if not choices:
                                continue
                            if choices[0].get("finish_reason"):
                                finish_reason = str(choices[0]["finish_reason"])
                            delta_obj = choices[0].get("delta") or {}
                            vd = delta_obj.get("content") or ""
                            if vd:
                                clean_vd = think_filter.feed(str(vd))
                                if clean_vd:
                                    collected.append(clean_vd)
                                    yield {
                                        "event": "token",
                                        "data": {
                                            "delta": clean_vd,
                                            "model": vlm_model,
                                            "request_id": req_id,
                                            "part": 1,
                                        },
                                    }
                        except json.JSONDecodeError:
                            continue

                    tail = think_filter.flush()
                    if tail:
                        collected.append(tail)
                        yield {
                            "event": "token",
                            "data": {
                                "delta": tail,
                                "model": vlm_model,
                                "request_id": req_id,
                                "part": 1,
                            },
                        }

                v_final = "".join(collected).strip()
                if v_final:
                    total_ms = round((time.perf_counter() - t_vlm) * 1000.0, 2)
                    yield {
                        "event": "pipeline_complete",
                        "data": {
                            "request_id": req_id,
                            "selected_model": model_slug,
                            "upstream_model": vlm_model,
                            "final_text": v_final,
                            "reasoning_chars": 0,
                            "continuation_count": 0,
                            "finish_reason": finish_reason,
                            "total_latency_ms": total_ms,
                            "cached": False,
                        },
                    }
                    yield {
                        "event": "done",
                        "data": {
                            "request_id": req_id,
                            "selected_model": model_slug,
                            "upstream_model": vlm_model,
                            "finish_reason": finish_reason,
                            "continuation_count": 0,
                            "total_latency_ms": total_ms,
                        },
                    }
                    return

                if attempt < 2 and not ai_client.is_cancelled(req_id):
                    await asyncio.sleep(1.0)
                    continue
            except asyncio.CancelledError:
                ai_client.cancel_request(req_id)
                raise
            except Exception as exc:
                last_err = redact_secrets(str(exc), [api_key_secret])
                if attempt < 2 and not collected:
                    await asyncio.sleep(1.2 * (attempt + 1))
                    continue
                break

        yield {
            "event": "error",
            "data": {
                "code": "VISION_UNAVAILABLE",
                "error": (
                    f"LUMO Vision ({vlm_model}) could not analyze the image right now. "
                    f"Details: {last_err}"
                ),
                "request_id": req_id,
            },
        }

    async def stream_chat_turn(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        user_id: str = "default",
        model_slug: str = "auto",
        thinking_level: Optional[str] = None,
        response_length: str = "balanced",
        max_tokens: Optional[int] = None,
        project_instructions: Optional[str] = None,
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
        if not raw_prompt and attachments:
            raw_prompt = "Analyze the attached image(s) or file(s) in detail."
        if not raw_prompt:
            yield {
                "event": "error",
                "data": {"code": "INVALID_REQUEST", "error": "Message prompt cannot be empty."},
            }
            return

        uid = (user_id or "default").strip() or "default"
        clean_length = normalize_response_length(response_length)
        clean_project_instructions = (project_instructions or "").strip()[:3000]
        has_attachments = bool(attachments and len(attachments) > 0)

        safe_history = [
            {
                "role": str(m.get("role") or "user"),
                "content": str(m.get("content") or "").strip()[:14000],
            }
            for m in (history or [])[-20:]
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
                    "cache_hit": decision.cache_hit and not has_attachments and not web_search,
                    "cache_similarity": decision.cache_similarity,
                    "est_cost_savings_pct": decision.est_cost_savings_pct,
                    "reasons": decision.reasons,
                },
            }

            # Semantic Cache Hit ONLY when prompt has no attachments, no web_search, no PII, and no custom project instructions
            if (
                decision.cache_hit
                and vault_token_count == 0
                and not has_attachments
                and not web_search
                and not clean_project_instructions
            ):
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

        # Honest Inference Readiness Gate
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
        # PARSE ATTACHMENTS (IMAGES + TEXT FILES) & LIVE WEB SEARCH ONCE
        # =====================================================================
        image_data_urls: List[str] = []
        text_attachment_blocks: List[str] = []
        for att in (attachments or [])[:5]:
            if not isinstance(att, dict):
                continue
            att_name = str(att.get("name") or "attachment")
            data_url = str(att.get("dataUrl") or att.get("data_url") or "")
            att_text = str(
                att.get("textContent")
                or att.get("content")
                or att.get("text")
                or ""
            )
            if data_url.startswith("data:image/"):
                image_data_urls.append(data_url)
            elif att_text.strip():
                text_attachment_blocks.append(
                    f"[Attached File: {att_name}]\n{att_text.strip()[:12000]}"
                )

        effective_user_prompt = sanitized_prompt
        if text_attachment_blocks:
            effective_user_prompt = (
                effective_user_prompt + "\n\n" + "\n\n".join(text_attachment_blocks)
            )

        web_context_block = ""
        auto_web = bool(
            web_search
            or (
                not image_data_urls
                and re.search(
                    r"\b(today|latest|current price|live score|news|2026|weather|stock price)\b",
                    sanitized_prompt,
                    re.I,
                )
            )
        )
        if auto_web:
            web_items, search_status = await self._run_live_web_search(sanitized_prompt, max_results=4)
            if web_items:
                src_lines = [
                    f"[{idx_w}] {item['title']} ({item['url']}): {item['snippet']}"
                    for idx_w, item in enumerate(web_items, 1)
                ]
                web_context_block = (
                    "LIVE WEB SEARCH RESULTS (use these up-to-date facts and cite [1], [2]):\n"
                    + "\n".join(src_lines)
                )
                yield {
                    "event": "sources",
                    "data": {
                        "sources": web_items,
                        "search_status": search_status,
                        "request_id": req_id,
                    },
                }
            elif web_search:
                yield {
                    "event": "sources",
                    "data": {
                        "sources": [],
                        "search_status": search_status,
                        "request_id": req_id,
                    },
                }

        # =====================================================================
        # MULTIMODAL VISION SHORT-CIRCUIT (NEVER SILENTLY FALLS BACK TO TEXT)
        # =====================================================================
        if image_data_urls:
            vision_sys_parts = [
                f"You are LUMO Vision AI (Founder: Prince Verma, ProjectX Hub).",
            ]
            if clean_project_instructions:
                vision_sys_parts.append(f"Project Instructions:\n{clean_project_instructions}")
            if memory_prompt_block:
                vision_sys_parts.append(memory_prompt_block)
            if web_context_block:
                vision_sys_parts.append(web_context_block)

            async for v_evt in self._stream_vision_turn(
                req_id=req_id,
                model_slug=chosen_slug,
                sanitized_prompt=effective_user_prompt,
                image_data_urls=image_data_urls,
                sys_parts=vision_sys_parts,
                safe_history=safe_history,
                max_tokens=max_tokens or 2048,
            ):
                yield v_evt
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
            if clean_project_instructions:
                sys_parts.append(f"Project Instructions:\n{clean_project_instructions}")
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
            if web_context_block:
                sys_parts.append(web_context_block)

            length_policy = {
                "short": "LENGTH MODE (SHORT): Give a crisp, direct, complete answer without unnecessary filler.",
                "balanced": "LENGTH MODE (BALANCED): Give a clear, thorough, well-structured complete answer.",
                "detailed": (
                    "LENGTH MODE (DETAILED): Deliver an exhaustive, complete, full-length response directly. "
                    "NEVER stop early or tell the user to ask chapter-by-chapter."
                ),
            }[clean_length]

            lumo_policy = (
                "LUMO RESPONSE POLICY: Always deliver complete responses directly. "
                "NEVER claim you lack tools or cannot finish due to token limits — "
                "the LUMO platform handles seamless multi-part continuation automatically. "
                + length_policy
            )
            if chosen_thinking == "fast":
                lumo_policy += " FAST MODE: Reply immediately, clearly, and directly with zero preamble."
            sys_parts.append(lumo_policy)

            base_messages: List[Dict[str, str]] = [
                {"role": "system", "content": "\n\n".join(sys_parts)}
            ]
            base_messages.extend(safe_history)
            base_messages.append({"role": "user", "content": effective_user_prompt})

            resolved_temp = (
                float(temperature)
                if temperature is not None
                else float(getattr(model, "default_temperature", 1.0))
            )
            resolved_top_p = float(getattr(model, "default_top_p", 0.95))
            enable_thinking = (
                False if chosen_thinking == "fast" else bool(getattr(model, "enable_thinking", True))
            )

            # Respect explicit max_tokens and response_length budget
            requested_budget = max_tokens
            if requested_budget is None and clean_length == "short":
                requested_budget = 1024
            token_budget = model.resolve_max_tokens(requested_budget)

            supports_argon_cont = bool(getattr(model, "supports_chunk_continuation", False))
            tier_cont_map = {
                "lumo-lite": 2,
                "lumo-pro": 4,
                "lumo-pro-ultra": 6,
                "lumo-argon-ultra": 12,
            }
            cont_ctrl = ArgonContinuationController(
                context_window_tokens=model.context_window,
                max_continuations=tier_cont_map.get(getattr(model, "slug", ""), 6),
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
                    overlap_buf: List[str] = []
                    overlap_flushed = part_idx == 0
                    part_finish = "stop"
                    prior_text_snapshot = "".join(collected) if part_idx > 0 else ""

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
                                if not clean_delta:
                                    continue
                                part_buf.append(clean_delta)

                                if overlap_flushed:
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
                                else:
                                    # Buffer only the first ~220 chars of a continuation part to trim overlap,
                                    # then stream live token-by-token with zero perceived freeze.
                                    overlap_buf.append(clean_delta)
                                    joined_lead = "".join(overlap_buf)
                                    if len(joined_lead) >= _CONT_OVERLAP_BUFFER_CHARS:
                                        sanitized_lead = cont_ctrl.sanitize_next_part(
                                            prior_text_snapshot, joined_lead
                                        )
                                        overlap_flushed = True
                                        overlap_buf.clear()
                                        if sanitized_lead:
                                            collected.append(sanitized_lead)
                                            yield {
                                                "event": "token",
                                                "data": {
                                                    "delta": sanitized_lead,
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
                        if overlap_flushed:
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
                        else:
                            overlap_buf.append(tail)

                    if not overlap_flushed and overlap_buf:
                        sanitized_lead = cont_ctrl.sanitize_next_part(
                            prior_text_snapshot, "".join(overlap_buf)
                        )
                        overlap_flushed = True
                        overlap_buf.clear()
                        if sanitized_lead:
                            collected.append(sanitized_lead)
                            yield {
                                "event": "token",
                                "data": {
                                    "delta": sanitized_lead,
                                    "model": model.slug,
                                    "request_id": req_id,
                                    "part": part_idx + 1,
                                },
                            }

                    finish_reason = part_finish
                    part_text = "".join(part_buf)
                    accumulated_now = "".join(collected)

                    if not supports_argon_cont:
                        break
                    should_cont, next_status = cont_ctrl.should_continue(
                        finish_reason=finish_reason,
                        continuation_index=continuation_count,
                        last_part_chars=len(part_text.strip()),
                        cancelled=ai_client.is_cancelled(req_id),
                        accumulated_text=accumulated_now,
                    )
                    if not should_cont:
                        if next_status in ("continuation_limit", "cancelled"):
                            finish_reason = next_status
                        break

                    continuation_count += 1
                    part_idx += 1
                    cont_reason = (
                        "unclosed_code_fence"
                        if finish_reason != "length" and has_unclosed_code_fence(accumulated_now)
                        else "length_truncated"
                    )
                    yield {
                        "event": "continuation",
                        "data": {
                            "request_id": req_id,
                            "model": model.slug,
                            "part": part_idx + 1,
                            "max_parts": cont_ctrl.max_continuations + 1,
                            "reason": cont_reason,
                        },
                    }
                    current_messages = cont_ctrl.build_continuation_messages(
                        base_messages=base_messages,
                        accumulated_text=accumulated_now,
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

                if (
                    use_auto
                    and vault_token_count == 0
                    and not has_attachments
                    and not web_search
                    and not clean_project_instructions
                    and raw_assistant_text
                ):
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
                last_err = redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])
                if cb:
                    cb.record_failure(last_err)
                logger.warning(
                    "Unified chat pipeline failed on '%s': %s", candidate_slug, last_err
                )
                # If partial tokens were already streamed to client, do NOT retry another model over them
                if collected:
                    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    partial_txt = "".join(collected).strip()
                    yield {
                        "event": "pipeline_complete",
                        "data": {
                            "request_id": req_id,
                            "selected_model": model.slug,
                            "upstream_model": upstream_model,
                            "thinking_mode": chosen_thinking,
                            "cached": False,
                            "failover_used": attempt_idx > 0,
                            "tokens_restored": 0,
                            "reasoning_chars": len("".join(reasoning_collected)),
                            "continuation_count": continuation_count,
                            "finish_reason": "truncated",
                            "final_text": partial_txt,
                            "total_latency_ms": total_ms,
                        },
                    }
                    yield {
                        "event": "done",
                        "data": {
                            "request_id": req_id,
                            "selected_model": model.slug,
                            "upstream_model": upstream_model,
                            "finish_reason": "truncated",
                            "continuation_count": continuation_count,
                            "total_latency_ms": total_ms,
                        },
                    }
                    return
                continue

        yield {
            "event": "error",
            "data": {
                "code": "ALL_MODELS_UNAVAILABLE",
                "error": f"All candidate models failed. Last error: {last_err}",
            },
        }


unified_chat_pipeline = UnifiedChatPipeline()
