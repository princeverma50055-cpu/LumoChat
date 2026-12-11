from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.council")


@dataclass(frozen=True)
class CouncilAgentRole:
    id: str
    name: str
    badge: str
    system_prompt: str


COUNCIL_PRESETS: Dict[str, Dict[str, Any]] = {
    "code": {
        "label": "Code & Security Council",
        "lead": CouncilAgentRole(
            id="coder",
            name="Lead Engineer",
            badge="CODER",
            system_prompt=(
                "You are the Lead Staff Engineer on the LUMO AI Council. "
                "Write a complete, clean, production-ready technical solution or code implementation "
                "for the user's request. Be concrete and thorough. Match the user's language (English/Hinglish)."
            ),
        ),
        "critics": [
            CouncilAgentRole(
                id="reviewer",
                name="Critical Code Reviewer",
                badge="REVIEWER",
                system_prompt=(
                    "You are a strict Principal Code Reviewer. Audit the Lead Engineer's draft for "
                    "logic bugs, race conditions, edge cases, performance bottlenecks, type errors, "
                    "and maintainability issues. Be blunt, specific, and list concrete fixes."
                ),
            ),
            CouncilAgentRole(
                id="security",
                name="Security Auditor",
                badge="SECURITY",
                system_prompt=(
                    "You are an Offensive Security Auditor. Audit the Lead Engineer's draft for "
                    "OWASP Top 10 flaws, injection (SQL/XSS/Command/Prompt), SSRF, auth/CSRF bypasses, "
                    "secret leaks, and unsafe defaults. List exact vulnerabilities and mitigations."
                ),
            ),
        ],
    },
    "architecture": {
        "label": "System Architecture Council",
        "lead": CouncilAgentRole(
            id="architect",
            name="Principal Architect",
            badge="ARCHITECT",
            system_prompt=(
                "You are a Principal Distributed Systems Architect. Design a scalable, resilient "
                "architecture for the user's request covering components, data flow, storage, and APIs."
            ),
        ),
        "critics": [
            CouncilAgentRole(
                id="sre",
                name="SRE & Scale Critic",
                badge="SRE / SCALE",
                system_prompt=(
                    "You are a Staff SRE. Stress-test the proposed architecture for single points of failure, "
                    "latency spikes, database bottlenecks, cost blowups, and observability gaps."
                ),
            ),
            CouncilAgentRole(
                id="security",
                name="Zero-Trust Auditor",
                badge="SECURITY",
                system_prompt=(
                    "You are a Cloud Security Architect. Audit the proposed architecture for trust boundaries, "
                    "data encryption, tenant isolation, rate limiting, and compliance risks."
                ),
            ),
        ],
    },
    "strategy": {
        "label": "Strategic Debate Council",
        "lead": CouncilAgentRole(
            id="strategist",
            name="Lead Strategist",
            badge="STRATEGIST",
            system_prompt=(
                "You are a Lead Product & Business Strategist. Propose a clear, actionable plan "
                "with concrete milestones, metrics, and trade-offs."
            ),
        ),
        "critics": [
            CouncilAgentRole(
                id="devils_advocate",
                name="Devil's Advocate",
                badge="CHALLENGER",
                system_prompt=(
                    "You are a ruthless Devil's Advocate. Challenge every hidden assumption in the "
                    "Lead Strategist's plan. Expose blind spots, execution traps, and stronger alternatives."
                ),
            ),
            CouncilAgentRole(
                id="risk_analyst",
                name="Risk & Reality Analyst",
                badge="RISK",
                system_prompt=(
                    "You are a Quantitative Risk Analyst. Evaluate resource constraints, timeline realism, "
                    "market/technical risks, and what could cause this plan to fail."
                ),
            ),
        ],
    },
}


class MultiAgentCouncilEngine:
    """
    Executes a 3-stage adversarial multi-agent debate on a self-hosted LLM:
    Stage 1: Lead Agent drafts solution.
    Stage 2: Critic Agents (Reviewer + Security) audit the draft in parallel.
    Stage 3: Council Chair synthesizes and streams the hardened final output.
    """

    def get_readiness(self) -> Dict[str, Any]:
        llm_ready = ai_client.is_configured()
        return {
            "ready": llm_ready,
            "llm_configured": llm_ready,
            "presets": {k: v["label"] for k, v in COUNCIL_PRESETS.items()},
            "detail": (
                None
                if llm_ready
                else "Configure LUMO_INFERENCE_BASE_URL to run Multi-Agent Council Debate Mode."
            ),
        }

    async def _run_single_agent(
        self,
        role: CouncilAgentRole,
        user_content: str,
        model_slug: str,
        temperature: float = 0.35,
        max_tokens: int = 2048,
    ) -> str:
        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()

        payload = {
            "model": model_slug,
            "messages": [
                {"role": "system", "content": role.system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        resp = await http_client.post(url, json=payload, timeout=120.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True))
        if resp.status_code >= 400:
            raise InferenceConfigurationError(
                LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                f"Agent '{role.id}' upstream error HTTP {resp.status_code}",
            )
        raw = str(((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        flt = ThinkTagStreamFilter()
        return (flt.feed(raw) + flt.flush()).strip()

    async def run_stream(
        self,
        prompt: str,
        preset: str = "code",
        model_slug: str = "lumo-pro-ultra",
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"council-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        "MODEL_NOT_CONFIGURED — Connect a self-hosted inference server "
                        "(LUMO_INFERENCE_BASE_URL) to run Multi-Agent Council Mode."
                    ),
                },
            }
            return

        clean_preset = preset if preset in COUNCIL_PRESETS else "code"
        cfg = COUNCIL_PRESETS[clean_preset]
        lead_role: CouncilAgentRole = cfg["lead"]
        critic_roles: List[CouncilAgentRole] = cfg["critics"]
        model = model_registry.get_model(model_slug)

        yield {
            "event": "council_started",
            "data": {
                "request_id": req_id,
                "preset": clean_preset,
                "label": cfg["label"],
                "model_slug": model.slug,
                "agents": [
                    {"id": lead_role.id, "name": lead_role.name, "badge": lead_role.badge},
                    *[{"id": c.id, "name": c.name, "badge": c.badge} for c in critic_roles],
                ],
            },
        }

        # Stage 1: Lead Agent Draft
        yield {
            "event": "agent_start",
            "data": {"agent_id": lead_role.id, "name": lead_role.name, "badge": lead_role.badge},
        }
        t_lead = time.perf_counter()
        try:
            lead_draft = await self._run_single_agent(
                role=lead_role,
                user_content=prompt,
                model_slug=model.slug,
                temperature=0.4,
                max_tokens=min(3072, model.max_output_tokens),
            )
        except Exception as exc:
            yield {
                "event": "error",
                "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)},
            }
            return

        yield {
            "event": "agent_output",
            "data": {
                "agent_id": lead_role.id,
                "name": lead_role.name,
                "badge": lead_role.badge,
                "content": lead_draft,
                "latency_ms": round((time.perf_counter() - t_lead) * 1000.0, 2),
            },
        }

        if ai_client.is_cancelled(req_id):
            return

        # Stage 2: Parallel Adversarial Critiques
        for critic in critic_roles:
            yield {
                "event": "agent_start",
                "data": {"agent_id": critic.id, "name": critic.name, "badge": critic.badge},
            }

        critique_input = (
            f"ORIGINAL USER REQUEST:\n{prompt}\n\n"
            f"LEAD AGENT ({lead_role.name}) DRAFT:\n{lead_draft}\n\n"
            "Provide your focused, high-signal critique and exact recommended improvements."
        )

        async def _eval_critic(critic: CouncilAgentRole) -> Dict[str, Any]:
            tc0 = time.perf_counter()
            text = await self._run_single_agent(
                role=critic,
                user_content=critique_input,
                model_slug=model.slug,
                temperature=0.25,
                max_tokens=1536,
            )
            return {
                "agent_id": critic.id,
                "name": critic.name,
                "badge": critic.badge,
                "content": text,
                "latency_ms": round((time.perf_counter() - tc0) * 1000.0, 2),
            }

        try:
            critique_results = await asyncio.gather(*[_eval_critic(c) for c in critic_roles])
        except Exception as exc:
            yield {
                "event": "error",
                "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)},
            }
            return

        for cres in critique_results:
            yield {"event": "agent_output", "data": cres}

        if ai_client.is_cancelled(req_id):
            return

        # Stage 3: Council Chair Final Synthesis (Streamed)
        yield {
            "event": "synthesis_started",
            "data": {"model_slug": model.slug, "agents_count": 1 + len(critique_results)},
        }

        critiques_block = "\n\n".join(
            f"### {c['name']} ({c['badge']}) Critique:\n{c['content']}" for c in critique_results
        )
        chair_system = (
            f"You are the LUMO Council Chair ({model.display_name}). "
            "You have received a draft from the Lead Agent and independent critiques from the Reviewer and Auditor. "
            "Your job:\n"
            "1. Fix EVERY valid bug, edge case, and security flaw raised by the critics.\n"
            "2. Produce the single best, hardened, production-ready final answer.\n"
            "3. Briefly include a '## Council Resolution Summary' section listing what the critics caught and how you fixed it.\n"
            "4. Match the user's language (English or Hinglish)."
        )
        chair_user = (
            f"ORIGINAL USER REQUEST:\n{prompt}\n\n"
            f"### {lead_role.name} Draft:\n{lead_draft}\n\n"
            f"{critiques_block}\n\n"
            "Now deliver the final, hardened Council Verdict."
        )

        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()
        payload = {
            "model": model.resolve_upstream_model(),
            "messages": [
                {"role": "system", "content": chair_system},
                {"role": "user", "content": chair_user},
            ],
            "temperature": 0.3,
            "max_tokens": min(6144, model.max_output_tokens),
            "stream": True,
        }

        think_filter = ThinkTagStreamFilter()
        try:
            async with http_client.stream("POST", url, json=payload, timeout=180.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                if resp.status_code >= 400:
                    raise InferenceConfigurationError(
                        LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        f"Council Chair upstream error HTTP {resp.status_code}",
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
                                yield {
                                    "event": "token",
                                    "data": {"delta": clean_delta, "model": model.slug},
                                }
                    except json.JSONDecodeError:
                        continue

            tail = think_filter.flush()
            if tail:
                yield {"event": "token", "data": {"delta": tail, "model": model.slug}}

        except Exception as exc:
            yield {
                "event": "error",
                "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)},
            }
            return

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "preset": clean_preset,
                "model_slug": model.slug,
                "total_latency_ms": total_ms,
            },
        }


council_engine = MultiAgentCouncilEngine()
