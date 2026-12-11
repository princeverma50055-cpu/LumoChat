from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.slash_workflows")

_CMD_NAME_RE = re.compile(r"^/?([a-z0-9][a-z0-9_-]{1,31})$")
_FLAG_RE = re.compile(r"--([a-zA-Z0-9_-]+)=(\"[^\"]*\"|'[^']*'|[^\s]+)")
_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)(?:\|([^}]+))?\s*\}\}")


def normalize_command(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if cleaned.startswith("/"):
        cleaned = cleaned[1:]
    if not _CMD_NAME_RE.match(cleaned):
        raise ValueError(
            "Command name must be 2-32 chars using lowercase letters, numbers, '-' or '_'."
        )
    return cleaned


def parse_slash_invocation(raw_input: str) -> Tuple[str, Dict[str, str], str]:
    """
    Parses strings like:
      '/audit --lang=python --focus=owasp def login(): ...'
    Returns: (command_name, flags_dict, remaining_input_text)
    """
    text = (raw_input or "").strip()
    if not text.startswith("/"):
        raise ValueError("Slash invocation must start with '/'.")

    parts = text.split(None, 1)
    cmd = normalize_command(parts[0])
    rest = parts[1].strip() if len(parts) > 1 else ""

    flags: Dict[str, str] = {}

    def _extract_flag(match: re.Match[str]) -> str:
        key = match.group(1).strip().lower()
        val = match.group(2).strip()
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        flags[key] = val
        return ""

    cleaned_rest = _FLAG_RE.sub(_extract_flag, rest).strip()
    return cmd, flags, cleaned_rest


def render_template(template: str, variables: Dict[str, str]) -> str:
    """Renders {{var}} and {{var|default}} placeholders safely."""
    def _replace(match: re.Match[str]) -> str:
        key = match.group(1).strip().lower()
        default_val = (match.group(2) or "").strip()
        val = variables.get(key)
        if val is not None and val != "":
            return val
        return default_val

    return _VAR_RE.sub(_replace, template or "")


@dataclass
class WorkflowStep:
    name: str
    system_prompt: str
    user_template: str
    temperature: float = 0.3

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "system_prompt": self.system_prompt,
            "user_template": self.user_template,
            "temperature": self.temperature,
        }


@dataclass
class SlashWorkflow:
    command: str  # stored without leading '/'
    title: str
    description: str
    category: str
    steps: List[WorkflowStep]
    default_model: str = "lumo-pro-ultra"
    builtin: bool = False
    usage_count: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "command": f"/{self.command}",
            "slug": self.command,
            "title": self.title,
            "description": self.description,
            "category": self.category,
            "default_model": self.default_model,
            "builtin": self.builtin,
            "usage_count": self.usage_count,
            "step_count": len(self.steps),
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
        }


class SlashWorkflowEngine:
    """
    Custom /Slash Workflow Engine for LUMO AI.
    Supports built-in + custom commands, typed {{variable|default}} templates,
    multi-step chained pipelines, dry-run preview, and live SSE streaming.
    """

    def __init__(self) -> None:
        self._workflows: Dict[str, SlashWorkflow] = {}
        self._register_builtin_workflows()

    def _register_builtin_workflows(self) -> None:
        builtins = [
            SlashWorkflow(
                command="audit",
                title="Production Code & Security Audit",
                description="Audits code for OWASP security flaws, race conditions, and performance, then outputs a hardened fix.",
                category="engineering",
                default_model="lumo-pro-ultra",
                builtin=True,
                steps=[
                    WorkflowStep(
                        name="Security & Bug Audit",
                        system_prompt=(
                            "You are a Principal Security & Staff Engineer. Audit the provided code for "
                            "OWASP vulnerabilities, injection risks, edge cases, and performance bottlenecks. "
                            "Be concrete and list severity (CRITICAL/HIGH/MEDIUM)."
                        ),
                        user_template=(
                            "Language: {{lang|auto-detect}}\nFocus: {{focus|security & reliability}}\n\n"
                            "Code to Audit:\n{{input}}"
                        ),
                        temperature=0.2,
                    ),
                    WorkflowStep(
                        name="Hardened Production Rewrite",
                        system_prompt=(
                            "You are a Staff Engineer. Using the audit findings, deliver the complete, "
                            "hardened, production-ready refactored code with a concise changelog."
                        ),
                        user_template=(
                            "Original Code:\n{{input}}\n\nAudit Findings:\n{{prev_output}}\n\n"
                            "Provide the fixed, complete code."
                        ),
                        temperature=0.25,
                    ),
                ],
            ),
            SlashWorkflow(
                command="fix-ts",
                title="Next.js 15 & TypeScript Error Fixer",
                description="Diagnoses strict TypeScript / Vercel build errors and returns exact copy-paste fixes.",
                category="engineering",
                default_model="lumo-pro",
                builtin=True,
                steps=[
                    WorkflowStep(
                        name="TypeScript Fix",
                        system_prompt=(
                            "You are a Next.js 15 + React 19 + strict TypeScript expert. "
                            "Identify the exact root cause of the build/type error and return the complete, "
                            "strictly typed drop-in replacement code."
                        ),
                        user_template="Framework: {{framework|Next.js 15}}\n\nError & Code:\n{{input}}",
                        temperature=0.2,
                    ),
                ],
            ),
            SlashWorkflow(
                command="hinglish-post",
                title="Viral Hinglish Social Post",
                description="Crafts a high-engagement Hinglish post for LinkedIn, X, or Instagram with strong hook & CTA.",
                category="content",
                default_model="lumo-pro",
                builtin=True,
                steps=[
                    WorkflowStep(
                        name="Hinglish Copywriting",
                        system_prompt=(
                            "You are an expert Indian tech & startup content creator. Write natural, "
                            "punchy Hinglish (not robotic Hindi) with a scroll-stopping hook, clean spacing, "
                            "concrete value, and a strong CTA."
                        ),
                        user_template=(
                            "Platform: {{platform|LinkedIn}}\nTone: {{tone|founder-authentic}}\n\n"
                            "Topic / Notes:\n{{input}}"
                        ),
                        temperature=0.65,
                    ),
                ],
            ),
            SlashWorkflow(
                command="arch",
                title="System Architecture Blueprint",
                description="Designs a scalable architecture covering APIs, database schema, caching, security, and deployment.",
                category="architecture",
                default_model="lumo-pro-ultra",
                builtin=True,
                steps=[
                    WorkflowStep(
                        name="Architecture Design",
                        system_prompt=(
                            "You are a Principal Systems Architect. Produce a production-grade architecture "
                            "blueprint with: 1) High-Level Components, 2) Database Schema, 3) API Contracts, "
                            "4) Scaling & Bottlenecks, 5) Security & Observability."
                        ),
                        user_template="Scale Target: {{scale|100k MAU}}\n\nSystem Requirement:\n{{input}}",
                        temperature=0.35,
                    ),
                ],
            ),
            SlashWorkflow(
                command="sql-opt",
                title="PostgreSQL & pgvector Optimizer",
                description="Analyzes slow SQL queries and recommends indexes, EXPLAIN plans, and rewritten queries.",
                category="database",
                default_model="lumo-pro",
                builtin=True,
                steps=[
                    WorkflowStep(
                        name="SQL Optimization",
                        system_prompt=(
                            "You are a PostgreSQL + pgvector performance specialist. Optimize the query, "
                            "suggest exact B-Tree/GIN/HNSW indexes, and explain why the rewrite is faster."
                        ),
                        user_template="Database: {{db|PostgreSQL 16 + pgvector}}\n\nQuery / Schema:\n{{input}}",
                        temperature=0.2,
                    ),
                ],
            ),
            SlashWorkflow(
                command="pitch",
                title="Investor Pitch & GTM Deck",
                description="Turns a rough startup idea into a sharp 10-slide investor narrative with metrics and moat.",
                category="strategy",
                default_model="lumo-pro-ultra",
                builtin=True,
                steps=[
                    WorkflowStep(
                        name="Pitch Blueprint",
                        system_prompt=(
                            "You are a YC-caliber startup advisor. Structure a crisp, investor-ready pitch "
                            "covering Problem, Solution, Secret Sauce/Moat, Market Size, GTM, and 90-day milestones."
                        ),
                        user_template="Stage: {{stage|Pre-Seed}}\n\nStartup Idea:\n{{input}}",
                        temperature=0.45,
                    ),
                ],
            ),
        ]
        for wf in builtins:
            self._workflows[wf.command] = wf

    def list_workflows(self) -> List[Dict[str, Any]]:
        items = list(self._workflows.values())
        items.sort(key=lambda w: (not w.builtin, w.command))
        return [w.to_dict() for w in items]

    def get_workflow(self, command: str) -> Optional[SlashWorkflow]:
        try:
            slug = normalize_command(command)
        except ValueError:
            return None
        return self._workflows.get(slug)

    def create_workflow(
        self,
        command: str,
        title: str,
        description: str,
        system_prompt: str,
        user_template: str,
        category: str = "custom",
        default_model: str = "lumo-pro",
        second_step_prompt: Optional[str] = None,
    ) -> SlashWorkflow:
        slug = normalize_command(command)
        existing = self._workflows.get(slug)
        if existing and existing.builtin:
            raise ValueError(f"Cannot overwrite built-in command '/{slug}'. Choose another name.")

        steps = [
            WorkflowStep(
                name="Primary Execution",
                system_prompt=system_prompt.strip()[:4000] or "You are LUMO AI.",
                user_template=user_template.strip()[:6000] or "{{input}}",
                temperature=0.35,
            )
        ]
        if second_step_prompt and second_step_prompt.strip():
            steps.append(
                WorkflowStep(
                    name="Refinement Pass",
                    system_prompt=second_step_prompt.strip()[:4000],
                    user_template=(
                        "Original Input:\n{{input}}\n\nDraft Output:\n{{prev_output}}\n\n"
                        "Deliver the refined final output."
                    ),
                    temperature=0.25,
                )
            )

        wf = SlashWorkflow(
            command=slug,
            title=title.strip()[:100] or f"/{slug}",
            description=description.strip()[:260] or "Custom LUMO /slash workflow.",
            category=category.strip()[:40] or "custom",
            steps=steps,
            default_model=default_model.strip() or "lumo-pro",
            builtin=False,
        )
        self._workflows[slug] = wf
        return wf

    def delete_workflow(self, command: str) -> bool:
        try:
            slug = normalize_command(command)
        except ValueError:
            return False
        wf = self._workflows.get(slug)
        if not wf or wf.builtin:
            return False
        del self._workflows[slug]
        return True

    def preview_invocation(self, raw_input: str) -> Dict[str, Any]:
        cmd, flags, body = parse_slash_invocation(raw_input)
        wf = self._workflows.get(cmd)
        if not wf:
            raise KeyError(f"Unknown slash command '/{cmd}'.")

        variables = {**flags, "input": body}
        expanded_steps = [
            {
                "step": idx,
                "name": step.name,
                "system_prompt": step.system_prompt,
                "rendered_user_prompt": render_template(step.user_template, variables),
            }
            for idx, step in enumerate(wf.steps, start=1)
        ]
        return {
            "command": f"/{wf.command}",
            "title": wf.title,
            "flags": flags,
            "input": body,
            "step_count": len(wf.steps),
            "expanded_steps": expanded_steps,
        }

    async def _run_non_streaming_step(
        self,
        model_slug: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> str:
        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()
        payload = {
            "model": model_slug,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": 2048,
            "stream": False,
        }
        resp = await http_client.post(url, json=payload, timeout=120.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True))
        if resp.status_code >= 400:
            raise InferenceConfigurationError(
                LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                f"Workflow step failed with HTTP {resp.status_code}",
            )
        raw = str(((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        flt = ThinkTagStreamFilter()
        return (flt.feed(raw) + flt.flush()).strip()

    async def run_stream(
        self,
        raw_input: str,
        model_slug: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"wf-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        try:
            cmd, flags, body = parse_slash_invocation(raw_input)
        except ValueError as exc:
            yield {"event": "error", "data": {"code": "INVALID_COMMAND", "error": str(exc)}}
            return

        wf = self._workflows.get(cmd)
        if not wf:
            yield {
                "event": "error",
                "data": {
                    "code": "COMMAND_NOT_FOUND",
                    "error": f"Unknown command '/{cmd}'. Available: "
                    + ", ".join(f"/{k}" for k in sorted(self._workflows.keys())),
                },
            }
            return

        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        f"MODEL_NOT_CONFIGURED — Command '/{wf.command}' parsed successfully, "
                        "but no self-hosted inference server (LUMO_INFERENCE_BASE_URL) is connected."
                    ),
                },
            }
            return

        model = model_registry.get_model(model_slug or wf.default_model)
        wf.usage_count += 1

        yield {
            "event": "workflow_started",
            "data": {
                "request_id": req_id,
                "command": f"/{wf.command}",
                "title": wf.title,
                "model_slug": model.slug,
                "step_count": len(wf.steps),
                "flags": flags,
            },
        }

        variables = {**flags, "input": body, "prev_output": ""}

        # Execute intermediate steps non-streaming, then stream the final step live
        for idx, step in enumerate(wf.steps, start=1):
            if ai_client.is_cancelled(req_id):
                return

            is_final = idx == len(wf.steps)
            rendered_user = render_template(step.user_template, variables)

            yield {
                "event": "step_started",
                "data": {"step": idx, "total_steps": len(wf.steps), "name": step.name},
            }

            if not is_final:
                try:
                    step_out = await self._run_non_streaming_step(
                        model_slug=model.slug,
                        system_prompt=step.system_prompt,
                        user_prompt=rendered_user,
                        temperature=step.temperature,
                    )
                    variables["prev_output"] = step_out
                    yield {
                        "event": "step_done",
                        "data": {"step": idx, "name": step.name, "preview": step_out[:240]},
                    }
                except Exception as exc:
                    yield {
                        "event": "error",
                        "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)},
                    }
                    return
            else:
                backend = ai_client.resolve_backend_type()
                url = ai_client._resolve_chat_completions_url(backend)
                http_client = ai_client._get_async_http()
                payload = {
                    "model": model.resolve_upstream_model(),
                    "messages": [
                        {"role": "system", "content": step.system_prompt},
                        {"role": "user", "content": rendered_user},
                    ],
                    "temperature": step.temperature,
                    "max_tokens": min(4096, model.max_output_tokens),
                    "stream": True,
                }
                think_filter = ThinkTagStreamFilter()
                try:
                    async with http_client.stream("POST", url, json=payload, timeout=150.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                        if resp.status_code >= 400:
                            raise InferenceConfigurationError(
                                LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                                f"Inference server returned HTTP {resp.status_code}",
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

        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "command": f"/{wf.command}",
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


slash_workflow_engine = SlashWorkflowEngine()
