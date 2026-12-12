from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple
import uuid

from app.ai.stream_persistence import (
    SSE_HEARTBEAT_INTERVAL_SECONDS,
    analyze_stream_completeness,
    format_sse_event,
    sse_stream_with_heartbeat,
    stream_checkpoint_store,
)
from app.security.privacy_vault import EphemeralVaultSession, StreamingVaultRestorer
from app.memory.unified_pgvector_memory import unified_memory_store
from app.connectors.store import connector_store
from app.scheduler.ist_scheduler import ist_scheduler, parse_ist_schedule
from app.ai.milestone2_agent import (
    browse_page,
    check_claims_against_sources,
    extract_public_urls,
)


logger = logging.getLogger("lumo.ai.m1_interceptor")


def _parse_sse_block(block: str) -> Tuple[Optional[str], Optional[Dict[str, Any]], str]:
    """Parses a raw SSE frame into (event_name, parsed_json_or_none, raw_block)."""
    stripped = (block or "").strip()
    if not stripped or stripped.startswith(":"):
        return None, None, block

    event_name: Optional[str] = None
    data_lines: List[str] = []
    for line in stripped.splitlines():
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    if not data_lines:
        return event_name, None, block

    raw_data = "\n".join(data_lines)
    try:
        parsed = json.loads(raw_data)
        if isinstance(parsed, dict):
            return event_name, parsed, block
    except Exception:
        pass
    return event_name, None, block


def _extract_routing_reason(parsed: Dict[str, Any]) -> Optional[str]:
    """
    Produces a single concise human line ONLY when the router switched models.
    Never dumps raw router JSON into the chat UI.
    """
    explicit = parsed.get("routing_reason") or parsed.get("switch_reason")
    switched = bool(parsed.get("switched") or parsed.get("model_switched"))
    requested = str(parsed.get("requested_model") or "").strip()
    selected = str(
        parsed.get("selected_model")
        or parsed.get("model")
        or parsed.get("model_id")
        or ""
    ).strip()

    if not switched and requested and selected and requested != selected:
        switched = True

    if not switched:
        return None

    display = str(parsed.get("display_name") or selected or "LUMO").strip()
    if isinstance(explicit, str) and explicit.strip():
        return f"{display}, because {explicit.strip().rstrip('.')}."
    intent = str(parsed.get("intent") or parsed.get("reason") or "this task needs deeper capacity").strip()
    return f"{display}, because {intent.rstrip('.')}."



def _detect_confirmable_connector_intent(prompt: str) -> Optional[Dict[str, Any]]:
    q = (prompt or "").strip()
    low = q.lower()
    if any(k in low for k in ("open a pr", "create a pr", "open pull request", "github pr")):
        return {
            "connector_id": "github",
            "action_name": "open_pr",
            "title": "Open GitHub Pull Request",
            "summary": "Review repo, branch diff, and title before creating this PR.",
            "payload": {"repo": "", "base": "main", "head": "", "title": q[:100]},
        }
    if any(k in low for k in ("email my ca", "send email", "send an email", "gmail bhej")):
        return {
            "connector_id": "gmail",
            "action_name": "send_email",
            "title": "Send Gmail Message",
            "summary": "Review recipient and draft body in chat before sending.",
            "payload": {"to": "", "subject": "Draft from LUMOChat", "body_preview": q[:240]},
        }
    if any(k in low for k in ("put this on calendar", "calendar event", "schedule meeting", "calendar par daal")):
        return {
            "connector_id": "google_calendar",
            "action_name": "create_event",
            "title": "Create Google Calendar Event (IST)",
            "summary": "Confirm exact date & time in IST (Asia/Kolkata) before adding to Calendar.",
            "payload": {"timezone": "Asia/Kolkata (IST)", "request": q[:220]},
        }
    if "webhook" in low and ("https://" in low or "post" in low):
        return {
            "connector_id": "webhooks",
            "action_name": "post_webhook",
            "title": "Send Outbound HTTPS Webhook",
            "summary": "SSRF-guarded outbound HTTPS POST. Confirm destination URL before sending.",
            "payload": {"request": q[:220]},
        }
    return None


class Milestone1StreamInterceptor:
    """
    Wraps the live unified SSE chat pipeline with:
      1. Ephemeral Indian Privacy Vault (masks PII pre-LLM, restores chunk-safely post-LLM)
      2. 10s SSE keepalive heartbeats for >60s never-stop streams
      3. Periodic + disconnect-safe partial answer checkpoints to Postgres (`lumo_chat_ledger`)
      4. Completeness analysis & continuation seam markers (`<!--LUMO_PART_SEAM:N-->`)
    """

    def __init__(
        self,
        *,
        conversation_id: str,
        message_id: str,
        vault: EphemeralVaultSession,
        model_hint: str = "",
        payload_ref: Any = None,
        prompt_urls: Optional[List[str]] = None,
        user_id: str = "default",
        clean_prompt: str = "",
    ) -> None:
        self.conversation_id = conversation_id
        self.message_id = message_id
        self.vault = vault
        self.restorer = StreamingVaultRestorer(vault)

        self._safe_accumulated: List[str] = []
        self._safe_char_len = 0
        self._last_ckpt_len = 0
        self._last_ckpt_ts = time.perf_counter()

        self._model_id = model_hint
        self._finish_reason = ""
        self._continuation_count = 0
        self._routing_reason: Optional[str] = None
        self._sources: List[Dict[str, Any]] = []
        self._firewall_emitted = False
        self._completed = False
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._payload_ref = payload_ref
        self._prompt_urls: List[str] = list(prompt_urls or [])
        self.user_id = user_id
        self._clean_prompt = clean_prompt
        self._m3_memory_report: Optional[Dict[str, Any]] = None

    @classmethod
    def from_payload(cls, payload: Any) -> "Milestone1StreamInterceptor":
        """
        Inspects incoming UnifiedChatRequest dynamically and redacts sensitive Indian PII
        in-place before any model call executes.
        """
        vault = EphemeralVaultSession()

        for attr in ("prompt", "message", "query", "text"):
            val = getattr(payload, attr, None)
            if isinstance(val, str) and val:
                redacted = vault.redact_text(val)
                if redacted != val:
                    try:
                        setattr(payload, attr, redacted)
                    except Exception:
                        pass

        for list_attr in ("messages", "history", "conversation_history"):
            items = getattr(payload, list_attr, None)
            if isinstance(items, list) and items:
                if isinstance(items[0], dict):
                    try:
                        setattr(payload, list_attr, vault.redact_messages(items))
                    except Exception:
                        pass
                else:
                    for item in items:
                        c = getattr(item, "content", None)
                        if isinstance(c, str) and c:
                            r = vault.redact_text(c)
                            if r != c:
                                try:
                                    setattr(item, "content", r)
                                except Exception:
                                    pass

        conv_id = str(
            getattr(payload, "conversation_id", None)
            or getattr(payload, "session_id", None)
            or f"conv-{uuid.uuid4().hex[:10]}"
        ).strip()
        model_hint = str(
            getattr(payload, "model", None)
            or getattr(payload, "model_slug", None)
            or ""
        ).strip()
        msg_id = f"m1-{uuid.uuid4().hex[:14]}"

        raw_prompt = str(
            getattr(payload, "prompt", None)
            or getattr(payload, "message", None)
            or getattr(payload, "query", None)
            or ""
        )
        prompt_urls = extract_public_urls(raw_prompt, limit=2)
        return cls(
            conversation_id=conv_id,
            message_id=msg_id,
            vault=vault,
            model_hint=model_hint,
            payload_ref=payload,
            prompt_urls=prompt_urls,
            user_id=str(getattr(payload, "user_id", None) or getattr(payload, "tenant_id", None) or "default").strip() or "default",
            clean_prompt=raw_prompt,
        )

    def _schedule_checkpoint(self, status_label: str) -> None:
        text_snapshot = "".join(self._safe_accumulated)
        if not text_snapshot.strip():
            return

        async def _save() -> None:
            try:
                await stream_checkpoint_store.upsert_checkpoint(
                    message_id=self.message_id,
                    conversation_id=self.conversation_id,
                    role="assistant",
                    content=text_snapshot,
                    status=status_label,
                    model_id=self._model_id,
                    finish_reason=self._finish_reason,
                    continuation_count=self._continuation_count,
                    routing_reason=self._routing_reason,
                    firewall_summary=self.vault.get_public_summary(),
                    sources=self._sources,
                )
            except Exception as exc:
                logger.debug("Background checkpoint skipped: %s", exc)

        task = asyncio.create_task(_save())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _flush_final_checkpoint(self, status_label: str) -> None:
        text_snapshot = "".join(self._safe_accumulated)
        if not text_snapshot.strip():
            return
        try:
            await asyncio.shield(
                stream_checkpoint_store.upsert_checkpoint(
                    message_id=self.message_id,
                    conversation_id=self.conversation_id,
                    role="assistant",
                    content=text_snapshot,
                    status=status_label,
                    model_id=self._model_id,
                    finish_reason=self._finish_reason or status_label,
                    continuation_count=self._continuation_count,
                    routing_reason=self._routing_reason,
                    firewall_summary=self.vault.get_public_summary(),
                    sources=self._sources,
                )
            )
        except Exception as exc:
            logger.warning("Final ledger checkpoint failed: %s", exc)

    async def _intercept_inner(
        self, raw_sse_gen: AsyncGenerator[str, None]
    ) -> AsyncGenerator[str, None]:
        fw_summary = self.vault.get_public_summary()

        # Emit immediate firewall telemetry if Indian PII was vaulted pre-stream
        if fw_summary["redacted_count"] > 0:
            self._firewall_emitted = True
            yield format_sse_event(
                "pipeline_firewall",
                {
                    "status": "redacted",
                    "message_id": self.message_id,
                    "conversation_id": self.conversation_id,
                    **fw_summary,
                },
            )

        # Milestone 3: Unified Postgres/pgvector memory recall + 'yeh bhool jao' + consent gate
        try:
            mem_report = await unified_memory_store.handle_turn_memory(
                prompt=self._clean_prompt,
                user_id=self.user_id,
                conversation_id=self.conversation_id,
            )
            self._m3_memory_report = mem_report
            yield format_sse_event("pipeline_memory", mem_report)

            recalled_list = mem_report.get("memories") or []
            if recalled_list and self._payload_ref is not None:
                mem_lines = [
                    f"- [{m.get('category', 'note')}] {m.get('content', '')}"
                    for m in recalled_list[:5]
                    if m.get("content")
                ]
                if mem_lines:
                    for attr in ("prompt", "message", "query"):
                        cur = getattr(self._payload_ref, attr, None)
                        if isinstance(cur, str) and cur:
                            injected = (
                                "[USER PERSONAL MEMORY — respect preferences & notes silently unless asked]:\n"
                                + "\n".join(mem_lines)
                                + "\n\n"
                                + cur
                            )
                            try:
                                setattr(self._payload_ref, attr, injected)
                            except Exception:
                                pass
                            break
        except Exception as mem_exc:
            logger.warning("Unified memory turn hook skipped: %s", mem_exc)

        # Milestone 6: Detect natural Hinglish/English IST schedule requests -> save persistently in Postgres
        try:
            parsed_sched = parse_ist_schedule(self._clean_prompt)
            if parsed_sched:
                h_ist, m_ist, _ = parsed_sched
                task_row = await ist_scheduler.create_task(
                    user_id=self.user_id,
                    conversation_id=self.conversation_id,
                    prompt=self._clean_prompt,
                    hour_ist=h_ist,
                    minute_ist=m_ist,
                )
                yield format_sse_event("scheduled_task", task_row)
        except Exception as sched_exc:
            logger.debug("IST scheduler auto-detect skipped: %s", sched_exc)

        # Milestone 4: Detect write/outbound connector intents -> persist Confirm/Cancel card (NO auto side effects)
        try:
            conn_intent = _detect_confirmable_connector_intent(self._clean_prompt)
            if conn_intent:
                proposal = await connector_store.create_proposal(
                    user_id=self.user_id,
                    conversation_id=self.conversation_id,
                    connector_id=conn_intent["connector_id"],
                    action_name=conn_intent["action_name"],
                    title=conn_intent["title"],
                    summary=conn_intent["summary"],
                    payload=conn_intent["payload"],
                )
                yield format_sse_event("connector_action", proposal)
        except Exception as conn_exc:
            logger.debug("Connector intent proposal skipped: %s", conn_exc)

        # Milestone 2: Auto-browse direct public URLs in prompt with live tool_trace + sources
        if self._prompt_urls:
            browsed_contexts: List[str] = []
            for url_idx, target_url in enumerate(self._prompt_urls, start=1):
                trace_id = f"browse-{url_idx}-{uuid.uuid4().hex[:6]}"
                yield format_sse_event(
                    "tool_trace",
                    {
                        "id": trace_id,
                        "tool": "browse_page",
                        "label": "Browse Page",
                        "status": "running",
                        "summary": f"Fetching {target_url[:70]}",
                        "input": {"url": target_url},
                    },
                )
                res = await browse_page(target_url)
                if res.get("ok"):
                    src_entry = {
                        "index": len(self._sources) + 1,
                        "title": res["title"],
                        "url": res["url"],
                        "domain": res["domain"],
                        "snippet": res["snippet"],
                        "text": res.get("text", "")[:2200],
                    }
                    self._sources.append(src_entry)
                    browsed_contexts.append(
                        f"[Source {src_entry['index']}: {src_entry['title']} ({src_entry['url']})]\n{res.get('text', '')[:2000]}"
                    )
                    yield format_sse_event(
                        "tool_trace",
                        {
                            "id": trace_id,
                            "tool": "browse_page",
                            "label": "Browse Page",
                            "status": "done",
                            "duration_ms": res.get("duration_ms", 0),
                            "summary": f"Read {res['domain']} ({len(res.get('text', ''))} chars)",
                            "input": {"url": target_url},
                            "output": {
                                "title": res["title"],
                                "domain": res["domain"],
                                "snippet": res["snippet"],
                                "screenshot_note": res.get("screenshot_note"),
                            },
                        },
                    )
                else:
                    yield format_sse_event(
                        "tool_trace",
                        {
                            "id": trace_id,
                            "tool": "browse_page",
                            "label": "Browse Page",
                            "status": "error",
                            "duration_ms": res.get("duration_ms", 0),
                            "summary": f"Could not fetch URL: {res.get('error', 'unknown')}",
                            "input": {"url": target_url},
                            "output": {"error": res.get("error")},
                        },
                    )

            if self._sources:
                yield format_sse_event(
                    "sources",
                    {
                        "sources": [
                            {k: v for k, v in s.items() if k != "text"}
                            for s in self._sources
                        ],
                        "web_search_offline": False,
                    },
                )
                # Ground upstream LLM prompt with fetched public page context
                if self._payload_ref is not None and browsed_contexts:
                    for attr in ("prompt", "message", "query"):
                        cur = getattr(self._payload_ref, attr, None)
                        if isinstance(cur, str) and cur:
                            grounded = (
                                cur
                                + "\n\n[LIVE FETCHED WEB CONTEXT — cite using [1], [2]]:\n"
                                + "\n\n".join(browsed_contexts)
                            )
                            try:
                                setattr(self._payload_ref, attr, grounded)
                            except Exception:
                                pass
                            break

        cancelled = False
        errored = False
        try:
            async for raw_frame in raw_sse_gen:
                event_name, parsed, _ = _parse_sse_block(raw_frame)

                if not event_name or parsed is None:
                    yield raw_frame
                    continue

                # 1. Firewall event enrichment
                if event_name == "pipeline_firewall":
                    merged = {**parsed, **fw_summary, "message_id": self.message_id}
                    self._firewall_emitted = True
                    yield format_sse_event(event_name, merged)
                    continue

                # 1b. Merge legacy pipeline_memory with unified pgvector memory payload
                if event_name == "pipeline_memory" and self._m3_memory_report is not None:
                    merged_mem = {**parsed, **self._m3_memory_report}
                    yield format_sse_event("pipeline_memory", merged_mem)
                    continue

                # 2. Routing telemetry (extract concise switch reason only)
                if event_name == "pipeline_routing":
                    sel = parsed.get("selected_model") or parsed.get("model") or parsed.get("model_id")
                    if sel:
                        self._model_id = str(sel)
                    reason = _extract_routing_reason(parsed)
                    if reason:
                        self._routing_reason = reason
                        parsed["routing_reason_line"] = reason
                    yield format_sse_event(event_name, parsed)
                    continue

                # 3. Sources capture for post-refresh persistence
                if event_name == "sources":
                    items = parsed.get("sources") or parsed.get("items") or []
                    if isinstance(items, list):
                        self._sources = [x for x in items if isinstance(x, dict)][:30]
                    yield format_sse_event(event_name, parsed)
                    continue

                # 4. Seamless Continuation Seam tracking
                if event_name == "continuation":
                    part_num = int(parsed.get("part") or (self._continuation_count + 2))
                    self._continuation_count = max(self._continuation_count, part_num - 1)
                    seam_marker = f"\n\n<!--LUMO_PART_SEAM:{part_num}-->\n\n"
                    self._safe_accumulated.append(seam_marker)
                    self._safe_char_len += len(seam_marker)
                    self._schedule_checkpoint("streaming")
                    parsed["part"] = part_num
                    parsed["message_id"] = self.message_id
                    yield format_sse_event(event_name, parsed)
                    continue

                # 5. Live token stream: store REDACTED text in ledger, emit RESTORED text to user
                if event_name in ("token", "delta", "chunk"):
                    delta = parsed.get("delta")
                    if isinstance(delta, str) and delta:
                        self._safe_accumulated.append(delta)
                        self._safe_char_len += len(delta)
                        if parsed.get("model") and not self._model_id:
                            self._model_id = str(parsed["model"])

                        now = time.perf_counter()
                        if (self._safe_char_len - self._last_ckpt_len) >= 800 or (
                            now - self._last_ckpt_ts
                        ) >= 2.5:
                            self._last_ckpt_len = self._safe_char_len
                            self._last_ckpt_ts = now
                            self._schedule_checkpoint("streaming")

                        restored_delta = self.restorer.feed(delta)
                        if not restored_delta:
                            continue
                        parsed["delta"] = restored_delta
                        yield format_sse_event(event_name, parsed)
                        continue

                # 6. Completion: flush restorer tail, verify completeness, persist ledger
                if event_name in ("done", "pipeline_complete"):
                    tail_delta = self.restorer.flush()
                    if tail_delta:
                        yield format_sse_event(
                            "token",
                            {"delta": tail_delta, "model": self._model_id},
                        )

                    self._finish_reason = str(
                        parsed.get("finish_reason") or self._finish_reason or "stop"
                    )
                    if isinstance(parsed.get("continuation_count"), int):
                        self._continuation_count = max(
                            self._continuation_count, int(parsed["continuation_count"])
                        )
                    is_complete, comp_reason = analyze_stream_completeness(
                        "".join(self._safe_accumulated), self._finish_reason
                    )
                    parsed["message_id"] = self.message_id
                    parsed["conversation_id"] = self.conversation_id
                    parsed["continuation_count"] = self._continuation_count
                    parsed["completeness"] = {"complete": is_complete, "reason": comp_reason}
                    parsed["firewall"] = fw_summary
                    if self._routing_reason:
                        parsed["routing_reason_line"] = self._routing_reason

                    claim_report = check_claims_against_sources(
                        "".join(self._safe_accumulated), self._sources
                    )
                    parsed["claim_verification"] = claim_report
                    yield format_sse_event("claim_verification", claim_report)
                    self._completed = True
                    await self._flush_final_checkpoint("complete" if is_complete else "partial")
                    yield format_sse_event(event_name, parsed)
                    continue

                yield raw_frame
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception:
            errored = True
            raise
        finally:
            if not self._completed and self._safe_char_len > 0:
                final_status = "aborted" if cancelled else ("partial" if errored else "partial")
                await self._flush_final_checkpoint(final_status)
            self.vault.wipe()

    def wrap_sse_stream(
        self,
        raw_sse_gen: AsyncGenerator[str, None],
        heartbeat_seconds: float = SSE_HEARTBEAT_INTERVAL_SECONDS,
    ) -> AsyncGenerator[str, None]:
        return sse_stream_with_heartbeat(
            self._intercept_inner(raw_sse_gen),
            heartbeat_seconds=heartbeat_seconds,
        )
