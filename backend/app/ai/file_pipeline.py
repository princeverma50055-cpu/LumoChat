from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional
import uuid

from app.ai.client import ai_client, redact_secrets
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.file_generator import normalize_format, universal_file_generator
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode
from app.search.engine import lumo_search_engine

logger = logging.getLogger("lumo.ai.file_pipeline")

_RESEARCH_TRIGGER_RE = re.compile(
    r"\b(news|today|latest|current|aaj|taaza|recent|2026|2025|research|report|market|stock|price|weather|score|trend|update|live)\b",
    re.IGNORECASE,
)


def derive_document_title(prompt: str, fmt: str) -> str:
    cleaned = re.sub(
        r"\b(create|generate|make|build|export|download|downloadable|give\s+me|mujhe|complete|full|ek|banao|bana\s*do|bana\s*kar\s*do|do|chahiye|file|document|aur|and|karo|please|pls|pdf|docx|word|xlsx|excel|pptx|ppt|csv|txt|html|json|zip)\b",
        " ",
        prompt or "",
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.:;-")
    return (cleaned[:90].title() if len(cleaned) >= 4 else f"LUMO {fmt.upper()} Report")


def should_run_live_research(prompt: str, explicit_flag: Optional[bool]) -> bool:
    if explicit_flag is not None:
        return bool(explicit_flag)
    return bool(_RESEARCH_TRIGGER_RE.search(prompt or ""))


async def stream_file_generation(
    prompt: str,
    file_format: str = "pdf",
    title: Optional[str] = None,
    use_research: Optional[bool] = None,
    model_slug: str = "lumo-pro",
    history: Optional[List[Dict[str, str]]] = None,
    request_id: Optional[str] = None,
) -> AsyncGenerator[Dict[str, Any], None]:
    req_id = request_id or f"fgen-{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()

    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        yield {"event": "error", "data": {"code": "INVALID_REQUEST", "error": "Prompt cannot be empty."}}
        return

    fmt = normalize_format(file_format)
    doc_title = (title or "").strip() or derive_document_title(clean_prompt, fmt)

    if not ai_client.is_configured():
        yield {"event": "error", "data": {"code": LumoErrorCode.MODEL_NOT_CONFIGURED.value, "error": "Inference backend is not configured."}}
        return

    sources: List[Dict[str, str]] = []
    web_context = ""
    if should_run_live_research(clean_prompt, use_research):
        yield {"event": "stage", "data": {"stage": f"Searching live web for {doc_title}…", "format": fmt}}
        try:
            today_str = datetime.now(timezone.utc).strftime("%B %d, %Y")
            search_q = clean_prompt[:200]
            if re.search(r"\b(today|aaj|latest|news)\b", clean_prompt, re.I) and "2026" not in search_q:
                search_q = f"{search_q} {today_str}"
            hits = await asyncio.wait_for(
                lumo_search_engine.search_and_extract(query=search_q, max_results=5, scrape_top_n=2),
                timeout=7.5,
            )
            for item in hits:
                url = str(getattr(item, "url", "") or "")
                stitle = str(getattr(item, "title", "") or "Source")
                body = str(getattr(item, "extracted_content", None) or getattr(item, "snippet", "") or "")[:1200]
                if url or body:
                    sources.append({"title": stitle, "url": url, "snippet": body[:320]})
            if sources:
                web_context = "LIVE WEB RESEARCH SOURCES (use these real facts and cite [1], [2]):\n" + "\n---\n".join(
                    f"[{i}] {s['title']} ({s['url']})\n{s['snippet']}" for i, s in enumerate(sources, 1)
                )
                yield {"event": "sources", "data": {"sources": sources, "count": len(sources)}}
        except Exception as exc:
            logger.warning("File pipeline live research skipped: %s", exc)

    yield {"event": "stage", "data": {"stage": f"Writing structured {fmt.upper()} content…", "format": fmt}}

    directives = {
        "pdf": "Write an executive-ready Markdown report with # Title, ## Executive Summary, ## Key Highlights, detailed ## Sections, bullet points, and tables. Use crisp English or Roman Hinglish (Latin script) so PDF typography renders cleanly.",
        "docx": "Write a polished Word document in Markdown with clear headings, structured paragraphs, bullets, and tables.",
        "xlsx": "Output clean, data-rich Markdown tables (`| Col1 | Col2 |`) with exact numbers and summary rows for Excel.",
        "csv": "Output ONE clean Markdown table (`| Col1 | Col2 |`) ready for CSV export.",
        "pptx": "Structure 6 to 10 slides. Start EACH slide with `## Slide Title` followed by 4 to 6 crisp bullets (`- ...`).",
        "json": "Output ONLY valid JSON inside a single ```json code block.",
        "html": "Output a complete responsive standalone HTML5 page inside a single ```html code block.",
        "zip": "Provide a short overview plus cleanly separated fenced code blocks (` ```py `, ` ```html `, ` ```json `) to package into ZIP.",
    }
    today_human = datetime.now(timezone.utc).strftime("%d %B %Y")
    sys_prompt = (
        f"You are LUMO AI Document & File Architect. Current date: {today_human}.\n"
        f"Target Format: {fmt.upper()} | Title: {doc_title}.\n"
        f"Rule: {directives.get(fmt, 'Write complete, clean content with zero preamble.')}\n"
        "NEVER say you cannot create/export files — LUMO compiles your output directly into a real downloadable file. "
        "Start immediately with the document content without filler. Keep it thorough yet crisp (700-1400 words) so it compiles cleanly into a complete downloadable file."
    )
    if web_context:
        sys_prompt += "\n\n" + web_context

    messages: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for h in (history or [])[-4:]:
        role, txt = str(h.get("role") or ""), str(h.get("content") or "").strip()
        if role in ("user", "assistant") and txt:
            messages.append({"role": role, "content": txt[:2500]})
    messages.append({"role": "user", "content": clean_prompt})

    model = model_registry.get_model(model_slug or "lumo-pro")
    think_filter = ThinkTagStreamFilter()
    collected: List[str] = []
    try:
        async for evt in ai_client.stream_chat_events(
            model_config=model, messages=messages, temperature=0.35,
            max_tokens=min(2400, model.max_output_tokens), enable_thinking=False, request_id=req_id,
        ):
            if evt.get("type") == "content" and evt.get("delta"):
                clean_d = think_filter.feed(str(evt["delta"]))
                if clean_d:
                    collected.append(clean_d)
                    yield {"event": "token", "data": {"delta": clean_d}}
        tail = think_filter.flush()
        if tail:
            collected.append(tail)
            yield {"event": "token", "data": {"delta": tail}}
    except Exception as exc:
        yield {"event": "error", "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": redact_secrets(str(exc), [ai_client._get_nvidia_api_key()])}}
        return

    full_content = "".join(collected).strip()
    if not full_content:
        yield {"event": "error", "data": {"code": "EMPTY_GENERATION", "error": "No content generated for file."}}
        return

    yield {"event": "stage", "data": {"stage": f"Compiling downloadable {fmt.upper()} file…", "format": fmt}}
    try:
        artifact = await asyncio.to_thread(universal_file_generator.build_file, doc_title, full_content, fmt, sources)
    except Exception as exc:
        yield {"event": "error", "data": {"code": "FILE_BUILD_FAILED", "error": f"Failed to build .{fmt}: {exc}"}}
        return

    artifact["title"] = doc_title
    artifact["total_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    yield {"event": "file_ready", "data": artifact}
    yield {"event": "done", "data": {"request_id": req_id, "file_id": artifact["file_id"], "filename": artifact["filename"], "format": fmt}}
