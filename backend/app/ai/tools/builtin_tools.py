from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from app.ai.prompt_builder import evaluate_safe_arithmetic
from app.ai.tools.registry import ToolDefinition, ToolRegistry
from app.code.sandbox import SandboxNotConfiguredError, sandbox_runner
from app.net.safe_fetch import SSRFBlockedError, safe_fetch_text
from app.search.engine import lumo_search_engine


async def _handle_calculator(args: Dict[str, Any]) -> Dict[str, Any]:
    expr = str(args.get("expression") or "").strip()
    result = evaluate_safe_arithmetic(expr)
    if result is None:
        return {"status": "INVALID_EXPRESSION", "expression": expr}
    return {"status": "OK", **result}


async def _handle_unit_convert(args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        value = float(args.get("value", 0))
    except (TypeError, ValueError):
        return {"status": "INVALID_VALUE"}

    src = str(args.get("from_unit") or "").strip().lower()
    dst = str(args.get("to_unit") or "").strip().lower()

    conversions = {
        ("c", "f"): lambda v: (v * 9.0 / 5.0) + 32.0,
        ("f", "c"): lambda v: (v - 32.0) * 5.0 / 9.0,
        ("km", "miles"): lambda v: v * 0.621371,
        ("miles", "km"): lambda v: v * 1.60934,
        ("km", "m"): lambda v: v * 1000.0,
        ("m", "km"): lambda v: v / 1000.0,
        ("kg", "lb"): lambda v: v * 2.20462,
        ("lb", "kg"): lambda v: v / 2.20462,
        ("kg", "g"): lambda v: v * 1000.0,
        ("g", "kg"): lambda v: v / 1000.0,
    }
    fn = conversions.get((src, dst))
    if fn is None:
        return {"status": "UNSUPPORTED_CONVERSION", "from_unit": src, "to_unit": dst}
    return {
        "status": "OK",
        "value": value,
        "from_unit": src,
        "to_unit": dst,
        "result": round(fn(value), 4),
    }


async def _handle_datetime(_args: Dict[str, Any]) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    return {
        "status": "OK",
        "utc_iso": now_utc.isoformat(),
        "unix_timestamp": int(now_utc.timestamp()),
    }


async def _handle_web_search(args: Dict[str, Any]) -> Dict[str, Any]:
    query = str(args.get("query") or "").strip()
    max_results = max(1, min(int(args.get("max_results", 5)), 8))
    if not query:
        return {"status": "INVALID_QUERY", "results": []}
    if not lumo_search_engine.searxng_url:
        return {
            "status": "SEARCH_NOT_CONFIGURED",
            "detail": "Set LUMO_SEARXNG_URL to enable self-hosted web search.",
            "results": [],
        }

    items = await lumo_search_engine.search_and_extract(query, max_results=max_results, scrape_top_n=2)
    citations: List[Dict[str, Any]] = []
    serialized: List[Dict[str, Any]] = []
    for item in items:
        citations.append(
            {
                "id": item.index,
                "title": item.title,
                "url": item.url,
                "quote_span": (item.snippet or "")[:220],
            }
        )
        serialized.append(
            {
                "index": item.index,
                "title": item.title,
                "url": item.url,
                "snippet": item.snippet,
                "content": (item.extracted_content or "")[:1200],
            }
        )
    return {"status": "OK", "results": serialized, "_citations": citations}


async def _handle_fetch_url(args: Dict[str, Any]) -> Dict[str, Any]:
    url = str(args.get("url") or "").strip()
    if not url:
        return {"status": "INVALID_URL"}
    try:
        resp = await safe_fetch_text(url, timeout_seconds=6.0, max_bytes=120_000)
        return {
            "status": "OK",
            "url": resp.url,
            "status_code": resp.status_code,
            "content": resp.text[:4000],
            "_citations": [{"id": 1, "title": resp.url, "url": resp.url, "quote_span": resp.text[:180]}],
        }
    except SSRFBlockedError as exc:
        return {"status": "BLOCKED_SSRF", "detail": str(exc)}
    except Exception as exc:
        return {"status": "FETCH_FAILED", "detail": str(exc)}


async def _handle_code_exec(args: Dict[str, Any]) -> Dict[str, Any]:
    language = str(args.get("language") or "python").strip().lower()
    source_code = str(args.get("source_code") or "")
    try:
        res = await sandbox_runner.execute(language=language, source_code=source_code, timeout_seconds=5.0)
        return {
            "status": "OK" if res.exit_code == 0 else "NON_ZERO_EXIT",
            "language": res.language,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "exit_code": res.exit_code,
            "execution_ms": res.execution_ms,
            "timed_out": res.timed_out,
        }
    except SandboxNotConfiguredError as exc:
        return {"status": "SANDBOX_NOT_CONFIGURED", "detail": str(exc)}


def register_default_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolDefinition(
            name="calculator",
            description="Safely evaluates mathematical arithmetic expressions (e.g. '25% of 1400', '(12 + 8) * 3').",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            handler=_handle_calculator,
            scope="compute",
        )
    )
    registry.register(
        ToolDefinition(
            name="unit_convert",
            description="Converts between common units (c, f, km, miles, m, kg, lb, g).",
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
            handler=_handle_unit_convert,
            scope="compute",
        )
    )
    registry.register(
        ToolDefinition(
            name="current_datetime",
            description="Returns the current UTC date and time.",
            parameters={"type": "object", "properties": {}},
            handler=_handle_datetime,
            scope="read",
        )
    )
    registry.register(
        ToolDefinition(
            name="web_search",
            description="Searches the public web via self-hosted SearXNG and returns cited results.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            handler=_handle_web_search,
            scope="network",
            timeout_seconds=10.0,
        )
    )
    registry.register(
        ToolDefinition(
            name="fetch_url",
            description="Fetches a public web page safely with SSRF protection.",
            parameters={
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
            handler=_handle_fetch_url,
            scope="network",
            timeout_seconds=8.0,
        )
    )
    registry.register(
        ToolDefinition(
            name="code_exec",
            description="Executes code inside an isolated container sandbox (requires approval).",
            parameters={
                "type": "object",
                "properties": {
                    "language": {"type": "string", "enum": ["python", "javascript", "bash"]},
                    "source_code": {"type": "string"},
                },
                "required": ["language", "source_code"],
            },
            handler=_handle_code_exec,
            scope="execute",
            requires_approval=True,
            timeout_seconds=12.0,
        )
    )
