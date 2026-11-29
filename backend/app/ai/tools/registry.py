from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

ToolHandler = Callable[[Dict[str, Any]], Awaitable[Dict[str, Any]]]


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: ToolHandler
    scope: str = "read"
    requires_approval: bool = False
    timeout_seconds: float = 10.0

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolExecutionResult:
    tool_name: str
    ok: bool
    output: Dict[str, Any]
    latency_ms: int
    error: Optional[str] = None
    citations: List[Dict[str, Any]] = field(default_factory=list)


class ToolRegistry:
    """Central registry for LUMO agent tools with permission and timeout enforcement."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_tools(self) -> List[ToolDefinition]:
        return list(self._tools.values())

    def openai_schemas(self, allowed_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if allowed_names is None:
            return [t.to_openai_schema() for t in self._tools.values()]
        allowed = set(allowed_names)
        return [t.to_openai_schema() for name, t in self._tools.items() if name in allowed]

    async def execute(
        self,
        name: str,
        arguments: Dict[str, Any],
        approved_tools: Optional[set[str]] = None,
    ) -> ToolExecutionResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output={},
                latency_ms=0,
                error=f"UNKNOWN_TOOL: '{name}' is not registered.",
            )

        if tool.requires_approval and (not approved_tools or name not in approved_tools):
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output={"status": "APPROVAL_REQUIRED"},
                latency_ms=0,
                error=f"APPROVAL_REQUIRED: Tool '{name}' requires explicit user approval.",
            )

        t0 = time.perf_counter()
        try:
            raw = await asyncio.wait_for(tool.handler(arguments), timeout=tool.timeout_seconds)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            citations = raw.pop("_citations", []) if isinstance(raw, dict) else []
            return ToolExecutionResult(
                tool_name=name,
                ok=True,
                output=raw if isinstance(raw, dict) else {"result": raw},
                latency_ms=latency_ms,
                citations=citations if isinstance(citations, list) else [],
            )
        except asyncio.TimeoutError:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output={},
                latency_ms=latency_ms,
                error=f"TOOL_TIMEOUT: '{name}' exceeded {tool.timeout_seconds}s.",
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output={},
                latency_ms=latency_ms,
                error=str(exc),
            )


tool_registry = ToolRegistry()
