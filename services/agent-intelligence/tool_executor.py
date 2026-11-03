from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

try:  # dual-import-guard
    from .tool_discovery import SemanticToolDiscoveryRegistry
except ImportError:
    from tool_discovery import SemanticToolDiscoveryRegistry


@dataclass
class ToolExecutionReceipt:
    tool_name: str
    succeeded: bool
    output: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None
    from_idempotency_cache: bool = False
    latency_ms: float = 0.0


class ResilientToolExecutor:
    """
    Executes registered agent tools inside bulkhead semaphores with timeout
    guards and SHA-256 idempotency deduplication.
    """

    def __init__(
        self,
        registry: Optional[SemanticToolDiscoveryRegistry] = None,
        max_concurrent_per_tool: int = 8,
    ) -> None:
        self.registry = registry or SemanticToolDiscoveryRegistry()
        self.max_concurrent = max_concurrent_per_tool
        self._semaphores: Dict[str, asyncio.Semaphore] = {}
        self._idempotency_cache: Dict[str, Dict[str, Any]] = {}

    async def execute_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        timeout_override_ms: Optional[int] = None,
        bypass_cache: bool = False,
    ) -> ToolExecutionReceipt:
        start_t = time.perf_counter()

        is_valid, validation_msg = self.registry.validate_arguments(tool_name, arguments)
        if not is_valid:
            return ToolExecutionReceipt(
                tool_name=tool_name,
                succeeded=False,
                error_message=validation_msg,
                latency_ms=round((time.perf_counter() - start_t) * 1000, 2),
            )

        spec, handler = self.registry.get_tool(tool_name)
        cache_key = self._compute_idempotency_key(tool_name, arguments)

        if spec.is_idempotent and not bypass_cache and cache_key in self._idempotency_cache:
            return ToolExecutionReceipt(
                tool_name=tool_name,
                succeeded=True,
                output=dict(self._idempotency_cache[cache_key]),
                from_idempotency_cache=True,
                latency_ms=round((time.perf_counter() - start_t) * 1000, 2),
            )

        sem = self._semaphores.setdefault(
            tool_name, asyncio.Semaphore(self.max_concurrent)
        )
        timeout_sec = (timeout_override_ms or spec.default_timeout_ms) / 1000.0

        try:
            async with sem:
                result = await asyncio.wait_for(handler(arguments), timeout=timeout_sec)
            if spec.is_idempotent:
                self._idempotency_cache[cache_key] = dict(result)

            return ToolExecutionReceipt(
                tool_name=tool_name,
                succeeded=True,
                output=result,
                from_idempotency_cache=False,
                latency_ms=round((time.perf_counter() - start_t) * 1000, 2),
            )
        except asyncio.TimeoutError:
            return ToolExecutionReceipt(
                tool_name=tool_name,
                succeeded=False,
                error_message=f"Tool '{tool_name}' timed out after {timeout_sec:.2f}s.",
                latency_ms=round((time.perf_counter() - start_t) * 1000, 2),
            )
        except Exception as exc:
            return ToolExecutionReceipt(
                tool_name=tool_name,
                succeeded=False,
                error_message=f"Tool execution error: {exc}",
                latency_ms=round((time.perf_counter() - start_t) * 1000, 2),
            )

    @staticmethod
    def _compute_idempotency_key(tool_name: str, arguments: Dict[str, Any]) -> str:
        serialized = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
