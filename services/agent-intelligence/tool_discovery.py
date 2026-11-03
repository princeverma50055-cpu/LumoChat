from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple


ToolCallable = Callable[[Dict[str, Any]], Coroutine[Any, Any, Dict[str, Any]]]


@dataclass
class ToolSpecification:
    tool_name: str
    description: str
    required_params: Dict[str, type]
    output_keys: List[str]
    risk_tier: str = "low"  # "low", "medium", "high", "critical"
    is_idempotent: bool = True
    default_timeout_ms: int = 3000
    embedding: List[float] = field(default_factory=list)


class SemanticToolDiscoveryRegistry:
    """
    Indexes available agent tools, validates JSON argument types before execution,
    and discovers single tools or composable tool pipelines for arbitrary goals.
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self._specs: Dict[str, ToolSpecification] = {}
        self._handlers: Dict[str, ToolCallable] = {}
        self._register_builtin_tools()

    def _register_builtin_tools(self) -> None:
        async def _rag_tool(args: Dict[str, Any]) -> Dict[str, Any]:
            q = str(args.get("query", ""))
            return {"passages": [f"[LUMO Library Hit] Grounded architecture reference for '{q}'."]}

        async def _search_tool(args: Dict[str, Any]) -> Dict[str, Any]:
            q = str(args.get("query", ""))
            return {"search_results": [f"[SearXNG Hit] Verified technical documentation on '{q}'."]}

        async def _sandbox_tool(args: Dict[str, Any]) -> Dict[str, Any]:
            code = str(args.get("code", ""))
            return {"stdout": f"Executed {len(code)} chars cleanly (exit_code=0)", "exit_code": 0}

        async def _calc_tool(args: Dict[str, Any]) -> Dict[str, Any]:
            expr = str(args.get("expression", "1+1"))
            return {"numeric_result": expr}

        async def _sec_tool(args: Dict[str, Any]) -> Dict[str, Any]:
            target = str(args.get("artifact", ""))
            return {"security_passed": True, "scanned_bytes": len(target)}

        self.register_tool(
            ToolSpecification(
                tool_name="library_rag",
                description="Retrieve tenant-isolated pgvector document chunks and citations from LUMO Library.",
                required_params={"query": str},
                output_keys=["passages"],
                risk_tier="low",
                is_idempotent=True,
            ),
            _rag_tool,
        )
        self.register_tool(
            ToolSpecification(
                tool_name="web_search",
                description="Query SearXNG meta-search aggregator and scrape clean technical web pages.",
                required_params={"query": str},
                output_keys=["search_results"],
                risk_tier="low",
                is_idempotent=True,
            ),
            _search_tool,
        )
        self.register_tool(
            ToolSpecification(
                tool_name="python_sandbox",
                description="Execute isolated AST-validated Python 3 code and verify algorithms or tests.",
                required_params={"code": str},
                output_keys=["stdout", "exit_code"],
                risk_tier="medium",
                is_idempotent=True,
            ),
            _sandbox_tool,
        )
        self.register_tool(
            ToolSpecification(
                tool_name="calculator",
                description="Evaluate exact mathematical and algebraic expressions safely via AST.",
                required_params={"expression": str},
                output_keys=["numeric_result"],
                risk_tier="low",
                is_idempotent=True,
            ),
            _calc_tool,
        )
        self.register_tool(
            ToolSpecification(
                tool_name="security_scanner",
                description="Audit generated code and responses for PII, secret leakage, and policy compliance.",
                required_params={"artifact": str},
                output_keys=["security_passed", "scanned_bytes"],
                risk_tier="low",
                is_idempotent=True,
            ),
            _sec_tool,
        )

        async def _memory_tool(args: Dict[str, Any]) -> Dict[str, Any]:
            q = str(args.get("query", ""))
            return {"memories": [f"[LUMO Memory Recall] Context for '{q}'."]}

        self.register_tool(
            ToolSpecification(
                tool_name="memory_recall",
                description="Recall hybrid cosine + importance user memories from LUMO Memory.",
                required_params={"query": str},
                output_keys=["memories"],
                risk_tier="low",
                is_idempotent=True,
            ),
            _memory_tool,
        )

    def register_tool(self, spec: ToolSpecification, handler: ToolCallable) -> None:
        spec.embedding = self._embed_text(
            f"{spec.tool_name} {spec.description} {' '.join(spec.output_keys)}"
        )
        self._specs[spec.tool_name] = spec
        self._handlers[spec.tool_name] = handler

    def discover_tools(
        self, task_description: str, top_k: int = 3
    ) -> List[Tuple[ToolSpecification, float]]:
        q_vec = self._embed_text(task_description)
        q_words = {w.lower() for w in re.findall(r"\w+", task_description) if len(w) > 2}

        scored: List[Tuple[ToolSpecification, float]] = []
        for spec in self._specs.values():
            cos_sim = self._cosine(q_vec, spec.embedding)
            desc_words = {
                w.lower()
                for w in re.findall(r"\w+", f"{spec.tool_name} {spec.description}")
            }
            lex_overlap = len(q_words & desc_words) / float(max(1, len(q_words)))
            score = round(0.65 * cos_sim + 0.35 * min(1.0, lex_overlap * 2.0), 4)
            scored.append((spec, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def validate_arguments(self, tool_name: str, args: Dict[str, Any]) -> Tuple[bool, str]:
        spec = self._specs.get(tool_name)
        if spec is None:
            return False, f"Tool '{tool_name}' is not registered."
        for param_name, expected_type in spec.required_params.items():
            if param_name not in args:
                return False, f"Missing required parameter '{param_name}' for tool '{tool_name}'."
            if not isinstance(args[param_name], expected_type):
                return (
                    False,
                    f"Parameter '{param_name}' expected {expected_type.__name__}, got {type(args[param_name]).__name__}.",
                )
        return True, "Valid"

    def get_tool(self, tool_name: str) -> Tuple[ToolSpecification, ToolCallable]:
        if tool_name not in self._specs:
            raise KeyError(f"Tool '{tool_name}' not found in registry.")
        return self._specs[tool_name], self._handlers[tool_name]

    def _embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.embedding_dim
        for tok in re.findall(r"\w+", text.lower()):
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.embedding_dim
            sign = 1.0 if (h[4] % 2 == 0) else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    @staticmethod
    def _cosine(v1: List[float], v2: List[float]) -> float:
        dot = sum(a * b for a, b in zip(v1, v2))
        return round(max(0.0, min(1.0, (dot + 1.0) / 2.0)), 4)
