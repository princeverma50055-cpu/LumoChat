import ast
import logging
import operator
import re
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple
from uuid import UUID

from app.ai.orchestrator import AIOrchestrator, ai_orchestrator
from app.code.sandbox import IsolatedCodeSandboxRunner, sandbox_runner
from app.schemas.ai import InferenceGenerateRequest
from app.schemas.memory_agents import ReActStepTrace
from app.search.engine import LumoSearchEngine, lumo_search_engine

logger = logging.getLogger("lumo.agents.react_engine")

ToolHandler = Callable[[str], Coroutine[Any, Any, str]]

class SafeMathEvaluator:
    """Evaluates arithmetic expressions safely using Python AST without eval()."""
    ALLOWED_OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    @classmethod
    def evaluate(cls, expression: str) -> str:
        node = ast.parse(expression.strip(), mode="eval").body
        return str(cls._eval_node(node))

    @classmethod
    def _eval_node(cls, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in cls.ALLOWED_OPS:
            left = cls._eval_node(node.left)
            right = cls._eval_node(node.right)
            return float(cls.ALLOWED_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in cls.ALLOWED_OPS:
            return float(cls.ALLOWED_OPS[type(node.op)](cls._eval_node(node.operand)))
        raise ValueError(f"Unsupported arithmetic syntax: {ast.dump(node)}")

OFFICIAL_AGENT_PROFILES: Dict[str, Dict[str, Any]] = {
    "research-agent": {
        "name": "Research Agent",
        "model_slug": "lumo-pro-ultra",
        "tools": ["web_search", "library_rag", "memory_recall"],
        "system_instructions": "Synthesize multi-source research with verified inline citations.",
    },
    "coding-agent": {
        "name": "Coding Agent",
        "model_slug": "lumo-pro-ultra",
        "tools": ["python_sandbox", "calculator", "library_rag"],
        "system_instructions": "Write, verify, and debug production-grade code in the isolated sandbox.",
    },
    "document-analyst": {
        "name": "Document Analyst",
        "model_slug": "lumo-pro",
        "tools": ["library_rag", "calculator"],
        "system_instructions": "Extract structured facts, tables, and summaries from uploaded documents.",
    },
    "planner-agent": {
        "name": "Planner Agent",
        "model_slug": "lumo-argon-ultra",
        "tools": ["calculator", "memory_recall", "library_rag"],
        "system_instructions": "Decompose complex projects into verifiable milestones and architecture plans.",
    },
    "web-research-agent": {
        "name": "Web Research Agent",
        "model_slug": "lumo-pro",
        "tools": ["web_search"],
        "system_instructions": "Fetch live web pages, verify facts, and cite canonical URLs.",
    },
}


class LumoReActEngine:
    SENSITIVE_ACTION_PATTERNS = [
        re.compile(r"\b(?:rm\s+-rf|mkfs|dd\s+if=|shutdown|reboot|chmod\s+777|chown\s+root)\b", re.IGNORECASE),
        re.compile(r"\b(?:DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE|DELETE\s+FROM\s+\w+\s*;)\b", re.IGNORECASE),
        re.compile(r"(?:/etc/shadow|/etc/passwd|\.env\b|AWS_SECRET_ACCESS_KEY|PRIVATE_KEY)", re.IGNORECASE),
    ]

    @classmethod
    def requires_human_approval(cls, action: str, action_input: str) -> bool:
        combined = f"{action or ''} {action_input or ''}"
        return any(pat.search(combined) for pat in cls.SENSITIVE_ACTION_PATTERNS)

    ACTION_PATTERN = re.compile(
        r"Thought:\s*(?P<thought>.*?)\s*Action:\s*(?P<action>[a-zA-Z0-9_]+)\s*Action Input:\s*(?P<input>.*)",
        re.DOTALL | re.IGNORECASE,
    )
    FINAL_PATTERN = re.compile(
        r"(?:Thought:\s*(?P<thought>.*?)\s*)?Final Answer:\s*(?P<final>.*)",
        re.DOTALL | re.IGNORECASE,
    )

    def __init__(
        self,
        orchestrator: AIOrchestrator = ai_orchestrator,
        search_engine: LumoSearchEngine = lumo_search_engine,
        code_runner: IsolatedCodeSandboxRunner = sandbox_runner,
    ):
        self.orchestrator = orchestrator
        self.search_engine = search_engine
        self.code_runner = code_runner

    def build_default_tool_map(
        self,
        rag_callback: Optional[ToolHandler] = None,
        memory_callback: Optional[ToolHandler] = None,
    ) -> Dict[str, ToolHandler]:
        async def run_web_search(query: str) -> str:
            hits = await self.search_engine.search_and_extract(query.strip(), max_results=3, scrape_top_n=1)
            return "\n".join(f"[{h.index}] {h.title} ({h.url}): {h.snippet}" for h in hits)

        async def run_python_sandbox(code: str) -> str:
            cleaned = code.strip().strip("`")
            if cleaned.startswith("python\n"):
                cleaned = cleaned[7:]
            res = await self.code_runner.execute("python", cleaned, timeout_seconds=4.0)
            return res.stdout.strip() if res.exit_code == 0 else f"Error: {res.stderr.strip()}"

        async def run_calculator(expr: str) -> str:
            try:
                return SafeMathEvaluator.evaluate(expr)
            except Exception as exc:
                return f"Calculator error: {exc}"

        async def default_rag(query: str) -> str:
            if rag_callback:
                return await rag_callback(query)
            return "No LUMO Library documents linked to this agent run."

        async def default_memory(query: str) -> str:
            if memory_callback:
                return await memory_callback(query)
            return "No matching user memories found."

        return {
            "web_search": run_web_search,
            "python_sandbox": run_python_sandbox,
            "calculator": run_calculator,
            "library_rag": default_rag,
            "memory_recall": default_memory,
        }

    @classmethod
    def parse_llm_step(cls, raw_output: str) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
        """Returns (thought, action, action_input, final_answer)."""
        cleaned = raw_output.strip()

        action_match = cls.ACTION_PATTERN.search(cleaned)
        if action_match and "Final Answer:" not in cleaned.split("Action Input:")[0]:
            thought = action_match.group("thought").strip()
            action = action_match.group("action").strip().lower()
            action_input = action_match.group("input").strip()
            return thought, action, action_input, None

        final_match = cls.FINAL_PATTERN.search(cleaned)
        if final_match:
            thought = (final_match.group("thought") or "Synthesizing final response.").strip()
            final_ans = final_match.group("final").strip()
            return thought, None, None, final_ans

        return "Completed reasoning step.", None, None, cleaned

    async def execute_agent_loop(
        self,
        goal: str,
        system_instructions: str,
        model_slug: str,
        enabled_tools: List[str],
        max_iterations: int = 4,
        rag_callback: Optional[ToolHandler] = None,
        memory_callback: Optional[ToolHandler] = None,
    ) -> Tuple[List[ReActStepTrace], str]:
        tool_map = self.build_default_tool_map(rag_callback=rag_callback, memory_callback=memory_callback)
        allowed_set = set(enabled_tools) if enabled_tools else set(tool_map.keys())

        react_system_prompt = (
            f"{system_instructions}\n\n"
            f"Available Tools: {', '.join(sorted(allowed_set))}\n"
            "When you need a tool, respond strictly in this format:\n"
            "Thought: <your reasoning>\n"
            "Action: <tool_name>\n"
            "Action Input: <input string>\n\n"
            "When you have the final answer, respond with:\n"
            "Thought: <final verification>\n"
            "Final Answer: <complete response>"
        )

        scratchpad = f"User Goal: {goal}\n"
        traces: List[ReActStepTrace] = []
        final_output = ""

        for step_idx in range(1, max_iterations + 1):
            step_start = time.perf_counter()
            try:
                llm_text, _ = await self.orchestrator.generate_complete(
                    InferenceGenerateRequest(
                        model_slug=model_slug,
                        prompt=scratchpad,
                        system_prompt=react_system_prompt,
                        temperature=0.2,
                        max_tokens=1024,
                        stream=False,
                    )
                )
            except Exception as exc:
                logger.warning(f"Agent LLM call failed on step {step_idx} ({exc}).")
                llm_text = (
                    f"Thought: Self-hosted inference backend is unavailable ({exc}).\n"
                    f"Final Answer: [MODEL NOT CONFIGURED] Agent cannot complete multi-step reasoning for '{goal}' because no self-hosted inference server is reachable."
                )

            thought, action, action_input, final_ans = self.parse_llm_step(llm_text)

            if final_ans is not None or action is None:
                elapsed_ms = int((time.perf_counter() - step_start) * 1000)
                final_output = final_ans or llm_text
                traces.append(
                    ReActStepTrace(
                        step_number=step_idx,
                        thought=thought,
                        final_answer=final_output,
                        latency_ms=elapsed_ms,
                    )
                )
                break

            # Execute requested tool if permitted
            if action not in allowed_set or action not in tool_map:
                observation = f"Tool '{action}' is not enabled for this agent. Allowed: {sorted(allowed_set)}"
            elif self.requires_human_approval(action, action_input or ""):
                observation = f"[HUMAN APPROVAL REQUIRED] Blocked sensitive or destructive operation in tool '{action}'."
            else:
                try:
                    observation = await tool_map[action](action_input or "")
                except Exception as tool_exc:
                    observation = f"Tool execution error: {tool_exc}"

            elapsed_ms = int((time.perf_counter() - step_start) * 1000)
            traces.append(
                ReActStepTrace(
                    step_number=step_idx,
                    thought=thought,
                    action=action,
                    action_input=action_input,
                    observation=observation,
                    latency_ms=elapsed_ms,
                )
            )
            scratchpad += (
                f"\nThought: {thought}\nAction: {action}\n"
                f"Action Input: {action_input}\nObservation: {observation}\n"
            )

        if not final_output and traces:
            final_output = traces[-1].observation or f"Reached max iterations ({max_iterations}) for goal: {goal}"

        return traces, final_output

lumo_react_engine = LumoReActEngine()
