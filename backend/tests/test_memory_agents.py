import pytest

from app.agents.react_engine import LumoReActEngine, SafeMathEvaluator
from app.services.memory_agents_service import LumoMemoryService

def test_safe_math_evaluator_ast():
    assert float(SafeMathEvaluator.evaluate("(12 * 8) + 4")) == 100.0
    assert float(SafeMathEvaluator.evaluate("2 ** 10")) == 1024.0

    with pytest.raises(Exception):
        SafeMathEvaluator.evaluate("__import__('os').system('ls')")

def test_react_step_parser():
    raw_action = (
        "Thought: I need to calculate 256 * 16 first.\n"
        "Action: calculator\n"
        "Action Input: 256 * 16"
    )
    thought, action, action_input, final_ans = LumoReActEngine.parse_llm_step(raw_action)
    assert "calculate 256 * 16" in thought
    assert action == "calculator"
    assert action_input == "256 * 16"
    assert final_ans is None

    raw_final = (
        "Thought: I have verified the result.\n"
        "Final Answer: 256 multiplied by 16 is 4096."
    )
    thought2, action2, action_input2, final_ans2 = LumoReActEngine.parse_llm_step(raw_final)
    assert action2 is None
    assert final_ans2 == "256 multiplied by 16 is 4096."

def test_conversational_memory_fact_extractor():
    msg = "Hi LUMO, my name is Prince Verma and my stack is Next.js, FastAPI, and Docker. Please remember that I prefer dark mode."
    facts = LumoMemoryService.extract_candidate_facts(msg)
    assert len(facts) >= 2
    assert any("Prince Verma" in f for f in facts)
    assert any("dark mode" in f for f in facts)

@pytest.mark.asyncio
async def test_react_agent_multi_step_execution():
    class MockStepOrchestrator:
        def __init__(self):
            self.calls = 0

        async def generate_complete(self, req):
            self.calls += 1
            if self.calls == 1:
                return (
                    "Thought: Compute 15 * 15 using calculator.\n"
                    "Action: calculator\n"
                    "Action Input: 15 * 15",
                    None,
                )
            return (
                "Thought: The calculator returned 225.0.\n"
                "Final Answer: The square of 15 is 225.",
                None,
            )

    engine = LumoReActEngine(orchestrator=MockStepOrchestrator())  # type: ignore[arg-type]
    traces, final_output = await engine.execute_agent_loop(
        goal="What is 15 squared?",
        system_instructions="Use calculator tool.",
        model_slug="lumo-7b-instruct",
        enabled_tools=["calculator"],
        max_iterations=4,
    )
    assert len(traces) == 2
    assert traces[0].action == "calculator"
    assert traces[0].observation == "225.0"
    assert final_output == "The square of 15 is 225."
