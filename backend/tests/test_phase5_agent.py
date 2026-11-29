from __future__ import annotations

import pytest

from backend.app.ai.router import LumoModelRouter
from backend.app.ai.tools import tool_registry


def test_router_respects_explicit_model_and_routes_auto() -> None:
    router = LumoModelRouter()

    explicit = router.route("hi", requested_model="lumo-argon-ultra")
    assert explicit.model_slug == "lumo-argon-ultra"
    assert explicit.reason == "explicit_user_selection"

    quick = router.route("hello", requested_model="auto")
    assert quick.model_slug == "lumo-lite"

    deep = router.route("Design a distributed security architecture and benchmark trade-offs", requested_model="auto")
    assert deep.model_slug == "lumo-pro-ultra"


@pytest.mark.asyncio
async def test_builtin_calculator_and_unit_convert_tools() -> None:
    calc = await tool_registry.execute("calculator", {"expression": "25% of 1400"})
    assert calc.ok is True
    assert calc.output["value"] == 350

    conv = await tool_registry.execute(
        "unit_convert", {"value": 100, "from_unit": "c", "to_unit": "f"}
    )
    assert conv.ok is True
    assert conv.output["result"] == 212.0


@pytest.mark.asyncio
async def test_code_exec_requires_explicit_approval() -> None:
    res = await tool_registry.execute(
        "code_exec",
        {"language": "python", "source_code": "print(1)"},
        approved_tools=set(),
    )
    assert res.ok is False
    assert "APPROVAL_REQUIRED" in (res.error or "")
