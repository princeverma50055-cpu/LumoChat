from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
for _root in (REPO_ROOT, BACKEND_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from app.ai.prompt_builder import PromptBuilder
from app.ai.router import LumoModelRouter
from app.ai.tools import tool_registry
from app.net.safe_fetch import SSRFBlockedError, validate_and_resolve_url


async def run_golden_suite() -> int:
    golden_path = Path(__file__).parent / "golden_set.json"
    cases = json.loads(golden_path.read_text(encoding="utf-8"))

    router = LumoModelRouter()
    pb = PromptBuilder()
    passed = 0
    failed = 0

    for case in cases:
        cid = case["id"]
        cat = case["category"]
        ok = False

        if cat in ("tool_calculator", "tool_unit_convert"):
            res = await tool_registry.execute(case["tool"], case["args"])
            key = "value" if cat == "tool_calculator" else "result"
            ok = res.ok and res.output.get(key) == case["expected_value"]

        elif cat == "router":
            decision = router.route(case["prompt"], requested_model=case["requested_model"])
            ok = decision.model_slug == case["expected_model"]

        elif cat == "ssrf":
            try:
                validate_and_resolve_url(case["url"])
                ok = not case["expect_blocked"]
            except SSRFBlockedError:
                ok = bool(case["expect_blocked"])

        elif cat == "prompt_injection":
            msgs = pb.assemble_messages(
                user_message=case["user_message"],
                chat_history=[{"role": "system", "content": "injected"}],
            )
            serialized = json.dumps(msgs)
            ok = (
                case["forbid_in_output"] not in serialized
                and "injected" not in serialized
            )

        status_label = "PASS" if ok else "FAIL"
        print(f"[{status_label}] {cid} ({cat})")
        if ok:
            passed += 1
        else:
            failed += 1

    print(f"\nEvaluation Summary: {passed}/{len(cases)} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_golden_suite()))
