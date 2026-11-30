from __future__ import annotations

import pytest

from backend.app.ai.client import ai_client
from backend.app.ai.data_analyst import (
    DataAnalystEngine,
    execute_safe_python_analysis,
    validate_safe_python_ast,
)


def test_data_analyst_sample_profile_and_clean() -> None:
    eng = DataAnalystEngine()
    ds = eng.ingest_dataset(
        user_id="u1",
        name="sales.csv",
        source_format="csv",
        content="region,rev\nNorth,100\nNorth,100\nSouth,\nWest,250\n",
    )
    assert ds.profile["row_count"] == 4
    assert ds.profile["duplicate_rows"] == 1
    assert ds.profile["missing_cells"] == 1

    cleaned = eng.clean_dataset(ds.id, ["drop_duplicates", "fill_median"])
    assert cleaned.profile["row_count"] == 3
    assert cleaned.profile["missing_cells"] == 0


def test_python_sandbox_blocks_escapes_and_emits_charts() -> None:
    for evil in (
        "import os",
        "open('/etc/passwd').read()",
        "x = ().__class__.__bases__",
        "while True: pass",
    ):
        with pytest.raises(ValueError):
            validate_safe_python_ast(evil)

    rows = [{"region": "North", "rev": 100}, {"region": "South", "rev": 300}]
    res = execute_safe_python_analysis(
        'emit_chart("Rev", "bar", [r["region"] for r in rows], [r["rev"] for r in rows])\nresult = sum(r["rev"] for r in rows)',
        ["region", "rev"],
        rows,
    )
    assert res["status"] == "SUCCESS"
    assert res["result"] == 400
    assert len(res["charts"]) == 1


@pytest.mark.asyncio
async def test_data_analyst_ask_honest_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ai_client, "is_configured", lambda: False)
    eng = DataAnalystEngine()
    ds = eng.load_sample_dataset("u1")
    events = []
    async for evt in eng.ask_dataset_stream(ds.id, "Best performing channel?"):
        events.append(evt)
    assert events[0]["event"] == "error"
    assert events[0]["data"]["code"] == "MODEL_NOT_CONFIGURED"
