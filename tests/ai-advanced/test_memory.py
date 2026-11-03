from __future__ import annotations

from pathlib import Path
import sys
import time


def _load_memory_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "ai-core"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import memory.memory_brain as mb
    import memory.memory_decay as md
    import memory.memory_privacy as mp
    return mb, md, mp


def test_ebbinghaus_and_act_r_spaced_repetition():
    _, md, _ = _load_memory_pkg()
    decay = md.MemoryDecayEngine()
    now = time.time()

    state = md.MemoryLifecycleState(
        memory_id="mem_1",
        created_at_ts=now - 7200,
        last_accessed_ts=now - 3600,
        access_timestamps=[now - 7200, now - 3600],
        importance_score=0.80,
    )
    initial_eval = decay.evaluate_vitality(state, current_ts=now)
    initial_half_life = state.stability_half_life_sec

    decay.reinforce_on_access(state, importance_boost=0.05, current_ts=now + 60)
    assert state.access_count == 2
    assert state.stability_half_life_sec > initial_half_life
    post_eval = decay.evaluate_vitality(state, current_ts=now + 60)
    assert post_eval.combined_vitality >= initial_eval.combined_vitality


def test_memory_privacy_firewall_redacts_secrets_and_pan():
    _, _, mp = _load_memory_pkg()
    guard = mp.MemoryPrivacyGuard()

    raw = (
        "My secret key is lumo_sk_9f8e7d6c5b4a3f2e1d0c9b8a and PAN is ABCDE1234F "
        "and password=MySuperSecret123"
    )
    sanitized = guard.sanitize_for_storage(raw, tenant_id="t1", user_id="u1")
    assert sanitized.contains_redactions is True
    assert "lumo_sk_" not in sanitized.clean_text
    assert "ABCDE1234F" not in sanitized.clean_text
    assert "MySuperSecret123" not in sanitized.clean_text
    assert "[REDACTED_API_KEY]" in sanitized.clean_text
    assert "[REDACTED_PAN_ID]" in sanitized.clean_text


def test_memory_brain_conflict_resolution_ppr_and_erasure():
    mb, _, _ = _load_memory_pkg()
    brain = mb.LumoMemoryBrain()

    # Turn 1: User states primary stack
    res1 = brain.ingest_interaction_turn(
        tenant_id="tenant_x",
        user_id="prince",
        session_id="sess_01",
        user_message="My name is Prince Verma and my domain is projectxhub.in.",
        assistant_response="Noted your domain projectxhub.in.",
        detected_entities=["Prince Verma", "projectxhub.in", "FastAPI"],
    )
    assert res1.extracted_semantic_facts >= 2

    # Turn 2: Update single-valued functional predicate (domain change triggers conflict resolution)
    res2 = brain.ingest_interaction_turn(
        tenant_id="tenant_x",
        user_id="prince",
        session_id="sess_01",
        user_message="My domain is lumo.projectxhub.in and I prefer dark mode.",
        assistant_response="Updated domain and theme preference.",
        detected_entities=["lumo.projectxhub.in", "Next.js"],
    )
    assert res2.conflicts_resolved >= 1

    recalled = brain.recall_for_query(
        tenant_id="tenant_x",
        user_id="prince",
        session_id="sess_01",
        query="What is my domain and preferred stack?",
        top_k=5,
    )
    assert "lumo.projectxhub.in" in recalled["compiled_memory_prompt"]

    # Right-to-erasure must purge all memories and block subsequent access
    erasure = brain.erase_all_user_memories("tenant_x", "prince")
    assert erasure["status"] == "erased"

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
