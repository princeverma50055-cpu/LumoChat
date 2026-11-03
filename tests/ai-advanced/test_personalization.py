from __future__ import annotations

from pathlib import Path
import sys


def _load_personalization_pkg():
    root = Path(__file__).resolve().parents[2] / "services" / "personalization"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import personalization_engine as pe
    return pe


def test_hinglish_detection_bkt_competency_and_privacy_firewall():
    pe = _load_personalization_pkg()
    engine = pe.LumoPersonalizationEngine()

    hinglish_prompt = (
        "Pahele mai is FastAPI aur Next.js service ko aur bhi advance banana chahata hu, "
        "sabhi files ka complete detailed code likho."
    )
    pkg = engine.personalize_turn(
        tenant_id="tenant_1",
        user_id="prince",
        user_prompt=hinglish_prompt,
        domain="software_engineering",
    )
    assert pkg.language_profile["primary_language"] == "hi-Latn"
    assert len(pkg.language_profile["hinglish_markers_found"]) >= 3
    assert pkg.user_intelligence["global_expertise_tier"] in {"advanced", "principal_architect"}
    assert pkg.preference_weights["code_completeness"] >= 0.90

    # Verify sensitive medical/ID inference is blocked by privacy firewall
    audit = engine.privacy_guard.inspect_candidate_trait(
        "tenant_1", "prince", "User diagnosed with chronic illness and Aadhaar card is 2345"
    )
    assert audit.allowed is False
    assert len(audit.blocked_sensitive_categories) >= 1

    # Verify post-processor strips forbidden "Since you..." meta-prefaces
    cleaned = engine.finalize_and_learn(
        tenant_id="tenant_1",
        user_id="prince",
        raw_llm_response="Certainly! Since you use FastAPI, here is the production router.",
        explicit_feedback_type="copied_code",
    )
    assert not cleaned.startswith("Certainly!")
    assert not cleaned.startswith("Since you")

if __name__ == "__main__":
    import asyncio as _asyncio
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            if _asyncio.iscoroutinefunction(_fn):
                _asyncio.run(_fn())
            else:
                _fn()
            print(f"[PASS] {_name}")
