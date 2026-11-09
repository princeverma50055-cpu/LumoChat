from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FORBIDDEN_MARKERS = (
    "pollinations.ai",
    "dGV4dC5wb2xsaW5hdGlvbnMuYWk",
    "aHR0cHM6Ly90ZXh0LnBvbGxpbmF0aW9ucy5haQ",
    "api.openai.com",
    "openrouter.ai",
    "api.groq.com",
    "generativelanguage.googleapis.com",
    "api.anthropic.com",
    "buildPythonCode(",
    "generateOfflineIntelligentReply(",
)

def test_no_external_ai_hosts_or_fake_generators():
    for rel in (
        "apps/web/src/app/api/lumo/route.ts",
        "apps/web/src/hooks/useLumoChat.ts",
        "frontend/src/hooks/useLumoChat.ts",
        "backend/app/services/chat_service.py",
    ):
        txt = (REPO / rel).read_text(encoding="utf-8")
        for marker in FORBIDDEN_MARKERS:
            assert marker not in txt, f"Forbidden marker '{marker}' found in {rel}"

def test_chat_service_wires_guardrails_and_cognitive_pipeline():
    txt = (REPO / "backend/app/services/chat_service.py").read_text(encoding="utf-8")
    assert "ai_guardrails.validate_input" in txt and "cognitive_pipeline.pre_inference_plan" in txt

def test_production_secret_guard():
    jwt_txt = (REPO / "app/core/security/jwt.py").read_text(encoding="utf-8")
    assert 'os.getenv("ENVIRONMENT")' in jwt_txt and "len(secret) < 32" in jwt_txt
