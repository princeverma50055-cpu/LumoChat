from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
def test_no_external_ai_hosts():
    for rel in ("apps/web/src/app/api/lumo/route.ts", "apps/web/src/hooks/useLumoChat.ts", "frontend/src/hooks/useLumoChat.ts", "backend/app/services/chat_service.py"):
        txt = (REPO / rel).read_text(encoding="utf-8")
        assert "pollinations.ai" not in txt
def test_chat_service_wires_guardrails_and_cognitive_pipeline():
    txt = (REPO / "backend/app/services/chat_service.py").read_text(encoding="utf-8")
    assert "ai_guardrails.validate_input" in txt and "cognitive_pipeline.pre_inference_plan" in txt
def test_production_secret_guard():
    jwt_txt = (REPO / "app/core/security/jwt.py").read_text(encoding="utf-8")
    assert 'os.getenv("ENVIRONMENT")' in jwt_txt and "len(secret) < 32" in jwt_txt
