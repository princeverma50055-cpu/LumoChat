# LUMO CHAT — ARCHITECTURE & DEPENDENCY MAP

## 1. High-Level Request & Inference Dataflow

```text
[Next.js Web UI (apps/web + frontend Studios)] / [Developer API Client (lumo_live_*)]
       │
       ▼
[API Gateway & Middleware (backend/app/main.py)]
  ├── CORS, Security Headers, Tenant & Rate Limiters
  ├── Auth Verification (services/api/app/security/dependencies.py & API Key SHA-256 Hash Validator)
       │
       ▼
[AI Security Ingress Guardrails (services/ai-security/)]
  ├── prompt_injection_detector.py
  ├── jailbreak_detector.py
  ├── pii_detector.py & privacy_filter.py
  └── model_abuse_detector.py
       │
       ▼
[Conversation & Context Manager (backend/app/services/chat_service.py)]
  ├── Memory Intelligence (services/ai-core/memory/ + memory_privacy.py consent check)
  ├── Personalization Engine (services/personalization/ + personalization_privacy.py)
  └── Knowledge Engine & Hybrid RAG (services/knowledge-engine/ + backend/app/rag/ + search/engine.py)
       │
       ▼
[AI Orchestrator & Cognitive Brain (backend/app/ai/orchestrator.py <-> services/ai-core/brain/)]
  ├── brain_engine.py & cognitive_architecture.py
  ├── contextual_reasoner.py, logical_reasoner.py, deep_reasoning.py
  ├── planning_engine.py & Autonomous Agents (services/agent-intelligence/ + human_approval.py)
  └── Model Router & Context Optimizer (services/ai-research/optimization/model_router.py)
       │
       ▼
[Self-Hosted Inference Engine (backend/app/ai/client.py)]
  ├── Primary: llama.cpp server (OpenAI-compatible local HTTP/SSE or llama-cpp-python bindings)
  ├── Production GPU: vLLM server (Self-hosted local cluster)
  ├── Optional Local Dev: Ollama local runtime
  └── Strict Fail-Safe: Returns MODEL_NOT_CONFIGURED or AI_SERVICE_UNAVAILABLE (Never external APIs, never fake text)
       │
       ▼
[Post-Generation Verification & Output Guardrails]
  ├── Brain Verification: answer_verifier.py, self_reflection.py, confidence_estimator.py, uncertainty_detector.py
  ├── Factuality & Contradiction Check: fact_verifier.py, contradiction_detector.py
  ├── Security Egress: output_guardrails.py, hallucination_detector.py, toxic_content_filter.py, data_leakage_detector.py
  └── AI Observability: latency_tracker.py, token_analytics.py, inference_tracing.py
