# LUMO — Master System Architecture

**Product:** LUMO (`LUMO CHAT`, `LUMO SEARCH`, `LUMO CODE`, `LUMO VISION`, `LUMO VOICE`, `LUMO STUDIO`, `LUMO MEMORY`, `LUMO AGENTS`, `LUMO LIBRARY`, `LUMO API`)  
**Parent Organization:** ProjectX Hub (`https://projectxhub.in`)  
**Founder & Owner:** Prince Verma  

---

## 1. High-Level Topology

```text
                        +---------------------------------------+
                        |       Clients (Browser / Mobile)      |
                        |  Web | Admin | Developer | Capacitor  |
                        +-------------------+-------------------+
                                            | HTTPS / WSS / SSE
                                            v
                        +---------------------------------------+
                        |         Nginx Reverse Proxy           |
                        |  TLS Termination, Rate Limit, Unbuf   |
                        +---------+-------------------+---------+
                                  |                   |
          +-----------------------+                   +-----------------------+
          v                                                                   v
+--------------------+                                              +--------------------+
| Next.js Frontends  |                                              |  FastAPI Core API  |
| - apps/web         |                                              |   (services/api)   |
| - apps/admin       |                                              | - Auth (Argon2id)  |
| - apps/developer   |                                              | - RBAC & Sessions  |
+--------------------+                                              | - /v1/* Public API |
                                                                    | - Billing Webhooks |
                                                                    +---------+----------+
                                                                              |
              +-------------------------------+-------------------------------+-------------------------------+
              |                               |                               |                               |
              v                               v                               v                               v
+---------------------------+   +---------------------------+   +---------------------------+   +---------------------------+
|   PostgreSQL 16 + pgvec   |   |          Redis 7          |   |    AI Orchestrator Svc    |   |   Subsystem Microservices |
| - 32 Normalized Tables    |   | - Rate Limits             |   | (services/ai-orchestrator)|   | - services/search (SearX) |
| - HNSW Vector Indexes     |   | - SSE Cancel Signals      |   | - Model Registry & Health |   | - services/vision (OCR)   |
| - Strict User Isolation   |   | - Worker Job Queues       |   | - Context Window Manager  |   | - services/voice (STT/TTS)|
+---------------------------+   +---------------------------+   +-------------+-------------+   | - services/worker (RAG)   |
                                                                              |                 +---------------------------+
                                                                              v
                                                                +---------------------------+
                                                                | Self-Hosted Model Server  |
                                                                | - llama.cpp (CPU/GPU GGUF)|
                                                                | - Ollama (Local Dev)      |
                                                                | - vLLM (Prod GPU Cluster) |
                                                                +---------------------------+
