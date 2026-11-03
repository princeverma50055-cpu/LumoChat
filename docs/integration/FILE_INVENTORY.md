# LUMO CHAT — COMPLETE 322-FILE INVENTORY & CLASSIFICATION

Every file in the repository has been inspected and assigned an integration classification:
- `EXISTING_AND_WORKING`
- `EXISTING_BUT_INCOMPLETE`
- `NOT_CONNECTED`
- `DUPLICATE`
- `MISSING_DEPENDENCY`
- `NEEDS_TESTING`
- `BLOCKED_BY_INFRASTRUCTURE`

## 1. Root Configuration, Documentation & Verification Scripts (35 Files)
| Path | Classification | Role |
| :--- | :--- | :--- |
| `.editorconfig`, `.gitignore`, `LICENSE` | `EXISTING_AND_WORKING` | Repository standards and license |
| `.env.example` | `EXISTING_BUT_INCOMPLETE` | Needs explicit self-hosted `LLAMA_CPP_URL`, `VLLM_URL`, `OLLAMA_URL`, and `SEARCH_PROVIDER_URL` variables |
| `.github/workflows/ci.yml`, `lumo-ci-cd.yml` | `EXISTING_AND_WORKING` | GitHub Actions CI/CD pipelines |
| `ARCHITECTURE.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `DECISIONS.md`, `FILE_INVENTORY.md`, `IMPLEMENTATION_CHECKLIST.md`, `PROJECT_STATUS.md`, `README.md`, `SECURITY.md`, `docs/PROGRESS.md` | `EXISTING_AND_WORKING` | Baseline project documentation |
| `package.json`, `tsconfig.base.json` | `EXISTING_AND_WORKING` | Monorepo TypeScript workspace config |
| `docker-compose.yml`, `docker-compose.prod.yml` | `EXISTING_BUT_INCOMPLETE` | Needs unified backend + self-hosted inference service definitions |
| `scripts/setup/validate_env.py`, `scripts/health/check_foundation.py`, `scripts/health/check_phase1.py`, `scripts/health/check_phase2.py`, `check_phase3.py` .. `check_phase14.py` (17 files) | `EXISTING_AND_WORKING` | Phase verification scripts |

## 2. Layer 1: Legacy Root Prototype `app/` (10 Files)
| Path | Classification | Role |
| :--- | :--- | :--- |
| `app/api/dependencies/auth.py`, `app/api/routers/auth.py`, `app/api/routers/system.py`, `app/core/middleware/tenant.py`, `app/core/security/jwt.py`, `app/core/security/passwords.py`, `app/db/seed.py`, `app/repositories/base.py`, `app/repositories/entities.py`, `app/schemas/auth.py` | `DUPLICATE` | Preserved intact (Rule 1); superseded by `services/api/app/` and `backend/app/` |

## 3. Layer 2: Core SQLAlchemy/Alembic API `services/api/` (37 Files)
| Path | Classification | Role |
| :--- | :--- | :--- |
| `services/api/Dockerfile`, `alembic.ini`, `pytest.ini`, `requirements.txt` | `EXISTING_AND_WORKING` | Service container and migration config |
| `services/api/alembic/env.py`, `script.py.mako`, `versions/20261101_0001_initial_lumo_32_tables.py` | `EXISTING_AND_WORKING` | 32-table PostgreSQL schema migration |
| `services/api/app/models/{__init__,user,conversation,library_and_memory,model_registry,agents,developer_api,billing,operations}.py` (9 files) | `EXISTING_AND_WORKING` | Canonical SQLAlchemy 2.0 ORM models |
| `services/api/app/db/{__init__,base,session,types}.py` | `EXISTING_AND_WORKING` | Async/Sync SQLAlchemy engine and session management |
| `services/api/app/security/{__init__,dependencies,passwords,tokens}.py` | `EXISTING_AND_WORKING` | Argon2id hashing, JWT issuing/verification, RBAC dependencies |
| `services/api/app/api/v1/{__init__,auth,users,health}.py` | `EXISTING_AND_WORKING` | Auth, user profile, and DB health routers |
| `services/api/app/services/{__init__,auth_service,email_service}.py`, `repositories/user_repository.py`, `schemas/auth.py`, `core/config.py`, `middleware/rate_limit.py`, `main.py` | `EXISTING_AND_WORKING` | Core auth/user business logic |
| `services/api/tests/{__init__,conftest,test_auth_and_users}.py` | `EXISTING_AND_WORKING` | Auth & user integration tests |

## 4. Layer 3: Feature Backend `backend/` (61 Files)
| Path | Classification | Role |
| :--- | :--- | :--- |
| `backend/Dockerfile.prod`, `backend/sql/master_schema.sql` | `EXISTING_AND_WORKING` | Production container & SQL schema |
| `backend/app/main.py` | `EXISTING_BUT_INCOMPLETE` | Primary FastAPI app; updated in Stage 2 to mount `services/api` auth and load all 117 advanced AI modules |
| `backend/app/ai/{client,orchestrator,prompt_builder,registry,telemetry}.py` | `EXISTING_BUT_INCOMPLETE` | AI orchestration & inference client; must eliminate synthetic fallbacks and wire to self-hosted inference + Brain/Security/Observability |
| `backend/app/agents/react_engine.py`, `backend/app/code/sandbox.py`, `backend/app/search/engine.py`, `backend/app/rag/{chunker,embedder,parser}.py`, `backend/app/research/{architecture,evaluator,trainer}.py` | `EXISTING_BUT_INCOMPLETE` | Core engines to be connected with `services/*` advanced modules |
| `backend/app/api/dependencies/quota.py`, `backend/app/core/security/rate_limiter.py`, `backend/app/db/seed.py` | `EXISTING_AND_WORKING` | Quota enforcement, rate limiting, and seeding |
| `backend/app/api/routers/{admin,ai,billing,chat,developer,external_v1,library,memory_agents,research,search_code,vision_voice}.py` (11 files) | `EXISTING_BUT_INCOMPLETE` | Feature API endpoints; need real module wiring & complete `/v1/*` Developer API endpoints |
| `backend/app/services/{admin,billing,chat,memory_agents,rag,search_code,vision_voice}_service.py` (7 files) | `EXISTING_BUT_INCOMPLETE` | Domain services; must delegate to the 117 advanced AI modules |
| `backend/app/repositories/{admin,api_key,billing_ops,chat,memory_agents,rag,search_code,vision_voice}_repo.py` (8 files) | `EXISTING_AND_WORKING` | Persistence repositories |
| `backend/app/schemas/{admin,ai,billing,chat,dev_api,memory_agents,rag,research,search_code,vision_voice}.py` (10 files) | `EXISTING_AND_WORKING` | Pydantic v2 schemas |
| `backend/tests/test_{admin_ops,ai_engine,billing,deployment,dev_api,lumo_chat,lumo_rag,lumo_research,memory_agents,search_code,vision_voice}.py` (11 files) | `EXISTING_AND_WORKING` | Feature backend test suites |

## 5. Layer 4: Advanced AI Modules `services/*` & `tests/ai-advanced/` (131 Files)
- `services/ai-core/brain/*.py` (13 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/ai-core/memory/*.py` (12 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/knowledge-engine/*.py` (12 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/agent-intelligence/*.py` (12 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/ai-security/*.py` (12 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/multimodal/*.py` (12 files): `NOT_CONNECTED` / `BLOCKED_BY_INFRASTRUCTURE` -> Bridged via `service_loader.py`
- `services/ai-research/optimization/*.py` (12 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/ai-research/training/*.py` (12 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/ai-evaluation/*.py` (12 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/ai-observability/*.py` (11 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `services/personalization/*.py` (9 files): `NOT_CONNECTED` -> Bridged via `service_loader.py`
- `tests/ai-advanced/test_*.py` (12 files) + `tests/test_auth_rbac.py`, `tests/test_db_foundation.py` (2 files): `EXISTING_AND_WORKING`

## 6. Frontend, Packages, Research & Infra (93 Files)
- `apps/web/**` (33 files): `EXISTING_BUT_INCOMPLETE` (Next.js App Router shell; needs integration with `frontend/src/components/*`)
- `frontend/**` (15 files): `NOT_CONNECTED` (9 Studio TSX workspaces + `useLumoChat.ts` + PWA/Capacitor)
- `packages/{api-client,design-tokens,types,ui}/**` (31 files): `EXISTING_AND_WORKING`
- `research/*.md` (10 files): `EXISTING_AND_WORKING`
- `deploy/nginx/lumo.conf`, `infra/docker/postgres/init-db.sql`, `sql/master_schema.sql` (4 files): `EXISTING_AND_WORKING`
