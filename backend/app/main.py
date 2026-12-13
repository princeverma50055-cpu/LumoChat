from __future__ import annotations

from contextlib import asynccontextmanager
import importlib.util
import logging
import os
from pathlib import Path
import sys
import time
import uuid
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

# Dual-root sys.path setup works identically in Docker (/srv/backend), Render (rootDir=backend), and monorepo root
BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
SERVICES_API_ROOT = REPO_ROOT / "services" / "api"

for extra_path in (SERVICES_API_ROOT, REPO_ROOT, BACKEND_ROOT):
    if extra_path.exists():
        path_str = str(extra_path)
        if path_str in sys.path:
            sys.path.remove(path_str)
        sys.path.insert(0, path_str)

from app.ai.client import ai_client
from app.ai.scheduler import background_scheduler
from app.core.middleware.tenant import TenantContextMiddleware
from app.core.service_bridge import get_incident_detector, get_safety_evaluator
from app.core.service_loader import service_registry
from app.db.seed import seed_lumo_defaults
from app.db.session import AsyncSessionLocal, engine
from app.models import Base
import app.models.core  # noqa: F401
import app.models.chat  # noqa: F401
import app.models.rag  # noqa: F401
import app.models.ai_agents  # noqa: F401
import app.models.billing_ops  # noqa: F401

from app.api.routers import (
    admin,
    ai,
    auth as rbac_auth_router,
    billing,
    chat,
    developer,
    external_v1,
    library,
    memory_agents,
    research,
    search_code,
    system,
    vision_voice,
)
from app.api.v1 import artifacts as artifacts_v1
from app.api.v1 import branches as branches_v1
from app.api.v1 import browser as browser_v1
from app.api.v1 import chat_pipeline as chat_pipeline_v1
from app.api.v1 import context as context_v1
from app.api.v1 import council as council_v1
from app.api.v1 import data_analyst as data_analyst_v1
from app.api.v1 import eval_arena as eval_arena_v1
from app.api.v1 import files as files_v1
from app.api.v1 import images as images_v1
from app.api.v1 import ledger as ledger_v1
from app.api.v1 import tools_agent as tools_agent_v1
from app.api.v1 import unified_memory as unified_memory_v1
from app.api.v1 import connectors as connectors_v1
from app.api.v1 import neural_voice as neural_voice_v1
from app.api.v1 import ist_scheduler as ist_scheduler_v1
from app.api.v1 import admin_models as admin_models_v1
from app.api.v1 import firewall as firewall_v1
from app.api.v1 import hallucination as hallucination_v1
from app.api.v1 import mcp as mcp_v1
from app.api.v1 import memory as memory_v1
from app.api.v1 import model_hub as model_hub_v1
from app.api.v1 import repo_analyzer as repo_analyzer_v1
from app.api.v1 import research as deep_research_v1
from app.api.v1 import router as hybrid_router_v1
from app.api.v1 import scheduler as scheduler_v1
from app.api.v1 import vision_debug as vision_debug_v1
from app.api.v1 import voice as voice_v1
from app.api.v1 import workflows as workflows_v1
from app.api.v1 import workspaces as workspaces_v1

logger = logging.getLogger("lumo.main")
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


def _load_phase2_router(module_filename: str):
    """Loads a router module from `services/api/app/api/v1/` without shadowing `backend/app`."""
    file_path = SERVICES_API_ROOT / "app" / "api" / "v1" / f"{module_filename}.py"
    if not file_path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(
            f"lumo_phase2_{module_filename}", str(file_path)
        )
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return getattr(mod, "router", None)
    except Exception as exc:
        logger.warning("Deferred loading Phase 2 router %s: %s", module_filename, exc)
        return None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Initializes pgvector extension, verifies schema, runs idempotent seed, and manages pools."""
    logger.info("Starting Unified LUMO Backend (Render + Neon DB)...")
    service_registry.initialize_all()

    if os.getenv("LUMO_AUTO_CREATE_TABLES", "true").lower() == "true":
        try:
            async with engine.begin() as conn:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
                await conn.run_sync(Base.metadata.create_all)
                for _sql in (
                    "ALTER TABLE users ADD COLUMN IF NOT EXISTS status VARCHAR(50) NOT NULL DEFAULT 'ACTIVE';",
                    "ALTER TABLE users ADD COLUMN IF NOT EXISTS email_verified BOOLEAN NOT NULL DEFAULT FALSE;",
                    "ALTER TABLE users ADD COLUMN IF NOT EXISTS email_verified_at TIMESTAMPTZ;",
                    "ALTER TABLE users ADD COLUMN IF NOT EXISTS last_login_at TIMESTAMPTZ;",
                    "ALTER TABLE user_profiles ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();",
                    "ALTER TABLE user_preferences ADD COLUMN IF NOT EXISTS preferred_language VARCHAR(16) NOT NULL DEFAULT 'en';",
                    "ALTER TABLE user_preferences ADD COLUMN IF NOT EXISTS default_model_id VARCHAR(128) DEFAULT 'lumo-pro';",
                    "ALTER TABLE user_preferences ADD COLUMN IF NOT EXISTS search_citations_enabled BOOLEAN NOT NULL DEFAULT TRUE;",
                    "ALTER TABLE user_preferences ADD COLUMN IF NOT EXISTS reduced_motion BOOLEAN NOT NULL DEFAULT FALSE;",
                    "ALTER TABLE user_preferences ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();",
                    "ALTER TABLE verification_tokens ADD COLUMN IF NOT EXISTS purpose VARCHAR(50) NOT NULL DEFAULT 'EMAIL_VERIFICATION';",
                    "ALTER TABLE verification_tokens ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();",
                    "ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS user_agent VARCHAR(512);",
                    "ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();",
                ):
                    try:
                        await conn.execute(text(_sql))
                    except Exception:
                        pass
            logger.info("Verified PostgreSQL pgvector extension and LUMO tables on Neon DB.")
        except Exception as exc:
            logger.warning("Database schema auto-initialization warning: %s", exc)

    if os.getenv("LUMO_AUTO_SEED", "true").lower() == "true":
        try:
            async with AsyncSessionLocal() as session:
                seed_result = await seed_lumo_defaults(session)
                logger.info("Idempotent startup seed complete: %s", seed_result)
        except Exception as exc:
            logger.warning("Startup auto-seed deferred: %s", exc)

    background_scheduler.start()

    yield

    logger.info("Stopping LUMO Background Agent Scheduler...")
    await background_scheduler.stop()

    logger.info("Closing LUMO async inference HTTP pool...")
    await ai_client.shutdown()

    logger.info("Shutting down LUMO database connection pool...")
    await engine.dispose()


def create_lumo_app() -> FastAPI:
    app = FastAPI(
        title="LUMO — Private Self-Hosted AI Platform API",
        description=(
            "Unified Production Backend for LUMO Chat, Multimodal Vision, Neural Voice, "
            "Library (pgvector RAG), Live Search, Code Sandbox, Multi-Tier Memory, "
            "Autonomous Agents, Developer Gateway (/v1/*), Billing, Admin Console, and AI Research."
        ),
        version="1.1.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    raw_origins = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "https://lumochat-theta.vercel.app,https://projectxhub.in,https://www.projectxhub.in,http://localhost:3000,capacitor://localhost",
    )
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_origin_regex=r"https://.*\.vercel\.app",
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-CSRF-Token",
            "X-Requested-With",
            "X-Correlation-ID",
            "X-Razorpay-Signature",
            "traceparent",
        ],
        expose_headers=[
            "X-Correlation-ID",
            "X-Lumo-Request-Id",
            "X-Process-Time-Ms",
            "X-Tenant-Context",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
            "traceparent",
        ],
    )

    app.add_middleware(TenantContextMiddleware)

    @app.middleware("http")
    async def observability_and_timing_middleware(request: Request, call_next):
        correlation_id = request.headers.get("X-Correlation-ID") or str(uuid.uuid4())
        request.state.correlation_id = correlation_id
        start_t = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)
        response.headers["X-Correlation-ID"] = correlation_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "error": {
                    "code": exc.status_code,
                    "message": exc.detail,
                    "correlation_id": getattr(request.state, "correlation_id", None),
                },
            },
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "detail": "Request payload validation failed",
                "error": {
                    "code": 422,
                    "message": "Request payload validation failed",
                    "details": exc.errors(),
                    "correlation_id": getattr(request.state, "correlation_id", None),
                },
            },
        )

    # Core platform & legacy routers
    app.include_router(rbac_auth_router.router)
    app.include_router(system.router)
    app.include_router(system.router, prefix="/api/v1")
    app.include_router(ai.router)
    app.include_router(chat.router)
    app.include_router(library.router)
    app.include_router(search_code.router)
    app.include_router(vision_voice.router)
    app.include_router(developer.router)
    app.include_router(external_v1.router)
    app.include_router(billing.router)
    app.include_router(admin.router)
    app.include_router(research.router)

    # Unified 20-Feature Studio v1 routers (non-colliding paths)
    app.include_router(memory_v1.router, prefix="/api/v1")
    app.include_router(memory_agents.router)
    app.include_router(deep_research_v1.router, prefix="/api/v1")
    app.include_router(council_v1.router, prefix="/api/v1")
    app.include_router(scheduler_v1.router, prefix="/api/v1")
    app.include_router(browser_v1.router, prefix="/api/v1")
    app.include_router(mcp_v1.router, prefix="/api/v1")
    app.include_router(workspaces_v1.router, prefix="/api/v1")
    app.include_router(branches_v1.router, prefix="/api/v1")
    app.include_router(context_v1.router, prefix="/api/v1")
    app.include_router(workflows_v1.router, prefix="/api/v1")
    app.include_router(artifacts_v1.router, prefix="/api/v1")
    app.include_router(repo_analyzer_v1.router, prefix="/api/v1")
    app.include_router(voice_v1.router, prefix="/api/v1")
    app.include_router(vision_debug_v1.router, prefix="/api/v1")
    app.include_router(data_analyst_v1.router, prefix="/api/v1")
    app.include_router(hybrid_router_v1.router, prefix="/api/v1")
    app.include_router(hallucination_v1.router, prefix="/api/v1")
    app.include_router(eval_arena_v1.router, prefix="/api/v1")
    app.include_router(firewall_v1.router, prefix="/api/v1")
    app.include_router(model_hub_v1.router, prefix="/api/v1")
    app.include_router(chat_pipeline_v1.router, prefix="/api/v1")
    app.include_router(files_v1.router, prefix="/api/v1")
    app.include_router(images_v1.router, prefix="/api/v1")
    app.include_router(ledger_v1.router, prefix="/api/v1")
    app.include_router(tools_agent_v1.router, prefix="/api/v1")
    app.include_router(unified_memory_v1.router, prefix="/api/v1")
    app.include_router(connectors_v1.router, prefix="/api/v1")
    app.include_router(neural_voice_v1.router, prefix="/api/v1")
    app.include_router(ist_scheduler_v1.router, prefix="/api/v1")
    app.include_router(admin_models_v1.router, prefix="/api/v1")

    @app.get("/", tags=["Discovery"])
    async def root_discovery() -> dict:
        safety_ready = get_safety_evaluator() is not None
        obs_ready = get_incident_detector() is not None
        return {
            "service": "LUMO Self-Hosted AI Platform",
            "owner": "Prince Verma | ProjectX Hub (https://projectxhub.in)",
            "version": "1.1.0",
            "status": "online",
            "security_firewall_active": safety_ready,
            "observability_active": obs_ready,
            "service_registry": service_registry.summary(),
            "docs": "/api/docs",
            "openai_compatible_base_url": "/v1",
        }

    return app


app = create_lumo_app()
