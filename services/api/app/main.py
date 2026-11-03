
"""
LUMO Platform — FastAPI Core Application Entrypoint
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import auth, health, users
from app.core.config import get_settings
from app.db.session import engine

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """
    Manage API startup and shutdown.

    Database schema creation is intentionally not performed here.
    Use Alembic migrations before starting the production API.
    """
    try:
        yield
    finally:
        await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title=(
            f"{settings.LUMO_PRODUCT_NAME} Core API — "
            f"{settings.LUMO_PARENT_ORG}"
        ),
        description=(
            f"{settings.LUMO_PRODUCT_NAME} ({settings.LUMO_TAGLINE}) — "
            f"Owned and operated by {settings.LUMO_PARENT_ORG}, "
            f"founded by {settings.LUMO_FOUNDER}."
        ),
        version="0.2.0-phase2",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=[
            "GET",
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
            "OPTIONS",
        ],
        allow_headers=[
            "Content-Type",
            "Authorization",
            "X-CSRF-Token",
        ],
    )

    @app.middleware("http")
    async def attach_security_headers(
        request: Request,
        call_next,
    ) -> Response:
        response: Response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = (
            "strict-origin-when-cross-origin"
        )
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )

        return response

    app.include_router(health.router, prefix="/api/v1")
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(users.router, prefix="/api/v1")

    return app


app = create_app()
