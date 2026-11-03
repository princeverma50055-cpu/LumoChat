from __future__ import annotations

from contextvars import ContextVar
from typing import Optional
from uuid import UUID

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

current_tenant_ctx: ContextVar[Optional[UUID]] = ContextVar("current_tenant_ctx", default=None)
current_user_ctx: ContextVar[Optional[UUID]] = ContextVar("current_user_ctx", default=None)


def get_context_tenant_id() -> Optional[UUID]:
    return current_tenant_ctx.get()


def get_context_user_id() -> Optional[UUID]:
    return current_user_ctx.get()


class TenantContextMiddleware(BaseHTTPMiddleware):
    """Populates contextvars and request.state from the Bearer token if present."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        tenant_token = None
        user_token = None

        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.lower().startswith("bearer "):
            raw_token = auth_header.split(" ", 1)[1].strip()
            try:
                from app.core.security.jwt import decode_and_verify_token

                payload = decode_and_verify_token(raw_token, expected_type="access")
                t_id = UUID(payload["tid"])
                u_id = UUID(payload["sub"])
                tenant_token = current_tenant_ctx.set(t_id)
                user_token = current_user_ctx.set(u_id)
                request.state.tenant_id = t_id
                request.state.user_id = u_id
            except Exception:
                request.state.tenant_id = None
                request.state.user_id = None
        else:
            request.state.tenant_id = None
            request.state.user_id = None

        try:
            response = await call_next(request)
            if getattr(request.state, "tenant_id", None):
                response.headers["X-Tenant-Context"] = str(request.state.tenant_id)
            return response
        finally:
            if tenant_token is not None:
                current_tenant_ctx.reset(tenant_token)
            if user_token is not None:
                current_user_ctx.reset(user_token)
