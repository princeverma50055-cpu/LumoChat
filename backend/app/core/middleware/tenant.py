from __future__ import annotations

from contextvars import ContextVar
from typing import Optional
from uuid import UUID

from starlette.types import ASGIApp, Message, Receive, Scope, Send

current_tenant_ctx: ContextVar[Optional[UUID]] = ContextVar("current_tenant_ctx", default=None)
current_user_ctx: ContextVar[Optional[UUID]] = ContextVar("current_user_ctx", default=None)


def get_context_tenant_id() -> Optional[UUID]:
    return current_tenant_ctx.get()


def get_context_user_id() -> Optional[UUID]:
    return current_user_ctx.get()


class TenantContextMiddleware:
    """
    Pure ASGI middleware (replaces BaseHTTPMiddleware to preserve SSE streaming
    cancellation and contextvar propagation).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        tenant_token = None
        user_token = None
        resolved_tenant_id: Optional[UUID] = None

        headers = dict(scope.get("headers") or [])
        auth_bytes = headers.get(b"authorization", b"")
        auth_header = auth_bytes.decode("latin-1") if auth_bytes else ""

        if auth_header.lower().startswith("bearer "):
            raw_token = auth_header.split(" ", 1)[1].strip()
            try:
                from app.core.security.jwt import decode_and_verify_token

                payload = decode_and_verify_token(raw_token, expected_type="access")
                resolved_tenant_id = UUID(payload["tid"])
                resolved_user_id = UUID(payload["sub"])
                tenant_token = current_tenant_ctx.set(resolved_tenant_id)
                user_token = current_user_ctx.set(resolved_user_id)
                scope.setdefault("state", {})
                scope["state"]["tenant_id"] = resolved_tenant_id
                scope["state"]["user_id"] = resolved_user_id
            except Exception:
                pass

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start" and resolved_tenant_id is not None:
                resp_headers = list(message.get("headers") or [])
                resp_headers.append((b"x-tenant-context", str(resolved_tenant_id).encode("latin-1")))
                message["headers"] = resp_headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            if tenant_token is not None:
                current_tenant_ctx.reset(tenant_token)
            if user_token is not None:
                current_user_ctx.reset(user_token)
