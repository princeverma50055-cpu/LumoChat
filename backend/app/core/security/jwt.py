from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import secrets
from typing import Any, Dict, Literal, Optional
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError

JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
REFRESH_TOKEN_EXPIRE_DAYS = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))

TokenType = Literal["access", "refresh"]

INSECURE_SECRETS = frozenset({
    "",
    "super-secret-change-in-production",
    "CHANGE_ME_GENERATE_64_CHAR_RANDOM_SECRET_KEY_FOR_SIGNING",
    "lumo_default_jwt_secret",
})

# Cached per-process ephemeral secret for development/test only (fixes P0-8)
_EPHEMERAL_DEV_SECRET: Optional[str] = None


class TokenVerificationError(Exception):
    """Raised when a JWT is expired, malformed, or invalid."""


def _get_signing_secret() -> str:
    global _EPHEMERAL_DEV_SECRET

    secret = (os.getenv("LUMO_SECRET_KEY") or os.getenv("JWT_SECRET_KEY") or "").strip()
    environment = (os.getenv("LUMO_ENV") or os.getenv("ENVIRONMENT") or "development").strip().lower()

    if JWT_ALGORITHM != "HS256":
        raise RuntimeError("Unsupported JWT_ALGORITHM. Only HS256 is permitted.")

    if environment == "production":
        if secret in INSECURE_SECRETS or len(secret) < 32:
            raise RuntimeError(
                "Secure JWT signing secret is required in production. "
                "Set LUMO_SECRET_KEY or JWT_SECRET_KEY to a random string of at least 32 characters."
            )
        return secret

    if secret and secret not in INSECURE_SECRETS:
        return secret

    if _EPHEMERAL_DEV_SECRET is None:
        _EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)
    return _EPHEMERAL_DEV_SECRET


def validate_jwt_config_on_startup() -> None:
    """Called during app startup to fail fast in production if JWT secret is missing."""
    _get_signing_secret()


def create_token(
    user_id: UUID,
    tenant_id: UUID,
    role: str,
    token_type: TokenType = "access",
    expires_delta: timedelta | None = None,
) -> str:
    if token_type not in ("access", "refresh"):
        raise ValueError("Unsupported token type.")
    if not role or not role.strip():
        raise ValueError("A non-empty user role is required.")

    if expires_delta is None:
        expires_delta = (
            timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
            if token_type == "access"
            else timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
        )
    if expires_delta.total_seconds() <= 0:
        raise ValueError("Token expiration must be in the future.")

    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "tid": str(tenant_id),
        "role": role.strip(),
        "type": token_type,
        "iat": now,
        "exp": now + expires_delta,
    }
    return jwt.encode(payload, _get_signing_secret(), algorithm=JWT_ALGORITHM)


def decode_and_verify_token(
    token: str,
    expected_type: TokenType = "access",
) -> Dict[str, Any]:
    if not token or not token.strip():
        raise TokenVerificationError("Invalid or expired authentication token.")
    if expected_type not in ("access", "refresh"):
        raise TokenVerificationError("Unsupported expected token type.")

    try:
        payload = jwt.decode(
            token,
            _get_signing_secret(),
            algorithms=["HS256"],
            options={"require": ["sub", "tid", "iat", "exp", "type"]},
        )
    except (InvalidTokenError, RuntimeError, ValueError) as exc:
        raise TokenVerificationError("Invalid or expired authentication token.") from exc

    if payload.get("type") != expected_type:
        raise TokenVerificationError("Invalid or expired authentication token.")

    try:
        UUID(str(payload["sub"]))
        UUID(str(payload["tid"]))
    except (ValueError, TypeError, KeyError) as exc:
        raise TokenVerificationError("Invalid or expired authentication token.") from exc

    if not isinstance(payload.get("role"), str) or not payload["role"]:
        raise TokenVerificationError("Invalid or expired authentication token.")

    return payload
