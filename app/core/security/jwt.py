
from __future__ import annotations

import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError


JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")
)
REFRESH_TOKEN_EXPIRE_DAYS = int(
    os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7")
)

TokenType = Literal["access", "refresh"]

INSECURE_SECRETS = {
    "",
    "super-secret-change-in-production",
    "CHANGE_ME_GENERATE_64_CHAR_RANDOM_SECRET_KEY_FOR_SIGNING",
}


class TokenVerificationError(Exception):
    """Raised when a JWT is expired, malformed, or invalid."""


def _get_signing_secret() -> str:
    secret = (
        os.getenv("LUMO_SECRET_KEY")
        or os.getenv("JWT_SECRET_KEY")
        or ""
    )

    environment = (os.getenv("LUMO_ENV") or os.getenv("ENVIRONMENT") or "development").lower()

    if environment == "production":
        if secret in INSECURE_SECRETS or len(secret) < 32:
            raise RuntimeError(
                "Secure JWT signing secret is required in production. "
                "Set LUMO_SECRET_KEY to a random secret of at least 32 characters."
            )
    elif not secret:
        # Ephemeral development-only secret. Tokens become invalid
        # after a process restart. Never use this for production.
        secret = secrets.token_urlsafe(48)

    if JWT_ALGORITHM != "HS256":
        raise RuntimeError(
            "Unsupported JWT_ALGORITHM. This implementation permits HS256 only."
        )

    return secret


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

    return jwt.encode(
        payload,
        _get_signing_secret(),
        algorithm=JWT_ALGORITHM,
    )


def decode_and_verify_token(
    token: str,
    expected_type: TokenType = "access",
) -> Dict[str, Any]:
    if not token or not token.strip():
        raise TokenVerificationError("Token is empty.")

    if expected_type not in ("access", "refresh"):
        raise TokenVerificationError("Unsupported expected token type.")

    try:
        payload = jwt.decode(
            token,
            _get_signing_secret(),
            algorithms=["HS256"],
            options={
                "require": ["sub", "tid", "iat", "exp", "type"],
            },
        )
    except (InvalidTokenError, RuntimeError, ValueError) as exc:
        raise TokenVerificationError(
            "Invalid or expired authentication token."
        ) from exc

    if payload.get("type") != expected_type:
        raise TokenVerificationError("Incorrect token type.")

    try:
        UUID(str(payload["sub"]))
        UUID(str(payload["tid"]))
    except (ValueError, TypeError, KeyError) as exc:
        raise TokenVerificationError(
            "Token contains invalid user or tenant identifiers."
        ) from exc

    if not isinstance(payload.get("role"), str) or not payload["role"]:
        raise TokenVerificationError("Token contains an invalid role.")

    return payload
