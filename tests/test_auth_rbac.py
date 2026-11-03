import uuid
from datetime import timedelta
import pytest
from fastapi import HTTPException

from app.api.dependencies.auth import get_token_claims, require_roles
from app.core.security.jwt import (
    TokenVerificationError,
    create_token,
    decode_and_verify_token,
)
from app.core.security.passwords import hash_password, verify_password
from fastapi.security import HTTPAuthorizationCredentials

def test_password_hashing_roundtrip():
    raw = "S3cureP@ssw0rd!"
    hashed = hash_password(raw)
    assert hashed != raw
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongPassword123", hashed) is False

def test_jwt_lifecycle_and_type_enforcement():
    user_id = uuid.uuid4()
    tenant_id = uuid.uuid4()

    access = create_token(user_id, tenant_id, role="admin", token_type="access")
    refresh = create_token(user_id, tenant_id, role="admin", token_type="refresh")

    decoded = decode_and_verify_token(access, expected_type="access")
    assert decoded["sub"] == str(user_id)
    assert decoded["tid"] == str(tenant_id)
    assert decoded["role"] == "admin"

    # Reject refresh token when access token is expected
    with pytest.raises(TokenVerificationError, match="Invalid token type"):
        decode_and_verify_token(refresh, expected_type="access")

def test_expired_jwt_rejected():
    expired_token = create_token(
        uuid.uuid4(),
        uuid.uuid4(),
        role="member",
        expires_delta=timedelta(seconds=-10),
    )
    with pytest.raises(TokenVerificationError):
        decode_and_verify_token(expired_token)

@pytest.mark.asyncio
async def test_token_claims_dependency():
    u_id = uuid.uuid4()
    t_id = uuid.uuid4()
    token = create_token(u_id, t_id, role="editor", token_type="access")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

    claims = await get_token_claims(creds)
    assert claims.user_id == u_id
    assert claims.tenant_id == t_id
    assert claims.role == "editor"

@pytest.mark.asyncio
async def test_rbac_role_enforcement():
    class DummyUser:
        def __init__(self, role: str):
            self.id = uuid.uuid4()
            self.tenant_id = uuid.uuid4()
            self.role = role

    checker = require_roles("admin", "owner")

    # Allowed role succeeds
    admin_user = DummyUser(role="admin")
    result = await checker(current_user=admin_user)
    assert result.role == "admin"

    # Disallowed role raises 403 Forbidden
    member_user = DummyUser(role="member")
    with pytest.raises(HTTPException) as exc_info:
        await checker(current_user=member_user)
    assert exc_info.value.status_code == 403
