from uuid import UUID
from pydantic import BaseModel, ConfigDict, EmailStr, Field

class LoginRequest(BaseModel):
    tenant_slug: str = Field(..., min_length=2, max_length=100, examples=["system-default"])
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)

class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = Field(default=1800, description="Access token TTL in seconds")

class RefreshTokenRequest(BaseModel):
    refresh_token: str

class TokenClaims(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: UUID
    tenant_id: UUID
    role: str
    token_type: str

class AuthenticatedUserContext(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    email: EmailStr
    role: str
    is_active: bool
