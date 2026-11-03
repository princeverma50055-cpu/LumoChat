from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


def validate_strong_password(password: str) -> str:
    if len(password) < 10:
        raise ValueError("Password must be at least 10 characters long.")
    if len(password) > 128:
        raise ValueError("Password must not exceed 128 characters.")
    if not re.search(r"[A-Z]", password):
        raise ValueError("Password must contain at least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        raise ValueError("Password must contain at least one lowercase letter.")
    if not re.search(r"\d", password):
        raise ValueError("Password must contain at least one digit.")
    if not re.search(r"[^A-Za-z0-9]", password):
        raise ValueError("Password must contain at least one special character.")
    return password


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=10, max_length=128)
    display_name: str = Field(..., min_length=2, max_length=120)
    organization: Optional[str] = Field(default=None, max_length=160)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: EmailStr) -> str:
        return str(v).strip().lower()

    @field_validator("password")
    @classmethod
    def check_password_strength(cls, v: str) -> str:
        return validate_strong_password(v)

    @field_validator("display_name")
    @classmethod
    def sanitize_display_name(cls, v: str) -> str:
        cleaned = v.strip()
        if "<" in cleaned or ">" in cleaned:
            raise ValueError("Display name cannot contain HTML brackets.")
        return cleaned


class LoginRequest(BaseModel):
    tenant_slug: str = Field(default="projectxhub", min_length=2, max_length=100, examples=["projectxhub"])
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)
    device_label: Optional[str] = Field(default="Web Browser", max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: EmailStr) -> str:
        return str(v).strip().lower()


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


class VerifyEmailRequest(BaseModel):
    token: str = Field(..., min_length=16, max_length=256)


class PasswordResetRequest(BaseModel):
    email: EmailStr

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: EmailStr) -> str:
        return str(v).strip().lower()


class PasswordResetConfirmRequest(BaseModel):
    token: str = Field(..., min_length=16, max_length=256)
    new_password: str = Field(..., min_length=10, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_password_strength(cls, v: str) -> str:
        return validate_strong_password(v)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=10, max_length=128)

    @field_validator("new_password")
    @classmethod
    def check_password_strength(cls, v: str) -> str:
        return validate_strong_password(v)


class UserProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    display_name: str
    bio: Optional[str] = None
    organization: Optional[str] = None
    timezone: str
    avatar_url: Optional[str] = None


class UpdateProfileRequest(BaseModel):
    display_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    bio: Optional[str] = Field(default=None, max_length=1000)
    organization: Optional[str] = Field(default=None, max_length=160)
    timezone: Optional[str] = Field(default=None, max_length=64)
    avatar_url: Optional[str] = Field(default=None, max_length=512)

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            cleaned = v.strip()
            if "<" in cleaned or ">" in cleaned:
                raise ValueError("Display name cannot contain HTML brackets.")
            return cleaned
        return v


class UserPreferenceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    theme: Literal["dark", "light", "system"]
    preferred_language: str
    default_model_id: Optional[str] = None
    memory_enabled: bool
    search_citations_enabled: bool
    reduced_motion: bool


class UpdatePreferenceRequest(BaseModel):
    theme: Optional[Literal["dark", "light", "system"]] = None
    preferred_language: Optional[str] = Field(default=None, max_length=16)
    default_model_id: Optional[str] = Field(default=None, max_length=128)
    memory_enabled: Optional[bool] = None
    search_citations_enabled: Optional[bool] = None
    reduced_motion: Optional[bool] = None


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    role: str
    status: str
    email_verified: bool
    email_verified_at: Optional[datetime] = None
    last_login_at: Optional[datetime] = None
    created_at: datetime
    profile: UserProfileResponse
    preferences: UserPreferenceResponse


class AuthSessionResult(BaseModel):
    user: UserResponse
    csrf_token: str
    email_delivery_status: str
    verification_token_dev_only: Optional[str] = None


class SessionRecordResponse(BaseModel):
    id: uuid.UUID
    device_label: str
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    created_at: datetime
    last_active_at: datetime
    expires_at: datetime
    is_current: bool


class AccountDeleteRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=128)
    confirmation_phrase: Literal["DELETE MY LUMO ACCOUNT"]


class UserDataExportResponse(BaseModel):
    exported_at: datetime
    platform: str
    parent_organization: str
    user: UserResponse
    active_sessions: List[SessionRecordResponse]
    audit_events: List[Dict[str, Any]]
