"""
LUMO Platform — Authentication & User Lifecycle Service
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.user import AccountStatus, TokenPurpose, User, UserSession
from app.repositories.user_repository import UserRepository
from app.schemas.auth import (
    ChangePasswordRequest,
    LoginRequest,
    PasswordResetConfirmRequest,
    RegisterRequest,
    UpdatePreferenceRequest,
    UpdateProfileRequest,
)
from app.security.passwords import (
    DUMMY_ARGON2ID_HASH,
    check_needs_rehash,
    hash_password,
    verify_password,
)
from app.security.tokens import (
    generate_csrf_token,
    generate_secure_token,
    hash_token_sha256,
)
from app.services.email_service import EmailService

settings = get_settings()


class AuthService:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.repo = UserRepository(db)

    async def register_user(
        self,
        payload: RegisterRequest,
        ip_address: Optional[str],
        user_agent: Optional[str],
    ) -> Tuple[User, str, str, str, Optional[str]]:
        """
        Register a new user, create profile & preferences, create an authenticated
        session, and issue an email verification token.
        Returns: (user, raw_session_token, csrf_token, email_delivery_status, dev_verification_token)
        """
        existing = await self.repo.get_user_by_email(payload.email)
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email address already exists.",
            )

        pwd_hash = hash_password(payload.password)
        user = await self.repo.create_user_with_defaults(
            email=payload.email,
            password_hash=pwd_hash,
            display_name=payload.display_name,
            organization=payload.organization,
        )

        # Create email verification token
        raw_verify_token = generate_secure_token(32)
        verify_hash = hash_token_sha256(raw_verify_token)
        verify_expires = datetime.now(timezone.utc) + timedelta(
            minutes=settings.EMAIL_VERIFICATION_TTL_MINUTES
        )
        await self.repo.create_verification_token(
            user_id=user.id,
            token_hash=verify_hash,
            purpose=TokenPurpose.EMAIL_VERIFICATION,
            expires_at=verify_expires,
        )

        verify_url = f"{settings.WEB_PUBLIC_URL}/verify-email?token={raw_verify_token}"
        email_status = EmailService.send_transactional_email(
            recipient_email=user.email,
            subject="Verify your LUMO account (ProjectX Hub)",
            plain_body=(
                f"Hello {payload.display_name},\n\n"
                f"Welcome to LUMO by ProjectX Hub.\n"
                f"Verify your email address by visiting:\n{verify_url}\n\n"
                f"This link expires in {settings.EMAIL_VERIFICATION_TTL_MINUTES} minutes."
            ),
        )

        raw_session_token, csrf_token = await self._issue_session(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent,
            device_label="Web Browser",
        )

        await self.repo.record_audit_log(
            user_id=user.id,
            action="USER_REGISTERED",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
            user_agent=user_agent,
            metadata_json={"email_delivery_status": email_status},
        )
        await self.db.commit()

        dev_token = (
            raw_verify_token
            if settings.LUMO_ENV in ("development", "test")
            and email_status == "SMTP_NOT_CONFIGURED"
            else None
        )
        return user, raw_session_token, csrf_token, email_status, dev_token

    async def login_user(
        self,
        payload: LoginRequest,
        ip_address: Optional[str],
        user_agent: Optional[str],
    ) -> Tuple[User, str, str]:
        """Authenticate user with Argon2id and create a new session."""
        user = await self.repo.get_user_by_email(payload.email)
        if not user:
            verify_password(payload.password, DUMMY_ARGON2ID_HASH)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email address or password.",
            )

        if user.status in (AccountStatus.SUSPENDED, AccountStatus.DELETED) or not getattr(user, "is_active", True):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This LUMO account is suspended or has been deleted.",
            )

        if not verify_password(payload.password, user.password_hash):
            await self.repo.record_audit_log(
                user_id=user.id,
                action="USER_LOGIN_FAILED",
                resource_type="user",
                resource_id=str(user.id),
                ip_address=ip_address,
                user_agent=user_agent,
            )
            await self.db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email address or password.",
            )

        if check_needs_rehash(user.password_hash):
            user.password_hash = hash_password(payload.password)

        user.last_login_at = datetime.now(timezone.utc)
        raw_session_token, csrf_token = await self._issue_session(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent,
            device_label=payload.device_label or "Web Browser",
        )

        await self.repo.record_audit_log(
            user_id=user.id,
            action="USER_LOGIN_SUCCESS",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
            user_agent=user_agent,
        )
        await self.db.commit()
        return user, raw_session_token, csrf_token

    async def verify_email_token(
        self, raw_token: str, ip_address: Optional[str]
    ) -> User:
        token_hash = hash_token_sha256(raw_token)
        vt = await self.repo.get_valid_verification_token(
            token_hash=token_hash, purpose=TokenPurpose.EMAIL_VERIFICATION
        )
        if not vt:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Verification token is invalid, expired, or already used.",
            )

        user = await self.repo.get_user_by_id(vt.user_id)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="User not found."
            )

        now = datetime.now(timezone.utc)
        vt.consumed_at = now
        user.email_verified = True
        user.is_verified = True
        user.email_verified_at = now
        if user.status == AccountStatus.PENDING_VERIFICATION:
            user.status = AccountStatus.ACTIVE

        await self.repo.record_audit_log(
            user_id=user.id,
            action="EMAIL_VERIFIED",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        await self.db.commit()
        return user

    async def request_password_reset(
        self, email: str, ip_address: Optional[str]
    ) -> Tuple[str, Optional[str]]:
        user = await self.repo.get_user_by_email(email)
        if not user or user.status == AccountStatus.DELETED:
            return (
                "SENT" if settings.SMTP_ENABLED else "SMTP_NOT_CONFIGURED",
                None,
            )

        raw_reset_token = generate_secure_token(32)
        token_hash = hash_token_sha256(raw_reset_token)
        expires_at = datetime.now(timezone.utc) + timedelta(
            minutes=settings.PASSWORD_RESET_TTL_MINUTES
        )

        await self.repo.create_verification_token(
            user_id=user.id,
            token_hash=token_hash,
            purpose=TokenPurpose.PASSWORD_RESET,
            expires_at=expires_at,
        )

        reset_url = f"{settings.WEB_PUBLIC_URL}/reset-password?token={raw_reset_token}"
        email_status = EmailService.send_transactional_email(
            recipient_email=user.email,
            subject="Reset your LUMO password",
            plain_body=(
                f"A password reset was requested for your LUMO account.\n"
                f"Reset link: {reset_url}\n"
                f"Expires in {settings.PASSWORD_RESET_TTL_MINUTES} minutes."
            ),
        )

        await self.repo.record_audit_log(
            user_id=user.id,
            action="PASSWORD_RESET_REQUESTED",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        await self.db.commit()

        dev_token = (
            raw_reset_token
            if settings.LUMO_ENV in ("development", "test")
            and email_status == "SMTP_NOT_CONFIGURED"
            else None
        )
        return email_status, dev_token

    async def confirm_password_reset(
        self, payload: PasswordResetConfirmRequest, ip_address: Optional[str]
    ) -> None:
        token_hash = hash_token_sha256(payload.token)
        vt = await self.repo.get_valid_verification_token(
            token_hash=token_hash, purpose=TokenPurpose.PASSWORD_RESET
        )
        if not vt:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password reset token is invalid, expired, or already used.",
            )

        user = await self.repo.get_user_by_id(vt.user_id)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="User not found."
            )

        vt.consumed_at = datetime.now(timezone.utc)
        user.password_hash = hash_password(payload.new_password)

        await self.repo.revoke_all_sessions_for_user(user.id)

        await self.repo.record_audit_log(
            user_id=user.id,
            action="PASSWORD_RESET_COMPLETED",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        await self.db.commit()

    async def change_password(
        self,
        user: User,
        current_session: UserSession,
        payload: ChangePasswordRequest,
        ip_address: Optional[str],
    ) -> None:
        if not verify_password(payload.current_password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is incorrect.",
            )

        user.password_hash = hash_password(payload.new_password)
        await self.repo.revoke_all_sessions_for_user(
            user.id, except_session_id=current_session.id
        )
        await self.repo.record_audit_log(
            user_id=user.id,
            action="PASSWORD_CHANGED",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        await self.db.commit()

    async def update_profile(
        self, user: User, payload: UpdateProfileRequest
    ) -> User:
        profile = user.profile
        if payload.display_name is not None:
            profile.display_name = payload.display_name
        if payload.bio is not None:
            profile.bio = payload.bio
        if payload.organization is not None:
            profile.organization = payload.organization
        if payload.timezone is not None:
            profile.timezone = payload.timezone
        if payload.avatar_url is not None:
            profile.avatar_url = payload.avatar_url

        await self.repo.record_audit_log(
            user_id=user.id,
            action="PROFILE_UPDATED",
            resource_type="user_profile",
            resource_id=str(profile.id),
        )
        await self.db.commit()
        await self.db.refresh(user)
        return user

    async def update_preferences(
        self, user: User, payload: UpdatePreferenceRequest
    ) -> User:
        prefs = user.preferences
        if payload.theme is not None:
            prefs.theme = payload.theme
        if payload.preferred_language is not None:
            prefs.preferred_language = payload.preferred_language
        if payload.default_model_id is not None:
            prefs.default_model_id = payload.default_model_id
            if hasattr(prefs, "default_model_slug"):
                prefs.default_model_slug = payload.default_model_id
        if payload.memory_enabled is not None:
            prefs.memory_enabled = payload.memory_enabled
        if payload.search_citations_enabled is not None:
            prefs.search_citations_enabled = payload.search_citations_enabled
        if payload.reduced_motion is not None:
            prefs.reduced_motion = payload.reduced_motion

        await self.repo.record_audit_log(
            user_id=user.id,
            action="PREFERENCES_UPDATED",
            resource_type="user_preferences",
            resource_id=str(prefs.id),
        )
        await self.db.commit()
        await self.db.refresh(user)
        return user

    async def delete_account(
        self, user: User, password: str, ip_address: Optional[str]
    ) -> None:
        if not verify_password(password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password verification failed. Account was not deleted.",
            )

        await self.repo.record_audit_log(
            user_id=None,
            action="USER_ACCOUNT_DELETED",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        await self.db.delete(user)
        await self.db.commit()

    async def _issue_session(
        self,
        user: User,
        ip_address: Optional[str],
        user_agent: Optional[str],
        device_label: str,
    ) -> Tuple[str, str]:
        raw_session_token = generate_secure_token(32)
        token_hash = hash_token_sha256(raw_session_token)
        csrf_secret = generate_secure_token(24)
        expires_at = datetime.now(timezone.utc) + timedelta(
            seconds=settings.SESSION_TTL_SECONDS
        )

        await self.repo.create_session(
            user_id=user.id,
            token_hash=token_hash,
            csrf_secret=csrf_secret,
            expires_at=expires_at,
            ip_address=ip_address,
            user_agent=user_agent,
            device_label=device_label,
        )
        csrf_token = generate_csrf_token(csrf_secret)
        return raw_session_token, csrf_token
