from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import os
import secrets
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security.jwt import create_token
from app.core.security.passwords import (
    DUMMY_ARGON2ID_HASH,
    check_needs_rehash,
    hash_password,
    verify_password,
)
from app.models.core import (
    AccountStatus,
    AuditLog,
    DEFAULT_TENANT_UUID,
    Tenant,
    TokenPurpose,
    User,
    UserPreference,
    UserProfile,
    UserSession,
    VerificationToken,
)
from app.security.csrf import generate_csrf_token

SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", str(7 * 24 * 3600)))
MAX_FAILED_LOGINS = int(os.getenv("AUTH_MAX_FAILED_LOGINS", "5"))
LOCKOUT_WINDOW_MINUTES = int(os.getenv("AUTH_LOCKOUT_WINDOW_MINUTES", "15"))
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()


def _sha256_hex(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def serialize_user(user: User) -> Dict[str, Any]:
    prof = user.profile
    prefs = user.preferences
    return {
        "id": str(user.id),
        "email": user.email,
        "role": str(getattr(user.role, "value", user.role)).upper(),
        "status": str(getattr(user.status, "value", user.status)),
        "email_verified": bool(user.email_verified),
        "email_verified_at": user.email_verified_at.isoformat() if user.email_verified_at else None,
        "last_login_at": user.last_login_at.isoformat() if user.last_login_at else None,
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "profile": {
            "display_name": prof.display_name if prof else user.email.split("@")[0],
            "bio": prof.bio if prof else None,
            "organization": prof.organization if prof else None,
            "timezone": prof.timezone if prof else "Asia/Kolkata",
            "avatar_url": prof.avatar_url if prof else None,
        },
        "preferences": {
            "theme": prefs.theme if prefs else "dark",
            "preferred_language": prefs.preferred_language if prefs else "en",
            "default_model_id": prefs.default_model_id if prefs else "lumo-pro",
            "memory_enabled": bool(prefs.memory_enabled) if prefs else True,
            "search_citations_enabled": bool(prefs.search_citations_enabled) if prefs else True,
            "reduced_motion": bool(prefs.reduced_motion) if prefs else False,
        },
    }


class AuthService:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def _ensure_default_tenant(self) -> Tenant:
        tenant = (
            await self.db.execute(select(Tenant).where(Tenant.id == DEFAULT_TENANT_UUID))
        ).scalar_one_or_none()
        if tenant is None:
            tenant = Tenant(
                id=DEFAULT_TENANT_UUID,
                name="ProjectX Hub",
                slug="projectxhub",
                plan_tier="enterprise",
                is_active=True,
            )
            self.db.add(tenant)
            await self.db.flush()
        return tenant

    async def _record_audit(
        self,
        action: str,
        resource_type: str,
        resource_id: Optional[str],
        user_id: Optional[UUID] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> None:
        log = AuditLog(
            tenant_id=DEFAULT_TENANT_UUID,
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata_json=metadata_json or {},
        )
        self.db.add(log)

    async def _issue_session(
        self,
        user: User,
        ip_address: Optional[str],
        user_agent: Optional[str],
        device_label: str = "Web Browser",
    ) -> Tuple[str, str, str]:
        raw_session_token = secrets.token_urlsafe(32)
        csrf_secret = secrets.token_hex(24)
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=SESSION_TTL_SECONDS)

        sess = UserSession(
            tenant_id=user.tenant_id or DEFAULT_TENANT_UUID,
            user_id=user.id,
            token_hash=_sha256_hex(raw_session_token),
            csrf_secret=csrf_secret,
            ip_address=ip_address,
            user_agent=(user_agent or "")[:512] or None,
            device_label=(device_label or "Web Browser")[:128],
            expires_at=expires_at,
        )
        self.db.add(sess)
        await self.db.flush()

        access_token = create_token(
            user.id,
            user.tenant_id or DEFAULT_TENANT_UUID,
            str(getattr(user.role, "value", user.role)),
            token_type="access",
        )
        csrf_token = generate_csrf_token(csrf_secret)
        return raw_session_token, access_token, csrf_token

    async def register_user(
        self,
        email: str,
        password: str,
        display_name: str,
        organization: Optional[str],
        ip_address: Optional[str],
        user_agent: Optional[str],
    ) -> Tuple[User, str, str, str, str]:
        clean_email = email.strip().lower()
        if not clean_email or "@" not in clean_email:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid email address.")
        if len(password) < 8:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Password must be at least 8 characters long.",
            )

        await self._ensure_default_tenant()

        existing = (
            await self.db.execute(select(User).where(User.email == clean_email))
        ).scalar_one_or_none()
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )

        pwd_hash = hash_password(password)
        user = User(
            tenant_id=DEFAULT_TENANT_UUID,
            email=clean_email,
            password_hash=pwd_hash,
            role="USER",
            status=AccountStatus.ACTIVE,
            is_active=True,
            is_verified=False,
            email_verified=False,
        )
        self.db.add(user)
        await self.db.flush()

        profile = UserProfile(
            tenant_id=DEFAULT_TENANT_UUID,
            user_id=user.id,
            display_name=(display_name or clean_email.split("@")[0]).strip()[:120],
            organization=(organization or "ProjectX Hub").strip()[:160],
        )
        prefs = UserPreference(
            tenant_id=DEFAULT_TENANT_UUID,
            user_id=user.id,
            theme="dark",
            preferred_language="en",
            default_model_id="lumo-pro",
            default_model_slug="lumo-pro",
        )
        self.db.add_all([profile, prefs])
        await self.db.flush()

        raw_session, access_token, csrf_token = await self._issue_session(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent,
            device_label="Web Browser",
        )

        email_status = "SMTP_CONFIGURED" if SMTP_HOST else "EMAIL_NOT_CONFIGURED"
        await self._record_audit(
            action="USER_REGISTERED",
            resource_type="user",
            resource_id=str(user.id),
            user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata_json={"email_delivery_status": email_status},
        )
        await self.db.commit()
        await self.db.refresh(user)
        return user, raw_session, access_token, csrf_token, email_status

    async def login_user(
        self,
        email: str,
        password: str,
        device_label: Optional[str],
        ip_address: Optional[str],
        user_agent: Optional[str],
    ) -> Tuple[User, str, str, str]:
        clean_email = email.strip().lower()
        user = (
            await self.db.execute(select(User).where(User.email == clean_email))
        ).scalar_one_or_none()

        if user is None:
            verify_password(password, DUMMY_ARGON2ID_HASH)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )

        if not user.is_active or user.status in (AccountStatus.SUSPENDED, AccountStatus.DELETED):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is suspended or deleted.",
            )

        # Lockout check: count recent failed logins for this user
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=LOCKOUT_WINDOW_MINUTES)
        fail_count_stmt = select(func.count(AuditLog.id)).where(
            AuditLog.user_id == user.id,
            AuditLog.action == "USER_LOGIN_FAILED",
            AuditLog.created_at >= cutoff,
        )
        failed_attempts = int((await self.db.execute(fail_count_stmt)).scalar() or 0)
        if failed_attempts >= MAX_FAILED_LOGINS:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Account temporarily locked due to too many failed attempts. Retry in {LOCKOUT_WINDOW_MINUTES} minutes.",
            )

        if not verify_password(password, user.password_hash):
            await self._record_audit(
                action="USER_LOGIN_FAILED",
                resource_type="user",
                resource_id=str(user.id),
                user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
            )
            await self.db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )

        if check_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)

        user.last_login_at = datetime.now(timezone.utc)
        raw_session, access_token, csrf_token = await self._issue_session(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent,
            device_label=device_label or "Web Browser",
        )
        await self._record_audit(
            action="USER_LOGIN_SUCCESS",
            resource_type="user",
            resource_id=str(user.id),
            user_id=user.id,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        await self.db.commit()
        await self.db.refresh(user)
        return user, raw_session, access_token, csrf_token

    async def revoke_session(
        self, user: User, session_id: UUID
    ) -> bool:
        now = datetime.now(timezone.utc)
        stmt = (
            update(UserSession)
            .where(
                UserSession.id == session_id,
                UserSession.user_id == user.id,
                UserSession.revoked_at.is_(None),
            )
            .values(revoked_at=now, updated_at=now)
        )
        res = await self.db.execute(stmt)
        await self.db.commit()
        return (res.rowcount or 0) > 0

    async def list_active_sessions(self, user: User) -> List[UserSession]:
        now = datetime.now(timezone.utc)
        stmt = (
            select(UserSession)
            .where(
                UserSession.user_id == user.id,
                UserSession.revoked_at.is_(None),
                UserSession.expires_at > now,
            )
            .order_by(UserSession.created_at.desc())
        )
        return list((await self.db.execute(stmt)).scalars().all())

    async def change_password(
        self,
        user: User,
        current_password: str,
        new_password: str,
        current_session: Optional[UserSession],
        ip_address: Optional[str],
    ) -> None:
        if not verify_password(current_password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is incorrect.",
            )
        if len(new_password) < 8:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="New password must be at least 8 characters long.",
            )

        user.password_hash = hash_password(new_password)
        now = datetime.now(timezone.utc)
        revoke_stmt = update(UserSession).where(
            UserSession.user_id == user.id,
            UserSession.revoked_at.is_(None),
        )
        if current_session is not None:
            revoke_stmt = revoke_stmt.where(UserSession.id != current_session.id)
        await self.db.execute(revoke_stmt.values(revoked_at=now, updated_at=now))

        await self._record_audit(
            action="PASSWORD_CHANGED",
            resource_type="user",
            resource_id=str(user.id),
            user_id=user.id,
            ip_address=ip_address,
        )
        await self.db.commit()

    async def delete_account(
        self, user: User, password: str, ip_address: Optional[str]
    ) -> None:
        if not verify_password(password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Password verification failed.",
            )
        await self._record_audit(
            action="USER_ACCOUNT_DELETED",
            resource_type="user",
            resource_id=str(user.id),
            user_id=None,
            ip_address=ip_address,
        )
        await self.db.delete(user)
        await self.db.commit()
