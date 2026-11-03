"""
LUMO Platform — User, Profile, Session, Token & Audit Repository
Parent Organization: ProjectX Hub (https://projectxhub.in)
Founder & Owner: Prince Verma

All user-scoped queries enforce `WHERE user_id = :user_id` to guarantee tenant isolation.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.user import (
    AuditLog,
    TokenPurpose,
    User,
    UserPreference,
    UserProfile,
    UserSession,
    VerificationToken,
)


class UserRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get_user_by_email(self, email: str) -> Optional[User]:
        stmt = (
            select(User)
            .where(User.email == email.lower().strip())
            .options(selectinload(User.profile), selectinload(User.preferences))
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_user_by_id(self, user_id: uuid.UUID) -> Optional[User]:
        stmt = (
            select(User)
            .where(User.id == user_id)
            .options(selectinload(User.profile), selectinload(User.preferences))
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def create_user_with_defaults(
        self,
        email: str,
        password_hash: str,
        display_name: str,
        organization: Optional[str] = None,
    ) -> User:
        user = User(
            email=email.lower().strip(),
            password_hash=password_hash,
        )
        self.db.add(user)
        await self.db.flush()

        profile = UserProfile(
            user_id=user.id,
            display_name=display_name,
            organization=organization,
        )
        preferences = UserPreference(
            user_id=user.id,
            theme="dark",
            preferred_language="en",
            memory_enabled=False,
            search_citations_enabled=True,
            reduced_motion=False,
        )
        self.db.add_all([profile, preferences])
        await self.db.flush()

        user.profile = profile
        user.preferences = preferences
        return user

    async def create_session(
        self,
        user_id: uuid.UUID,
        token_hash: str,
        csrf_secret: str,
        expires_at: datetime,
        ip_address: Optional[str],
        user_agent: Optional[str],
        device_label: str,
    ) -> UserSession:
        now = datetime.now(timezone.utc)
        session = UserSession(
            user_id=user_id,
            token_hash=token_hash,
            csrf_secret=csrf_secret,
            expires_at=expires_at,
            last_active_at=now,
            ip_address=ip_address,
            user_agent=user_agent,
            device_label=device_label or "Web Browser",
        )
        self.db.add(session)
        await self.db.flush()
        return session

    async def get_active_session_by_hash(
        self, token_hash: str
    ) -> Optional[UserSession]:
        now = datetime.now(timezone.utc)
        stmt = select(UserSession).where(
            UserSession.token_hash == token_hash,
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > now,
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_active_sessions_for_user(
        self, user_id: uuid.UUID
    ) -> List[UserSession]:
        now = datetime.now(timezone.utc)
        stmt = (
            select(UserSession)
            .where(
                UserSession.user_id == user_id,
                UserSession.revoked_at.is_(None),
                UserSession.expires_at > now,
            )
            .order_by(UserSession.last_active_at.desc())
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def revoke_session_by_id(
        self, user_id: uuid.UUID, session_id: uuid.UUID
    ) -> bool:
        """Strictly requires matching user_id so a user can never revoke another user's session."""
        stmt = select(UserSession).where(
            UserSession.id == session_id,
            UserSession.user_id == user_id,
            UserSession.revoked_at.is_(None),
        )
        result = await self.db.execute(stmt)
        target = result.scalar_one_or_none()
        if not target:
            return False
        target.revoked_at = datetime.now(timezone.utc)
        await self.db.flush()
        return True

    async def revoke_all_sessions_for_user(
        self, user_id: uuid.UUID, except_session_id: Optional[uuid.UUID] = None
    ) -> int:
        now = datetime.now(timezone.utc)
        stmt = (
            update(UserSession)
            .where(
                UserSession.user_id == user_id,
                UserSession.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        if except_session_id:
            stmt = stmt.where(UserSession.id != except_session_id)
        res = await self.db.execute(stmt)
        return int(res.rowcount or 0)

    async def create_verification_token(
        self,
        user_id: uuid.UUID,
        token_hash: str,
        purpose: TokenPurpose,
        expires_at: datetime,
    ) -> VerificationToken:
        vt = VerificationToken(
            user_id=user_id,
            token_hash=token_hash,
            purpose=purpose,
            expires_at=expires_at,
        )
        self.db.add(vt)
        await self.db.flush()
        return vt

    async def get_valid_verification_token(
        self, token_hash: str, purpose: TokenPurpose
    ) -> Optional[VerificationToken]:
        now = datetime.now(timezone.utc)
        stmt = select(VerificationToken).where(
            VerificationToken.token_hash == token_hash,
            VerificationToken.purpose == purpose,
            VerificationToken.consumed_at.is_(None),
            VerificationToken.expires_at > now,
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def record_audit_log(
        self,
        user_id: Optional[uuid.UUID],
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        metadata_json: Optional[dict] = None,
    ) -> AuditLog:
        entry = AuditLog(
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            ip_address=ip_address,
            user_agent=user_agent,
            metadata_json=metadata_json or {},
        )
        self.db.add(entry)
        await self.db.flush()
        return entry

    async def list_audit_logs_for_user(
        self, user_id: uuid.UUID, limit: int = 100
    ) -> List[AuditLog]:
        stmt = (
            select(AuditLog)
            .where(AuditLog.user_id == user_id)
            .order_by(AuditLog.created_at.desc())
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())
