from datetime import datetime, timezone
import hashlib
import secrets
from typing import Optional, Sequence, Tuple
from uuid import UUID
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.billing_ops import APIKey
from app.repositories.base import TenantRepository

API_KEY_PREFIX_TAG = "lumo_sk_"

def generate_raw_api_key() -> Tuple[str, str, str]:
    """Returns (raw_secret_key, key_prefix, sha256_key_hash)."""
    random_hex = secrets.token_hex(24)  # 48 hex chars (192 bits of entropy)
    raw_key = f"{API_KEY_PREFIX_TAG}{random_hex}"
    key_prefix = raw_key[:16]
    key_hash = hash_api_key(raw_key)
    return raw_key, key_prefix, key_hash

def hash_api_key(raw_key: str) -> str:
    """Computes deterministic SHA-256 hex digest of an API key."""
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()

class APIKeyRepository(TenantRepository[APIKey]):
    def __init__(self, session: AsyncSession, tenant_id: UUID):
        super().__init__(APIKey, session, tenant_id)

    async def list_for_user(self, user_id: UUID) -> Sequence[APIKey]:
        stmt = (
            select(APIKey)
            .where(
                APIKey.tenant_id == self.tenant_id,
                APIKey.user_id == user_id,
            )
            .order_by(APIKey.created_at.desc())
        )
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def revoke_key(self, key_id: UUID, user_id: UUID) -> Optional[APIKey]:
        stmt = select(APIKey).where(
            APIKey.id == key_id,
            APIKey.tenant_id == self.tenant_id,
            APIKey.user_id == user_id,
        )
        result = await self.session.execute(stmt)
        api_key = result.scalar_one_or_none()
        if api_key is None:
            return None

        api_key.revoked_at = datetime.now(timezone.utc)
        await self.session.flush()
        return api_key

class SystemAPIKeyLookupRepository:
    """System-level lookup across tenants when authenticating an incoming Bearer lumo_sk_... key."""
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_active_by_raw_key(self, raw_key: str) -> Optional[APIKey]:
        if not raw_key.startswith(API_KEY_PREFIX_TAG):
            return None

        digest = hash_api_key(raw_key)
        stmt = select(APIKey).where(
            APIKey.key_hash == digest,
            APIKey.revoked_at.is_(None),
        )
        result = await self.session.execute(stmt)
        api_key = result.scalar_one_or_none()

        if api_key is not None:
            await self.session.execute(
                update(APIKey)
                .where(APIKey.id == api_key.id)
                .values(last_used_at=datetime.now(timezone.utc))
            )
            await self.session.commit()

        return api_key
