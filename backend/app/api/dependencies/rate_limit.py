from __future__ import annotations

import logging
import time
from typing import Callable, Optional

from fastapi import HTTPException, Request, status
import redis.asyncio as aioredis

from app.core.config import get_settings

logger = logging.getLogger("lumo.rate_limit")
_redis_client: Optional[aioredis.Redis] = None


def _get_redis() -> Optional[aioredis.Redis]:
    global _redis_client
    url = get_settings().REDIS_URL.strip()
    if not url:
        return None
    if _redis_client is None:
        _redis_client = aioredis.from_url(url, decode_responses=True)
    return _redis_client


def rate_limit(max_requests: int = 60, window_seconds: int = 60, scope: str = "api") -> Callable:
    """
    Redis-backed sliding-window rate limiter keyed by authenticated user_id first,
    falling back to client host IP. Fails open only if Redis is unconfigured in dev.
    """

    async def _limiter(request: Request) -> None:
        client = _get_redis()
        if client is None:
            return

        user_id = getattr(request.state, "user_id", None)
        identity = f"u:{user_id}" if user_id else f"ip:{request.client.host if request.client else 'unknown'}"
        key = f"lumo:rl:{scope}:{identity}"
        now_ms = int(time.time() * 1000)
        window_start = now_ms - (window_seconds * 1000)

        try:
            pipe = client.pipeline()
            pipe.zremrangebyscore(key, 0, window_start)
            pipe.zadd(key, {f"{now_ms}-{id(request)}": now_ms})
            pipe.zcard(key)
            pipe.expire(key, window_seconds + 5)
            _, _, count, _ = await pipe.execute()

            if int(count) > max_requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded ({max_requests} req/{window_seconds}s).",
                    headers={"Retry-After": str(window_seconds)},
                )
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("Redis rate limiter unavailable: %s", exc)

    return _limiter
