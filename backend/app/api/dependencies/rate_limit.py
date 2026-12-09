from __future__ import annotations

from collections import deque
import hashlib
import logging
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional

from fastapi import HTTPException, Request, status

from app.core.config import get_settings

logger = logging.getLogger("lumo.rate_limit")
_redis_client: Optional[Any] = None
_mem_lock = threading.Lock()
_mem_windows: Dict[str, Deque[float]] = {}


def reset_in_memory_rate_limits() -> None:
    """Clears in-memory sliding-window buckets (used in automated tests)."""
    with _mem_lock:
        _mem_windows.clear()


def _get_redis() -> Optional[Any]:
    global _redis_client
    url = get_settings().REDIS_URL.strip()
    if not url:
        return None
    if _redis_client is None:
        try:
            import redis.asyncio as aioredis

            _redis_client = aioredis.from_url(url, decode_responses=True)
        except Exception as exc:
            logger.warning("Redis client unavailable; using in-memory rate limiter: %s", exc)
            return None
    return _redis_client


def _resolve_identity(request: Request) -> str:
    user_id = getattr(request.state, "user_id", None)
    if user_id:
        return f"u:{user_id}"
    auth = (request.headers.get("authorization") or "").strip()
    if auth:
        digest = hashlib.sha256(auth.encode("utf-8")).hexdigest()[:16]
        return f"tok:{digest}"
    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"


def _enforce_in_memory(key: str, max_requests: int, window_seconds: int) -> None:
    now = time.monotonic()
    cutoff = now - float(window_seconds)
    with _mem_lock:
        if len(_mem_windows) > 5000:
            stale = [k for k, dq in _mem_windows.items() if not dq or dq[-1] < cutoff]
            for k in stale:
                _mem_windows.pop(k, None)

        dq = _mem_windows.setdefault(key, deque())
        while dq and dq[0] <= cutoff:
            dq.popleft()

        if len(dq) >= max_requests:
            retry_after = max(1, int(window_seconds - (now - dq[0])) + 1)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded ({max_requests} req/{window_seconds}s).",
                headers={"Retry-After": str(retry_after)},
            )
        dq.append(now)


def rate_limit(max_requests: int = 60, window_seconds: int = 60, scope: str = "api") -> Callable:
    """
    Sliding-window rate limiter keyed by authenticated user_id / auth token / IP.
    Uses Redis when REDIS_URL is configured and reachable; enforces an in-memory
    sliding window otherwise so rate limits stay active in single-instance deployments.
    """

    async def _limiter(request: Request) -> None:
        identity = _resolve_identity(request)
        key = f"lumo:rl:{scope}:{identity}"
        client = _get_redis()

        if client is not None:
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
                return
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("Redis rate limiter error; falling back to in-memory: %s", exc)

        _enforce_in_memory(key, max_requests, window_seconds)

    return _limiter
