
"""
LUMO Platform — Bounded In-Memory Sliding-Window Rate Limiter

Important:
This limiter is process-local. Production deployments with multiple
workers or instances must use a shared Redis-backed rate limiter
or enforce equivalent limits at the trusted API gateway.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """
    Process-local sliding-window limiter with bounded bucket storage.

    Do not treat this implementation as a distributed production
    rate-limiting solution.
    """

    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        max_buckets: int = 10000,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1.")

        if window_seconds < 1:
            raise ValueError("window_seconds must be at least 1.")

        if max_buckets < 1:
            raise ValueError("max_buckets must be at least 1.")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_buckets = max_buckets

        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._last_seen: Dict[str, float] = {}
        self._last_cleanup = time.monotonic()
        self._lock = Lock()

    def _cleanup_expired(self, now: float) -> None:
        """
        Remove expired request timestamps and stale empty buckets.
        Must be called while holding self._lock.
        """
        cutoff = now - self.window_seconds

        expired_keys = []

        for key, bucket in self._buckets.items():
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if not bucket:
                expired_keys.append(key)

        for key in expired_keys:
            self._buckets.pop(key, None)
            self._last_seen.pop(key, None)

        self._last_cleanup = now

    def check(
        self,
        request: Request,
        key_suffix: str = "",
    ) -> None:
        """
        Check and record a request.

        The caller must ensure request.client is populated using
        a trusted proxy configuration. Do not trust arbitrary
        forwarded IP headers from public clients.
        """
        client_ip = (
            request.client.host
            if request.client
            else "unknown"
        )

        bucket_key = (
            f"{client_ip}:{request.url.path}:{key_suffix}"
        )

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            # Periodically remove expired entries.
            if now - self._last_cleanup >= min(
                30,
                self.window_seconds,
            ):
                self._cleanup_expired(now)

            bucket = self._buckets.get(bucket_key)

            if bucket is None:
                # Bound memory usage. Reject new unique buckets
                # rather than silently allowing untracked requests.
                if len(self._buckets) >= self.max_buckets:
                    self._cleanup_expired(now)

                if len(self._buckets) >= self.max_buckets:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=(
                            "Rate limiter capacity reached. "
                            "Please retry later."
                        ),
                    )

                bucket = deque()
                self._buckets[bucket_key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(
                    1,
                    int(
                        self.window_seconds
                        - (now - bucket[0])
                    ),
                )

                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        f"Rate limit exceeded: "
                        f"{self.max_requests} requests per "
                        f"{self.window_seconds} seconds."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )

            bucket.append(now)
            self._last_seen[bucket_key] = now

    def reset(self) -> None:
        """Clear all buckets. Intended for tests only."""
        with self._lock:
            self._buckets.clear()
            self._last_seen.clear()
            self._last_cleanup = time.monotonic()


auth_rate_limiter = SlidingWindowRateLimiter(
    max_requests=15,
    window_seconds=60,
    max_buckets=10000,
)
