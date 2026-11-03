from collections import deque
from dataclasses import dataclass
import time
from typing import Deque, Dict

@dataclass
class RateLimitDecision:
    allowed: bool
    limit_rpm: int
    remaining: int
    reset_after_seconds: int

class SlidingWindowRateLimiter:
    def __init__(self, window_seconds: float = 60.0):
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = {}

    def check_and_record(
        self, key_identifier: str, limit_rpm: int, now: float | None = None
    ) -> RateLimitDecision:
        current_time = now if now is not None else time.monotonic()
        cutoff = current_time - self.window_seconds

        bucket = self._buckets.setdefault(key_identifier, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= limit_rpm:
            oldest = bucket[0]
            reset_sec = max(1, int(self.window_seconds - (current_time - oldest)))
            return RateLimitDecision(
                allowed=False,
                limit_rpm=limit_rpm,
                remaining=0,
                reset_after_seconds=reset_sec,
            )

        bucket.append(current_time)
        remaining = max(0, limit_rpm - len(bucket))
        reset_sec = int(self.window_seconds)
        return RateLimitDecision(
            allowed=True,
            limit_rpm=limit_rpm,
            remaining=remaining,
            reset_after_seconds=reset_sec,
        )

    def reset_key(self, key_identifier: str) -> None:
        self._buckets.pop(key_identifier, None)

api_key_rate_limiter = SlidingWindowRateLimiter()
