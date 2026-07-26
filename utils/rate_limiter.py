"""
Sliding Window Rate Limiter for System Design & API Protection.

Implements an in-memory thread-safe sliding window rate limiter:
  - Tracks request timestamps per key (e.g. client IP or user_id).
  - Automatically cleans up expired timestamps outside the time window.
  - Enforces max_requests per window_seconds.
  - Exposes FastAPI middleware and dependency guards.
"""

import time
import threading
from typing import Dict, List, Tuple
from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse


class SlidingWindowRateLimiter:
    """Thread-safe Sliding Window Rate Limiter."""

    def __init__(self, max_requests: int = 15, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.lock = threading.Lock()
        # Storage format: { key: [timestamp1, timestamp2, ...] }
        self._history: Dict[str, List[float]] = {}

    def is_allowed(self, key: str) -> Tuple[bool, int, int]:
        """
        Check if request for `key` is allowed within current sliding window.

        Returns:
            (allowed: bool, remaining_requests: int, retry_after_seconds: int)
        """
        now = time.time()
        cutoff = now - self.window_seconds

        with self.lock:
            timestamps = self._history.get(key, [])
            # Filter out timestamps older than current window cutoff
            valid_timestamps = [ts for ts in timestamps if ts > cutoff]

            if len(valid_timestamps) >= self.max_requests:
                # Calculate retry_after based on earliest valid timestamp in window
                oldest_in_window = valid_timestamps[0]
                retry_after = int(oldest_in_window + self.window_seconds - now) + 1
                self._history[key] = valid_timestamps
                return False, 0, max(1, retry_after)

            # Record current timestamp and allow
            valid_timestamps.append(now)
            self._history[key] = valid_timestamps
            remaining = self.max_requests - len(valid_timestamps)
            return True, remaining, 0

    def reset(self) -> None:
        """Clear all stored rate limit history."""
        with self.lock:
            self._history.clear()


# Global singleton instance configured for application-wide protection
rate_limiter = SlidingWindowRateLimiter(max_requests=15, window_seconds=60)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    FastAPI Middleware enforcing IP-based sliding window rate limits on API endpoints.
    Excluded routes: /health, static documentation.
    """

    def __init__(self, app, max_requests: int = 15, window_seconds: int = 60):
        super().__init__(app)
        self.limiter = SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=window_seconds)

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        # Skip rate limiting for health check and root endpoints
        if path.startswith("/api/v1/health") or path == "/":
            return await call_next(request)

        # Get client IP address
        client_ip = request.client.host if request.client else "127.0.0.1"
        # Combine path and IP for endpoint-specific limits if needed
        rate_key = f"{client_ip}:{path}"

        allowed, remaining, retry_after = self.limiter.is_allowed(rate_key)

        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Rate limit exceeded",
                    "detail": f"Too many requests. Please try again in {retry_after} seconds.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.limiter.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
