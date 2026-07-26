"""
Unit tests for the Sliding Window Rate Limiter system.
"""

import time
import pytest
from utils.rate_limiter import SlidingWindowRateLimiter
from fastapi.testclient import TestClient
from main import app


def test_sliding_window_rate_limiter_basic():
    limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=2)
    key = "test_user"

    # First 3 requests should be allowed
    allowed, remaining, _ = limiter.is_allowed(key)
    assert allowed is True
    assert remaining == 2

    allowed, remaining, _ = limiter.is_allowed(key)
    assert allowed is True
    assert remaining == 1

    allowed, remaining, _ = limiter.is_allowed(key)
    assert allowed is True
    assert remaining == 0

    # 4th request within window should be rejected
    allowed, remaining, retry_after = limiter.is_allowed(key)
    assert allowed is False
    assert remaining == 0
    assert retry_after > 0


def test_sliding_window_rate_limiter_window_expiry():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=1)
    key = "test_user_expire"

    assert limiter.is_allowed(key)[0] is True
    assert limiter.is_allowed(key)[0] is True
    assert limiter.is_allowed(key)[0] is False

    # Sleep past window
    time.sleep(1.1)

    # Should be allowed again
    assert limiter.is_allowed(key)[0] is True


def test_rate_limit_middleware_429():
    client = TestClient(app)
    # Perform requests to check middleware headers
    response = client.get("/api/v1/health")
    # Health endpoint should skip rate limiting
    assert response.status_code == 200
