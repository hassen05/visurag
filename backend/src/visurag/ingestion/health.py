"""Redis readiness probe adapter."""

from __future__ import annotations

import redis

from visurag.domain.health import DependencyStatus, HealthStatus


class RedisHealthProbe:
    """Checks Redis reachability with bounded socket timeouts."""

    name = "redis"

    def __init__(self, redis_url: str, timeout_seconds: float = 3.0) -> None:
        self._redis_url = redis_url
        self._timeout_seconds = timeout_seconds

    def check(self) -> DependencyStatus:
        client: redis.Redis | None = None
        try:
            client = redis.Redis.from_url(
                self._redis_url,
                socket_connect_timeout=self._timeout_seconds,
                socket_timeout=self._timeout_seconds,
            )
            if client.ping():
                return DependencyStatus(name=self.name, status=HealthStatus.OK)
            return DependencyStatus(
                name=self.name,
                status=HealthStatus.UNAVAILABLE,
                detail="Redis ping returned false",
            )
        except Exception:
            return DependencyStatus(
                name=self.name,
                status=HealthStatus.UNAVAILABLE,
                detail="Redis connection failed",
            )
        finally:
            if client is not None:
                client.close()
