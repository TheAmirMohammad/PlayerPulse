"""Online feature store: latest feature vector per player, keyed by pseudonymous id.

Redis hash ``pp:f:<player_id>`` when ``redis_url`` is set, otherwise a process-local dict with
the same interface (tests, single-process demo). Values are written by ``pipeline.sync_online``
from the offline table, never recomputed here, so online and offline cannot diverge by design.
"""

from __future__ import annotations

from typing import Any, Protocol

PREFIX = "pp:f:"


class OnlineStore(Protocol):
    def put(self, player_id: str, values: dict[str, float]) -> None: ...
    def get(self, player_id: str) -> dict[str, float] | None: ...
    def delete(self, player_id: str) -> None: ...


class MemoryStore:
    def __init__(self) -> None:
        self._d: dict[str, dict[str, float]] = {}

    def put(self, player_id: str, values: dict[str, float]) -> None:
        self._d[player_id] = dict(values)

    def get(self, player_id: str) -> dict[str, float] | None:
        v = self._d.get(player_id)
        return dict(v) if v is not None else None

    def delete(self, player_id: str) -> None:
        self._d.pop(player_id, None)


class RedisStore:
    def __init__(self, client: Any) -> None:
        self.r = client

    def put(self, player_id: str, values: dict[str, float]) -> None:
        key = PREFIX + player_id
        pipe = self.r.pipeline()
        pipe.delete(key)
        pipe.hset(key, mapping={k: repr(float(v)) for k, v in values.items()})
        pipe.execute()

    def get(self, player_id: str) -> dict[str, float] | None:
        raw = self.r.hgetall(PREFIX + player_id)
        if not raw:
            return None
        return {_s(k): float(_s(v)) for k, v in raw.items()}

    def delete(self, player_id: str) -> None:
        self.r.delete(PREFIX + player_id)


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def make_store(redis_url: str) -> OnlineStore:
    if not redis_url:
        return MemoryStore()
    import redis

    return RedisStore(redis.Redis.from_url(redis_url))
