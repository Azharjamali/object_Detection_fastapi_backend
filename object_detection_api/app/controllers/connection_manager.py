"""WebSocket connection manager for Flutter clients."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from fastapi import WebSocket
from loguru import logger
from redis.asyncio import Redis

from app.core.config import Settings


@dataclass
class ClientSession:
    """Tracks per-client WebSocket session state."""

    client_id: str
    websocket: WebSocket
    connected_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    frames_received: int = 0
    frames_processed: int = 0
    frames_skipped: int = 0
    last_frame_time: float = field(default_factory=time.time)
    confidence_threshold: float = 0.5
    iou_threshold: float | None = None
    frame_counter: int = 0


class ConnectionManager:
    """Manages active WebSocket connections with Redis-backed session tracking."""

    def __init__(self, settings: Settings, redis: Redis | None = None) -> None:
        """Initialize connection manager with settings and optional Redis client."""
        self._settings = settings
        self._redis = redis
        self._connections: dict[str, ClientSession] = {}
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        """Return the number of active WebSocket connections."""
        return len(self._connections)

    async def connect(self, client_id: str, websocket: WebSocket) -> ClientSession:
        """
        Accept a new WebSocket connection.

        Raises:
            ConnectionRefusedError: If max connections limit is reached.
        """
        async with self._lock:
            if len(self._connections) >= self._settings.max_ws_connections:
                raise ConnectionRefusedError(
                    f"Max connections ({self._settings.max_ws_connections}) reached"
                )

            old_session = self._connections.get(client_id)
            if old_session is not None:
                logger.info(
                    "Replacing existing WebSocket for client '{}'", client_id
                )
                try:
                    await old_session.websocket.close(
                        code=1000,
                        reason="Replaced by new connection",
                    )
                except Exception:
                    pass

            await websocket.accept()
            session = ClientSession(
                client_id=client_id,
                websocket=websocket,
                confidence_threshold=self._settings.confidence_threshold,
                iou_threshold=self._settings.iou_threshold,
            )
            self._connections[client_id] = session

            if self._redis:
                await self._redis.sadd("ws:active_clients", client_id)
                await self._redis.hset(
                    f"ws:session:{client_id}",
                    mapping={"connected_at": session.connected_at.isoformat()},
                )

            logger.info(
                "Client '{}' connected — {} active connections",
                client_id,
                self.active_count,
            )
            return session

    async def disconnect(
        self, client_id: str, websocket: WebSocket | None = None
    ) -> None:
        """Remove a client connection and log session stats."""
        async with self._lock:
            session = self._connections.get(client_id)
            if session is None:
                return

            if websocket is not None and session.websocket is not websocket:
                logger.debug(
                    "Ignoring stale disconnect for client '{}' (connection replaced)",
                    client_id,
                )
                return

            session = self._connections.pop(client_id)

            duration = (datetime.now(timezone.utc) - session.connected_at).total_seconds()
            logger.info(
                "Client '{}' disconnected — duration={:.1f}s, received={}, processed={}, skipped={}",
                client_id,
                duration,
                session.frames_received,
                session.frames_processed,
                session.frames_skipped,
            )

            if self._redis:
                await self._redis.srem("ws:active_clients", client_id)
                await self._redis.delete(f"ws:session:{client_id}")

    def get_session(self, client_id: str) -> ClientSession | None:
        """Return the session for a client_id, or None if not connected."""
        return self._connections.get(client_id)

    async def send_json(self, client_id: str, data: dict) -> None:
        """Send a JSON message to a specific client."""
        session = self._connections.get(client_id)
        if session is None:
            return
        await session.websocket.send_text(json.dumps(data, default=str))

    async def send_error(self, client_id: str, message: str, code: int = 400) -> None:
        """Send a structured error message to a client."""
        await self.send_json(
            client_id,
            {"type": "error", "message": message, "code": code},
        )

    def should_process_frame(self, session: ClientSession) -> bool:
        """Return True if this frame should be processed (respects frame_skip_count)."""
        session.frame_counter += 1
        return session.frame_counter % self._settings.frame_skip_count == 0

    def calculate_fps(self, session: ClientSession) -> float:
        """Calculate approximate FPS based on recent frame timing."""
        now = time.time()
        elapsed = now - session.last_frame_time
        session.last_frame_time = now
        if elapsed <= 0:
            return 0.0
        return round(1.0 / elapsed, 1)

    async def check_rate_limit(self, client_id: str) -> bool:
        """
        Check if client is within rate limit using Redis sliding window.

        Returns:
            True if within limit, False if rate limited.
        """
        if self._redis is None:
            return True

        key = f"ws:ratelimit:{client_id}"
        count = await self._redis.incr(key)
        if count == 1:
            await self._redis.expire(key, 60)
        return count <= self._settings.ws_rate_limit_per_minute

    async def disconnect_all(self) -> None:
        """Gracefully close all active WebSocket connections."""
        client_ids = list(self._connections.keys())
        for client_id in client_ids:
            session = self._connections.get(client_id)
            if session:
                try:
                    await session.websocket.close(code=1001, reason="Server shutdown")
                except Exception:
                    pass
            await self.disconnect(client_id)
        logger.info("All WebSocket connections closed")
