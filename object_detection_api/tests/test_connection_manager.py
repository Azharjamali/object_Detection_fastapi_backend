"""Unit tests for connection manager."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.controllers.connection_manager import ConnectionManager, ClientSession
from app.core.config import Settings


@pytest.fixture
def manager() -> ConnectionManager:
    """Return a connection manager with test settings."""
    settings = Settings(_env_file=None, max_ws_connections=5, frame_skip_count=2)
    return ConnectionManager(settings)


class TestConnectionManager:
    """Tests for WebSocket connection management."""

    def test_active_count_starts_at_zero(self, manager: ConnectionManager) -> None:
        """No connections should be active initially."""
        assert manager.active_count == 0

    def test_should_process_frame_respects_skip_count(
        self, manager: ConnectionManager
    ) -> None:
        """Frame skip count should alternate processing."""
        session = ClientSession(
            client_id="test",
            websocket=MagicMock(),
        )
        assert manager.should_process_frame(session) is False  # frame 1 skipped
        assert manager.should_process_frame(session) is True   # frame 2 processed
        assert manager.should_process_frame(session) is False  # frame 3 skipped

    def test_get_session_returns_none_for_unknown(
        self, manager: ConnectionManager
    ) -> None:
        """Unknown client should return None."""
        assert manager.get_session("unknown") is None

    @pytest.mark.asyncio
    async def test_connect_and_disconnect(self, manager: ConnectionManager) -> None:
        """Connect should increment count, disconnect should decrement."""
        ws = AsyncMock()
        session = await manager.connect("client-1", ws)
        assert manager.active_count == 1
        assert session.client_id == "client-1"
        await manager.disconnect("client-1")
        assert manager.active_count == 0

    @pytest.mark.asyncio
    async def test_max_connections_rejected(self, manager: ConnectionManager) -> None:
        """Connecting beyond max should raise ConnectionRefusedError."""
        for i in range(5):
            await manager.connect(f"client-{i}", AsyncMock())

        with pytest.raises(ConnectionRefusedError):
            await manager.connect("client-overflow", AsyncMock())
