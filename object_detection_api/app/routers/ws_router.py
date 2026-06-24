"""WebSocket route mounting."""

from fastapi import APIRouter, WebSocket

from app.controllers.websocket_controller import WebSocketController
from app.core.database import async_session_factory

ws_router = APIRouter()


def create_ws_router(ws_controller: WebSocketController) -> APIRouter:
    """Create WebSocket router with injected controller."""

    @ws_router.websocket("/ws/detect/{client_id}")
    async def websocket_detect(websocket: WebSocket, client_id: str) -> None:
        """WebSocket endpoint for real-time frame detection."""
        await ws_controller.handle_detection_stream(
            websocket=websocket,
            client_id=client_id,
            db_session_factory=async_session_factory,
        )

    return ws_router
