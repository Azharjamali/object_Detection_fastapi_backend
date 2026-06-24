"""WebSocket handlers for real-time object detection."""

import asyncio
import json
from datetime import datetime, timezone

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger
from pydantic import ValidationError

from app.controllers.connection_manager import ConnectionManager
from app.core.config import Settings
from app.models.detection_model import (
    WebSocketDetectionResponse,
    WebSocketMessage,
    WebSocketPongResponse,
)
from app.repositories.detection_repository import DetectionRepository
from app.services.detection_service import DetectionService
from app.utils.image_utils import decode_base64_image


class WebSocketController:
    """Handles WebSocket detection sessions for Flutter clients."""

    def __init__(
        self,
        connection_manager: ConnectionManager,
        detection_service: DetectionService,
        settings: Settings,
    ) -> None:
        """Initialize WebSocket controller with required dependencies."""
        self._manager = connection_manager
        self._detection_service = detection_service
        self._settings = settings

    async def handle_detection_stream(
        self,
        websocket: WebSocket,
        client_id: str,
        db_session_factory,
    ) -> None:
        """
        Main WebSocket handler for /ws/detect/{client_id}.

        Accepts frame/config/ping messages and returns detection results.
        """
        try:
            session = await self._manager.connect(client_id, websocket)
        except ConnectionRefusedError as exc:
            await websocket.close(code=1008, reason=str(exc))
            return

        heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(client_id)
        )

        try:
            while True:
                raw = await websocket.receive_text()

                if not await self._manager.check_rate_limit(client_id):
                    await self._manager.send_error(
                        client_id, "Rate limit exceeded", code=429
                    )
                    continue

                try:
                    payload = json.loads(raw)
                    message = WebSocketMessage.model_validate(payload)
                except (json.JSONDecodeError, ValidationError) as exc:
                    await self._manager.send_error(
                        client_id, f"Invalid message format: {exc}", code=400
                    )
                    continue

                if message.type == "ping":
                    pong = WebSocketPongResponse(
                        server_time=datetime.now(timezone.utc)
                    )
                    await self._manager.send_json(
                        client_id, pong.model_dump(mode="json")
                    )
                    continue

                if message.type == "config":
                    await self._handle_config(client_id, message)
                    continue

                if message.type == "frame":
                    await self._handle_frame(
                        client_id, session, message, db_session_factory
                    )

        except WebSocketDisconnect:
            logger.info("WebSocket disconnected for client '{}'", client_id)
        except Exception as exc:
            logger.exception("WebSocket error for client '{}': {}", client_id, exc)
            try:
                await self._manager.send_error(client_id, str(exc), code=500)
            except Exception:
                pass
        finally:
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
            await self._manager.disconnect(client_id, websocket)

    async def _handle_config(self, client_id: str, message: WebSocketMessage) -> None:
        """Process a config message to update thresholds or switch model."""
        session = self._manager.get_session(client_id)
        if session is None:
            return

        if message.confidence_threshold is not None:
            session.confidence_threshold = message.confidence_threshold
            self._detection_service.set_thresholds(
                confidence=message.confidence_threshold
            )

        if message.iou_threshold is not None:
            session.iou_threshold = message.iou_threshold
            self._detection_service.set_thresholds(iou=message.iou_threshold)

        if message.model:
            try:
                self._detection_service.switch_model(message.model)
                await self._manager.send_json(
                    client_id,
                    {
                        "type": "config_ack",
                        "model": message.model,
                        "message": f"Switched to {message.model}",
                    },
                )
            except Exception as exc:
                await self._manager.send_error(
                    client_id, f"Model switch failed: {exc}", code=400
                )

    async def _handle_frame(
        self,
        client_id: str,
        session,
        message: WebSocketMessage,
        db_session_factory,
    ) -> None:
        """Process an incoming frame message."""
        session.frames_received += 1

        if not self._manager.should_process_frame(session):
            session.frames_skipped += 1
            return

        if not message.frame_data:
            await self._manager.send_error(
                client_id, "Missing frame_data in frame message", code=400
            )
            return

        try:
            frame = decode_base64_image(message.frame_data)
        except ValueError as exc:
            await self._manager.send_error(client_id, str(exc), code=400)
            return

        if message.confidence_threshold is not None:
            self._detection_service.set_thresholds(
                confidence=message.confidence_threshold
            )

        try:
            result = await self._detection_service.detect_from_frame_async(frame)
        except TimeoutError:
            await self._manager.send_error(
                client_id, "Inference timeout — frame skipped", code=408
            )
            return

        session.frames_processed += 1
        fps = self._manager.calculate_fps(session)

        response = WebSocketDetectionResponse(data=result, fps=fps)
        await self._manager.send_json(client_id, response.model_dump(mode="json"))

        # Persist detection log asynchronously
        try:
            async with db_session_factory() as db_session:
                repo = DetectionRepository(db_session)
                await repo.save_detection(result, client_id=client_id)
                await db_session.commit()
        except Exception as exc:
            logger.warning("Failed to save detection log: {}", exc)

    async def _heartbeat_loop(self, client_id: str) -> None:
        """Send periodic ping messages to keep the connection alive."""
        interval = self._settings.ws_heartbeat_interval
        while True:
            await asyncio.sleep(interval)
            session = self._manager.get_session(client_id)
            if session is None:
                break
            try:
                pong = WebSocketPongResponse(server_time=datetime.now(timezone.utc))
                await self._manager.send_json(
                    client_id, pong.model_dump(mode="json")
                )
            except Exception:
                break
