"""Pydantic request/response schemas for detection API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    x: float
    y: float
    width: float
    height: float


class DetectionObject(BaseModel):
    """Single detected object with label, confidence, and bounding box."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    color: str


class DetectionResult(BaseModel):
    """Complete detection inference result for a single frame or image."""

    detections: list[DetectionObject]
    inference_ms: float
    model_name: str
    image_width: int
    image_height: int
    timestamp: datetime


class WebSocketMessage(BaseModel):
    """Incoming WebSocket message from Flutter client."""

    type: Literal["frame", "config", "ping"]
    frame_data: str | None = None
    confidence_threshold: float | None = 0.5
    model: str | None = None
    iou_threshold: float | None = None


class WebSocketDetectionResponse(BaseModel):
    """Outgoing WebSocket detection response."""

    type: Literal["detection"] = "detection"
    data: DetectionResult
    fps: float | None = None


class WebSocketErrorResponse(BaseModel):
    """Outgoing WebSocket error response."""

    type: Literal["error"] = "error"
    message: str
    code: int = 400


class WebSocketPongResponse(BaseModel):
    """Outgoing WebSocket pong heartbeat response."""

    type: Literal["pong"] = "pong"
    server_time: datetime


class Base64DetectionRequest(BaseModel):
    """Request body for base64 image detection endpoint."""

    image_base64: str
    confidence_threshold: float | None = None
    iou_threshold: float | None = None


class ModelSwitchRequest(BaseModel):
    """Request body for hot-swapping the active detection model."""

    model_name: str = Field(..., examples=["yolov8n", "yolov8s", "yolov11n"])


class ModelInfo(BaseModel):
    """Information about a loaded or available model."""

    name: str
    is_active: bool
    device: str
    num_classes: int | None = None


class DetectionHistoryItem(BaseModel):
    """Single detection log entry from the database."""

    id: int
    client_id: str | None
    model_used: str
    num_objects: int
    top_label: str | None
    confidence_avg: float | None
    inference_ms: float
    created_at: datetime

    model_config = {"from_attributes": True}


class PaginatedHistoryResponse(BaseModel):
    """Paginated list of detection history records."""

    items: list[DetectionHistoryItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class HealthResponse(BaseModel):
    """Health check response with service and model status."""

    status: str
    model_loaded: bool
    model_name: str | None
    device: str | None
    num_classes: int | None
    active_ws_connections: int
    redis_connected: bool
    database_connected: bool


class MetricsResponse(BaseModel):
    """Aggregated detection metrics."""

    total_detections: int
    avg_inference_ms: float
    total_frames_processed: int
    active_model: str
