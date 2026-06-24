"""HTTP REST endpoints for object detection."""

from __future__ import annotations

import asyncio
import math
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import (
    DetectionRepoDep,
    DetectionServiceDep,
    DetectionServiceSwitchDep,
    ModelLoaderDep,
    ModelLoaderSwitchDep,
    get_connection_manager,
    get_db_session,
    get_model_loader_optional,
)
from app.models.detection_model import (
    Base64DetectionRequest,
    DetectionHistoryItem,
    DetectionResult,
    HealthResponse,
    MetricsResponse,
    ModelInfo,
    ModelSwitchRequest,
    PaginatedHistoryResponse,
)
from app.repositories.detection_repository import DetectionRepository
from app.utils.image_utils import decode_base64_image, decode_image_bytes

router = APIRouter(prefix="/api/v1", tags=["detection"])


def _ok(data: Any, message: str = "Success") -> dict[str, Any]:
    """Build a standardized success response dict."""
    return {"success": True, "message": message, "data": data}


async def _persist_detection(
    repo: DetectionRepository,
    session: AsyncSession,
    result: DetectionResult,
    client_id: str | None,
) -> None:
    """Save detection log; rollback session if persistence is unavailable."""
    try:
        await repo.save_detection(result, client_id=client_id)
    except Exception as exc:
        logger.warning("Failed to persist detection log: {}", exc)
        await session.rollback()


@router.post("/detect/image")
async def detect_image(
    detection_service: DetectionServiceDep,
    repo: DetectionRepoDep,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    file: UploadFile = File(...),
    confidence_threshold: float | None = Query(default=None, ge=0.0, le=1.0),
    client_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Upload an image file and return object detections."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be an image",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file uploaded",
        )

    try:
        frame = decode_image_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if confidence_threshold is not None:
        detection_service.set_thresholds(confidence=confidence_threshold)

    try:
        result = await detection_service.detect_from_frame_async(frame)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            detail=str(exc),
        ) from exc

    await _persist_detection(repo, session, result, client_id)

    return _ok(result.model_dump(mode="json"), "Detection completed")


@router.post("/detect/base64")
async def detect_base64(
    request: Base64DetectionRequest,
    detection_service: DetectionServiceDep,
    repo: DetectionRepoDep,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    client_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Accept a base64-encoded image and return object detections."""
    try:
        frame = decode_base64_image(request.image_base64)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    detection_service.set_thresholds(
        confidence=request.confidence_threshold,
        iou=request.iou_threshold,
    )

    try:
        result = await detection_service.detect_from_frame_async(frame)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            detail=str(exc),
        ) from exc

    await _persist_detection(repo, session, result, client_id)

    return _ok(result.model_dump(mode="json"), "Detection completed")


@router.get("/detect/history")
async def get_detection_history(
    repo: DetectionRepoDep,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    client_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return paginated detection history logs."""
    items, total = await repo.get_history(
        page=page, page_size=page_size, client_id=client_id
    )
    total_pages = math.ceil(total / page_size) if total > 0 else 0

    response = PaginatedHistoryResponse(
        items=[DetectionHistoryItem.model_validate(item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )
    return _ok(response.model_dump(mode="json"), "History retrieved")


@router.get("/models")
async def list_models(model_loader: ModelLoaderDep) -> dict[str, Any]:
    """List available and currently loaded detection models."""
    available = model_loader.list_available_models()
    models = [
        ModelInfo(
            name=name,
            is_active=name == model_loader.current_model_name,
            device=model_loader.device,
            num_classes=(
                model_loader.num_classes
                if name == model_loader.current_model_name
                else None
            ),
        )
        for name in available
    ]
    return _ok([m.model_dump() for m in models], "Models listed")


@router.post("/models/switch")
async def switch_model(
    request: ModelSwitchRequest,
    detection_service: DetectionServiceSwitchDep,
    model_loader: ModelLoaderSwitchDep,
) -> dict[str, Any]:
    """Hot-swap the active detection model."""
    try:
        # Model download/load is blocking — run in thread pool
        await asyncio.to_thread(detection_service.switch_model, request.model_name)
    except Exception as exc:
        logger.error("Model switch failed: {}", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to switch model: {exc}",
        ) from exc

    return _ok(
        {
            "model_name": model_loader.current_model_name,
            "device": model_loader.device,
            "num_classes": model_loader.num_classes,
        },
        f"Switched to {request.model_name}",
    )


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Health check with model and service status."""
    from app.core.database import engine
    from app.core.dependencies import _redis_client
    from sqlalchemy import text

    model_loader = get_model_loader_optional()
    try:
        manager = get_connection_manager()
        active_ws = manager.active_count
    except HTTPException:
        active_ws = 0

    db_connected = False
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            db_connected = True
    except Exception:
        pass

    redis_connected = False
    if _redis_client is not None:
        try:
            await _redis_client.ping()
            redis_connected = True
        except Exception:
            pass

    is_loaded = model_loader is not None and model_loader.is_loaded
    health = HealthResponse(
        status="healthy" if is_loaded else "degraded",
        model_loaded=is_loaded,
        model_name=model_loader.current_model_name if is_loaded else None,
        device=model_loader.device if is_loaded else None,
        num_classes=model_loader.num_classes if is_loaded else None,
        active_ws_connections=active_ws,
        redis_connected=redis_connected,
        database_connected=db_connected,
    )
    return _ok(health.model_dump(mode="json"), "Health check")


@router.get("/metrics")
async def get_metrics(
    detection_service: DetectionServiceDep,
    repo: DetectionRepoDep,
) -> dict[str, Any]:
    """Return aggregated detection metrics."""
    db_metrics = await repo.get_metrics()
    service_metrics = detection_service.metrics

    metrics = MetricsResponse(
        total_detections=int(db_metrics["total_detections"]),
        avg_inference_ms=float(db_metrics["avg_inference_ms"]),
        total_frames_processed=int(db_metrics["total_frames_processed"]),
        active_model=str(service_metrics["active_model"]),
    )
    return _ok(metrics.model_dump(mode="json"), "Metrics retrieved")
