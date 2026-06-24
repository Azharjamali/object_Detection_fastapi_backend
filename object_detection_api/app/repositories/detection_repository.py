"""Database CRUD operations for detection history."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_model import DetectionLog
from app.models.detection_model import DetectionResult


class DetectionRepository:
    """Async repository for detection log persistence and queries."""

    def __init__(self, session: AsyncSession) -> None:
        """Bind repository to an async database session."""
        self._session = session

    async def save_detection(
        self,
        result: DetectionResult,
        client_id: str | None = None,
    ) -> DetectionLog:
        """Persist a detection result to the database."""
        num_objects = len(result.detections)
        top_label = result.detections[0].label if result.detections else None
        confidence_avg = (
            sum(d.confidence for d in result.detections) / num_objects
            if num_objects > 0
            else None
        )

        log = DetectionLog(
            client_id=client_id,
            model_used=result.model_name,
            num_objects=num_objects,
            top_label=top_label,
            confidence_avg=confidence_avg,
            inference_ms=result.inference_ms,
        )
        self._session.add(log)
        await self._session.flush()
        await self._session.refresh(log)
        return log

    async def get_history(
        self,
        page: int = 1,
        page_size: int = 20,
        client_id: str | None = None,
    ) -> tuple[list[DetectionLog], int]:
        """Return paginated detection history, optionally filtered by client_id."""
        query = select(DetectionLog)
        count_query = select(func.count()).select_from(DetectionLog)

        if client_id:
            query = query.where(DetectionLog.client_id == client_id)
            count_query = count_query.where(DetectionLog.client_id == client_id)

        total_result = await self._session.execute(count_query)
        total = total_result.scalar() or 0

        offset = (page - 1) * page_size
        query = (
            query.order_by(DetectionLog.created_at.desc())
            .offset(offset)
            .limit(page_size)
        )
        result = await self._session.execute(query)
        items = list(result.scalars().all())
        return items, total

    async def get_metrics(self) -> dict[str, float | int]:
        """Return aggregated metrics across all detection logs."""
        count_result = await self._session.execute(
            select(func.count()).select_from(DetectionLog)
        )
        total = count_result.scalar() or 0

        avg_result = await self._session.execute(
            select(func.avg(DetectionLog.inference_ms))
        )
        avg_ms = avg_result.scalar() or 0.0

        objects_result = await self._session.execute(
            select(func.sum(DetectionLog.num_objects))
        )
        total_objects = objects_result.scalar() or 0

        return {
            "total_detections": int(total_objects),
            "avg_inference_ms": round(float(avg_ms), 2),
            "total_frames_processed": int(total),
        }
