"""SQLAlchemy ORM models for detection logs."""

from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class DetectionLog(Base):
    """ORM model for persisted detection history."""

    __tablename__ = "detection_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    client_id: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, index=True
    )
    model_used: Mapped[str] = mapped_column(String(64), nullable=False)
    num_objects: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    top_label: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    confidence_avg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    inference_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )
