"""Application configuration via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.core.vocab_classes import DEFAULT_OPEN_VOCAB_CLASSES


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Object Detection API"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # Model — YOLO-World for bags, AC, LCD screens, and 100+ custom classes
    model_path: str = "ml_models"
    model_size: Literal["n", "s", "m", "l", "x"] = "l"
    model_name: str = "yolov8l-worldv2"
    confidence_threshold: float = Field(default=0.28, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    inference_img_size: int = Field(default=1280, ge=320, le=1920)
    max_detections: int = Field(default=150, ge=1, le=300)
    enable_gpu: bool = True
    inference_timeout_seconds: float = 15.0

    # Open-vocabulary class list (used with *-world* models)
    open_vocab_classes: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_OPEN_VOCAB_CLASSES)
    )

    # Accuracy enhancements
    enable_hand_detection: bool = True
    hand_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    enable_frame_enhancement: bool = True
    max_frame_width: int = Field(default=1920, ge=640)
    max_frame_height: int = Field(default=1080, ge=480)
    small_object_confidence: float = Field(default=0.20, ge=0.0, le=1.0)
    merge_nms_iou: float = Field(default=0.5, ge=0.0, le=1.0)

    # WebSocket
    max_ws_connections: int = Field(default=100, ge=1)
    frame_skip_count: int = Field(default=1, ge=1)
    ws_heartbeat_interval: int = Field(default=30, ge=5)
    ws_rate_limit_per_minute: int = Field(default=120, ge=1)

    # Database
    database_url: str = (
        "postgresql+asyncpg://postgres:postgres@localhost:5432/object_detection"
    )

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # CORS
    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:8080",
            "http://127.0.0.1:3000",
        ]
    )

    # JWT
    jwt_secret_key: str = "change-me-in-production-use-a-long-random-string"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # Workers
    uvicorn_workers: int = 1

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def parse_allowed_origins(cls, value: str | list[str]) -> list[str]:
        """Parse comma-separated origins from env string."""
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("open_vocab_classes", mode="before")
    @classmethod
    def parse_open_vocab_classes(cls, value: str | list[str]) -> list[str]:
        """Parse comma-separated open-vocab class names from env string."""
        if isinstance(value, str):
            return [c.strip() for c in value.split(",") if c.strip()]
        return value

    @property
    def is_world_model(self) -> bool:
        """Return True if the configured model is a YOLO-World open-vocab model."""
        return "world" in self.model_name.lower()

    @property
    def default_model_filename(self) -> str:
        """Return the default YOLO model filename based on model_name and size."""
        if self.model_name.startswith("yolo"):
            return f"{self.model_name}.pt"
        return f"yolov8{self.model_size}.pt"

    @property
    def device(self) -> str:
        """Return compute device string based on GPU availability setting."""
        if not self.enable_gpu:
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
