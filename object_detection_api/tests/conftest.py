"""Pytest configuration and shared fixtures."""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from app.core.config import Settings
from app.services.detection_service import DetectionService


@pytest.fixture
def settings() -> Settings:
    """Return test settings with CPU-only inference."""
    return Settings(
        _env_file=None,
        model_name="yolov8n",
        enable_gpu=False,
        confidence_threshold=0.5,
        iou_threshold=0.45,
        inference_timeout_seconds=5.0,
    )


@pytest.fixture
def sample_frame() -> np.ndarray:
    """Return a dummy BGR frame for testing."""
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def mock_model_loader(settings: Settings) -> MagicMock:
    """Return a mocked ModelLoader."""
    loader = MagicMock()
    loader.is_loaded = True
    loader.current_model_name = "yolov8n"
    loader.device = "cpu"
    loader.class_names = {0: "person", 1: "car"}
    loader.get_color_for_class.return_value = "#FF3838"
    return loader


@pytest.fixture
def detection_service(
    mock_model_loader: MagicMock, settings: Settings
) -> DetectionService:
    """Return a DetectionService with mocked model loader."""
    return DetectionService(mock_model_loader, settings)
