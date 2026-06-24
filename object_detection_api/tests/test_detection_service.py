"""Unit tests for detection service."""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.models.detection_model import DetectionResult
from app.services.detection_service import DetectionService


def _make_mock_result(num_detections: int = 1) -> MagicMock:
    """Build a mock ultralytics Results object."""
    result = MagicMock()
    if num_detections == 0:
        result.boxes = None
        return result

    boxes = []
    for i in range(num_detections):
        box = MagicMock()
        box.cls = [float(i)]
        box.conf = [0.9 - i * 0.1]
        box.xyxy = [np.array([10.0, 20.0, 110.0, 120.0])]
        boxes.append(box)

    result.boxes = boxes
    return result


class TestDetectionService:
    """Tests for DetectionService inference logic."""

    def test_is_ready_when_model_loaded(
        self, detection_service: DetectionService
    ) -> None:
        """Service should report ready when model is loaded."""
        assert detection_service.is_ready is True

    def test_detect_from_frame_returns_result(
        self,
        detection_service: DetectionService,
        mock_model_loader: MagicMock,
        sample_frame: np.ndarray,
    ) -> None:
        """detect_from_frame should return a DetectionResult."""
        mock_model_loader.predict.return_value = _make_mock_result(2)
        result = detection_service.detect_from_frame(sample_frame)

        assert isinstance(result, DetectionResult)
        assert len(result.detections) == 2
        assert result.model_name == "yolov8n"
        assert result.inference_ms >= 0

    def test_detect_from_frame_empty(
        self,
        detection_service: DetectionService,
        mock_model_loader: MagicMock,
        sample_frame: np.ndarray,
    ) -> None:
        """Empty detection result should return zero objects."""
        mock_model_loader.predict.return_value = _make_mock_result(0)
        result = detection_service.detect_from_frame(sample_frame)
        assert len(result.detections) == 0

    def test_metrics_tracking(
        self,
        detection_service: DetectionService,
        mock_model_loader: MagicMock,
        sample_frame: np.ndarray,
    ) -> None:
        """Metrics should increment after each detection."""
        mock_model_loader.predict.return_value = _make_mock_result(1)
        detection_service.detect_from_frame(sample_frame)
        detection_service.detect_from_frame(sample_frame)

        metrics = detection_service.metrics
        assert metrics["total_frames_processed"] == 2
        assert metrics["avg_inference_ms"] >= 0

    def test_set_thresholds(
        self, detection_service: DetectionService
    ) -> None:
        """Threshold overrides should be stored."""
        detection_service.set_thresholds(confidence=0.7, iou=0.3)
        assert detection_service._confidence_override == 0.7
        assert detection_service._iou_override == 0.3

    @pytest.mark.asyncio
    async def test_detect_from_frame_async(
        self,
        detection_service: DetectionService,
        mock_model_loader: MagicMock,
        sample_frame: np.ndarray,
    ) -> None:
        """Async detection should return same result as sync."""
        mock_model_loader.predict.return_value = _make_mock_result(1)
        result = await detection_service.detect_from_frame_async(sample_frame)
        assert isinstance(result, DetectionResult)
        assert len(result.detections) == 1

    def test_parse_bbox_dimensions(
        self,
        detection_service: DetectionService,
        mock_model_loader: MagicMock,
        sample_frame: np.ndarray,
    ) -> None:
        """Bounding box width/height should be computed correctly."""
        mock_model_loader.predict.return_value = _make_mock_result(1)
        result = detection_service.detect_from_frame(sample_frame)
        bbox = result.detections[0].bbox
        assert bbox.width == pytest.approx(100.0)
        assert bbox.height == pytest.approx(100.0)
