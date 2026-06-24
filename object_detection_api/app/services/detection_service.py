"""Core ML inference service for object detection."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import numpy as np
from loguru import logger

from app.core.config import Settings
from app.models.detection_model import BoundingBox, DetectionObject, DetectionResult
from app.services.detection_postprocess import (
    apply_label_aliases,
    filter_detections,
    nms_detections,
    sort_by_confidence,
)
from app.services.frame_processor import FrameProcessor
from app.services.hand_detector import HandDetector
from app.services.model_loader import ModelLoader


class DetectionService:
    """Orchestrates frame preprocessing, YOLO inference, and hand detection."""

    def __init__(self, model_loader: ModelLoader, settings: Settings) -> None:
        """Initialize detection service with model loader and settings."""
        self._model_loader = model_loader
        self._settings = settings
        self._frame_processor = FrameProcessor(
            max_width=settings.max_frame_width,
            max_height=settings.max_frame_height,
            enable_clahe=settings.enable_frame_enhancement,
            sharpen=settings.enable_frame_enhancement,
        )
        self._hand_detector = (
            HandDetector(model_dir=settings.model_path)
            if settings.enable_hand_detection
            else None
        )
        self._total_frames: int = 0
        self._total_inference_ms: float = 0.0
        self._confidence_override: float | None = None
        self._iou_override: float | None = None

    @property
    def is_ready(self) -> bool:
        """Return True if the underlying model is loaded."""
        return self._model_loader.is_loaded

    @property
    def metrics(self) -> dict[str, float | int | str]:
        """Return aggregated inference metrics."""
        avg_ms = (
            self._total_inference_ms / self._total_frames
            if self._total_frames > 0
            else 0.0
        )
        return {
            "total_frames_processed": self._total_frames,
            "avg_inference_ms": round(avg_ms, 2),
            "active_model": self._model_loader.current_model_name,
        }

    def set_thresholds(
        self,
        confidence: float | None = None,
        iou: float | None = None,
    ) -> None:
        """Override confidence and IoU thresholds for subsequent inferences."""
        if confidence is not None:
            self._confidence_override = confidence
        if iou is not None:
            self._iou_override = iou

    def _effective_confidence(self) -> float:
        """Return active confidence threshold (override or config default)."""
        return self._confidence_override or self._settings.confidence_threshold

    def _parse_yolo_results(
        self,
        result,
        image_width: int,
        image_height: int,
    ) -> list[DetectionObject]:
        """Convert ultralytics Results into DetectionObject list."""
        detections: list[DetectionObject] = []

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self._model_loader.class_names.get(class_id, f"class_{class_id}")
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(
                    DetectionObject(
                        label=label,
                        confidence=confidence,
                        bbox=BoundingBox(
                            x=x1,
                            y=y1,
                            width=x2 - x1,
                            height=y2 - y1,
                        ),
                        color=self._model_loader.get_color_for_label(label, class_id),
                    )
                )

        conf = self._effective_confidence()
        filtered = filter_detections(
            detections,
            global_threshold=conf,
            small_object_threshold=self._settings.small_object_confidence,
        )
        merged = nms_detections(filtered, iou_threshold=self._settings.merge_nms_iou)
        aliased = apply_label_aliases(merged)
        return sort_by_confidence(aliased)

    def _merge_hand_detections(
        self,
        yolo_detections: list[DetectionObject],
        frame: np.ndarray,
    ) -> list[DetectionObject]:
        """Append MediaPipe hand boxes to YOLO results."""
        if self._hand_detector is None or not self._hand_detector.is_enabled:
            return yolo_detections

        hand_dets = self._hand_detector.detect(
            frame,
            min_confidence=self._settings.hand_min_confidence,
        )
        if not hand_dets:
            return yolo_detections

        merged = yolo_detections + hand_dets
        deduped = nms_detections(merged, iou_threshold=self._settings.merge_nms_iou)
        return sort_by_confidence(deduped)

    def _build_result(
        self,
        detections: list[DetectionObject],
        image_width: int,
        image_height: int,
        inference_ms: float,
    ) -> DetectionResult:
        """Build a DetectionResult from a list of detections."""
        return DetectionResult(
            detections=detections,
            inference_ms=round(inference_ms, 2),
            model_name=self._model_loader.current_model_name,
            image_width=image_width,
            image_height=image_height,
            timestamp=datetime.now(timezone.utc),
        )

    def detect_from_frame(self, frame: np.ndarray) -> DetectionResult:
        """
        Run object detection on a single BGR frame.

        Args:
            frame: Raw BGR numpy array.

        Returns:
            DetectionResult with bounding boxes, labels, and timing.
        """
        processed = self._frame_processor.preprocess(frame)
        height, width = processed.shape[:2]

        start = time.perf_counter()
        result = self._model_loader.predict(
            processed,
            confidence=self._confidence_override,
            iou=self._iou_override,
        )
        inference_ms = (time.perf_counter() - start) * 1000

        yolo_dets = self._parse_yolo_results(result, width, height)
        all_dets = self._merge_hand_detections(yolo_dets, processed)

        self._total_frames += 1
        self._total_inference_ms += inference_ms

        return self._build_result(all_dets, width, height, inference_ms)

    async def detect_from_frame_async(self, frame: np.ndarray) -> DetectionResult:
        """
        Async wrapper for detect_from_frame with timeout protection.

        Raises:
            TimeoutError: If inference exceeds configured timeout.
        """
        loop = asyncio.get_event_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(None, self.detect_from_frame, frame),
                timeout=self._settings.inference_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Inference timeout after {}s",
                self._settings.inference_timeout_seconds,
            )
            raise TimeoutError(
                f"Inference exceeded {self._settings.inference_timeout_seconds}s timeout"
            ) from None

    def detect_batch(self, frames: list[np.ndarray]) -> list[DetectionResult]:
        """Run batch detection on multiple frames."""
        processed = self._frame_processor.preprocess_batch(frames)

        start = time.perf_counter()
        results = self._model_loader.predict_batch(
            processed,
            confidence=self._confidence_override,
            iou=self._iou_override,
        )
        total_ms = (time.perf_counter() - start) * 1000
        per_frame_ms = total_ms / len(frames) if frames else 0.0

        detection_results: list[DetectionResult] = []
        for frame, result in zip(processed, results):
            h, w = frame.shape[:2]
            yolo_dets = self._parse_yolo_results(result, w, h)
            all_dets = self._merge_hand_detections(yolo_dets, frame)
            detection_results.append(
                self._build_result(all_dets, w, h, per_frame_ms)
            )
            self._total_frames += 1
            self._total_inference_ms += per_frame_ms

        return detection_results

    def switch_model(self, model_name: str) -> None:
        """Hot-swap the underlying detection model."""
        self._model_loader.switch_model(model_name)

    def close(self) -> None:
        """Release auxiliary detectors."""
        if self._hand_detector is not None:
            self._hand_detector.close()
