"""MediaPipe hand detection — supplements YOLO for accurate hand localisation."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from app.models.detection_model import BoundingBox, DetectionObject

HAND_COLOR = "#00D4FF"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


class HandDetector:
    """Detects hands using MediaPipe Tasks API and returns bounding boxes."""

    def __init__(
        self,
        model_dir: str = "ml_models",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.4,
        max_num_hands: int = 2,
    ) -> None:
        """Initialize MediaPipe HandLandmarker (Tasks API)."""
        self._enabled = False
        self._landmarker = None
        self._mp = None
        self._model_dir = Path(model_dir)

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            model_path = self._ensure_model_file()
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._mp = mp
            self._enabled = True
            logger.info("MediaPipe hand detector initialized (Tasks API)")
        except Exception as exc:
            logger.warning("Hand detection disabled: {}", exc)

    def _ensure_model_file(self) -> Path:
        """Download hand landmarker model if not present locally."""
        self._model_dir.mkdir(parents=True, exist_ok=True)
        model_path = self._model_dir / "hand_landmarker.task"
        if not model_path.exists():
            logger.info("Downloading hand landmarker model to {}", model_path)
            urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
        return model_path

    @property
    def is_enabled(self) -> bool:
        """Return True if hand detection is available."""
        return self._enabled and self._landmarker is not None

    def detect(
        self,
        frame_bgr: np.ndarray,
        min_confidence: float = 0.4,
    ) -> list[DetectionObject]:
        """
        Detect hands in a BGR frame.

        Returns:
            List of hand DetectionObject with pixel-coordinate bounding boxes.
        """
        if not self.is_enabled or self._mp is None:
            return []

        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return []

        detections: list[DetectionObject] = []

        for idx, landmarks in enumerate(result.hand_landmarks):
            xs = [lm.x * width for lm in landmarks]
            ys = [lm.y * height for lm in landmarks]

            pad_x = width * 0.04
            pad_y = height * 0.04
            x1 = max(0.0, min(xs) - pad_x)
            y1 = max(0.0, min(ys) - pad_y)
            x2 = min(float(width), max(xs) + pad_x)
            y2 = min(float(height), max(ys) + pad_y)

            confidence = 0.85
            side = "hand"
            if result.handedness and idx < len(result.handedness):
                categories = result.handedness[idx]
                if categories:
                    confidence = float(categories[0].score)
                    side = f"hand ({categories[0].category_name.lower()})"

            if confidence < min_confidence:
                continue

            detections.append(
                DetectionObject(
                    label=side,
                    confidence=round(confidence, 3),
                    bbox=BoundingBox(
                        x=x1,
                        y=y1,
                        width=x2 - x1,
                        height=y2 - y1,
                    ),
                    color=HAND_COLOR,
                )
            )

        return detections

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
