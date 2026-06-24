"""YOLO model loading and management."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from app.core.config import Settings

if TYPE_CHECKING:
    from ultralytics import YOLO


# Deterministic hex colors per class index for Flutter overlay rendering
CLASS_COLORS: list[str] = [
    "#FF3838", "#FF9D97", "#FF701F", "#FFB21D", "#CFD231",
    "#48F90A", "#92CC17", "#3DDB86", "#1A9334", "#00D4BB",
    "#2C99A8", "#00C2FF", "#344593", "#6473FF", "#0018EC",
    "#8438FF", "#520085", "#CB38FF", "#FF95C8", "#FF37C7",
]


class ModelLoader:
    """Loads and manages YOLOv8/v11 detection models."""

    def __init__(self, settings: Settings) -> None:
        """Initialize the model loader with application settings."""
        self._settings = settings
        self._model: YOLO | None = None
        self._current_model_name: str = settings.model_name
        self._device: str = settings.device
        self._model_path = Path(settings.model_path)
        self._model_path.mkdir(parents=True, exist_ok=True)
        self._switch_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True if a model is currently loaded."""
        return self._model is not None

    @property
    def current_model_name(self) -> str:
        """Return the name of the currently loaded model."""
        return self._current_model_name

    @property
    def device(self) -> str:
        """Return the compute device (cpu or cuda)."""
        return self._device

    @property
    def num_classes(self) -> int:
        """Return the number of classes in the loaded model."""
        if self._model is None or self._model.names is None:
            return 0
        return len(self._model.names)

    @property
    def class_names(self) -> dict[int, str]:
        """Return the class id to name mapping."""
        if self._model is None or self._model.names is None:
            return {}
        return dict(self._model.names)

    def _resolve_model_path(self, model_name: str) -> str:
        """Resolve model path — use local file if exists, otherwise let ultralytics download."""
        local_path = self._model_path / f"{model_name}.pt"
        if local_path.exists():
            return str(local_path)
        return f"{model_name}.pt"

    def _is_world_model(self, model_name: str) -> bool:
        """Return True if model name refers to a YOLO-World variant."""
        return "world" in model_name.lower()

    def _configure_model(self, model: YOLO, model_name: str) -> None:
        """Apply open-vocabulary classes for YOLO-World models."""
        if self._is_world_model(model_name):
            classes = self._settings.open_vocab_classes
            model.set_classes(classes)
            logger.info(
                "YOLO-World configured with {} open-vocabulary classes",
                len(classes),
            )

    def load(self, model_name: str | None = None) -> None:
        """
        Load a YOLO model into memory.

        Args:
            model_name: Optional model name override (e.g. yolov8n, yolov8l-worldv2).
        """
        from ultralytics import YOLO

        name = model_name or self._settings.model_name
        model_file = self._resolve_model_path(name)

        logger.info("Loading model '{}' on device '{}'", name, self._device)
        self._model = YOLO(model_file)
        self._model.to(self._device)
        self._configure_model(self._model, name)
        self._current_model_name = name
        logger.info(
            "Model '{}' loaded — {} classes on {}",
            name,
            self.num_classes,
            self._device,
        )

    def switch_model(self, model_name: str) -> None:
        """
        Hot-swap to a different YOLO model without downtime.

        Loads the new model first, then replaces the old one atomically.
        Rolls back to the previous model if loading fails.
        """
        with self._switch_lock:
            if self._model is not None and model_name == self._current_model_name:
                logger.info("Model '{}' is already active", model_name)
                return

            previous_name = self._current_model_name
            previous_model = self._model

            logger.info(
                "Switching model from '{}' to '{}'", previous_name, model_name
            )

            try:
                from ultralytics import YOLO

                model_file = self._resolve_model_path(model_name)
                logger.info("Loading model '{}' on device '{}'", model_name, self._device)
                new_model = YOLO(model_file)
                new_model.to(self._device)
                self._configure_model(new_model, model_name)

                self._model = new_model
                self._current_model_name = model_name

                if previous_model is not None:
                    del previous_model

                logger.info(
                    "Model '{}' loaded — {} classes on {}",
                    model_name,
                    self.num_classes,
                    self._device,
                )
            except Exception as exc:
                logger.error("Failed to switch to '{}': {}", model_name, exc)
                if self._model is None and previous_model is not None:
                    logger.warning("Rolling back to '{}'", previous_name)
                    self._model = previous_model
                    self._current_model_name = previous_name
                raise RuntimeError(f"Failed to load model '{model_name}': {exc}") from exc

    def unload(self) -> None:
        """Release the loaded model from memory."""
        if self._model is not None:
            del self._model
            self._model = None
            logger.info("Model unloaded")

    def warmup(self) -> float:
        """
        Run a dummy inference to warm up the model.

        Returns:
            Warmup inference time in milliseconds.
        """
        if self._model is None:
            raise RuntimeError("Cannot warmup — no model loaded")

        import time

        dummy = np.zeros(
            (self._settings.inference_img_size, self._settings.inference_img_size, 3),
            dtype=np.uint8,
        )
        start = time.perf_counter()
        self._model.predict(
            dummy,
            conf=self._settings.confidence_threshold,
            iou=self._settings.iou_threshold,
            imgsz=self._settings.inference_img_size,
            verbose=False,
            device=self._device,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("Model warmup complete in {:.2f}ms", elapsed_ms)
        return elapsed_ms

    def predict(
        self,
        frame: np.ndarray,
        confidence: float | None = None,
        iou: float | None = None,
    ):
        """
        Run inference on a single frame.

        Args:
            frame: BGR numpy array.
            confidence: Optional confidence threshold override.
            iou: Optional NMS IoU threshold override.

        Returns:
            Ultralytics Results object.
        """
        if self._model is None:
            raise RuntimeError("Model is not loaded")

        return self._model.predict(
            frame,
            conf=confidence or self._settings.confidence_threshold,
            iou=iou or self._settings.iou_threshold,
            imgsz=self._settings.inference_img_size,
            max_det=self._settings.max_detections,
            verbose=False,
            device=self._device,
        )[0]

    def predict_batch(
        self,
        frames: list[np.ndarray],
        confidence: float | None = None,
        iou: float | None = None,
    ) -> list:
        """Run batch inference on multiple frames."""
        if self._model is None:
            raise RuntimeError("Model is not loaded")

        results = self._model.predict(
            frames,
            conf=confidence or self._settings.confidence_threshold,
            iou=iou or self._settings.iou_threshold,
            imgsz=self._settings.inference_img_size,
            max_det=self._settings.max_detections,
            verbose=False,
            device=self._device,
        )
        return list(results)

    def get_color_for_class(self, class_id: int) -> str:
        """Return a hex color string for a given class index."""
        return CLASS_COLORS[class_id % len(CLASS_COLORS)]

    def get_color_for_label(self, label: str, class_id: int | None = None) -> str:
        """Return hex color for a label (world models) or class id (COCO models)."""
        if class_id is not None and not self._is_world_model(self._current_model_name):
            return self.get_color_for_class(class_id)
        from app.services.detection_postprocess import color_for_label
        return color_for_label(label, CLASS_COLORS)

    def list_available_models(self) -> list[str]:
        """List model files available in the ml_models directory."""
        models = [p.stem for p in self._model_path.glob("*.pt")]
        defaults = [
            "yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x",
            "yolov8m-worldv2", "yolov8l-worldv2", "yolov8x-worldv2",
            "yolov11n", "yolov11s", "yolov11m", "yolov11l",
        ]
        return sorted(set(models + defaults))
