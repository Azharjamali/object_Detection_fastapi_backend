"""Frame preprocessing pipeline for detection inference."""

from __future__ import annotations

import cv2
import numpy as np

from app.utils.image_utils import normalize_frame, resize_frame


class FrameProcessor:
    """Preprocesses raw frames before passing them to the detection model."""

    def __init__(
        self,
        max_width: int = 1920,
        max_height: int = 1080,
        enable_clahe: bool = True,
        sharpen: bool = True,
    ) -> None:
        """Initialize the frame processor with resize limits and enhancement options."""
        self.max_width = max_width
        self.max_height = max_height
        self.enable_clahe = enable_clahe
        self.sharpen = sharpen
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _enhance(self, frame: np.ndarray) -> np.ndarray:
        """Apply contrast, denoising, and sharpening for small-object visibility."""
        if self.enable_clahe:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = self._clahe.apply(lab[:, :, 0])
            frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Bilateral filter preserves edges while reducing noise
        frame = cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)

        if self.sharpen:
            kernel = np.array(
                [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32
            )
            frame = cv2.filter2D(frame, -1, kernel)

        return frame

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply resize, enhancement, and normalization to a raw BGR frame.

        Args:
            frame: Raw BGR numpy array from camera or decoded image.

        Returns:
            Preprocessed contiguous uint8 BGR array.
        """
        resized = resize_frame(frame, self.max_width, self.max_height)
        enhanced = self._enhance(resized)
        return normalize_frame(enhanced)

    def preprocess_batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Preprocess a batch of frames."""
        return [self.preprocess(frame) for frame in frames]
