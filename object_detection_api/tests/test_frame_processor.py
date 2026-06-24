"""Unit tests for frame preprocessing."""

import numpy as np

from app.services.frame_processor import FrameProcessor
from app.utils.image_utils import decode_base64_image, normalize_frame, resize_frame


class TestFrameProcessor:
    """Tests for FrameProcessor."""

    def test_preprocess_returns_uint8(self, sample_frame: np.ndarray) -> None:
        """Preprocessed frame should be uint8 contiguous array."""
        processor = FrameProcessor()
        result = processor.preprocess(sample_frame)
        assert result.dtype == np.uint8
        assert result.flags["C_CONTIGUOUS"]

    def test_preprocess_batch(self, sample_frame: np.ndarray) -> None:
        """Batch preprocessing should return same count as input."""
        processor = FrameProcessor()
        frames = [sample_frame, sample_frame]
        results = processor.preprocess_batch(frames)
        assert len(results) == 2


class TestImageUtils:
    """Tests for image utility functions."""

    def test_resize_frame_no_change_for_small_image(self) -> None:
        """Small images should not be resized."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        result = resize_frame(frame, max_width=1280, max_height=720)
        assert result.shape == frame.shape

    def test_resize_frame_scales_large_image(self) -> None:
        """Large images should be scaled down."""
        frame = np.zeros((2000, 2000, 3), dtype=np.uint8)
        result = resize_frame(frame, max_width=1280, max_height=720)
        assert result.shape[0] <= 720
        assert result.shape[1] <= 1280

    def test_normalize_frame(self) -> None:
        """Normalization should produce uint8 array."""
        frame = np.random.rand(100, 100, 3)
        result = normalize_frame(frame)
        assert result.dtype == np.uint8

    def test_decode_base64_invalid_raises(self) -> None:
        """Invalid base64 should raise ValueError."""
        import pytest

        with pytest.raises(ValueError, match="Invalid base64"):
            decode_base64_image("not-valid-base64!!!")
