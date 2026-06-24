"""Image preprocessing and manipulation utilities."""

import base64
import binascii
from io import BytesIO

import cv2
import numpy as np
from PIL import Image


def decode_base64_image(image_base64: str) -> np.ndarray:
    """
    Decode a base64-encoded image string into a BGR numpy array.

    Raises:
        ValueError: If the string is not valid base64 or cannot be decoded as an image.
    """
    try:
        if "," in image_base64:
            image_base64 = image_base64.split(",", 1)[1]
        image_bytes = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image data") from exc

    try:
        pil_image = Image.open(BytesIO(image_bytes))
        rgb_array = np.array(pil_image.convert("RGB"))
        return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError("Unable to decode image from base64 data") from exc


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Decode raw image bytes into a BGR numpy array.

    Raises:
        ValueError: If bytes cannot be decoded as an image.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image bytes")
    return frame


def resize_frame(
    frame: np.ndarray,
    max_width: int = 1280,
    max_height: int = 720,
) -> np.ndarray:
    """Resize frame to fit within max dimensions while preserving aspect ratio."""
    height, width = frame.shape[:2]
    if width <= max_width and height <= max_height:
        return frame

    scale = min(max_width / width, max_height / height)
    new_width = int(width * scale)
    new_height = int(height * scale)
    return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Ensure frame is a contiguous uint8 BGR array suitable for inference."""
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)
