"""Image ingestion with validation and letterboxing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from squaresight.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_BYTES, MODEL_INPUT_SIZE
from squaresight.geometry.frames import ImageTransform


class ImageValidationError(ValueError):
    """Raised when uploaded image fails validation."""


@dataclass
class IngestResult:
    """Result of image ingestion."""

    original_bgr: np.ndarray
    model_bgr: np.ndarray
    transform: ImageTransform


def validate_upload(filename: str, data: bytes) -> None:
    """Validate file extension and size (FR-A1/A2)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageValidationError(f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")


def letterbox_image(
    image_bgr: np.ndarray,
    target_size: int = MODEL_INPUT_SIZE,
) -> tuple[np.ndarray, float, float, float]:
    """Aspect-preserving letterbox to target_size x target_size.

    Returns:
        (letterboxed image, scale, pad_x, pad_y)
    """
    h, w = image_bgr.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target_size - new_w) / 2.0
    pad_y = (target_size - new_h) / 2.0
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x0, y0 = int(round(pad_x)), int(round(pad_y))
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas, scale, pad_x, pad_y


def ingest_bytes(
    data: bytes,
    display_scale: float = 1.0,
    target_size: int = MODEL_INPUT_SIZE,
) -> IngestResult:
    """Decode bytes, letterbox, and build ImageTransform."""
    arr = np.frombuffer(data, dtype=np.uint8)
    original_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if original_bgr is None:
        raise ImageValidationError("Could not decode image data.")
    return ingest_array(original_bgr, display_scale=display_scale, target_size=target_size)


def ingest_array(
    original_bgr: np.ndarray,
    display_scale: float = 1.0,
    target_size: int = MODEL_INPUT_SIZE,
) -> IngestResult:
    """Letterbox a BGR image and produce transform."""
    h, w = original_bgr.shape[:2]
    model_bgr, scale, pad_x, pad_y = letterbox_image(original_bgr, target_size)
    transform = ImageTransform.from_letterbox(
        original_width=w,
        original_height=h,
        letterbox_scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        display_scale=display_scale,
        model_size=target_size,
    )
    return IngestResult(original_bgr=original_bgr, model_bgr=model_bgr, transform=transform)


def ingest_file(path: Path | str, display_scale: float = 1.0) -> IngestResult:
    """Load image from disk with validation."""
    path = Path(path)
    data = path.read_bytes()
    validate_upload(path.name, data)
    return ingest_bytes(data, display_scale=display_scale)
