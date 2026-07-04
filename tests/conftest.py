"""Shared test fixtures."""

from __future__ import annotations

import json

import numpy as np
import pytest

from squaresight.config import BOARD_PLANE_SIZE, PROJECT_ROOT
from squaresight.detection.base import Detection
from squaresight.detection.demo_fixture import ensure_demo_assets
from squaresight.geometry.frames import ImageTransform, Point2D
from squaresight.geometry.homography import compute_homography
from squaresight.geometry.orientation import OrientationMode, order_corners
from squaresight.ingestion.image_io import ingest_array

DEMO_DIR = PROJECT_ROOT / "assets" / "demo"


@pytest.fixture(scope="session", autouse=True)
def ensure_demo_assets_fixture():
    """Generate demo assets if missing."""
    board_path = DEMO_DIR / "board.jpg"
    detections_path = DEMO_DIR / "detections.json"
    if board_path.exists() and detections_path.exists():
        return
    ensure_demo_assets(board_path, detections_path)


@pytest.fixture
def square_board_image() -> np.ndarray:
    """800x800 checkerboard image."""
    size = BOARD_PLANE_SIZE
    sq = size // 8
    img = np.zeros((size, size, 3), dtype=np.uint8)
    for row in range(8):
        for col in range(8):
            v = 200 if (row + col) % 2 == 0 else 100
            img[row * sq : (row + 1) * sq, col * sq : (col + 1) * sq] = (v, v, v)
    return img


@pytest.fixture
def identity_transform(square_board_image) -> ImageTransform:
    """Transform with identity-like homography for square board."""
    ingest = ingest_array(square_board_image, display_scale=1.0)
    corners = [
        Point2D(0, 0),
        Point2D(BOARD_PLANE_SIZE, 0),
        Point2D(BOARD_PLANE_SIZE, BOARD_PLANE_SIZE),
        Point2D(0, BOARD_PLANE_SIZE),
    ]
    canonical = order_corners(corners, OrientationMode.WHITE_AT_BOTTOM)
    compute_homography(canonical, ingest.transform)
    return ingest.transform


@pytest.fixture
def starting_position_detections() -> list[Detection]:
    path = DEMO_DIR / "detections.json"
    with open(path) as f:
        data = json.load(f)
    return [
        Detection(
            class_id=0,
            class_name=d["class_name"],
            fen_char=d["fen_char"],
            confidence=d["confidence"],
            bbox=tuple(d["bbox"]),
        )
        for d in data["detections"]
    ]
