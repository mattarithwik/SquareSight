"""Homography computation between original image and board plane."""

from __future__ import annotations

import numpy as np

from squaresight.config import BOARD_PLANE_SIZE
from squaresight.geometry.frames import ImageTransform, Point2D


def board_corner_targets(board_size: int = BOARD_PLANE_SIZE) -> np.ndarray:
    """Target corners on board plane: A8, H8, H1, A1."""
    s = float(board_size)
    return np.array(
        [
            [0.0, 0.0],  # A8
            [s, 0.0],  # H8
            [s, s],  # H1
            [0.0, s],  # A1
        ],
        dtype=np.float64,
    )


def compute_homography(
    canonical_corners_original: list[Point2D],
    transform: ImageTransform,
    board_size: int = BOARD_PLANE_SIZE,
) -> np.ndarray:
    """Compute 3x3 homography mapping original image -> board plane.

    Args:
        canonical_corners_original: Four corners in original frame, ordered A8,H8,H1,A1.
        transform: ImageTransform to store the result on.

    Returns:
        3x3 homography matrix (original -> board).
    """
    if len(canonical_corners_original) != 4:
        raise ValueError("Need exactly 4 canonical corners")

    src = np.array([p.as_tuple() for p in canonical_corners_original], dtype=np.float64)
    dst = board_corner_targets(board_size)

    m, _ = cv_find_homography(src, dst)
    transform.set_homography(m)
    return m


def cv_find_homography(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, object]:
    """Wrapper around OpenCV findHomography for testability."""
    import cv2

    m, mask = cv2.findHomography(src, dst, method=0)
    if m is None:
        raise ValueError("Could not compute homography from given corners")
    return m, mask


def project_point(m: np.ndarray, pt: Point2D) -> Point2D:
    """Apply homography to a point (any frame if matrix matches)."""
    src = np.array([pt.x, pt.y, 1.0], dtype=np.float64)
    dst = m @ src
    return Point2D(dst[0] / dst[2], dst[1] / dst[2])
