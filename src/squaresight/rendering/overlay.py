"""AR move arrow overlay on original image."""

from __future__ import annotations

import re

import cv2
import numpy as np

from squaresight.config import ARROW_ALPHA, ARROW_COLOR_BGR, ARROW_THICKNESS, SQUARE_SIZE
from squaresight.geometry.anchors import square_center_board
from squaresight.geometry.frames import ImageTransform, Point2D
from squaresight.geometry.orientation import square_name_to_indices

UCI_PATTERN = re.compile(r"^([a-h][1-8])([a-h][1-8])([qrbn])?$")


def parse_uci(uci: str) -> tuple[str, str]:
    """Parse UCI move into from/to squares (FR-E1)."""
    m = UCI_PATTERN.match(uci.strip())
    if not m:
        raise ValueError(f"Invalid UCI move: {uci}")
    return m.group(1), m.group(2)


def square_to_original(square: str, transform: ImageTransform) -> Point2D:
    """Square center on board plane -> original image (FR-E2/E3)."""
    col, row = square_name_to_indices(square)
    center_board = square_center_board(col, row, SQUARE_SIZE)
    return transform.board_to_original(center_board)


def draw_arrow_on_original(
    original_bgr: np.ndarray,
    transform: ImageTransform,
    uci_move: str,
    color: tuple[int, int, int] = ARROW_COLOR_BGR,
    thickness: int = ARROW_THICKNESS,
    alpha: float = ARROW_ALPHA,
) -> np.ndarray:
    """Render alpha-blended arrow on the ORIGINAL image (FR-E4)."""
    from_sq, to_sq = parse_uci(uci_move)
    pt_from = square_to_original(from_sq, transform)
    pt_to = square_to_original(to_sq, transform)

    overlay = original_bgr.copy()
    cv2.arrowedLine(
        overlay,
        (int(round(pt_from.x)), int(round(pt_from.y))),
        (int(round(pt_to.x)), int(round(pt_to.y))),
        color,
        thickness,
        tipLength=0.25,
    )
    return cv2.addWeighted(overlay, alpha, original_bgr, 1 - alpha, 0)
