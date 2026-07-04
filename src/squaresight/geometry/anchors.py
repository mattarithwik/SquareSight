"""Square assignment from detections via base anchor projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from squaresight.config import BOARD_PLANE_SIZE, BORDER_TIE_THRESHOLD_PX, SQUARE_SIZE
from squaresight.detection.base import Detection
from squaresight.geometry.frames import ImageTransform, Point2D
from squaresight.geometry.orientation import indices_to_square_name


@dataclass
class SquareAssignment:
    """A piece assigned to a board square."""

    square: str  # e.g. "e2"
    col: int
    row: int
    piece_class: str
    fen_char: str
    confidence: float
    anchor: Point2D  # in board plane
    detection: Detection


def base_anchor(det: Detection) -> Point2D:
    """Compute base anchor in model frame: ((xmin+xmax)/2, ymax)."""
    x1, y1, x2, y2 = det.bbox
    return Point2D((x1 + x2) / 2.0, y2)


def bbox_center(det: Detection) -> Point2D:
    x1, y1, x2, y2 = det.bbox
    return Point2D((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def anchor_to_square(
    anchor_board: Point2D,
    board_size: int = BOARD_PLANE_SIZE,
) -> tuple[str, int, int] | None:
    """Map board-plane anchor to square; None if outside board."""
    if not (0 <= anchor_board.x < board_size and 0 <= anchor_board.y < board_size):
        return None

    col = int(anchor_board.x // SQUARE_SIZE)
    row = int(anchor_board.y // SQUARE_SIZE)

    # Border tie-break (EC-02): if within threshold of grid line, nudge to nearest
    local_x = anchor_board.x - col * SQUARE_SIZE
    local_y = anchor_board.y - row * SQUARE_SIZE

    if local_x < BORDER_TIE_THRESHOLD_PX and col > 0:
        col -= 1
    elif local_x > SQUARE_SIZE - BORDER_TIE_THRESHOLD_PX and col < 7:
        col += 1

    if local_y < BORDER_TIE_THRESHOLD_PX and row > 0:
        row -= 1
    elif local_y > SQUARE_SIZE - BORDER_TIE_THRESHOLD_PX and row < 7:
        row += 1

    col = max(0, min(7, col))
    row = max(0, min(7, row))
    return indices_to_square_name(col, row), col, row


def nearest_square_from_center(center_board: Point2D) -> tuple[str, int, int]:
    """Fallback: snap bbox center to nearest square center."""
    col = int(np.clip(round((center_board.x - SQUARE_SIZE / 2) / SQUARE_SIZE), 0, 7))
    row = int(np.clip(round((center_board.y - SQUARE_SIZE / 2) / SQUARE_SIZE), 0, 7))
    return indices_to_square_name(col, row), col, row


def assign_detections_to_squares(
    detections: list[Detection],
    transform: ImageTransform,
) -> list[SquareAssignment]:
    """Project detection anchors to squares; resolve duplicates by confidence."""
    candidates: list[SquareAssignment] = []

    for det in detections:
        anchor_model = base_anchor(det)
        anchor_board = transform.model_to_board(anchor_model)

        square_info = anchor_to_square(anchor_board)
        if square_info is None:
            # Try bbox center fallback
            center_model = bbox_center(det)
            center_board = transform.model_to_board(center_model)
            sq, col, row = nearest_square_from_center(center_board)
        else:
            sq, col, row = square_info
            # Border tie-break via bbox center when near grid line
            local_x = anchor_board.x - col * SQUARE_SIZE
            local_y = anchor_board.y - row * SQUARE_SIZE
            near_border = (
                local_x < BORDER_TIE_THRESHOLD_PX
                or local_x > SQUARE_SIZE - BORDER_TIE_THRESHOLD_PX
                or local_y < BORDER_TIE_THRESHOLD_PX
                or local_y > SQUARE_SIZE - BORDER_TIE_THRESHOLD_PX
            )
            if near_border:
                center_model = bbox_center(det)
                center_board = transform.model_to_board(center_model)
                sq, col, row = nearest_square_from_center(center_board)

        candidates.append(
            SquareAssignment(
                square=sq,
                col=col,
                row=row,
                piece_class=det.class_name,
                fen_char=det.fen_char,
                confidence=det.confidence,
                anchor=anchor_board,
                detection=det,
            )
        )

    # Resolve duplicate squares: keep highest confidence
    by_square: dict[str, SquareAssignment] = {}
    for cand in sorted(candidates, key=lambda c: c.confidence, reverse=True):
        if cand.square not in by_square:
            by_square[cand.square] = cand

    return list(by_square.values())


def square_center_board(col: int, row: int, square_size: int = SQUARE_SIZE) -> Point2D:
    """Center of square on board plane (FR-E2): e2 -> col=4, row=6."""
    return Point2D(col * square_size + square_size / 2, row * square_size + square_size / 2)
