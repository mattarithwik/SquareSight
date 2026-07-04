"""Board orientation and corner ordering."""

from __future__ import annotations

from enum import StrEnum

from squaresight.geometry.frames import Point2D

# Canonical corner order: A8 (top-left), H8, H1, A1 (bottom-left)
CANONICAL_CORNERS = ("A8", "H8", "H1", "A1")


class OrientationMode(StrEnum):
    WHITE_AT_BOTTOM = "white_at_bottom"
    BLACK_AT_BOTTOM = "black_at_bottom"
    EXPLICIT = "explicit"


def order_corners(
    clicks: list[Point2D],
    mode: OrientationMode,
    labels: list[str] | None = None,
) -> list[Point2D]:
    """Reorder 4 clicked corners into canonical [A8, H8, H1, A1] order.

    Args:
        clicks: Four corner points in display or original frame.
        mode: Orientation preset or explicit labels.
        labels: Required when mode is EXPLICIT; labels for each click in click order.

    Returns:
        Four points ordered as A8, H8, H1, A1 on the board plane.
    """
    if len(clicks) != 4:
        raise ValueError(f"Expected 4 corner clicks, got {len(clicks)}")

    if mode == OrientationMode.EXPLICIT:
        if labels is None or len(labels) != 4:
            raise ValueError("Explicit mode requires 4 corner labels")
        label_to_point = {lbl.upper(): pt for lbl, pt in zip(labels, clicks, strict=True)}
        missing = [c for c in CANONICAL_CORNERS if c not in label_to_point]
        if missing:
            raise ValueError(f"Missing explicit labels: {missing}")
        return [label_to_point[c] for c in CANONICAL_CORNERS]

    # Sort by y then x to find geometric extremes
    by_y = sorted(clicks, key=lambda p: (p.y, p.x))
    top_two = sorted(by_y[:2], key=lambda p: p.x)
    bottom_two = sorted(by_y[2:], key=lambda p: p.x)

    if mode == OrientationMode.WHITE_AT_BOTTOM:
        # White at bottom: A1 bottom-left, H1 bottom-right, A8 top-left, H8 top-right
        a8, h8 = top_two[0], top_two[1]
        a1, h1 = bottom_two[0], bottom_two[1]
    else:
        # Black at bottom: flip ranks — A8 bottom-left from camera view
        a8, h8 = bottom_two[0], bottom_two[1]
        a1, h1 = top_two[0], top_two[1]

    return [a8, h8, h1, a1]


def square_name_to_indices(square: str) -> tuple[int, int]:
    """Convert square like 'e2' to (col, row) with rank 8 -> row 0."""
    if len(square) != 2:
        raise ValueError(f"Invalid square: {square}")
    file_char, rank_char = square[0].lower(), square[1]
    col = ord(file_char) - ord("a")
    row = 8 - int(rank_char)
    if not (0 <= col <= 7 and 0 <= row <= 7):
        raise ValueError(f"Square out of range: {square}")
    return col, row


def indices_to_square_name(col: int, row: int) -> str:
    """Convert (col, row) to square name; rank 8 -> row 0."""
    if not (0 <= col <= 7 and 0 <= row <= 7):
        raise ValueError(f"Indices out of range: ({col}, {row})")
    return f"{chr(ord('a') + col)}{8 - row}"
