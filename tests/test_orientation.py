"""Corner ordering and orientation tests."""

from squaresight.geometry.frames import Point2D
from squaresight.geometry.orientation import (
    OrientationMode,
    indices_to_square_name,
    order_corners,
    square_name_to_indices,
)


def test_white_at_bottom_ordering():
    # Geometric corners: TL, TR, BR, BL for white-at-bottom view
    clicks = [
        Point2D(0, 0),  # top-left -> A8
        Point2D(800, 0),  # top-right -> H8
        Point2D(800, 800),  # bottom-right -> H1
        Point2D(0, 800),  # bottom-left -> A1
    ]
    ordered = order_corners(clicks, OrientationMode.WHITE_AT_BOTTOM)
    assert ordered[0].x == 0 and ordered[0].y == 0
    assert ordered[1].x == 800
    assert ordered[3].x == 0 and ordered[3].y == 800


def test_black_at_bottom_flips_ranks():
    clicks = [
        Point2D(0, 0),
        Point2D(800, 0),
        Point2D(800, 800),
        Point2D(0, 800),
    ]
    white = order_corners(clicks, OrientationMode.WHITE_AT_BOTTOM)
    black = order_corners(clicks, OrientationMode.BLACK_AT_BOTTOM)
    assert white[0].y < white[3].y  # A8 above A1
    assert black[0].y > black[3].y  # flipped


def test_explicit_labels():
    clicks = [
        Point2D(10, 10),
        Point2D(20, 20),
        Point2D(30, 30),
        Point2D(40, 40),
    ]
    labels = ["H1", "A1", "A8", "H8"]
    ordered = order_corners(clicks, OrientationMode.EXPLICIT, labels)
    assert ordered[0].x == 30  # A8
    assert ordered[1].x == 40  # H8


def test_e2_indices():
    col, row = square_name_to_indices("e2")
    assert col == 4
    assert row == 6
    assert indices_to_square_name(4, 6) == "e2"
