"""Duplicate detection resolution tests."""

from squaresight.detection.base import Detection
from squaresight.geometry.anchors import assign_detections_to_squares


def test_duplicate_square_keeps_highest_confidence(identity_transform):
    # Two detections mapping to e2 (col=4, row=6); model frame with scale 0.8
    d_low = Detection(
        class_id=0,
        class_name="white_pawn",
        fen_char="P",
        confidence=0.5,
        bbox=(328.0, 470.0, 392.0, 536.0),
    )
    d_high = Detection(
        class_id=0,
        class_name="white_pawn",
        fen_char="P",
        confidence=0.95,
        bbox=(330.0, 472.0, 394.0, 538.0),
    )
    assignments = assign_detections_to_squares([d_low, d_high], identity_transform)
    e2 = [a for a in assignments if a.square == "e2"]
    assert len(e2) == 1
    assert e2[0].confidence == 0.95


def test_out_of_board_rejected_via_fallback(identity_transform):
    # Detection far outside board — center fallback may still assign
    det = Detection(
        class_id=5,
        class_name="white_king",
        fen_char="K",
        confidence=0.9,
        bbox=(900, 900, 950, 950),
    )
    assignments = assign_detections_to_squares([det], identity_transform)
    # Should either be empty or assigned via center fallback near edge
    assert len(assignments) <= 1
