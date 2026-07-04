"""Tests for bundled demo catalog detection accuracy."""

from __future__ import annotations

import cv2

from squaresight.detection.base import Detection
from squaresight.detection.demo_catalog import DEMO_FIXTURES
from squaresight.detection.demo_fixture import make_detections_from_board
from squaresight.geometry.anchors import assign_detections_to_squares
from squaresight.geometry.homography import compute_homography
from squaresight.geometry.orientation import order_corners
from squaresight.ingestion.image_io import ingest_array
from squaresight.pipeline.static_pipeline import run_board_from_assignments


def test_chesscom_demos_assign_all_pieces_correctly():
    for demo in DEMO_FIXTURES:
        if demo.id == "demo1":
            continue
        img = cv2.imread(str(demo.image_path))
        assert img is not None, demo.image_path
        ingest = ingest_array(img, display_scale=1.0)
        labels = list(demo.corner_labels) if demo.corner_labels else None
        canonical = order_corners(list(demo.default_corners), demo.orientation, labels)
        compute_homography(canonical, ingest.transform)
        dets = [
            Detection(
                class_id=0,
                class_name=d["class_name"],
                fen_char=d["fen_char"],
                confidence=d["confidence"],
                bbox=tuple(d["bbox"]),
            )
            for d in make_detections_from_board(demo.board, ingest.transform)
        ]
        assignments = assign_detections_to_squares(dets, ingest.transform)
        board = run_board_from_assignments(assignments)
        for row in range(8):
            for col in range(8):
                assert board.get_square(col, row) == demo.board.get_square(col, row), (
                    f"{demo.id} mismatch at ({col},{row})"
                )
