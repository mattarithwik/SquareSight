"""Full static pipeline integration test."""

import numpy as np

from squaresight.chess_logic.board import BoardState
from squaresight.chess_logic.fen import FenMetadata
from squaresight.detection.stub import SyntheticDetector
from squaresight.geometry.frames import Point2D
from squaresight.geometry.homography import compute_homography
from squaresight.geometry.orientation import OrientationMode, order_corners
from squaresight.ingestion.image_io import ingest_array
from squaresight.pipeline.static_pipeline import (
    run_full_pipeline,
)
from squaresight.rendering.overlay import draw_arrow_on_original, parse_uci


def test_full_pipeline_fixture(
    square_board_image, starting_position_detections, identity_transform
):
    ingest = ingest_array(square_board_image)
    # Re-use identity homography on ingest transform
    corners = [
        Point2D(0, 0),
        Point2D(800, 0),
        Point2D(800, 800),
        Point2D(0, 800),
    ]
    canonical = order_corners(corners, OrientationMode.WHITE_AT_BOTTOM)
    compute_homography(canonical, ingest.transform)

    detector = SyntheticDetector()
    # Override with fixture detections
    detector._detections = starting_position_detections

    meta = FenMetadata(active_color="w", castling="KQkq")
    state = run_full_pipeline(
        ingest=ingest,
        transform=ingest.transform,
        detector=detector,
        metadata=meta,
        stockfish_path="/nonexistent/stockfish",
    )

    assert not state.halted
    assert state.fen is not None
    assert state.validation.valid

    # Engine unavailable but pipeline should not crash
    assert state.engine_result is not None
    assert not state.engine_result.available or state.engine_result.best_move_uci is not None


def test_pipeline_halts_on_invalid_board(square_board_image, identity_transform):
    ingest = ingest_array(square_board_image)
    corners = [
        Point2D(0, 0),
        Point2D(800, 0),
        Point2D(800, 800),
        Point2D(0, 800),
    ]
    compute_homography(order_corners(corners, OrientationMode.WHITE_AT_BOTTOM), ingest.transform)

    bad_board = BoardState.from_grid([["K"] * 8 for _ in range(8)])
    meta = FenMetadata()
    state = run_full_pipeline(
        ingest=ingest,
        transform=ingest.transform,
        detector=SyntheticDetector.empty(),
        metadata=meta,
        stockfish_path="stockfish",
        board_override=bad_board,
    )
    assert state.halted
    assert state.halt_reason


def test_overlay_arrow_shape(square_board_image, identity_transform):
    ingest = ingest_array(square_board_image)
    corners = [
        Point2D(0, 0),
        Point2D(800, 0),
        Point2D(800, 800),
        Point2D(0, 800),
    ]
    compute_homography(order_corners(corners, OrientationMode.WHITE_AT_BOTTOM), ingest.transform)

    overlay = draw_arrow_on_original(ingest.original_bgr, ingest.transform, "e2e4")
    assert overlay.shape == ingest.original_bgr.shape
    assert not np.array_equal(overlay, ingest.original_bgr)


def test_parse_uci():
    assert parse_uci("e2e4") == ("e2", "e4")
    assert parse_uci("e7e8q") == ("e7", "e8")
