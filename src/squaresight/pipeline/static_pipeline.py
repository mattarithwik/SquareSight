"""Static image pipeline orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from squaresight.chess_logic.board import BoardState
from squaresight.chess_logic.engine import EngineResult, analyze_position
from squaresight.chess_logic.fen import FenMetadata, build_fen
from squaresight.chess_logic.validation import ValidationResult, validate_board
from squaresight.detection.base import Detection, Detector
from squaresight.geometry.anchors import SquareAssignment, assign_detections_to_squares
from squaresight.geometry.frames import ImageTransform, Point2D
from squaresight.geometry.homography import compute_homography
from squaresight.geometry.orientation import OrientationMode, order_corners
from squaresight.ingestion.image_io import IngestResult, ingest_array, ingest_bytes
from squaresight.rendering.overlay import draw_arrow_on_original


@dataclass
class PipelineState:
    ingest: IngestResult | None = None
    detections: list[Detection] = field(default_factory=list)
    assignments: list[SquareAssignment] = field(default_factory=list)
    board: BoardState | None = None
    validation: ValidationResult | None = None
    fen: str | None = None
    engine_result: EngineResult | None = None
    overlay_bgr: np.ndarray | None = None
    halted: bool = False
    halt_reason: str | None = None


def run_ingest(data: bytes, display_scale: float = 1.0) -> IngestResult:
    return ingest_bytes(data, display_scale=display_scale)


def run_calibration(
    transform: ImageTransform,
    corner_clicks: list[Point2D],
    mode: OrientationMode,
    labels: list[str] | None = None,
    input_frame: str = "display",
) -> ImageTransform:
    """Convert corner clicks to original frame, order corners, compute homography."""
    if input_frame == "display":
        corners_original = [transform.display_to_original(pt) for pt in corner_clicks]
    else:
        corners_original = corner_clicks
    canonical = order_corners(corners_original, mode, labels)
    compute_homography(canonical, transform)
    return transform


def find_board_corners_classical(bgr_img: np.ndarray) -> list[Point2D]:
    import cv2

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise ValueError("No contours found")

    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (bgr_img.shape[0] * bgr_img.shape[1] * 0.05):
            continue

        peri = cv2.arcLength(cnt, True)
        for eps in [0.01, 0.02, 0.03, 0.04, 0.05]:
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4:
                return [Point2D(float(pt[0][0]), float(pt[0][1])) for pt in approx]

    raise ValueError("Could not find a 4-corner board via classical CV. Please use manual steps.")


def run_auto_calibration(
    detections: list[Detection],
    transform: ImageTransform,
    mode: OrientationMode = OrientationMode.WHITE_AT_BOTTOM,
    original_bgr: np.ndarray | None = None,
) -> ImageTransform:
    """Automatically detect corners based on the convex hull of piece detections."""

    if len(detections) < 4:
        if original_bgr is not None:
            corners_original = find_board_corners_classical(original_bgr)
            return run_calibration(transform, corners_original, mode, input_frame="original")
        raise ValueError("Not enough pieces detected to estimate board corners automatically.")

    centers = []
    for d in detections:
        # Detections are in the model frame (e.g. 640x640).
        # Map them to the original image frame before computing corners.
        cx = (d.bbox[0] + d.bbox[2]) / 2
        cy = (d.bbox[1] + d.bbox[3]) / 2
        pt_orig = transform.model_to_original(Point2D(cx, cy))
        centers.append([pt_orig.x, pt_orig.y])

    centers = np.array(centers, dtype=np.float32)

    # Find the 4 extreme points by sorting x+y and x-y
    s = centers.sum(axis=1)
    diff = np.diff(centers, axis=1)

    tl = centers[np.argmin(s)]
    br = centers[np.argmax(s)]
    tr = centers[np.argmin(diff)]
    bl = centers[np.argmax(diff)]

    corners = np.array([tl, tr, br, bl])

    # Extrapolate outwards. Assuming extreme pieces are roughly at the 4 corners (A1, A8, H1, H8).
    # Center of corner squares is 3.5 square widths from center; board edge is 4.0 square widths.
    # Scale factor from center of mass: 4.0 / 3.5 = 1.142857
    center_of_mass = np.mean(corners, axis=0)
    scale_factor = 4.0 / 3.5
    extrapolated = center_of_mass + (corners - center_of_mass) * scale_factor

    corners_original = [Point2D(float(p[0]), float(p[1])) for p in extrapolated]

    # Run normal calibration assuming the model coordinates are in original frame
    return run_calibration(transform, corners_original, mode, input_frame="original")


def run_detection(
    ingest: IngestResult,
    detector: Detector,
) -> list[Detection]:
    return detector.detect(ingest.model_bgr)


def run_square_assignment(
    detections: list[Detection],
    transform: ImageTransform,
) -> list[SquareAssignment]:
    if transform.homography_original_to_board is None:
        raise ValueError("Homography required for square assignment")
    return assign_detections_to_squares(detections, transform)


def run_board_from_assignments(assignments: list[SquareAssignment]) -> BoardState:
    return BoardState.from_assignments(assignments)


def run_validation(
    board: BoardState,
    metadata: FenMetadata,
) -> ValidationResult:
    return validate_board(
        board,
        active_color=metadata.active_color,
        castling=metadata.castling,
        en_passant=metadata.en_passant,
        halfmove=metadata.halfmove_clock,
        fullmove=metadata.fullmove_number,
    )


def run_fen(board: BoardState, metadata: FenMetadata) -> str:
    return build_fen(board, metadata)


def run_engine(fen: str, stockfish_path: str) -> EngineResult:
    return analyze_position(fen, stockfish_path=stockfish_path)


def run_overlay(
    original_bgr: np.ndarray,
    transform: ImageTransform,
    uci_move: str,
) -> np.ndarray:
    return draw_arrow_on_original(original_bgr, transform, uci_move)


def run_full_pipeline(
    ingest: IngestResult,
    transform: ImageTransform,
    detector: Detector,
    metadata: FenMetadata,
    stockfish_path: str,
    board_override: BoardState | None = None,
) -> PipelineState:
    """Orchestrate detect -> map -> validate -> FEN -> engine -> overlay.

    Halts before Stockfish on invalid state (NFR-R3, EC-03).
    """
    state = PipelineState(ingest=ingest)

    if board_override is not None:
        state.board = board_override
    else:
        state.detections = run_detection(ingest, detector)
        state.assignments = run_square_assignment(state.detections, transform)
        state.board = run_board_from_assignments(state.assignments)

    state.validation = run_validation(state.board, metadata)
    if not state.validation.valid:
        state.halted = True
        state.halt_reason = "; ".join(state.validation.errors)
        return state

    state.fen = run_fen(state.board, metadata)
    state.engine_result = run_engine(state.fen, stockfish_path)

    if state.engine_result.best_move_uci:
        state.overlay_bgr = run_overlay(
            ingest.original_bgr,
            transform,
            state.engine_result.best_move_uci,
        )

    return state


def load_demo_ingest(image_path, display_scale: float = 1.0) -> IngestResult:
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Demo image not found: {image_path}")
    return ingest_array(img, display_scale=display_scale)
