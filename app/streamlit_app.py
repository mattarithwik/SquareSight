"""SquareSight Streamlit workspace."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import replace
from pathlib import Path

# Allow `streamlit run app/streamlit_app.py` without `pip install -e .`.
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import chess
import cv2
import numpy as np
import PIL.Image
import PIL.ImageDraw
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from squaresight.chess_logic.board import EMPTY, BoardState
from squaresight.chess_logic.engine import find_stockfish
from squaresight.chess_logic.fen import FenMetadata, infer_castling, parse_fen_metadata
from squaresight.config import DEFAULT_CONFIDENCE, DEFAULT_IOU, DEFAULT_STOCKFISH_PATH, MODEL_PATH
from squaresight.detection.demo_catalog import (
    DEMO_FIXTURES,
    DemoFixture,
    corner_labels_for,
    get_demo,
)
from squaresight.detection.stub import SyntheticDetector
from squaresight.detection.yolo import YoloDetector
from squaresight.geometry.frames import Point2D
from squaresight.geometry.orientation import OrientationMode
from squaresight.ingestion.image_io import ImageValidationError, ingest_bytes
from squaresight.pipeline.static_pipeline import (
    load_demo_ingest,
    run_auto_calibration,
    run_board_from_assignments,
    run_calibration,
    run_detection,
    run_engine,
    run_fen,
    run_square_assignment,
    run_validation,
)
from squaresight.rendering.overlay import draw_arrow_on_original

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
FILES = list("abcdefgh")
PIECE_OPTIONS = ["", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
CALIBRATION_MAX_WIDTH = 560


def init_session_state() -> None:
    defaults = {
        "ingest": None,
        "transform": None,
        "board": None,
        "fen_metadata": FenMetadata(),
        "detections": [],
        "assignments": [],
        "calibrated": False,
        "click_history": [],
        "corner_clicks": [],
        "demo_detections_path": None,
        "demo_corner_labels": None,
        "demo_orientation": OrientationMode.WHITE_AT_BOTTOM.value,
        "selected_demo_id": None,
        "uploaded_signature": None,
        "pipeline_result": None,
        "fen": None,
        "last_status": None,
        "confidence": DEFAULT_CONFIDENCE,
        "force_demo": False,
        "stockfish_path": DEFAULT_STOCKFISH_PATH,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.25rem;
            max-width: 1360px;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.25rem;
        }
        .ss-panel {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            background: #ffffff;
        }
        .ss-muted {
            color: #6b7280;
            font-size: 0.9rem;
        }
        .ss-board-status {
            border-left: 4px solid #d1d5db;
            padding: 0.6rem 0.8rem;
            background: #f9fafb;
            border-radius: 4px;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def clear_board_widget_state() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith("sq_") or key.startswith("meta_"):
            del st.session_state[key]


def clone_board(board: BoardState) -> BoardState:
    return BoardState.from_grid([row[:] for row in board.grid])


def set_board(board: BoardState, metadata: FenMetadata | None = None) -> None:
    st.session_state.board = clone_board(board)
    if metadata is not None:
        st.session_state.fen_metadata = replace(metadata)
    st.session_state.pipeline_result = None
    st.session_state.fen = None
    clear_board_widget_state()


def reset_position(*, keep_image: bool) -> None:
    st.session_state.board = None
    st.session_state.detections = []
    st.session_state.assignments = []
    st.session_state.pipeline_result = None
    st.session_state.fen = None
    clear_board_widget_state()
    if not keep_image:
        st.session_state.ingest = None
        st.session_state.transform = None
        st.session_state.uploaded_signature = None
    st.session_state.calibrated = False
    st.session_state.click_history = []
    st.session_state.corner_clicks = []
    st.session_state.demo_detections_path = None
    st.session_state.demo_corner_labels = None
    st.session_state.selected_demo_id = None
    st.session_state.last_status = None


def bgr_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Could not encode image for display.")
    return buf.tobytes()


def calibration_view_image(ingest) -> tuple[PIL.Image.Image, float, int]:
    """Build a fixed-size clickable image and return display-to-original scale."""
    original_width = ingest.transform.original_width
    original_height = ingest.transform.original_height
    scale = min(1.0, CALIBRATION_MAX_WIDTH / float(original_width))
    display_width = max(1, int(round(original_width * scale)))
    display_height = max(1, int(round(original_height * scale)))

    img_rgb = cv2.cvtColor(ingest.original_bgr, cv2.COLOR_BGR2RGB)
    img_pil = PIL.Image.fromarray(img_rgb)
    if (display_width, display_height) != img_pil.size:
        img_pil = img_pil.resize(
            (display_width, display_height),
            PIL.Image.Resampling.LANCZOS,
        )

    draw = PIL.ImageDraw.Draw(img_pil)
    radius = max(5, int(display_width * 0.012))
    for idx, point in enumerate(st.session_state.click_history):
        x = float(point[0]) * scale
        y = float(point[1]) * scale
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#ef4444")
        draw.text((x + radius + 3, y - radius), str(idx + 1), fill="#ef4444")

    return img_pil, scale, display_width


def upload_signature(filename: str, data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    return f"{filename}:{len(data)}:{digest}"


def board_or_empty() -> BoardState:
    if st.session_state.board is None:
        st.session_state.board = BoardState()
    return st.session_state.board


def piece_counts(board: BoardState) -> dict[str, int]:
    white = sum(1 for row in board.grid for cell in row if cell.isupper())
    black = sum(1 for row in board.grid for cell in row if cell.islower())
    kings = board.kings()
    return {"white": white, "black": black, "pieces": white + black, "wk": kings[0], "bk": kings[1]}


def get_detector():
    if MODEL_PATH.is_file() and not st.session_state.force_demo:
        return YoloDetector(confidence=st.session_state.confidence, iou=DEFAULT_IOU)
    fixture_path = st.session_state.get("demo_detections_path")
    if fixture_path:
        return SyntheticDetector(fixture_path=fixture_path)
    return SyntheticDetector.empty()


def load_demo_fixture(demo: DemoFixture) -> None:
    ingest = load_demo_ingest(demo.image_path, display_scale=1.0)
    labels = corner_labels_for(demo)
    st.session_state.ingest = ingest
    st.session_state.transform = ingest.transform
    st.session_state.selected_demo_id = demo.id
    st.session_state.demo_detections_path = demo.detections_path
    st.session_state.demo_orientation = demo.orientation.value
    st.session_state.demo_corner_labels = labels
    st.session_state.click_history = [(corner.x, corner.y) for corner in demo.default_corners]
    st.session_state.corner_clicks = list(demo.default_corners)
    st.session_state.detections = []
    st.session_state.assignments = []
    st.session_state.uploaded_signature = None
    set_board(demo.board, demo.metadata)
    for idx, corner in enumerate(demo.default_corners):
        st.session_state[f"cx_{idx}"] = float(corner.x)
        st.session_state[f"cy_{idx}"] = float(corner.y)
    run_calibration(
        ingest.transform,
        list(demo.default_corners),
        demo.orientation,
        list(labels) if labels else None,
        input_frame="original",
    )
    st.session_state.calibrated = True
    st.session_state.last_status = f"Loaded {demo.name}."


def load_uploaded_image(filename: str, data: bytes) -> None:
    signature = upload_signature(filename, data)
    if signature == st.session_state.uploaded_signature:
        return
    ingest = ingest_bytes(data, display_scale=1.0)
    reset_position(keep_image=False)
    st.session_state.ingest = ingest
    st.session_state.transform = ingest.transform
    st.session_state.uploaded_signature = signature
    st.session_state.fen_metadata = FenMetadata()
    st.session_state.last_status = f"Loaded {filename}."


def render_header() -> None:
    st.title("SquareSight")
    st.caption("Calibrate a board photo, review the position, then analyze a legal FEN.")


def render_sidebar() -> None:
    st.sidebar.header("Runtime")
    model_available = MODEL_PATH.is_file()
    if model_available:
        st.sidebar.success("YOLO model ready")
        st.sidebar.checkbox("Use demo detector", key="force_demo")
    else:
        st.sidebar.info("Demo/manual mode")
        st.session_state.force_demo = True

    st.sidebar.slider(
        "Detection confidence",
        min_value=0.1,
        max_value=1.0,
        step=0.05,
        key="confidence",
    )

    path = st.sidebar.text_input("Stockfish path", st.session_state.stockfish_path)
    st.session_state.stockfish_path = path.strip() or DEFAULT_STOCKFISH_PATH
    if find_stockfish(st.session_state.stockfish_path):
        st.sidebar.success("Stockfish found")
    else:
        st.sidebar.warning("Stockfish unavailable")

    if st.sidebar.button("Reset Workspace", use_container_width=True):
        reset_position(keep_image=False)
        st.rerun()


def render_source_panel() -> None:
    st.subheader("Source")
    demo_labels = {demo.id: demo.name for demo in DEMO_FIXTURES}
    selected_id = st.selectbox(
        "Demo board",
        options=list(demo_labels),
        format_func=lambda key: demo_labels[key],
    )
    selected_demo = get_demo(selected_id)
    st.caption(selected_demo.description)
    if st.button("Load Demo", type="secondary", use_container_width=True):
        load_demo_fixture(selected_demo)
        st.rerun()

    uploaded = st.file_uploader("Upload board photo", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        try:
            load_uploaded_image(uploaded.name, uploaded.getvalue())
        except ImageValidationError as exc:
            st.error(str(exc))

    if st.session_state.last_status:
        st.success(st.session_state.last_status)


def render_image_preview() -> None:
    ingest = st.session_state.ingest
    if ingest is None:
        st.info("Load a demo or upload a board photo to begin.")
        return
    image = (
        st.session_state.pipeline_result
        if st.session_state.pipeline_result is not None
        else ingest.original_bgr
    )
    caption = "Best-move overlay" if st.session_state.pipeline_result is not None else "Board image"
    st.image(bgr_to_png_bytes(image), caption=caption, use_container_width=True)


def render_calibration_panel() -> None:
    ingest = st.session_state.ingest
    if ingest is None:
        return

    st.subheader("Calibration")
    orientation_values = [
        OrientationMode.WHITE_AT_BOTTOM.value,
        OrientationMode.BLACK_AT_BOTTOM.value,
        OrientationMode.EXPLICIT.value,
    ]
    current = st.session_state.demo_orientation
    current_index = orientation_values.index(current) if current in orientation_values else 0
    mode_value = st.radio(
        "Board orientation",
        orientation_values,
        index=current_index,
        format_func=lambda value: value.replace("_", " ").title(),
        horizontal=True,
    )
    orientation = OrientationMode(mode_value)

    labels = None
    if orientation == OrientationMode.EXPLICIT:
        preset = st.session_state.get("demo_corner_labels")
        if preset:
            labels = list(preset)
            st.caption(f"Corner labels: {', '.join(labels)}")
        else:
            label_cols = st.columns(4)
            labels = []
            for idx, col in enumerate(label_cols):
                with col:
                    labels.append(
                        st.selectbox(
                            f"Corner {idx + 1}",
                            ["A8", "H8", "H1", "A1"],
                            key=f"corner_label_{idx}",
                        )
                    )

    img_pil, display_to_original_scale, display_width = calibration_view_image(ingest)

    st.caption("Click corners in this order: top-left, top-right, bottom-right, bottom-left.")
    click = streamlit_image_coordinates(img_pil, key="corner_picker", width=display_width)
    if click is not None:
        original_x = np.clip(
            click["x"] / display_to_original_scale,
            0,
            ingest.transform.original_width,
        )
        original_y = np.clip(
            click["y"] / display_to_original_scale,
            0,
            ingest.transform.original_height,
        )
        point = (
            float(original_x),
            float(original_y),
        )
        history = st.session_state.click_history
        is_new_point = not history or (
            abs(point[0] - history[-1][0]) > 1.0 or abs(point[1] - history[-1][1]) > 1.0
        )
        if len(history) < 4 and is_new_point:
            idx = len(history)
            history.append(point)
            st.session_state[f"cx_{idx}"] = float(point[0])
            st.session_state[f"cy_{idx}"] = float(point[1])
            st.rerun()

    col_apply, col_auto, col_clear = st.columns(3)
    with col_apply:
        if st.button("Apply Corners", type="primary", use_container_width=True):
            clicks = [
                Point2D(
                    float(st.session_state.get(f"cx_{idx}", 0.0)),
                    float(st.session_state.get(f"cy_{idx}", 0.0)),
                )
                for idx in range(4)
            ]
            try:
                run_calibration(
                    st.session_state.transform,
                    clicks,
                    orientation,
                    labels,
                    input_frame="original",
                )
                st.session_state.calibrated = True
                st.session_state.corner_clicks = clicks
                st.session_state.pipeline_result = None
                st.success("Calibration applied.")
            except Exception as exc:
                st.error(f"Calibration failed: {exc}")
    with col_auto:
        if st.button("Find Board", use_container_width=True):
            try:
                detections = run_detection(ingest, get_detector())
                st.session_state.detections = detections
                run_auto_calibration(
                    detections,
                    st.session_state.transform,
                    orientation,
                    original_bgr=ingest.original_bgr,
                )
                st.session_state.calibrated = True
                st.session_state.pipeline_result = None
                st.success("Board calibration found.")
            except Exception as exc:
                st.warning(f"Could not auto-calibrate: {exc}")
    with col_clear:
        if st.button("Clear Corners", use_container_width=True):
            st.session_state.click_history = []
            st.session_state.corner_clicks = []
            st.session_state.calibrated = False
            for idx in range(4):
                st.session_state[f"cx_{idx}"] = 0.0
                st.session_state[f"cy_{idx}"] = 0.0
            st.rerun()

    coord_cols = st.columns(4)
    width = float(ingest.transform.original_width)
    height = float(ingest.transform.original_height)
    for idx, col in enumerate(coord_cols):
        with col:
            st.number_input(f"C{idx + 1} X", 0.0, width, key=f"cx_{idx}")
            st.number_input(f"C{idx + 1} Y", 0.0, height, key=f"cy_{idx}")


def run_piece_detection() -> None:
    ingest = st.session_state.ingest
    if ingest is None:
        st.warning("Load an image first.")
        return
    if not st.session_state.calibrated:
        st.warning("Calibrate the board before assigning detections to squares.")
        return

    try:
        detections = run_detection(ingest, get_detector())
        st.session_state.detections = detections
        if not detections:
            st.warning("No pieces were detected. Existing board edits were left unchanged.")
            return
        assignments = run_square_assignment(detections, st.session_state.transform)
        st.session_state.assignments = assignments
        if not assignments:
            st.warning("Detections were found, but none landed on board squares.")
            return
        set_board(run_board_from_assignments(assignments))
        st.success(f"Detected {len(detections)} pieces and assigned {len(assignments)} squares.")
    except Exception as exc:
        st.error(f"Detection failed: {exc}")


def render_position_tools() -> None:
    st.subheader("Position")
    tool_cols = st.columns(4)
    with tool_cols[0]:
        if st.button("Detect Pieces", type="primary", use_container_width=True):
            run_piece_detection()
    with tool_cols[1]:
        if st.button("Starting Position", use_container_width=True):
            board, metadata = parse_fen_metadata(STARTING_FEN)
            set_board(board, metadata)
            st.rerun()
    with tool_cols[2]:
        if st.button("Clear Board", use_container_width=True):
            set_board(BoardState(), FenMetadata())
            st.rerun()
    with tool_cols[3]:
        if st.button("Keep Image, Reset", use_container_width=True):
            reset_position(keep_image=True)
            st.rerun()

    with st.expander("Load from FEN", expanded=False):
        fen_text = st.text_input("FEN", placeholder=STARTING_FEN)
        if st.button("Load FEN", use_container_width=True):
            try:
                board, metadata = parse_fen_metadata(fen_text)
                set_board(board, metadata)
                st.rerun()
            except (TypeError, ValueError) as exc:
                st.error(f"Could not read FEN: {exc}")


def render_board_status(board: BoardState) -> None:
    counts = piece_counts(board)
    st.markdown(
        f"""
        <div class="ss-board-status">
        <strong>Board status</strong><br>
        <span class="ss-muted">
        {counts["pieces"]} pieces · white {counts["white"]} · black {counts["black"]} ·
        kings {counts["wk"]}/{counts["bk"]}
        </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_board_editor(board: BoardState) -> BoardState:
    render_board_status(board)
    new_grid = [[EMPTY] * 8 for _ in range(8)]
    header_cols = st.columns([0.45, *([1] * 8)])
    header_cols[0].markdown("**Rank**")
    for idx, file_label in enumerate(FILES):
        header_cols[idx + 1].markdown(f"**{file_label}**")

    for row in range(8):
        rank = 8 - row
        cols = st.columns([0.45, *([1] * 8)])
        cols[0].markdown(f"**{rank}**")
        for col in range(8):
            current = board.get_square(col, row)
            with cols[col + 1]:
                value = st.selectbox(
                    f"{FILES[col]}{rank}",
                    PIECE_OPTIONS,
                    index=PIECE_OPTIONS.index(current) if current in PIECE_OPTIONS else 0,
                    key=f"sq_{col}_{row}",
                    label_visibility="collapsed",
                )
                new_grid[row][col] = value if value else EMPTY
    return BoardState.from_grid(new_grid)


def render_metadata_editor(board: BoardState) -> FenMetadata:
    metadata = st.session_state.fen_metadata
    default_castling = infer_castling(board)
    meta_cols = st.columns(5)
    with meta_cols[0]:
        metadata.active_color = st.selectbox(
            "Turn",
            ["w", "b"],
            index=0 if metadata.active_color == "w" else 1,
            format_func=lambda value: "White" if value == "w" else "Black",
            key="meta_active_color",
        )
    with meta_cols[1]:
        metadata.castling = st.text_input(
            "Castling",
            metadata.castling or default_castling,
            key="meta_castling",
        )
    with meta_cols[2]:
        metadata.en_passant = st.text_input(
            "En passant",
            metadata.en_passant or "-",
            key="meta_en_passant",
        )
    with meta_cols[3]:
        metadata.halfmove_clock = st.number_input(
            "Halfmove",
            min_value=0,
            max_value=200,
            value=int(metadata.halfmove_clock),
            key="meta_halfmove",
        )
    with meta_cols[4]:
        metadata.fullmove_number = st.number_input(
            "Fullmove",
            min_value=1,
            max_value=500,
            value=int(metadata.fullmove_number),
            key="meta_fullmove",
        )
    return metadata


def render_analysis_panel(board: BoardState, metadata: FenMetadata) -> None:
    st.subheader("Analysis")
    preview_fen = run_fen(board, metadata)
    st.code(preview_fen, language=None)

    if st.button("Validate and Analyze", type="primary", use_container_width=True):
        validation = run_validation(board, metadata)
        st.session_state.pipeline_result = None
        if not validation.valid:
            st.error("Fix the position before analysis.")
            for error in validation.errors:
                st.error(error)
            return

        st.session_state.fen = preview_fen
        engine_result = run_engine(preview_fen, st.session_state.stockfish_path)
        if not engine_result.available:
            st.warning(engine_result.message)
            return
        if not engine_result.best_move_uci:
            st.warning(engine_result.message)
            return

        chess_board = chess.Board(preview_fen)
        move = chess.Move.from_uci(engine_result.best_move_uci)
        if move not in chess_board.legal_moves:
            st.error("Engine returned a move that is illegal for the reviewed board.")
            return

        san = chess_board.san(move)
        st.success(f"Best move: {san} ({engine_result.best_move_uci})")
        if engine_result.evaluation:
            st.caption(f"Evaluation: {engine_result.evaluation}")

        transform = st.session_state.transform
        ingest = st.session_state.ingest
        if ingest is None or transform is None or transform.homography_original_to_board is None:
            st.info("Calibrate the board to draw the move arrow on the image.")
            return
        st.session_state.pipeline_result = draw_arrow_on_original(
            ingest.original_bgr,
            transform,
            engine_result.best_move_uci,
        )
        st.rerun()


def render_workspace() -> None:
    left, right = st.columns([0.95, 1.25], gap="large")
    with left:
        render_source_panel()
        st.divider()
        render_image_preview()
        render_calibration_panel()
    with right:
        render_position_tools()
        if st.session_state.board is None:
            st.info(
                "No position loaded yet. Detect pieces, load a demo, "
                "set the start position, or load a FEN."
            )
            return
        board = render_board_editor(board_or_empty())
        st.session_state.board = board
        metadata = render_metadata_editor(board)
        render_analysis_panel(board, metadata)


def main() -> None:
    st.set_page_config(page_title="SquareSight", page_icon="♟", layout="wide")
    init_session_state()
    inject_css()
    render_sidebar()
    render_header()
    render_workspace()


if __name__ == "__main__":
    main()
