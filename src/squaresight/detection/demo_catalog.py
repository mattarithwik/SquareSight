"""Catalog of bundled demo images and board states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from squaresight.chess_logic.board import BoardState
from squaresight.chess_logic.fen import FenMetadata
from squaresight.config import PROJECT_ROOT
from squaresight.geometry.frames import Point2D
from squaresight.geometry.orientation import OrientationMode

DEMO_DIR = PROJECT_ROOT / "assets" / "demo"

# Chess.com screenshots: white at top, files h-a left-to-right (reversed vs standard).
# Click order is top-left, top-right, bottom-right, bottom-left.
_CHESSCOM_CORNER_LABELS = ("H1", "A1", "A8", "H8")

STARTING_POSITION = [
    "rnbqkbnr",
    "pppppppp",
    "........",
    "........",
    "........",
    "........",
    "PPPPPPPP",
    "RNBQKBNR",
]

AFTER_E4_E5 = [
    "rnbqkbnr",
    "pppp.ppp",
    "........",
    "....p...",
    "....P...",
    "........",
    "PPPP.PPP",
    "RNBQKBNR",
]

MIDGAME_POSITION = [
    "rn.q.k.r",
    "pp....pp",
    "....Npn.",
    "........",
    "..QB....",
    "........",
    "PP...PPP",
    "R..K...R",
]


@dataclass(frozen=True)
class DemoFixture:
    id: str
    name: str
    image_path: Path
    detections_path: Path
    board: BoardState
    orientation: OrientationMode
    default_corners: tuple[Point2D, Point2D, Point2D, Point2D]
    metadata: FenMetadata
    description: str = ""
    # Labels for each default corner click: top-left, top-right, bottom-right, bottom-left
    corner_labels: tuple[str, str, str, str] | None = None


def _grid(rows: list[str]) -> BoardState:
    if len(rows) != 8 or any(len(r) != 8 for r in rows):
        raise ValueError("Board grid must be 8x8")
    return BoardState.from_grid([list(row) for row in rows])


def corners_for_image(path: Path, inset: float = 2.0) -> tuple[Point2D, Point2D, Point2D, Point2D]:
    """Outer board corners for chess.com-style screenshots (board fills the frame)."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Demo image not found: {path}")
    height, width = img.shape[:2]
    return (
        Point2D(inset, inset),
        Point2D(width - inset, inset),
        Point2D(width - inset, height - inset),
        Point2D(inset, height - inset),
    )


def _chesscom_demo(
    demo_id: str,
    name: str,
    image_name: str,
    board_rows: list[str],
    metadata: FenMetadata,
    description: str,
) -> DemoFixture:
    image_path = DEMO_DIR / image_name
    return DemoFixture(
        id=demo_id,
        name=name,
        image_path=image_path,
        detections_path=DEMO_DIR / f"{demo_id}_detections.json",
        board=_grid(board_rows),
        orientation=OrientationMode.EXPLICIT,
        default_corners=corners_for_image(image_path),
        corner_labels=_CHESSCOM_CORNER_LABELS,
        metadata=metadata,
        description=description,
    )


DEMO_FIXTURES: list[DemoFixture] = [
    DemoFixture(
        id="demo1",
        name="Demo 1 — Synthetic starting position",
        image_path=DEMO_DIR / "board.jpg",
        detections_path=DEMO_DIR / "detections.json",
        board=_grid(STARTING_POSITION),
        orientation=OrientationMode.WHITE_AT_BOTTOM,
        default_corners=(
            Point2D(0, 0),
            Point2D(800, 0),
            Point2D(800, 800),
            Point2D(0, 800),
        ),
        metadata=FenMetadata(),
        description="Generated checkerboard with piece markers.",
    ),
    _chesscom_demo(
        "demo2",
        "Demo 2 — Starting position (blue board)",
        "demo2.jpg",
        STARTING_POSITION,
        FenMetadata(),
        "Standard starting position; white pieces at the top of the image.",
    ),
    _chesscom_demo(
        "demo3",
        "Demo 3 — After 1.e4 e5",
        "demo3.jpg",
        AFTER_E4_E5,
        FenMetadata(fullmove_number=2),
        "Open game with white pawn on e4 and black pawn on e5.",
    ),
    _chesscom_demo(
        "demo4",
        "Demo 4 — Midgame (knight fork)",
        "demo4.jpg",
        MIDGAME_POSITION,
        FenMetadata(active_color="w", castling="-", fullmove_number=15),
        "Tactical position with white knight on e6 and black king in check.",
    ),
]


def get_demo(demo_id: str) -> DemoFixture:
    for demo in DEMO_FIXTURES:
        if demo.id == demo_id:
            return demo
    raise KeyError(f"Unknown demo id: {demo_id}")


def corner_labels_for(demo: DemoFixture) -> tuple[str, str, str, str] | None:
    """Return corner labels for a demo (handles older cached DemoFixture instances)."""
    labels = getattr(demo, "corner_labels", None)
    if labels:
        return labels
    if demo.id in ("demo2", "demo3", "demo4"):
        return _CHESSCOM_CORNER_LABELS
    return None
