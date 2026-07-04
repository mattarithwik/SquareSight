"""Demo board image and canned detections for no-model mode."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from squaresight.chess_logic.board import EMPTY, BoardState
from squaresight.config import BOARD_PLANE_SIZE, DEMO_DETECTIONS_PATH, DEMO_IMAGE_PATH, SQUARE_SIZE

STARTING_GRID = [
    list("rnbqkbnr"),
    list("pppppppp"),
    list("........"),
    list("........"),
    list("........"),
    list("........"),
    list("PPPPPPPP"),
    list("RNBQKBNR"),
]

CLASS_FOR_CHAR = {
    "P": "white_pawn",
    "N": "white_knight",
    "B": "white_bishop",
    "R": "white_rook",
    "Q": "white_queen",
    "K": "white_king",
    "p": "black_pawn",
    "n": "black_knight",
    "b": "black_bishop",
    "r": "black_rook",
    "q": "black_queen",
    "k": "black_king",
}

DISPLAY_FOR_CHAR = {
    "P": "P",
    "N": "N",
    "B": "B",
    "R": "R",
    "Q": "Q",
    "K": "K",
    "p": "p",
    "n": "n",
    "b": "b",
    "r": "r",
    "q": "q",
    "k": "k",
}


def draw_demo_board(size: int = BOARD_PLANE_SIZE) -> np.ndarray:
    """Checkerboard with simple piece markers so the demo image is not blank."""
    sq = size // 8
    img = np.zeros((size, size, 3), dtype=np.uint8)
    light = (220, 180, 120)
    dark = (160, 110, 60)
    for row in range(8):
        for col in range(8):
            color = light if (row + col) % 2 == 0 else dark
            y0, x0 = row * sq, col * sq
            img[y0 : y0 + sq, x0 : x0 + sq] = color

    font = cv2.FONT_HERSHEY_SIMPLEX
    for row in range(8):
        for col in range(8):
            ch = STARTING_GRID[row][col]
            if ch == ".":
                continue
            cx = int(col * sq + sq / 2)
            cy = int(row * sq + sq / 2)
            radius = int(sq * 0.38)
            is_white = ch.isupper()
            fill = (245, 245, 245) if is_white else (40, 40, 40)
            outline = (30, 30, 30) if is_white else (220, 220, 220)
            cv2.circle(img, (cx, cy), radius, fill, -1)
            cv2.circle(img, (cx, cy), radius, outline, 2)
            label = DISPLAY_FOR_CHAR[ch]
            scale = 0.9 if label in {"Q", "K"} else 0.75
            thickness = 2
            (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
            cv2.putText(
                img,
                label,
                (cx - tw // 2, cy + th // 2),
                font,
                scale,
                outline,
                thickness,
                cv2.LINE_AA,
            )
    return img


def make_demo_detections(model_size: int = 640) -> list[dict]:
    return make_detections_from_grid(STARTING_GRID, model_size)


def make_detections_from_grid(
    grid: list[list[str]],
    model_size: int = 640,
) -> list[dict]:
    scale = model_size / BOARD_PLANE_SIZE
    dets = []
    for row in range(8):
        for col in range(8):
            ch = grid[row][col]
            if ch == "." or ch == EMPTY:
                continue
            cx = col * SQUARE_SIZE + SQUARE_SIZE / 2
            cy = row * SQUARE_SIZE + SQUARE_SIZE / 2
            half = SQUARE_SIZE * 0.35
            class_name = CLASS_FOR_CHAR[ch]
            dets.append(
                {
                    "class_name": class_name,
                    "fen_char": ch,
                    "confidence": 0.95,
                    "bbox": [
                        (cx - half) * scale,
                        (cy - half) * scale,
                        (cx + half) * scale,
                        (cy + half) * scale,
                    ],
                }
            )
    return dets


def make_detections_from_board(
    board: BoardState,
    transform,
    half_size: float | None = None,
) -> list[dict]:
    """Build model-frame bboxes from a calibrated board state."""
    from squaresight.geometry.frames import Point2D

    if transform.homography_board_to_original is None:
        raise ValueError("Homography required to build detections from board")

    if half_size is None:
        half_size = SQUARE_SIZE * 0.35 * transform.letterbox_scale

    dets = []
    for row in range(8):
        for col in range(8):
            ch = board.get_square(col, row)
            if ch == EMPTY:
                continue
            center_board = Point2D(
                col * SQUARE_SIZE + SQUARE_SIZE / 2,
                row * SQUARE_SIZE + SQUARE_SIZE / 2,
            )
            center_model = transform.board_to_model(center_board)
            x1 = center_model.x - half_size
            y1 = center_model.y - half_size
            x2 = center_model.x + half_size
            y2 = center_model.y + half_size
            class_name = CLASS_FOR_CHAR[ch]
            dets.append(
                {
                    "class_name": class_name,
                    "fen_char": ch,
                    "confidence": 0.95,
                    "bbox": [x1, y1, x2, y2],
                }
            )
    return dets


def ensure_demo_assets(
    board_path: Path = DEMO_IMAGE_PATH,
    detections_path: Path = DEMO_DETECTIONS_PATH,
) -> None:
    board_path.parent.mkdir(parents=True, exist_ok=True)
    board = draw_demo_board()
    cv2.imwrite(str(board_path), board)
    payload = {"detections": make_demo_detections()}
    detections_path.write_text(json.dumps(payload, indent=2))
