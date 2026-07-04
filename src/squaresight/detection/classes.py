"""YOLO class definitions and FEN character mapping."""

from __future__ import annotations

# 12 classes: 6 white + 6 black piece types
CLASS_NAMES: list[str] = [
    "white_pawn",
    "white_knight",
    "white_bishop",
    "white_rook",
    "white_queen",
    "white_king",
    "black_pawn",
    "black_knight",
    "black_bishop",
    "black_rook",
    "black_queen",
    "black_king",
]

FEN_CHAR_MAP: dict[str, str] = {
    "white_pawn": "P",
    "white_knight": "N",
    "white_bishop": "B",
    "white_rook": "R",
    "white_queen": "Q",
    "white_king": "K",
    "black_pawn": "p",
    "black_knight": "n",
    "black_bishop": "b",
    "black_rook": "r",
    "black_queen": "q",
    "black_king": "k",
}

NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}


def fen_char_for_class(class_name: str) -> str:
    if class_name not in FEN_CHAR_MAP:
        raise ValueError(f"Unknown class: {class_name}")
    return FEN_CHAR_MAP[class_name]
