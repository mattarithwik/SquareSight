"""FEN builder with full metadata (FR-D3/D4)."""

from __future__ import annotations

from dataclasses import dataclass

from squaresight.chess_logic.board import BoardState


@dataclass
class FenMetadata:
    active_color: str = "w"
    castling: str = "-"
    en_passant: str = "-"
    halfmove_clock: int = 0
    fullmove_number: int = 1


def infer_castling(board: BoardState) -> str:
    """Infer castling rights from standard home squares."""
    rights = []
    if board.get_square(4, 7) == "K" and board.get_square(7, 7) == "R":
        rights.append("K")
    if board.get_square(4, 7) == "K" and board.get_square(0, 7) == "R":
        rights.append("Q")
    if board.get_square(4, 0) == "k" and board.get_square(7, 0) == "r":
        rights.append("k")
    if board.get_square(4, 0) == "k" and board.get_square(0, 0) == "r":
        rights.append("q")
    return "".join(rights) if rights else "-"


def build_fen(board: BoardState, metadata: FenMetadata | None = None) -> str:
    """Build complete FEN string with metadata."""
    meta = metadata or FenMetadata()
    castling = meta.castling.strip() if meta.castling else infer_castling(board)
    en_passant = meta.en_passant.strip() if meta.en_passant else "-"
    placement = board.piece_placement_fen()
    return (
        f"{placement} {meta.active_color} {castling or '-'} "
        f"{en_passant or '-'} {meta.halfmove_clock} {meta.fullmove_number}"
    )


def parse_fen_metadata(fen: str) -> tuple[BoardState, FenMetadata]:
    """Parse a FEN string into board state and metadata."""
    parts = fen.strip().split()
    if len(parts) != 6:
        raise ValueError("FEN must have 6 fields")
    ranks = parts[0].split("/")
    if len(ranks) != 8:
        raise ValueError("FEN must have 8 ranks")
    grid: list[list[str]] = []
    for rank_str in ranks:
        row: list[str] = []
        for ch in rank_str:
            if ch.isdigit():
                row.extend(["."] * int(ch))
            else:
                row.append(ch)
        if len(row) != 8:
            raise ValueError(f"Rank has {len(row)} squares: {rank_str}")
        grid.append(row)
    board = BoardState.from_grid(grid)
    meta = FenMetadata(
        active_color=parts[1],
        castling=parts[2],
        en_passant=parts[3],
        halfmove_clock=int(parts[4]),
        fullmove_number=int(parts[5]),
    )
    return board, meta
