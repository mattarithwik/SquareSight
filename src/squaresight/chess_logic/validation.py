"""Strict board validation with python-chess and custom diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field

import chess

from squaresight.chess_logic.board import BoardState


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fen: str | None = None

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.valid = False


def validate_castling_rights(board: BoardState, castling: str) -> list[str]:
    """Check castling rights against king/rook home squares."""
    issues = []
    if not castling:
        return issues
    if castling == "-":
        return issues
    if "-" in castling:
        issues.append("Castling rights must be '-' or a combination of KQkq")
        return issues
    if len(set(castling)) != len(castling):
        issues.append("Castling rights contain duplicate entries")
    # White king e1, rooks a1/h1; Black king e8, rooks a8/h8
    rights_map = {
        "K": (board.get_square(4, 7) == "K" and board.get_square(7, 7) == "R"),
        "Q": (board.get_square(4, 7) == "K" and board.get_square(0, 7) == "R"),
        "k": (board.get_square(4, 0) == "k" and board.get_square(7, 0) == "r"),
        "q": (board.get_square(4, 0) == "k" and board.get_square(0, 0) == "r"),
    }
    for ch in castling:
        if ch not in rights_map:
            issues.append(f"Invalid castling character: {ch}")
        elif not rights_map[ch]:
            issues.append(f"Castling right '{ch}' inconsistent with piece positions")
    return issues


def validate_en_passant(board: BoardState, ep_square: str, active_color: str) -> list[str]:
    """Basic en-passant square consistency."""
    if ep_square == "-":
        return []
    try:
        sq = chess.parse_square(ep_square)
    except ValueError:
        return [f"Invalid en-passant square: {ep_square}"]

    file = chess.square_file(sq)
    issues = []
    if active_color == "w":
        pawn_row = 3  # rank 5 in chess = row index 3 from top (rank 8=0)
        pawn_char = "P"
        behind_row = 2
    else:
        pawn_row = 4
        pawn_char = "p"
        behind_row = 5

    if board.get_square(file, pawn_row) != pawn_char:
        issues.append(f"En-passant square {ep_square} has no eligible pawn")
    elif board.get_square(file, behind_row) != ".":
        issues.append(f"En-passant capture square behind {ep_square} is occupied")
    return issues


def validate_board(
    board: BoardState,
    active_color: str = "w",
    castling: str = "-",
    en_passant: str = "-",
    halfmove: int = 0,
    fullmove: int = 1,
) -> ValidationResult:
    """Run PRD checks (FR-D2) plus python-chess validation."""
    result = ValidationResult(valid=True)
    castling = castling.strip() if castling else "-"
    en_passant = en_passant.strip() if en_passant else "-"

    if active_color not in {"w", "b"}:
        result.add_error(f"Active color must be 'w' or 'b', got {active_color!r}")
    if halfmove < 0:
        result.add_error(f"Halfmove clock must be non-negative, got {halfmove}")
    if fullmove < 1:
        result.add_error(f"Fullmove number must be at least 1, got {fullmove}")

    # King counts
    wk, bk = board.kings()
    if wk != 1:
        result.add_error(f"Expected 1 white king, found {wk}")
    if bk != 1:
        result.add_error(f"Expected 1 black king, found {bk}")

    # Pawns on back ranks
    bad_pawns = board.pawns_on_back_rank()
    if bad_pawns:
        result.add_error(f"Pawns on back rank: {', '.join(bad_pawns)}")

    # Piece count
    if board.count_pieces() > 32:
        result.add_error(f"More than 32 pieces: {board.count_pieces()}")

    # Pawn counts
    wp, bp = board.pawn_counts()
    if wp > 8:
        result.add_error(f"White has {wp} pawns (max 8)")
    if bp > 8:
        result.add_error(f"Black has {bp} pawns (max 8)")

    for issue in board.promoted_piece_violations():
        result.add_error(issue)

    for issue in validate_castling_rights(board, castling):
        result.add_error(issue)

    if active_color in {"w", "b"}:
        for issue in validate_en_passant(board, en_passant, active_color):
            result.add_error(issue)

    placement = board.piece_placement_fen()
    fen = f"{placement} {active_color} {castling} {en_passant} {halfmove} {fullmove}"
    result.fen = fen

    if result.valid:
        try:
            chess_board = chess.Board(fen)
            if not chess_board.is_valid():
                result.add_error("python-chess Board.is_valid() returned False")
            # Side to move legality: king not left in illegal check from prior move
            if chess_board.is_check():
                result.warnings.append("Current side to move is in check")
        except ValueError as e:
            result.add_error(f"Invalid FEN: {e}")

    return result
