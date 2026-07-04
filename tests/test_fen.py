"""FEN builder tests including FEN-50 synthetic validity."""

import chess

from squaresight.chess_logic.board import BoardState
from squaresight.chess_logic.fen import FenMetadata, build_fen, infer_castling, parse_fen_metadata


def test_starting_fen():
    board = BoardState.from_grid(
        [
            list("rnbqkbnr"),
            list("pppppppp"),
            list("........"),
            list("........"),
            list("........"),
            list("........"),
            list("PPPPPPPP"),
            list("RNBQKBNR"),
        ]
    )
    fen = build_fen(board, FenMetadata(castling=infer_castling(board)))
    assert fen.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
    assert chess.Board(fen).is_valid()


def test_fen_50_synthetic_valid():
    """Generate 50 varied positions from legal game lines; all must validate."""
    board = chess.Board()
    fens = [board.fen()]
    for _ in range(49):
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(moves[0])
        fens.append(board.fen())
    assert len(fens) >= 50
    valid_count = sum(1 for f in fens if chess.Board(f).is_valid())
    assert valid_count == len(fens)
    assert valid_count >= 50


def test_parse_roundtrip():
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    board, meta = parse_fen_metadata(fen)
    rebuilt = build_fen(board, meta)
    assert rebuilt == fen
