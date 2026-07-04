"""Validation and invalid FEN diagnostic tests."""

import chess

from squaresight.chess_logic.board import BoardState
from squaresight.chess_logic.validation import validate_board


def _board_from_placement(placement: str) -> BoardState:
    ranks = placement.split("/")
    grid = []
    for rank_str in ranks:
        row = []
        for ch in rank_str:
            if ch.isdigit():
                row.extend(["."] * int(ch))
            else:
                row.append(ch)
        grid.append(row)
    return BoardState.from_grid(grid)


def test_invalid_two_white_kings():
    # Two white kings
    board = _board_from_placement("k7/8/8/8/8/8/8/KK6")
    result = validate_board(board)
    assert not result.valid
    assert any("white king" in e.lower() for e in result.errors)


def test_pawns_on_back_rank():
    board = _board_from_placement("8/8/8/8/8/8/8/P7")
    result = validate_board(board)
    assert not result.valid
    assert any("back rank" in e.lower() for e in result.errors)


def test_valid_starting_position():
    board = _board_from_placement("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
    result = validate_board(board, castling="KQkq")
    assert result.valid
    assert chess.Board(result.fen).is_valid()


def test_invalid_castling_rights():
    board = _board_from_placement("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
    validate_board(board, castling="K")
    # Move king away — K castling right should fail
    board.set_square(4, 7, ".")
    result = validate_board(board, castling="K")
    assert not result.valid


def test_invalid_metadata_is_reported_clearly():
    board = _board_from_placement("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
    result = validate_board(
        board,
        active_color="white",
        castling="KK",
        halfmove=-1,
        fullmove=0,
    )
    assert not result.valid
    assert any("Active color" in e for e in result.errors)
    assert any("duplicate" in e for e in result.errors)
    assert any("Halfmove" in e for e in result.errors)
    assert any("Fullmove" in e for e in result.errors)
