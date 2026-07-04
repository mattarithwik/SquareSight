"""Stockfish engine integration with caching and graceful fallback."""

from __future__ import annotations

import atexit
import shutil
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

from squaresight.config import DEFAULT_STOCKFISH_PATH, ENGINE_TIME_LIMIT_MS


@dataclass
class EngineResult:
    best_move_uci: str | None
    evaluation: str | None
    available: bool
    message: str


_engines: list[chess.engine.SimpleEngine] = []


def _register_cleanup(engine: chess.engine.SimpleEngine) -> None:
    _engines.append(engine)
    atexit.register(_cleanup_engines)


def _cleanup_engines() -> None:
    for eng in _engines:
        try:
            eng.quit()
        except Exception:
            pass
    _engines.clear()


def find_stockfish(path: str | Path = DEFAULT_STOCKFISH_PATH) -> Path | None:
    """Locate Stockfish binary."""
    p = Path(path)
    if p.is_file():
        return p
    which = shutil.which(str(path))
    if which:
        return Path(which)
    return None


def create_engine(
    stockfish_path: str | Path = DEFAULT_STOCKFISH_PATH,
) -> chess.engine.SimpleEngine | None:
    """Open Stockfish engine; returns None if unavailable."""
    found = find_stockfish(stockfish_path)
    if found is None:
        return None
    try:
        engine = chess.engine.SimpleEngine.popen_uci(str(found))
        _register_cleanup(engine)
        return engine
    except (chess.engine.EngineError, OSError):
        return None


def get_cached_engine(stockfish_path: str = DEFAULT_STOCKFISH_PATH):
    """Streamlit-cached engine factory. Falls back to module-level cache outside Streamlit."""
    try:
        import streamlit as st

        @st.cache_resource
        def _cached(path: str) -> chess.engine.SimpleEngine | None:
            return create_engine(path)

        return _cached(stockfish_path)
    except ImportError:
        return create_engine(stockfish_path)


def analyze_position(
    fen: str,
    stockfish_path: str = DEFAULT_STOCKFISH_PATH,
    time_limit_ms: int = ENGINE_TIME_LIMIT_MS,
    engine: chess.engine.SimpleEngine | None = None,
) -> EngineResult:
    """Analyze FEN and return best move UCI."""
    eng = engine if engine is not None else get_cached_engine(stockfish_path)
    if eng is None:
        return EngineResult(
            best_move_uci=None,
            evaluation=None,
            available=False,
            message="Stockfish not found. Install Stockfish and set STOCKFISH_PATH.",
        )
    try:
        board = chess.Board(fen)
        limit = chess.engine.Limit(time=time_limit_ms / 1000.0)
        result = eng.play(board, limit)
        if result.move is None:
            return EngineResult(
                best_move_uci=None,
                evaluation=None,
                available=True,
                message="Engine returned no move.",
            )
        if result.move not in board.legal_moves:
            return EngineResult(
                best_move_uci=None,
                evaluation=None,
                available=True,
                message="Engine returned an illegal move for this position.",
            )
        info = eng.analyse(board, limit)
        score = info.get("score")
        eval_str = str(score) if score else None
        return EngineResult(
            best_move_uci=result.move.uci(),
            evaluation=eval_str,
            available=True,
            message="OK",
        )
    except Exception as e:
        return EngineResult(
            best_move_uci=None,
            evaluation=None,
            available=False,
            message=f"Engine error: {e}",
        )
