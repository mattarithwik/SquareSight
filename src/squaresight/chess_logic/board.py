"""8x8 board reconstruction from square assignments."""

from __future__ import annotations

from dataclasses import dataclass, field

from squaresight.geometry.anchors import SquareAssignment

EMPTY = "."


@dataclass
class BoardState:
    """8x8 grid: rows 0-7 = ranks 8-1, cols 0-7 = files a-h."""

    grid: list[list[str]] = field(default_factory=lambda: [[EMPTY] * 8 for _ in range(8)])

    def set_square(self, col: int, row: int, fen_char: str) -> None:
        if not (0 <= col <= 7 and 0 <= row <= 7):
            raise ValueError(f"Square out of range: ({col}, {row})")
        self.grid[row][col] = fen_char if fen_char else EMPTY

    def get_square(self, col: int, row: int) -> str:
        return self.grid[row][col]

    def clear(self) -> None:
        self.grid = [[EMPTY] * 8 for _ in range(8)]

    @classmethod
    def from_assignments(cls, assignments: list[SquareAssignment]) -> BoardState:
        board = cls()
        for a in assignments:
            board.set_square(a.col, a.row, a.fen_char)
        return board

    @classmethod
    def from_grid(cls, grid: list[list[str]]) -> BoardState:
        if len(grid) != 8 or any(len(row) != 8 for row in grid):
            raise ValueError("Grid must be 8x8")
        board = cls()
        for r in range(8):
            for c in range(8):
                board.set_square(c, r, grid[r][c] if grid[r][c] != EMPTY else "")
        return board

    def piece_placement_fen(self) -> str:
        """Rank 8 -> rank 1 FEN piece placement (FR-D3)."""
        ranks = []
        for row in range(8):
            rank_str = ""
            empty_count = 0
            for col in range(8):
                ch = self.grid[row][col]
                if ch == EMPTY:
                    empty_count += 1
                else:
                    if empty_count:
                        rank_str += str(empty_count)
                        empty_count = 0
                    rank_str += ch
            if empty_count:
                rank_str += str(empty_count)
            ranks.append(rank_str if rank_str else "8")
        return "/".join(ranks)

    def count_pieces(self) -> int:
        return sum(1 for row in self.grid for ch in row if ch != EMPTY)

    def kings(self) -> tuple[int, int]:
        white = sum(1 for row in self.grid for ch in row if ch == "K")
        black = sum(1 for row in self.grid for ch in row if ch == "k")
        return white, black

    def pawns_on_back_rank(self) -> list[str]:
        """Return squares with pawns on rank 1 or 8."""
        bad = []
        for col, ch in enumerate(self.grid[0]):
            if ch in ("P", "p"):
                bad.append(f"{chr(ord('a') + col)}8")
        for col, ch in enumerate(self.grid[7]):
            if ch in ("P", "p"):
                bad.append(f"{chr(ord('a') + col)}1")
        return bad

    def pawn_counts(self) -> tuple[int, int]:
        white = sum(1 for row in self.grid for ch in row if ch == "P")
        black = sum(1 for row in self.grid for ch in row if ch == "p")
        return white, black

    def promoted_piece_violations(self) -> list[str]:
        """Detect impossible piece counts given pawn promotions."""
        issues = []
        starting = {
            "white": {"Q": 1, "R": 2, "N": 2, "B": 2},
            "black": {"q": 1, "r": 2, "n": 2, "b": 2},
        }
        wp, bp = self.pawn_counts()
        for color, pawns, pieces in (
            ("white", wp, starting["white"]),
            ("black", bp, starting["black"]),
        ):
            missing_pawns = 8 - pawns
            for ch, start_count in pieces.items():
                actual = sum(1 for row in self.grid for cell in row if cell == ch)
                max_possible = start_count + missing_pawns
                if actual > max_possible:
                    issues.append(
                        f"{color}: {actual} {ch} pieces exceeds max {max_possible} "
                        f"for {pawns} pawns"
                    )
        return issues

    def duplicate_occupancy(self) -> list[str]:
        """Should not happen in grid but check assignments source."""
        return []
