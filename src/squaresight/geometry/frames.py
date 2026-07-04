"""Coordinate frame hub for image geometry conversions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from squaresight.config import BOARD_PLANE_SIZE, MODEL_INPUT_SIZE


@dataclass(frozen=True)
class Point2D:
    """A 2D point in a named coordinate frame."""

    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)


@dataclass
class ImageTransform:
    """Tracks conversions between original, display, model, and board-plane frames.

    Frames:
    - original: native uploaded image pixels (W x H)
    - display: Streamlit-rendered image (scaled for UI, same aspect as original)
    - model: letterboxed 640x640 YOLO input
    - board: 800x800 canonical board plane (via homography M)
    """

    original_width: int
    original_height: int
    display_scale: float = 1.0
    letterbox_scale: float = 1.0
    pad_x: float = 0.0
    pad_y: float = 0.0
    model_size: int = MODEL_INPUT_SIZE
    board_size: int = BOARD_PLANE_SIZE
    # Optional 3x3 homography: original -> board (set after calibration)
    homography_original_to_board: np.ndarray | None = None
    homography_board_to_original: np.ndarray | None = None

    @classmethod
    def from_letterbox(
        cls,
        original_width: int,
        original_height: int,
        letterbox_scale: float,
        pad_x: float,
        pad_y: float,
        display_scale: float = 1.0,
        model_size: int = MODEL_INPUT_SIZE,
    ) -> ImageTransform:
        return cls(
            original_width=original_width,
            original_height=original_height,
            display_scale=display_scale,
            letterbox_scale=letterbox_scale,
            pad_x=pad_x,
            pad_y=pad_y,
            model_size=model_size,
        )

    def set_homography(self, m_original_to_board: np.ndarray) -> None:
        """Set homography matrices (original <-> board plane)."""
        self.homography_original_to_board = m_original_to_board.astype(np.float64)
        self.homography_board_to_original = np.linalg.inv(m_original_to_board).astype(np.float64)

    # --- Display <-> Original ---
    def display_to_original(self, pt: Point2D) -> Point2D:
        """Convert display-frame point to original image pixels."""
        if self.display_scale == 0:
            raise ValueError("display_scale must be non-zero")
        return Point2D(pt.x / self.display_scale, pt.y / self.display_scale)

    def original_to_display(self, pt: Point2D) -> Point2D:
        return Point2D(pt.x * self.display_scale, pt.y * self.display_scale)

    # --- Original <-> Model (letterbox) ---
    def original_to_model(self, pt: Point2D) -> Point2D:
        """Map original image coords into letterboxed model frame."""
        return Point2D(
            pt.x * self.letterbox_scale + self.pad_x,
            pt.y * self.letterbox_scale + self.pad_y,
        )

    def model_to_original(self, pt: Point2D) -> Point2D:
        """Inverse of letterbox: model frame back to original."""
        if self.letterbox_scale == 0:
            raise ValueError("letterbox_scale must be non-zero")
        return Point2D(
            (pt.x - self.pad_x) / self.letterbox_scale,
            (pt.y - self.pad_y) / self.letterbox_scale,
        )

    # --- Display <-> Model (via original) ---
    def display_to_model(self, pt: Point2D) -> Point2D:
        return self.original_to_model(self.display_to_original(pt))

    def model_to_display(self, pt: Point2D) -> Point2D:
        return self.original_to_display(self.model_to_original(pt))

    # --- Original <-> Board (homography) ---
    def _require_homography(self) -> np.ndarray:
        if self.homography_original_to_board is None:
            raise ValueError("Homography not set; calibrate board corners first.")
        return self.homography_original_to_board

    def _require_inverse_homography(self) -> np.ndarray:
        if self.homography_board_to_original is None:
            raise ValueError("Homography not set; calibrate board corners first.")
        return self.homography_board_to_original

    def original_to_board(self, pt: Point2D) -> Point2D:
        """Project original-image point to 800x800 board plane."""
        m = self._require_homography()
        src = np.array([pt.x, pt.y, 1.0], dtype=np.float64)
        dst = m @ src
        if abs(dst[2]) < 1e-12:
            raise ValueError("Homography projection degenerate")
        return Point2D(dst[0] / dst[2], dst[1] / dst[2])

    def board_to_original(self, pt: Point2D) -> Point2D:
        """Back-project board-plane point to original image."""
        m_inv = self._require_inverse_homography()
        src = np.array([pt.x, pt.y, 1.0], dtype=np.float64)
        dst = m_inv @ src
        if abs(dst[2]) < 1e-12:
            raise ValueError("Homography back-projection degenerate")
        return Point2D(dst[0] / dst[2], dst[1] / dst[2])

    def model_to_board(self, pt: Point2D) -> Point2D:
        return self.original_to_board(self.model_to_original(pt))

    def board_to_model(self, pt: Point2D) -> Point2D:
        return self.original_to_model(self.board_to_original(pt))

    def display_to_board(self, pt: Point2D) -> Point2D:
        return self.original_to_board(self.display_to_original(pt))

    def board_to_display(self, pt: Point2D) -> Point2D:
        return self.original_to_display(self.board_to_original(pt))
