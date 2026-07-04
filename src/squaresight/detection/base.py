"""Detector abstract base and Detection dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """A single piece detection in model (640x640) frame."""

    class_id: int
    class_name: str
    fen_char: str
    confidence: float
    # bbox in model frame: (x1, y1, x2, y2)
    bbox: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class Detector(ABC):
    """Swappable piece detector interface."""

    @abstractmethod
    def detect(self, model_image) -> list[Detection]:
        """Run detection on a letterboxed model-frame image (numpy BGR)."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this detector can run (model loaded, etc.)."""
