"""Synthetic / demo detector for no-model path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from squaresight.config import DEMO_DETECTIONS_PATH
from squaresight.detection.base import Detection, Detector
from squaresight.detection.classes import CLASS_NAMES, fen_char_for_class


class SyntheticDetector(Detector):
    """Loads canned detections from a JSON fixture (demo/manual mode)."""

    def __init__(self, fixture_path: Path | str = DEMO_DETECTIONS_PATH) -> None:
        self.fixture_path = Path(fixture_path)
        self._detections: list[Detection] | None = None

    def is_available(self) -> bool:
        return self.fixture_path.is_file()

    def _load_fixture(self) -> list[Detection]:
        if self._detections is not None:
            return self._detections
        with open(self.fixture_path) as f:
            data = json.load(f)
        dets = []
        for item in data["detections"]:
            class_name = item["class_name"]
            dets.append(
                Detection(
                    class_id=item.get("class_id", CLASS_NAMES.index(class_name)),
                    class_name=class_name,
                    fen_char=item.get("fen_char", fen_char_for_class(class_name)),
                    confidence=item["confidence"],
                    bbox=tuple(item["bbox"]),
                )
            )
        self._detections = dets
        return dets

    def detect(self, model_image: np.ndarray) -> list[Detection]:
        return list(self._load_fixture())

    @staticmethod
    def empty() -> SyntheticDetector:
        """Detector that returns no detections (pure manual mode)."""
        det = SyntheticDetector.__new__(SyntheticDetector)
        det.fixture_path = Path()
        det._detections = []
        return det
