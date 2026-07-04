"""YOLOv8 detector implementation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from squaresight.config import DEFAULT_CONFIDENCE, DEFAULT_IOU, MODEL_PATH
from squaresight.detection.base import Detection, Detector
from squaresight.detection.classes import CLASS_NAMES, NAME_TO_ID, fen_char_for_class


class YoloDetector(Detector):
    """Ultralytics YOLO piece detector."""

    def __init__(
        self,
        model_path: Path | str = MODEL_PATH,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence = confidence
        self.iou = iou
        self._model = None

    def is_available(self) -> bool:
        return self.model_path.is_file()

    def _load_model(self):
        if self._model is None:
            if not self.is_available():
                raise FileNotFoundError(f"YOLO model not found: {self.model_path}")
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
        return self._model

    def detect(self, model_image: np.ndarray) -> list[Detection]:
        model = self._load_model()
        results = model.predict(
            model_image,
            conf=self.confidence,
            iou=self.iou,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if hasattr(model, "names") and cls_id in model.names:
                    class_name = model.names[cls_id].replace("-", "_")
                elif 0 <= cls_id < len(CLASS_NAMES):
                    class_name = CLASS_NAMES[cls_id]
                else:
                    class_name = f"class_{cls_id}"

                # Try to map back to our standard CLASS_NAMES index
                standard_cls_id = NAME_TO_ID.get(class_name, cls_id)
                try:
                    fen_char = fen_char_for_class(class_name)
                except ValueError:
                    continue
                detections.append(
                    Detection(
                        class_id=standard_cls_id,
                        class_name=class_name,
                        fen_char=fen_char,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                    )
                )
        return detections
