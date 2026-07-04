"""Image ingestion validation tests."""

import pytest

from squaresight.ingestion.image_io import ImageValidationError, validate_upload


def test_reject_bad_extension():
    with pytest.raises(ImageValidationError):
        validate_upload("file.gif", b"data")


def test_reject_oversized():
    with pytest.raises(ImageValidationError):
        validate_upload("big.jpg", b"x" * (26 * 1024 * 1024))


def test_accept_valid_extension():
    validate_upload("board.png", b"small")


def test_detector_stub_available():
    from squaresight.config import DEMO_DETECTIONS_PATH
    from squaresight.detection.stub import SyntheticDetector

    det = SyntheticDetector()
    assert det.is_available() == DEMO_DETECTIONS_PATH.is_file()


def test_yolo_not_available_without_model():
    from pathlib import Path

    from squaresight.detection.yolo import YoloDetector

    det = YoloDetector(model_path=Path("/nonexistent/best.pt"))
    assert not det.is_available()
