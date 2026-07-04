"""Letterbox coordinate roundtrip tests."""

import numpy as np

from squaresight.geometry.frames import Point2D
from squaresight.ingestion.image_io import ingest_array


def test_letterbox_roundtrip_non_square():
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    result = ingest_array(img, display_scale=0.5)
    t = result.transform
    original = Point2D(400.0, 300.0)
    model = t.original_to_model(original)
    back = t.model_to_original(model)
    assert abs(back.x - original.x) < 0.001
    assert abs(back.y - original.y) < 0.001


def test_display_roundtrip():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    result = ingest_array(img, display_scale=0.75)
    t = result.transform
    pt = Point2D(100.0, 200.0)
    back = t.display_to_original(t.original_to_display(pt))
    assert abs(back.x - pt.x) < 0.001
    assert abs(back.y - pt.y) < 0.001


def test_model_output_size():
    img = np.zeros((1000, 500, 3), dtype=np.uint8)
    result = ingest_array(img)
    assert result.model_bgr.shape == (640, 640, 3)
