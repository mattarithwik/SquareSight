"""Generate demo board images and canned detections fixtures."""

from __future__ import annotations

import json

import cv2

from squaresight.config import DEMO_DETECTIONS_PATH, DEMO_IMAGE_PATH
from squaresight.detection.demo_catalog import DEMO_FIXTURES, DEMO_DIR
from squaresight.detection.demo_fixture import ensure_demo_assets, make_detections_from_board
from squaresight.geometry.homography import compute_homography
from squaresight.geometry.orientation import order_corners
from squaresight.ingestion.image_io import ingest_array


def write_detections(path, detections: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"detections": detections}, indent=2))


def generate_catalog_detections() -> None:
    """Generate detection JSON for each catalog demo using default corners."""
    for demo in DEMO_FIXTURES:
        if demo.id == "demo1":
            continue
        if not demo.image_path.is_file():
            print(f"Skipping {demo.id}: image missing at {demo.image_path}")
            continue
        img = cv2.imread(str(demo.image_path))
        if img is None:
            print(f"Skipping {demo.id}: could not read image")
            continue
        ingest = ingest_array(img, display_scale=1.0)
        corners = list(demo.default_corners)
        labels = list(demo.corner_labels) if demo.corner_labels else None
        canonical = order_corners(corners, demo.orientation, labels)
        compute_homography(canonical, ingest.transform)
        dets = make_detections_from_board(demo.board, ingest.transform)
        write_detections(demo.detections_path, dets)
        print(f"Wrote {demo.detections_path} ({len(dets)} detections)")


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    ensure_demo_assets(DEMO_IMAGE_PATH, DEMO_DETECTIONS_PATH)
    print(f"Wrote {DEMO_IMAGE_PATH} and {DEMO_DETECTIONS_PATH}")
    generate_catalog_detections()


if __name__ == "__main__":
    main()
