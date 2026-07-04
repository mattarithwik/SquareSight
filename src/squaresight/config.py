"""PRD constants and configurable paths."""

from __future__ import annotations

import os
from pathlib import Path

# Project root (repo root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Model / assets
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
DEMO_IMAGE_PATH = PROJECT_ROOT / "assets" / "demo" / "board.jpg"
DEMO_DETECTIONS_PATH = PROJECT_ROOT / "assets" / "demo" / "detections.json"

# Image ingestion (FR-A1/A2)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Model input (letterbox)
MODEL_INPUT_SIZE = 640

# Board plane homography target
BOARD_PLANE_SIZE = 800
SQUARE_SIZE = BOARD_PLANE_SIZE // 8  # 100 px per square

# YOLO detection defaults (FR-B2)
DEFAULT_CONFIDENCE = 0.65
DEFAULT_IOU = 0.45

# Stockfish (FR-D5 / NFR-P3)
ENGINE_TIME_LIMIT_MS = 300
DEFAULT_STOCKFISH_PATH = os.environ.get("STOCKFISH_PATH", "stockfish")

# Square assignment (EC-02)
BORDER_TIE_THRESHOLD_PX = 3.0

# Rendering
ARROW_COLOR_BGR = (0, 200, 255)  # cyan-ish for visibility
ARROW_THICKNESS = 4
ARROW_ALPHA = 0.75
