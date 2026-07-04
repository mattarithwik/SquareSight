# SquareSight

SquareSight was an experiment in turning a single chessboard photo into an engine suggestion with an arrow drawn back onto the original image.

The project is being scrapped for now. This repository is left as a record of the initial direction, the parts that worked in isolation, and the reasons the overall product did not become reliable enough for real users.

## Original Direction

The earliest idea was more ambitious than the prototype in this repo: point a live camera at any chessboard, including a real physical board, recognize the position continuously, ask an engine for the best move, and immediately transpose that move back onto the live camera feed as an arrow or overlay on top of the real board shown on screen.

That version would have been closer to real-time augmented chess assistance. It would need live video processing, stable board tracking, piece recognition under real lighting, occlusion handling, and a UI that could keep the overlay aligned while the camera or board moved.

The project was later narrowed into a static-image prototype. That reduced goal was to make chess analysis feel immediate:

1. Upload a photo or screenshot of a chessboard.
2. Calibrate the board corners.
3. Detect pieces with a YOLO model or a demo fixture.
4. Convert the detected position into FEN.
5. Validate the board state.
6. Ask Stockfish for the best move.
7. Draw an AR-style move arrow back on the source image.

The intended user experience was simple: take a board image, get a useful next move, and avoid manually entering a full chess position.

## What Exists

The repo contains a Python package and a Streamlit prototype:

```text
app/streamlit_app.py          Streamlit UI prototype
src/squaresight/ingestion     Image upload, decoding, and letterboxing
src/squaresight/detection     YOLO and demo fixture detectors
src/squaresight/geometry      Homography, orientation, square mapping
src/squaresight/chess_logic   Board state, FEN, validation, Stockfish wrapper
src/squaresight/rendering     Move arrow overlay
tests/                        Unit and golden tests for core pieces
assets/demo/                  Demo boards and canned detections
```

Several underlying pieces do work: FEN building, board validation, homography math, demo fixtures, and Stockfish fallback behavior are covered by tests. The problem is not that every part failed. The problem is that the complete user workflow was too brittle.

## Why It Failed

SquareSight did not reach a standard where it should be shipped to real users.

The main failures were:

- Board calibration was fragile. Small coordinate-frame mismatches caused clicks and corners to land in the wrong place.
- The UI exposed too much internal pipeline state. Users saw validation errors before they had a fair chance to fix the board.
- Piece detection was not dependable without a properly trained model and a clear dataset strategy.
- Demo fixtures made the app look more complete than it really was.
- The pipeline mixed prototype conveniences with product expectations, which made failures confusing.
- Streamlit was useful for experimentation, but the interaction model was awkward for precise image calibration.
- The app could pass unit tests while still feeling broken in normal use.

The most important lesson: this kind of product is not mainly a chess-engine problem. It is an image calibration, computer vision, and UX reliability problem.

## Useful Ideas To Reuse

If you want to take the idea further, the strongest parts to keep are:

- Treat board geometry as a first-class concern.
- Keep coordinate frames explicit: original image, displayed image, model image, and board plane.
- Validate generated FEN before calling an engine.
- Always let the user correct the board manually.
- Separate detection confidence from final board truth.
- Build demo fixtures, but do not let them stand in for real-world validation.

The weaker parts should probably be replaced:

- Rebuild the UI with a frontend that supports precise image interactions.
- Use a stronger calibration flow, ideally with draggable corners rather than one-off clicks.
- Train and evaluate detection on a real dataset of board photos/screenshots.
- Add end-to-end tests using real images, not just synthetic fixtures.
- Design clear recovery paths when detection returns an empty or illegal board.

## If You Rebuild It

A better version would likely look like this:

1. Web frontend with a proper image canvas.
2. Four draggable board corners with live square-grid preview.
3. Optional orientation labels for ambiguous board views.
4. Model-assisted piece detection, never model-authoritative board state.
5. Fast manual correction UI using chess-piece icons.
6. FEN preview and validation beside the board.
7. Stockfish analysis only after the user accepts the position.
8. Arrow overlay after calibration is confirmed.

The core product promise is still compelling. A reliable "photo to best move" workflow would be useful. This implementation just did not get there.

## Running The Prototype

This is preserved for reference, not recommended as a production app.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
streamlit run app/streamlit_app.py
```

Optional:

```bash
export STOCKFISH_PATH=/path/to/stockfish
```

Place YOLO weights at:

```text
models/best.pt
```

Without weights, the app uses demo/manual behavior.

## Tests

```bash
pytest
ruff check src tests app
ruff format --check src tests app
```

The tests are still useful for anyone studying or reusing the geometry and chess-logic pieces.

## Status

Scrapped for now.

If this idea interests you, take it. Fork it, copy the useful pieces, throw away the prototype UI, train a better model, or rebuild the whole thing from scratch. The concept deserves a cleaner implementation than this repo became.
