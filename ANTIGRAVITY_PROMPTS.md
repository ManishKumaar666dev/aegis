# Prompts to paste into Antigravity (one per agent task)

1. "Read README.md and src/aegis. Install deps, run the unit tests with pytest, fix any failures. Do not change public function signatures."
2. "Create scripts/train_detector.py that fine-tunes YOLO11s on a YOLO-format dataset in data/yolo/ with classes person, vehicle, building, boat; imgsz 960; export best.pt. Add argparse and logging."
3. "Add src/aegis/earth_engine.py: given a bounding box and two date ranges, use Google Earth Engine (COPERNICUS/S1_GRD, VV, IW) to download pre/post-event backscatter as numpy arrays, then reuse flood_extent.flood_mask and vectorise the result to GeoJSON polygons. Authenticate via ee.Initialize(project=...) from an env var."
4. "Add a synthetic end-to-end test: generate a 3-second video with coloured rectangles, matching telemetry, a stub detector, and assert the georeferenced output is within 1 m."
5. "Add GitHub Actions CI (ruff, mypy, pytest) and a Dockerfile (python:3.12-slim, non-root user)."
6. "Add a Cloud Run FastAPI service wrapping the analyse pipeline with API-key auth, file-size limits and rate limiting."
