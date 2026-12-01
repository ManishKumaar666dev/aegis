"""Command-line entry point:  python -m aegis.cli analyse|evaluate ..."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Settings
from .evaluation import evaluate_georeferencing
from .exporters import write_detections_csv, write_detections_geojson, write_zones_geojson
from .georeferencing import CameraIntrinsics, Georeferencer

logger = logging.getLogger("aegis")


def _require_file(path: Path, allowed_suffixes: tuple[str, ...]) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file() or resolved.suffix.lower() not in allowed_suffixes:
        raise SystemExit(f"Invalid input file (expected {allowed_suffixes}): {path}")
    return resolved


def _analyse(args: argparse.Namespace) -> int:
    # Heavy imports are local so `evaluate` works on a machine without the ML stack.
    import cv2
    from shapely.geometry.base import BaseGeometry  # noqa: F401

    from .agents import run_agent_team
    from .damage import apply_damage_assessments
    from .detection import ColourBlobDetector, ObjectDetector
    from .gemini_client import GeminiClient
    from .planning import allocate_resources
    from .roads import RoadNetwork, load_flood_polygons
    from .schemas import Facility, ResponseResource
    from .telemetry import TelemetryTrack
    from .video_pipeline import run_video_pipeline
    from .zoning import build_zones

    settings = Settings.from_environment()
    video = _require_file(args.video, (".mp4", ".mov", ".avi", ".mkv"))
    telemetry = TelemetryTrack.from_csv(_require_file(args.telemetry, (".csv",)))
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    probe = cv2.VideoCapture(str(video))
    width, height = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)), int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    probe.release()
    intrinsics = CameraIntrinsics.from_field_of_view(width, height, args.horizontal_fov_deg)
    terrain = None
    if args.dem:
        from .terrain import GeoTiffTerrain

        terrain = GeoTiffTerrain(_require_file(args.dem, (".tif", ".tiff")))
    georeferencer = Georeferencer(intrinsics, settings.max_slant_range_m, settings.min_depression_angle_deg, terrain)
    detector = (ColourBlobDetector() if args.detector == "demo" else
                ObjectDetector(settings.yolo_weights_path, settings.detection_confidence_threshold,
                               settings.detection_image_size_px))
    gemini = GeminiClient(settings.gemini_api_key, settings.gemini_model) if settings.gemini_api_key else None
    if gemini is None:
        logger.warning("GEMINI_API_KEY not set: running with deterministic offline fallbacks.")

    records, building_crops = run_video_pipeline(video, telemetry, georeferencer, detector, settings,
                                                 output_dir / "annotated.webm")
    apply_damage_assessments(records, building_crops, gemini, settings.max_buildings_sent_to_gemini)

    flood_polygons = []
    if args.flood_geojson:
        flood_path = _require_file(args.flood_geojson, (".geojson", ".json"))
        flood_polygons = load_flood_polygons(json.loads(flood_path.read_text(encoding="utf-8")))
    facilities = (
        [Facility(**f) for f in json.loads(_require_file(args.facilities, (".json",)).read_text(encoding="utf-8"))]
        if args.facilities
        else []
    )
    resources = (
        [
            ResponseResource(**r)
            for r in json.loads(_require_file(args.resources, (".json",)).read_text(encoding="utf-8"))
        ]
        if args.resources
        else []
    )
    roads = None
    if args.osm_roads and records:
        roads = RoadNetwork.from_openstreetmap(records[0].latitude_deg, records[0].longitude_deg)
        roads.block_flooded_roads(flood_polygons)

    zones = build_zones(records, flood_polygons, [f for f in facilities if f.kind == "hospital"],
                        roads, settings.zone_cell_size_m)
    assignments = allocate_resources(zones, resources)
    class_counts: dict[str, int] = {}
    for record in records:
        class_counts[record.class_name] = class_counts.get(record.class_name, 0) + 1
    reports = run_agent_team(zones, assignments, class_counts, gemini)

    write_detections_geojson(records, output_dir / "detections.geojson")
    write_detections_csv(records, output_dir / "detections.csv")
    write_zones_geojson(zones, output_dir / "zones.geojson")
    (output_dir / "plan.json").write_text(json.dumps({
        "assignments": [a.model_dump() for a in assignments],
        "agent_reports": {k: r.model_dump() for k, r in reports.items()}}, indent=2), encoding="utf-8")
    print(f"Done: {len(records)} objects, {len(zones)} zones, {len(assignments)} assignments -> {output_dir}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    geojson = json.loads(_require_file(args.detections, (".geojson", ".json")).read_text())
    predictions = [type("Prediction", (), {"class_name": f["properties"]["class_name"],
                                           "longitude_deg": f["geometry"]["coordinates"][0],
                                           "latitude_deg": f["geometry"]["coordinates"][1]})()
                   for f in geojson["features"]]
    report = evaluate_georeferencing(predictions, _require_file(args.ground_truth, (".csv",)))
    print(json.dumps(report.__dict__, indent=2))
    return 0 if report.meets_target else 1


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected AEGIS subcommand."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="aegis")
    sub = parser.add_subparsers(dest="command", required=True)

    analyse = sub.add_parser("analyse", help="Run the full disaster-assessment pipeline on a UAV video.")
    analyse.add_argument("--video", type=Path, required=True)
    analyse.add_argument("--telemetry", type=Path, required=True, help="CSV: timestamp_s,latitude_deg,...")
    analyse.add_argument("--detector", choices=("yolo", "demo"), default="yolo",
                         help="'demo' = colour detector for simulator videos (rehearsal only).")
    analyse.add_argument("--dem", type=Path, help="GeoTIFF elevation model for terrain-aware georeferencing.")
    analyse.add_argument("--horizontal-fov-deg", type=float, default=84.0)
    analyse.add_argument("--flood-geojson", type=Path)
    analyse.add_argument("--facilities", type=Path)
    analyse.add_argument("--resources", type=Path)
    analyse.add_argument("--osm-roads", action="store_true", help="Download roads from OpenStreetMap (needs osmnx).")
    analyse.add_argument("--output", type=Path, default=Path("outputs"))
    analyse.set_defaults(handler=_analyse)

    evaluate = sub.add_parser("evaluate", help="Georeferencing accuracy vs ground truth (target <= 10 m).")
    evaluate.add_argument("--detections", type=Path, required=True)
    evaluate.add_argument("--ground-truth", type=Path, required=True)
    evaluate.set_defaults(handler=_evaluate)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
