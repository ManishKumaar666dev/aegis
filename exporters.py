"""Write detection records as GeoJSON and CSV (required deliverable format)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .schemas import DetectionRecord, Zone

_CSV_COLUMNS = ["detection_id", "track_id", "class_name", "confidence", "latitude_deg", "longitude_deg",
                "bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px", "first_seen_s", "last_seen_s",
                "damage_level"]


def write_detections_geojson(records: list[DetectionRecord], output_path: Path) -> None:
    """Write georeferenced detection records to a GeoJSON FeatureCollection file."""
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [r.longitude_deg, r.latitude_deg]},  # lon, lat
        "properties": {
            "detection_id": r.detection_id, "class_name": r.class_name,
            "confidence": round(r.confidence, 3), "bounding_box_xyxy_px": list(r.bounding_box_xyxy_px),
            "first_seen_s": r.first_seen_s, "last_seen_s": r.last_seen_s,
            "damage_level": r.damage_level.value, "damage_rationale": r.damage_rationale},
    } for r in records]
    output_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
                           encoding="utf-8")


def write_detections_csv(records: list[DetectionRecord], output_path: Path) -> None:
    """Write georeferenced detection records to a flat CSV file."""
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for r in records:
            x1, y1, x2, y2 = r.bounding_box_xyxy_px
            writer.writerow({
                "detection_id": r.detection_id, "track_id": r.track_id, "class_name": r.class_name,
                "confidence": round(r.confidence, 3), "latitude_deg": f"{r.latitude_deg:.7f}",
                "longitude_deg": f"{r.longitude_deg:.7f}", "bbox_x1_px": round(x1, 1),
                "bbox_y1_px": round(y1, 1), "bbox_x2_px": round(x2, 1), "bbox_y2_px": round(y2, 1),
                "first_seen_s": round(r.first_seen_s, 2), "last_seen_s": round(r.last_seen_s, 2),
                "damage_level": r.damage_level.value})


def write_zones_geojson(zones: list[Zone], output_path: Path) -> None:
    """Write scored disaster zones to a GeoJSON FeatureCollection file."""
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [z.longitude_deg, z.latitude_deg]},
        "properties": z.model_dump(exclude={"latitude_deg", "longitude_deg"}),
    } for z in zones]
    output_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=2),
                           encoding="utf-8")
