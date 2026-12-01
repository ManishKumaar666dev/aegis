"""Cluster detections into zones and compute an explainable, deterministic risk score.

The score is computed by plain code (not by an LLM) so that it is reproducible and auditable.
Gemini agents only *explain* and *plan around* these numbers.
"""

from __future__ import annotations

import math
from collections import defaultdict

from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from .georeferencing import haversine_distance_m
from .roads import RoadNetwork
from .schemas import DAMAGE_SEVERITY, DetectionRecord, Facility, Zone

# Risk-score weights (sum to 1.0). Tune with domain experts; documented in the README.
WEIGHT_PEOPLE = 0.40
WEIGHT_DAMAGE = 0.25
WEIGHT_FLOOD = 0.20
WEIGHT_ISOLATION = 0.15
PEOPLE_SATURATION_COUNT = 10      # >= this many people in a zone = maximum people score
BUILDING_SATURATION_COUNT = 5
ISOLATION_SATURATION_M = 5000.0   # >= this distance to a hospital = maximum isolation score


def _grid_key(lat: float, lon: float, lat0: float, lon0: float, cell_m: float) -> tuple[int, int]:
    north_m = (lat - lat0) * 110_574.0
    east_m = (lon - lon0) * 111_320.0 * math.cos(math.radians(lat0))
    return int(north_m // cell_m), int(east_m // cell_m)


def build_zones(detections: list[DetectionRecord], flood_polygons: list[BaseGeometry],
                hospitals: list[Facility], roads: RoadNetwork | None, cell_size_m: float) -> list[Zone]:
    """Group detections on a metric grid and score each cell. Result is sorted by risk (high first)."""
    if not detections:
        return []
    lat0 = min(d.latitude_deg for d in detections)
    lon0 = min(d.longitude_deg for d in detections)
    cells: dict[tuple[int, int], list[DetectionRecord]] = defaultdict(list)
    for detection in detections:
        cells[_grid_key(detection.latitude_deg, detection.longitude_deg, lat0, lon0, cell_size_m)].append(detection)

    zones: list[Zone] = []
    for index, members in enumerate(cells.values(), start=1):
        centre_lat = sum(m.latitude_deg for m in members) / len(members)
        centre_lon = sum(m.longitude_deg for m in members) / len(members)
        buildings = [m for m in members if m.class_name == "building"]
        damaged = [b for b in buildings if DAMAGE_SEVERITY[b.damage_level] >= 0.5]
        person_count = sum(m.class_name == "person" for m in members)
        flooded = sum(any(p.contains(Point(m.longitude_deg, m.latitude_deg)) for p in flood_polygons)
                      for m in members)
        flooded_fraction = flooded / len(members)
        mean_severity = (sum(DAMAGE_SEVERITY[b.damage_level] for b in buildings) / len(buildings)) if buildings else 0.0

        hospital, hospital_distance, accessible = _nearest_hospital(centre_lat, centre_lon, hospitals, roads)
        isolation = 1.0 if not accessible else min((hospital_distance or 0.0) / ISOLATION_SATURATION_M, 1.0)
        factors = {
            "people": min(person_count / PEOPLE_SATURATION_COUNT, 1.0),
            "building_damage": mean_severity * min(len(buildings) / BUILDING_SATURATION_COUNT, 1.0),
            "flooding": flooded_fraction,
            "isolation": isolation,
        }
        score = 100.0 * (WEIGHT_PEOPLE * factors["people"] + WEIGHT_DAMAGE * factors["building_damage"]
                         + WEIGHT_FLOOD * factors["flooding"] + WEIGHT_ISOLATION * factors["isolation"])
        zones.append(Zone(
            zone_id=f"Z{index:02d}", latitude_deg=centre_lat, longitude_deg=centre_lon,
            person_count=person_count, vehicle_count=sum(m.class_name == "vehicle" for m in members),
            building_count=len(buildings), damaged_building_count=len(damaged),
            mean_damage_severity=round(mean_severity, 3), flooded_fraction=round(flooded_fraction, 3),
            nearest_hospital_id=hospital.facility_id if hospital else None,
            distance_to_hospital_m=round(hospital_distance, 1) if hospital_distance is not None else None,
            route_accessible=accessible, risk_score=round(score, 1),
            risk_factors={k: round(v, 3) for k, v in factors.items()}))
    zones.sort(key=lambda z: z.risk_score, reverse=True)
    return zones


def _nearest_hospital(lat: float, lon: float, hospitals: list[Facility], roads: RoadNetwork | None):
    """Return (hospital, distance_m, accessible). Uses road routing when a network is available."""
    if not hospitals:
        return None, None, True
    nearest = min(hospitals, key=lambda h: haversine_distance_m(lat, lon, h.latitude_deg, h.longitude_deg))
    if roads is None:
        return nearest, haversine_distance_m(lat, lon, nearest.latitude_deg, nearest.longitude_deg), True
    route = roads.shortest_route((lat, lon), (nearest.latitude_deg, nearest.longitude_deg))
    if route is None:
        return nearest, haversine_distance_m(lat, lon, nearest.latitude_deg, nearest.longitude_deg), False
    return nearest, route.distance_m, True
