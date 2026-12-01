"""Deterministic resource allocation. Gemini may explain a plan but can never invent resources."""

from __future__ import annotations

from .georeferencing import haversine_distance_m
from .schemas import ResourceAssignment, ResponseResource, Zone

_FLOOD_RESCUE_THRESHOLD = 0.3
_RELIEF_DAMAGED_BUILDINGS = 3
_MIN_RISK_TO_DEPLOY = 15.0


def _needs(zone: Zone) -> list[tuple[str, str]]:
    """(resource_kind, reason) pairs a zone requires, derived from its measured conditions."""
    needs: list[tuple[str, str]] = []
    if zone.person_count > 0 and zone.flooded_fraction >= _FLOOD_RESCUE_THRESHOLD:
        needs.append(("rescue_boat", f"{zone.person_count} people detected in flooded area"))
    if zone.person_count > 0 or zone.damaged_building_count > 0:
        needs.append(("ambulance", "people present or heavily damaged buildings"))
    if zone.damaged_building_count >= _RELIEF_DAMAGED_BUILDINGS:
        needs.append(("relief_truck", f"{zone.damaged_building_count} damaged buildings need supplies"))
    return needs


def allocate_resources(zones: list[Zone], resources: list[ResponseResource]) -> list[ResourceAssignment]:
    """Greedy allocation: highest-risk zone first, nearest free resource of the needed kind."""
    free = list(resources)
    assignments: list[ResourceAssignment] = []
    for zone in sorted(zones, key=lambda z: z.risk_score, reverse=True):
        if zone.risk_score < _MIN_RISK_TO_DEPLOY:
            continue
        for kind, reason in _needs(zone):
            candidates = [r for r in free if r.kind == kind]
            if not candidates:
                continue
            best = min(candidates, key=lambda r: haversine_distance_m(
                zone.latitude_deg, zone.longitude_deg, r.latitude_deg, r.longitude_deg))
            free.remove(best)
            assignments.append(ResourceAssignment(
                zone_id=zone.zone_id, resource_id=best.resource_id, resource_kind=kind,
                distance_m=round(haversine_distance_m(zone.latitude_deg, zone.longitude_deg,
                                                      best.latitude_deg, best.longitude_deg), 1),
                reason=reason))
    return assignments
