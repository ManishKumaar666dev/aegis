"""Typed data contracts shared by every stage of the pipeline."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class DamageLevel(StrEnum):
    """Four-level scale used by the xBD building-damage benchmark, plus UNKNOWN."""

    NO_DAMAGE = "no_damage"
    MINOR = "minor_damage"
    MAJOR = "major_damage"
    DESTROYED = "destroyed"
    UNKNOWN = "unknown"


# Numeric severity used by the deterministic risk score (0 = fine, 1 = destroyed).
DAMAGE_SEVERITY: dict[DamageLevel, float] = {
    DamageLevel.NO_DAMAGE: 0.0,
    DamageLevel.MINOR: 0.25,
    DamageLevel.MAJOR: 0.6,
    DamageLevel.DESTROYED: 1.0,
    DamageLevel.UNKNOWN: 0.3,
}


class DetectionRecord(BaseModel):
    """One georeferenced object (a tracked instance, not a single frame)."""

    detection_id: str
    track_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bounding_box_xyxy_px: tuple[float, float, float, float]
    latitude_deg: float = Field(ge=-90.0, le=90.0)
    longitude_deg: float = Field(ge=-180.0, le=180.0)
    first_seen_s: float
    last_seen_s: float
    frame_index: int
    damage_level: DamageLevel = DamageLevel.UNKNOWN
    damage_rationale: str = ""


class Facility(BaseModel):
    facility_id: str
    name: str
    kind: str  # hospital | shelter | fire_station | police | school
    latitude_deg: float
    longitude_deg: float


class ResponseResource(BaseModel):
    resource_id: str
    kind: str  # rescue_boat | ambulance | medical_team | relief_truck
    latitude_deg: float
    longitude_deg: float


class Zone(BaseModel):
    """A spatial cluster of detections that is scored and prioritised as one unit."""

    zone_id: str
    latitude_deg: float
    longitude_deg: float
    person_count: int
    vehicle_count: int
    building_count: int
    damaged_building_count: int
    mean_damage_severity: float
    flooded_fraction: float
    nearest_hospital_id: str | None
    distance_to_hospital_m: float | None
    route_accessible: bool
    risk_score: float = Field(ge=0.0, le=100.0)
    risk_factors: dict[str, float]


class ResourceAssignment(BaseModel):
    zone_id: str
    resource_id: str
    resource_kind: str
    distance_m: float
    reason: str


class ZoneNote(BaseModel):
    zone_id: str
    note: str


class AgentReport(BaseModel):
    """Common structured output returned by every Gemini agent."""

    headline: str
    findings: list[str]
    zone_notes: list[ZoneNote] = []


class BuildingDamageVerdict(BaseModel):
    """Structured answer of the Gemini vision damage-check."""

    damage_level: DamageLevel
    rationale: str
