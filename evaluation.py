"""Georeferencing accuracy evaluation against surveyed ground-truth points."""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .georeferencing import haversine_distance_m

TARGET_MEAN_ERROR_M = 10.0
MAX_MATCH_DISTANCE_M = 50.0


class _HasLocation(Protocol):
    class_name: str
    latitude_deg: float
    longitude_deg: float


@dataclass(frozen=True)
class AccuracyReport:
    matched_count: int
    missed_ground_truth_count: int
    mean_error_m: float
    median_error_m: float
    rmse_m: float
    p90_error_m: float
    fraction_within_target: float
    meets_target: bool


def evaluate_georeferencing(predictions: Iterable[_HasLocation],
                            ground_truth_csv: Path) -> AccuracyReport:
    """Greedy one-to-one matching (nearest same-class prediction within 50 m), then error stats.

    Ground-truth CSV columns: class_name, latitude_deg, longitude_deg.
    """
    with ground_truth_csv.open(newline="", encoding="utf-8") as handle:
        truth = [(row["class_name"], float(row["latitude_deg"]), float(row["longitude_deg"]))
                 for row in csv.DictReader(handle)]
    remaining = list(predictions)
    errors: list[float] = []
    for class_name, lat, lon in truth:
        candidates = [(haversine_distance_m(lat, lon, p.latitude_deg, p.longitude_deg), p)
                      for p in remaining if p.class_name == class_name]
        if not candidates:
            continue
        distance, best = min(candidates, key=lambda pair: pair[0])
        if distance <= MAX_MATCH_DISTANCE_M:
            errors.append(distance)
            remaining.remove(best)
    if not errors:
        raise ValueError("No predictions could be matched to ground truth.")
    errors.sort()
    mean_error = sum(errors) / len(errors)
    return AccuracyReport(
        matched_count=len(errors), missed_ground_truth_count=len(truth) - len(errors),
        mean_error_m=mean_error, median_error_m=errors[len(errors) // 2],
        rmse_m=math.sqrt(sum(e * e for e in errors) / len(errors)),
        p90_error_m=errors[min(len(errors) - 1, int(0.9 * len(errors)))],
        fraction_within_target=sum(e <= TARGET_MEAN_ERROR_M for e in errors) / len(errors),
        meets_target=mean_error <= TARGET_MEAN_ERROR_M)
