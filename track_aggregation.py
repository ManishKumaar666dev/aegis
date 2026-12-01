"""Merge per-frame detections into one record per tracked object (robust median position)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

import numpy as np

from .schemas import DetectionRecord


@dataclass
class _TrackState:
    class_name: str
    latitudes: list[float] = field(default_factory=list)
    longitudes: list[float] = field(default_factory=list)
    best_confidence: float = 0.0
    best_box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    best_frame_index: int = 0
    first_seen_s: float = float("inf")
    last_seen_s: float = float("-inf")
    best_crop: np.ndarray | None = None


class TrackAggregator:
    """Accumulates georeferenced observations and emits de-duplicated records."""

    def __init__(self) -> None:
        self._tracks: dict[int, _TrackState] = {}
        self._next_untracked_id = -1  # negative ids for detections without a tracker identity

    def add_observation(self, track_id: int | None, class_name: str, confidence: float,
                        box_xyxy_px: tuple[float, float, float, float], latitude_deg: float,
                        longitude_deg: float, timestamp_s: float, frame_index: int,
                        crop_bgr: np.ndarray | None) -> None:
        """Record one georeferenced frame observation for a tracked (or untracked) object."""
        if track_id is None:
            track_id, self._next_untracked_id = self._next_untracked_id, self._next_untracked_id - 1
        state = self._tracks.setdefault(track_id, _TrackState(class_name))
        state.latitudes.append(latitude_deg)
        state.longitudes.append(longitude_deg)
        state.first_seen_s = min(state.first_seen_s, timestamp_s)
        state.last_seen_s = max(state.last_seen_s, timestamp_s)
        if confidence >= state.best_confidence:
            state.best_confidence, state.best_box = confidence, box_xyxy_px
            state.best_frame_index, state.best_crop = frame_index, crop_bgr

    def finalise(self, min_observations: int = 2) -> tuple[list[DetectionRecord], dict[str, np.ndarray]]:
        """Return records and best building crops. Tracks seen < `min_observations` times are noise."""
        records: list[DetectionRecord] = []
        crops: dict[str, np.ndarray] = {}
        for track_id, state in self._tracks.items():
            if len(state.latitudes) < min_observations:
                continue
            detection_id = f"{state.class_name}-{track_id}"
            records.append(DetectionRecord(
                detection_id=detection_id, track_id=track_id, class_name=state.class_name,
                confidence=state.best_confidence, bounding_box_xyxy_px=state.best_box,
                latitude_deg=statistics.median(state.latitudes),
                longitude_deg=statistics.median(state.longitudes),
                first_seen_s=state.first_seen_s, last_seen_s=state.last_seen_s,
                frame_index=state.best_frame_index))
            if state.class_name == "building" and state.best_crop is not None:
                crops[detection_id] = state.best_crop
        return records, crops
