"""UAV telemetry loading and time interpolation."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from .georeferencing import UavPose

_REQUIRED_COLUMNS = ("timestamp_s", "latitude_deg", "longitude_deg",
                     "altitude_agl_m", "yaw_deg", "pitch_deg", "roll_deg")


class TelemetryTrack:
    """Time-ordered UAV poses with linear interpolation (yaw is unwrapped first)."""

    def __init__(self, poses: list[UavPose]) -> None:
        if len(poses) < 2:
            raise ValueError("Telemetry needs at least two samples to interpolate.")
        ordered = sorted(poses, key=lambda pose: pose.timestamp_s)
        self._time = np.array([p.timestamp_s for p in ordered])
        self._series = {
            "latitude_deg": np.array([p.latitude_deg for p in ordered]),
            "longitude_deg": np.array([p.longitude_deg for p in ordered]),
            "altitude_agl_m": np.array([p.altitude_agl_m for p in ordered]),
            "yaw_deg": np.degrees(np.unwrap(np.radians([p.yaw_deg for p in ordered]))),
            "pitch_deg": np.array([p.pitch_deg for p in ordered]),
            "roll_deg": np.array([p.roll_deg for p in ordered]),
        }

    @classmethod
    def from_csv(cls, csv_path: Path) -> TelemetryTrack:
        """Load telemetry from a CSV with the columns in `_REQUIRED_COLUMNS`."""
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in _REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"Telemetry CSV is missing columns: {missing}")
            poses = [UavPose(**{c: float(row[c]) for c in _REQUIRED_COLUMNS}) for row in reader]
        return cls(poses)

    @classmethod
    def from_dji_srt(cls, srt_path: Path, fixed_pitch_deg: float = -90.0, fixed_yaw_deg: float = 0.0,
                     frames_per_second: float = 30.0) -> TelemetryTrack:
        """Parse a DJI subtitle (.SRT) log. DJI SRT carries position/altitude but usually NOT gimbal
        attitude, so pitch/yaw are supplied by the operator (nadir survey: -90 deg)."""
        text = srt_path.read_text(encoding="utf-8", errors="replace")
        pattern = re.compile(r"\[latitude\s*:\s*(-?[\d.]+)\].*?\[longitude\s*:\s*(-?[\d.]+)\]"
                             r".*?\[rel_alt\s*:\s*(-?[\d.]+)", re.S)
        poses = [UavPose(index / frames_per_second, float(lat), float(lon), float(alt),
                         fixed_yaw_deg, fixed_pitch_deg, 0.0)
                 for index, (lat, lon, alt) in enumerate(pattern.findall(text))]
        if len(poses) < 2:
            raise ValueError("No telemetry blocks found in SRT file.")
        return cls(poses)

    def pose_at(self, timestamp_s: float) -> UavPose:
        """Interpolated pose at `timestamp_s` (clamped to the recorded interval)."""
        values = {name: float(np.interp(timestamp_s, self._time, series))
                  for name, series in self._series.items()}
        return UavPose(timestamp_s=timestamp_s, **values)
