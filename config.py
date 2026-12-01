"""Runtime configuration. Secrets are read from the environment only - never hard-coded."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    gemini_api_key: str | None
    gemini_model: str
    yolo_weights_path: Path
    detection_confidence_threshold: float = 0.35
    detection_image_size_px: int = 960
    frame_stride: int = 3                     # process every Nth frame (edge-friendly)
    max_slant_range_m: float = 1500.0         # reject rays that hit the ground too far away
    min_depression_angle_deg: float = 8.0     # reject rays too close to the horizon
    zone_cell_size_m: float = 150.0           # spatial clustering resolution
    max_buildings_sent_to_gemini: int = 12    # cost / latency cap for vision damage checks

    @classmethod
    def from_environment(cls) -> Settings:
        """Build settings from environment variables (loads .env if python-dotenv exists)."""
        try:
            from dotenv import load_dotenv  # type: ignore

            load_dotenv()
        except ImportError:
            pass
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            yolo_weights_path=Path(os.environ.get("YOLO_WEIGHTS", "weights/disaster_yolo.pt")),
        )
