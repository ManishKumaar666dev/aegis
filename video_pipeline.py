"""End-to-end UAV video pipeline: detect -> track -> georeference -> annotate."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .detection import Detector
from .georeferencing import Georeferencer
from .schemas import DetectionRecord
from .telemetry import TelemetryTrack
from .track_aggregation import TrackAggregator

logger = logging.getLogger(__name__)

_BOX_COLOURS_BGR = {"person": (0, 0, 255), "vehicle": (255, 140, 0), "building": (0, 200, 255), "boat": (255, 0, 255)}
_OBLIQUE_PITCH_THRESHOLD_DEG = -60.0  # shallower than this -> use ground-contact point of the box


def _ground_pixel(box_xyxy: tuple[float, float, float, float], pitch_deg: float) -> tuple[float, float]:
    """Pixel to georeference: box centre for top-down views, bottom-centre for oblique views."""
    x1, y1, x2, y2 = box_xyxy
    centre_x = (x1 + x2) / 2.0
    return (centre_x, (y1 + y2) / 2.0) if pitch_deg <= _OBLIQUE_PITCH_THRESHOLD_DEG else (centre_x, y2)


def run_video_pipeline(video_path: Path, telemetry: TelemetryTrack, georeferencer: Georeferencer,
                       detector: Detector, settings: Settings,
                       annotated_video_path: Path) -> tuple[list[DetectionRecord], dict[str, np.ndarray]]:
    """Process the video and write an annotated copy. Returns records and building crops."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    frames_per_second = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # WebM/VP8 plays natively in browsers without requiring an external H.264/OpenH264 DLL.
    fourcc = "VP80" if annotated_video_path.suffix.lower() == ".webm" else "mp4v"
    writer = cv2.VideoWriter(str(annotated_video_path), cv2.VideoWriter_fourcc(*fourcc),
                             frames_per_second / settings.frame_stride, (width, height))
    aggregator = TrackAggregator()
    frame_index = skipped_ungeoreferenceable = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % settings.frame_stride == 0:
                timestamp_s = frame_index / frames_per_second
                pose = telemetry.pose_at(timestamp_s)
                for detection in detector.detect_and_track(frame):
                    pixel_x, pixel_y = _ground_pixel(detection.bounding_box_xyxy_px, pose.pitch_deg)
                    ground = georeferencer.pixel_to_ground(pixel_x, pixel_y, pose)
                    if ground is None:
                        skipped_ungeoreferenceable += 1
                        continue
                    x1, y1, x2, y2 = map(int, detection.bounding_box_xyxy_px)
                    # Clamp both bounds to >= 0 so out-of-frame boxes never wrap negative slice indices.
                    crop = (frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)].copy()
                            if detection.class_name == "building" else None)
                    aggregator.add_observation(detection.track_id, detection.class_name, detection.confidence,
                                               detection.bounding_box_xyxy_px, ground.latitude_deg,
                                               ground.longitude_deg, timestamp_s, frame_index, crop)
                    _draw_detection(frame, detection.class_name, detection.track_id, (x1, y1, x2, y2),
                                    ground.latitude_deg, ground.longitude_deg)
                writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()
    logger.info("Processed %d frames; %d detections skipped (unreliable geometry).",
                frame_index, skipped_ungeoreferenceable)
    return aggregator.finalise()


def _draw_detection(frame: np.ndarray, class_name: str, track_id: int | None,
                    box: tuple[int, int, int, int], lat: float, lon: float) -> None:
    colour = _BOX_COLOURS_BGR.get(class_name, (255, 255, 255))
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    label = f"{class_name} #{track_id} {lat:.5f},{lon:.5f}"
    cv2.putText(frame, label, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
