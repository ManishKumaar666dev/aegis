"""Object detection + multi-object tracking (Ultralytics YOLO, edge-exportable)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

# Map raw model labels onto the three classes the brief asks for (+ flood/boat helpers).
CLASS_ALIASES: dict[str, str] = {
    "person": "person", "people": "person", "pedestrian": "person",
    "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "van": "vehicle",
    "motorcycle": "vehicle", "vehicle": "vehicle", "boat": "boat",
    "building": "building", "house": "building", "roof": "building",
}


class Detector(Protocol):
    """Anything that turns a BGR frame into tracked detections (YOLO, demo, or a test stub)."""

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[FrameDetection]:
        """Return tracked detections for a single BGR video frame."""
        ...


@dataclass(frozen=True)
class FrameDetection:
    """A single detection in one frame."""

    track_id: int | None
    class_name: str
    confidence: float
    bounding_box_xyxy_px: tuple[float, float, float, float]


class ObjectDetector:
    """Wraps a YOLO model. Fine-tune on xView / VisDrone / xBD / AIDER for disaster scenes."""

    def __init__(self, weights_path: Path, confidence_threshold: float, image_size_px: int) -> None:
        if not weights_path.exists():
            raise FileNotFoundError(f"Detector weights not found: {weights_path}")
        from ultralytics import YOLO

        self._model = YOLO(str(weights_path))
        self._confidence_threshold = confidence_threshold
        self._image_size_px = image_size_px

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[FrameDetection]:
        """Detect objects and keep identities across frames with ByteTrack."""
        result = self._model.track(frame_bgr, persist=True, tracker="bytetrack.yaml",
                                   conf=self._confidence_threshold, imgsz=self._image_size_px,
                                   verbose=False)[0]
        detections: list[FrameDetection] = []
        if result.boxes is None:
            return detections
        track_ids = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(result.boxes)
        for box, confidence, class_index, track_id in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                result.boxes.cls.int().tolist(), track_ids, strict=True):
            raw_label = str(self._model.names[class_index]).lower()
            class_name = CLASS_ALIASES.get(raw_label)
            if class_name is None:
                continue  # ignore classes irrelevant to disaster response
            detections.append(FrameDetection(track_id, class_name, float(confidence), tuple(box)))
        return detections


class ColourBlobDetector:
    """Rehearsal detector for the simulator's colour-coded scenes (no weights needed).

    NOT a real model - it exists so the whole pipeline can be demonstrated and tested end to end.
    A nearest-centre tracker keeps identities stable between frames.
    """

    _TRACK_MATCH_RADIUS_PX = 150.0
    _MIN_AREA_PX = 12

    def __init__(self) -> None:
        from .simulation import OBJECT_COLOUR_BGR

        self._colours = OBJECT_COLOUR_BGR
        self._previous: list[tuple[int, str, tuple[float, float]]] = []
        self._next_track_id = 1

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[FrameDetection]:
        """Detect colour-coded synthetic objects and match track IDs across frames."""
        import cv2

        detections: list[FrameDetection] = []
        current: list[tuple[int, str, tuple[float, float]]] = []
        for class_name, colour in self._colours.items():
            mask = cv2.inRange(frame_bgr, np.array(colour) - 5, np.array(colour) + 5)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if w * h < self._MIN_AREA_PX:
                    continue
                centre = (x + w / 2.0, y + h / 2.0)
                track_id = self._match_or_create(class_name, centre)
                current.append((track_id, class_name, centre))
                box = (float(x), float(y), float(x + w), float(y + h))
                detections.append(FrameDetection(track_id, class_name, 0.9, box))
        self._previous = current
        return detections

    def _match_or_create(self, class_name: str, centre: tuple[float, float]) -> int:
        best_id, best_distance = None, self._TRACK_MATCH_RADIUS_PX
        for track_id, previous_class, previous_centre in self._previous:
            distance = float(np.hypot(centre[0] - previous_centre[0], centre[1] - previous_centre[1]))
            if previous_class == class_name and distance < best_distance:
                best_id, best_distance = track_id, distance
        if best_id is None:
            best_id, self._next_track_id = self._next_track_id, self._next_track_id + 1
        return best_id
