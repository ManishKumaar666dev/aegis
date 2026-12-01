"""Synthetic UAV flights with known ground truth.

Used for (a) a reproducible georeferencing error budget under realistic sensor noise,
(b) rendering a demo video that exercises the whole pipeline without real footage or weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .georeferencing import CameraIntrinsics, Georeferencer, UavPose, haversine_distance_m, metres_to_degrees

IMAGE_WIDTH_PX, IMAGE_HEIGHT_PX, HORIZONTAL_FOV_DEG = 1280, 720, 84.0
OBJECT_SIZE_M = {"person": 1.2, "vehicle": 4.5, "building": 12.0}
# Distinct BGR colours so the demo detector can find each class by colour.
OBJECT_COLOUR_BGR = {"person": (0, 0, 255), "vehicle": (255, 120, 0), "building": (0, 220, 255)}


@dataclass(frozen=True)
class SensorNoise:
    """1-sigma sensor errors. `*_bias` is constant over a flight, `*_white` varies per frame."""

    gnss_bias_m: float = 0.0
    gnss_white_m: float = 0.0
    altitude_sigma_m: float = 0.0
    yaw_sigma_deg: float = 0.0
    pitch_sigma_deg: float = 0.0
    pixel_sigma_px: float = 0.0


NOISE_PROFILES = {
    "ideal": SensorNoise(),
    # Consumer GNSS drone (e.g. DJI Mavic/Mini class): typical open-sky figures.
    "consumer_gnss": SensorNoise(gnss_bias_m=2.0, gnss_white_m=0.8, altitude_sigma_m=1.5,
                                 yaw_sigma_deg=1.0, pitch_sigma_deg=0.5, pixel_sigma_px=4.0),
    # Pessimistic: poor GNSS, magnetometer interference, loose gimbal.
    "stress": SensorNoise(gnss_bias_m=4.0, gnss_white_m=1.5, altitude_sigma_m=3.0,
                          yaw_sigma_deg=2.5, pitch_sigma_deg=1.0, pixel_sigma_px=8.0),
}


@dataclass(frozen=True)
class SceneObject:
    object_id: int
    class_name: str
    latitude_deg: float
    longitude_deg: float


def make_scene(centre_lat: float, centre_lon: float, object_count: int, spread_m: float,
               rng: np.random.Generator) -> list[SceneObject]:
    """Generate a synthetic ground scene of randomly scattered people, vehicles, and buildings."""
    classes = ["person", "vehicle", "building"]
    objects = []
    for index in range(object_count):
        north_m, east_m = rng.uniform(-spread_m, spread_m, 2)
        d_lat, d_lon = metres_to_degrees(centre_lat, north_m, east_m)
        objects.append(SceneObject(index, classes[index % 3], centre_lat + d_lat, centre_lon + d_lon))
    return objects


def make_survey_flight(centre_lat: float, centre_lon: float, altitude_m: float, pitch_deg: float,
                       yaw_deg: float, duration_s: float, fps: float, leg_m: float = 300.0) -> list[UavPose]:
    """Straight pass over the scene (constant altitude and attitude)."""
    poses = []
    for index in range(int(duration_s * fps)):
        progress = index / max(int(duration_s * fps) - 1, 1)
        along_m = (progress - 0.5) * leg_m
        yaw = math.radians(yaw_deg)
        d_lat, d_lon = metres_to_degrees(centre_lat, along_m * math.cos(yaw), along_m * math.sin(yaw))
        poses.append(UavPose(index / fps, centre_lat + d_lat, centre_lon + d_lon, altitude_m, yaw_deg, pitch_deg, 0.0))
    return poses


def default_intrinsics() -> CameraIntrinsics:
    """Return default pinhole camera intrinsics for the synthetic survey camera."""
    return CameraIntrinsics.from_field_of_view(IMAGE_WIDTH_PX, IMAGE_HEIGHT_PX, HORIZONTAL_FOV_DEG)


def render_frame(objects: list[SceneObject], pose: UavPose, georeferencer: Georeferencer) -> np.ndarray:
    """Draw the scene as seen by the camera (coloured squares on a dark-green ground)."""
    import cv2

    frame = np.full((IMAGE_HEIGHT_PX, IMAGE_WIDTH_PX, 3), (40, 70, 40), dtype=np.uint8)
    focal_px = default_intrinsics().focal_length_x_px
    for obj in objects:
        pixel = georeferencer.ground_to_pixel(obj.latitude_deg, obj.longitude_deg, 0.0, pose)
        if pixel is None:
            continue
        range_m = max(pose.altitude_agl_m / max(math.sin(math.radians(-pose.pitch_deg)), 0.2), 1.0)
        half_side = max(int(OBJECT_SIZE_M[obj.class_name] * focal_px / range_m / 2), 3)
        x, y = int(pixel[0]), int(pixel[1])
        cv2.rectangle(frame, (x - half_side, y - half_side), (x + half_side, y + half_side),
                      OBJECT_COLOUR_BGR[obj.class_name], thickness=-1)
    return frame


@dataclass(frozen=True)
class AccuracyResult:
    profile: str
    observation_mean_m: float
    object_mean_m: float
    object_median_m: float
    object_p90_m: float
    fraction_within_10m: float


def run_accuracy_simulation(profile: str, pitch_deg: float, altitude_m: float = 90.0, trials: int = 30,
                            seed: int = 7) -> AccuracyResult:
    """Monte-Carlo georeferencing error: noisy pose + noisy pixels, per-object median over frames."""
    noise = NOISE_PROFILES[profile]
    rng = np.random.default_rng(seed)
    georeferencer = Georeferencer(default_intrinsics())
    observation_errors: list[float] = []
    object_errors: list[float] = []
    for _ in range(trials):
        scene = make_scene(13.0827, 80.2707, 18, 60.0, rng)
        flight = make_survey_flight(13.0827, 80.2707, altitude_m, pitch_deg, 30.0, 20.0, 5.0)
        bias_n, bias_e = rng.normal(0, noise.gnss_bias_m, 2)
        yaw_bias, pitch_bias = rng.normal(0, noise.yaw_sigma_deg), rng.normal(0, noise.pitch_sigma_deg)
        per_object: dict[int, list[tuple[float, float]]] = {o.object_id: [] for o in scene}
        for true_pose in flight:
            d_lat, d_lon = metres_to_degrees(true_pose.latitude_deg,
                                             bias_n + rng.normal(0, noise.gnss_white_m),
                                             bias_e + rng.normal(0, noise.gnss_white_m))
            noisy_pose = UavPose(true_pose.timestamp_s, true_pose.latitude_deg + d_lat,
                                 true_pose.longitude_deg + d_lon,
                                 true_pose.altitude_agl_m + rng.normal(0, noise.altitude_sigma_m),
                                 true_pose.yaw_deg + yaw_bias + rng.normal(0, noise.yaw_sigma_deg * 0.3),
                                 true_pose.pitch_deg + pitch_bias + rng.normal(0, noise.pitch_sigma_deg * 0.3), 0.0)
            for obj in scene:
                pixel = georeferencer.ground_to_pixel(obj.latitude_deg, obj.longitude_deg, 0.0, true_pose)
                if pixel is None or not (0 <= pixel[0] < IMAGE_WIDTH_PX and 0 <= pixel[1] < IMAGE_HEIGHT_PX):
                    continue
                measured = georeferencer.pixel_to_ground(pixel[0] + rng.normal(0, noise.pixel_sigma_px),
                                                         pixel[1] + rng.normal(0, noise.pixel_sigma_px), noisy_pose)
                if measured is None:
                    continue
                observation_errors.append(haversine_distance_m(obj.latitude_deg, obj.longitude_deg,
                                                               measured.latitude_deg, measured.longitude_deg))
                per_object[obj.object_id].append((measured.latitude_deg, measured.longitude_deg))
        for obj in scene:
            samples = per_object[obj.object_id]
            if len(samples) >= 2:
                lat, lon = np.median(np.array(samples), axis=0)
                object_errors.append(haversine_distance_m(obj.latitude_deg, obj.longitude_deg, lat, lon))
    errors = np.array(object_errors)
    return AccuracyResult(profile=profile, observation_mean_m=float(np.mean(observation_errors)),
                          object_mean_m=float(errors.mean()), object_median_m=float(np.median(errors)),
                          object_p90_m=float(np.percentile(errors, 90)),
                          fraction_within_10m=float((errors <= 10.0).mean()))
