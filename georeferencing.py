"""Pixel -> ground coordinate conversion for a UAV camera.

Method (ray / flat-ground intersection):
  1. Convert the pixel to a normalised camera ray using the intrinsic matrix.
  2. Rotate the ray into the local North-East-Down (NED) frame using the camera
     yaw / pitch / roll (gimbal attitude).
  3. Intersect the ray with a horizontal ground plane located `altitude_agl_m` below the UAV.
  4. Convert the resulting North/East metre offsets into latitude / longitude using
     WGS-84 radii of curvature.

Conventions
  * Camera frame : x = right, y = down, z = forward (optical axis).
  * Yaw          : degrees clockwise from true north.
  * Pitch        : degrees, 0 = looking at the horizon, -90 = looking straight down (nadir).
  * Roll         : degrees, positive = right side down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

_WGS84_SEMI_MAJOR_AXIS_M = 6_378_137.0
_WGS84_ECCENTRICITY_SQUARED = 0.00669437999014

# Camera axes (right, down, forward) -> NED axes when the camera looks at the horizon.
_CAMERA_TO_LEVEL_NED = np.array(
    [[0.0, 0.0, 1.0],   # North <- forward
     [1.0, 0.0, 0.0],   # East  <- right
     [0.0, 1.0, 0.0]],  # Down  <- down
)


class ElevationModel(Protocol):
    """Anything that returns terrain height (metres above sea level) for a lat/lon."""

    def elevation_m(self, latitude_deg: float, longitude_deg: float) -> float: ...


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera model (all values in pixels). Distortion is optional (OpenCV order)."""

    focal_length_x_px: float
    focal_length_y_px: float
    principal_point_x_px: float
    principal_point_y_px: float
    distortion_coefficients: tuple[float, ...] = ()

    @classmethod
    def from_field_of_view(cls, image_width_px: int, image_height_px: int,
                           horizontal_fov_deg: float) -> CameraIntrinsics:
        """Approximate intrinsics from a datasheet FOV when a calibration is unavailable."""
        focal_px = (image_width_px / 2.0) / math.tan(math.radians(horizontal_fov_deg) / 2.0)
        return cls(focal_px, focal_px, image_width_px / 2.0, image_height_px / 2.0)


@dataclass(frozen=True)
class UavPose:
    """UAV position (GNSS) and camera attitude at one instant."""

    timestamp_s: float
    latitude_deg: float
    longitude_deg: float
    altitude_agl_m: float   # height above the ground directly below the UAV
    yaw_deg: float
    pitch_deg: float
    roll_deg: float = 0.0


@dataclass(frozen=True)
class GroundPoint:
    """Result of georeferencing one pixel."""

    latitude_deg: float
    longitude_deg: float
    slant_range_m: float


def _rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Body->NED rotation (aerospace Z-Y-X order)."""
    yaw, pitch, roll = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rot_yaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    rot_pitch = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rot_roll = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rot_yaw @ rot_pitch @ rot_roll


def metres_to_degrees(latitude_deg: float, north_m: float, east_m: float) -> tuple[float, float]:
    """Convert a small North/East offset (metres) at `latitude_deg` into degree deltas."""
    sin_lat = math.sin(math.radians(latitude_deg))
    denominator = 1.0 - _WGS84_ECCENTRICITY_SQUARED * sin_lat**2
    meridian_radius = _WGS84_SEMI_MAJOR_AXIS_M * (1 - _WGS84_ECCENTRICITY_SQUARED) / denominator**1.5
    prime_vertical_radius = _WGS84_SEMI_MAJOR_AXIS_M / math.sqrt(denominator)
    delta_lat = math.degrees(north_m / meridian_radius)
    delta_lon = math.degrees(east_m / (prime_vertical_radius * math.cos(math.radians(latitude_deg))))
    return delta_lat, delta_lon


def degrees_to_metres(latitude_deg: float, delta_lat_deg: float, delta_lon_deg: float) -> tuple[float, float]:
    """Inverse of `metres_to_degrees`: degree deltas -> (north_m, east_m)."""
    sin_lat = math.sin(math.radians(latitude_deg))
    denominator = 1.0 - _WGS84_ECCENTRICITY_SQUARED * sin_lat**2
    meridian_radius = _WGS84_SEMI_MAJOR_AXIS_M * (1 - _WGS84_ECCENTRICITY_SQUARED) / denominator**1.5
    prime_vertical_radius = _WGS84_SEMI_MAJOR_AXIS_M / math.sqrt(denominator)
    return (math.radians(delta_lat_deg) * meridian_radius,
            math.radians(delta_lon_deg) * prime_vertical_radius * math.cos(math.radians(latitude_deg)))


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    earth_radius_m = 6_371_008.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * earth_radius_m * math.asin(math.sqrt(a))


class Georeferencer:
    """Projects image pixels onto the ground for a calibrated UAV camera.

    With no `terrain`, the ground is a flat plane `altitude_agl_m` below the UAV. With a
    terrain model (DEM) the ray is intersected with the real surface by fixed-point iteration.
    """

    _TERRAIN_ITERATIONS = 6
    _TERRAIN_TOLERANCE_M = 0.25

    def __init__(self, intrinsics: CameraIntrinsics,
                 max_slant_range_m: float = 1500.0,
                 min_depression_angle_deg: float = 8.0,
                 terrain: ElevationModel | None = None) -> None:
        self._intrinsics = intrinsics
        self._max_slant_range_m = max_slant_range_m
        self._min_depression_angle_deg = min_depression_angle_deg
        self._terrain = terrain

    def _normalised_ray(self, pixel_x: float, pixel_y: float) -> np.ndarray:
        """Undistorted camera-frame ray (x right, y down, z forward) for a pixel."""
        k = self._intrinsics
        if k.distortion_coefficients:
            import cv2  # local import keeps the core maths dependency-free

            camera_matrix = np.array([[k.focal_length_x_px, 0, k.principal_point_x_px],
                                      [0, k.focal_length_y_px, k.principal_point_y_px],
                                      [0, 0, 1]], dtype=np.float64)
            points = np.array([[[pixel_x, pixel_y]]], dtype=np.float64)
            undistorted = cv2.undistortPoints(points, camera_matrix,
                                              np.array(k.distortion_coefficients, dtype=np.float64))
            return np.array([undistorted[0, 0, 0], undistorted[0, 0, 1], 1.0])
        return np.array([(pixel_x - k.principal_point_x_px) / k.focal_length_x_px,
                         (pixel_y - k.principal_point_y_px) / k.focal_length_y_px,
                         1.0])

    def pixel_to_ground(self, pixel_x: float, pixel_y: float, pose: UavPose) -> GroundPoint | None:
        """Return the ground coordinate seen at a pixel, or None if the estimate is unreliable.

        None is returned when the ray points at/above the horizon, is too shallow
        (error explodes near the horizon) or exceeds the configured maximum range.
        """
        if pose.altitude_agl_m <= 0:
            return None
        ray_ned = _rotation_matrix(pose.yaw_deg, pose.pitch_deg, pose.roll_deg) @ (
            _CAMERA_TO_LEVEL_NED @ self._normalised_ray(pixel_x, pixel_y))
        ray_ned /= np.linalg.norm(ray_ned)
        north_component, east_component, down_component = ray_ned
        if down_component <= math.sin(math.radians(self._min_depression_angle_deg)):
            return None

        under_uav_elevation_m = (self._terrain.elevation_m(pose.latitude_deg, pose.longitude_deg)
                                 if self._terrain else 0.0)
        uav_elevation_m = under_uav_elevation_m + pose.altitude_agl_m
        hit_elevation_m = under_uav_elevation_m
        iterations = self._TERRAIN_ITERATIONS if self._terrain else 1
        for _ in range(iterations):
            height_above_hit_m = uav_elevation_m - hit_elevation_m
            if height_above_hit_m <= 0:
                return None
            slant_range_m = height_above_hit_m / down_component
            if slant_range_m > self._max_slant_range_m:
                return None
            delta_lat, delta_lon = metres_to_degrees(
                pose.latitude_deg, north_component * slant_range_m, east_component * slant_range_m)
            latitude_deg, longitude_deg = pose.latitude_deg + delta_lat, pose.longitude_deg + delta_lon
            if self._terrain is None:
                break
            new_elevation_m = self._terrain.elevation_m(latitude_deg, longitude_deg)
            converged = abs(new_elevation_m - hit_elevation_m) < self._TERRAIN_TOLERANCE_M
            hit_elevation_m = new_elevation_m
            if converged:
                break
        return GroundPoint(latitude_deg, longitude_deg, float(slant_range_m))

    def ground_to_pixel(self, latitude_deg: float, longitude_deg: float, elevation_m: float,
                        pose: UavPose, under_uav_elevation_m: float = 0.0) -> tuple[float, float] | None:
        """Inverse projection (used by the simulator): where does a ground point appear in the image?

        `elevation_m` and `under_uav_elevation_m` are terrain heights; flat ground = 0 for both.
        Returns None if the point is behind the camera.
        """
        north_m, east_m = degrees_to_metres(pose.latitude_deg, latitude_deg - pose.latitude_deg,
                                            longitude_deg - pose.longitude_deg)
        down_m = (under_uav_elevation_m + pose.altitude_agl_m) - elevation_m
        rotation = _rotation_matrix(pose.yaw_deg, pose.pitch_deg, pose.roll_deg)
        camera_ray = _CAMERA_TO_LEVEL_NED.T @ (rotation.T @ np.array([north_m, east_m, down_m]))
        if camera_ray[2] <= 1e-6:
            return None
        k = self._intrinsics
        return (k.focal_length_x_px * camera_ray[0] / camera_ray[2] + k.principal_point_x_px,
                k.focal_length_y_px * camera_ray[1] / camera_ray[2] + k.principal_point_y_px)
