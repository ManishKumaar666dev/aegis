import math

import numpy as np

from aegis.flood_extent import flood_mask
from aegis.georeferencing import CameraIntrinsics, Georeferencer, UavPose, haversine_distance_m

# Tolerance 1 m: the test measures with a spherical haversine, the code uses the WGS-84 ellipsoid.
INTRINSICS = CameraIntrinsics(1000.0, 1000.0, 960.0, 540.0)
GEOREF = Georeferencer(INTRINSICS)


def _pose(**overrides) -> UavPose:
    base = dict(timestamp_s=0.0, latitude_deg=13.0827, longitude_deg=80.2707,
                altitude_agl_m=100.0, yaw_deg=0.0, pitch_deg=-90.0, roll_deg=0.0)
    base.update(overrides)
    return UavPose(**base)


def _offset_m(pose: UavPose, point) -> tuple[float, float]:
    north = haversine_distance_m(pose.latitude_deg, pose.longitude_deg,
                                 point.latitude_deg, pose.longitude_deg)
    east = haversine_distance_m(pose.latitude_deg, pose.longitude_deg,
                                pose.latitude_deg, point.longitude_deg)
    return math.copysign(north, point.latitude_deg - pose.latitude_deg), \
        math.copysign(east, point.longitude_deg - pose.longitude_deg)


def test_nadir_centre_pixel_is_directly_below_uav():
    point = GEOREF.pixel_to_ground(960, 540, _pose())
    assert haversine_distance_m(13.0827, 80.2707, point.latitude_deg, point.longitude_deg) < 0.01


def test_nadir_right_pixel_maps_east_with_yaw_north():
    # 1000 px right of centre at f=1000 px and 100 m altitude -> 100 m east.
    point = GEOREF.pixel_to_ground(1960, 540, _pose())
    north, east = _offset_m(_pose(), point)
    assert abs(east - 100.0) < 1.0 and abs(north) < 1.0


def test_nadir_top_pixel_maps_north():
    point = GEOREF.pixel_to_ground(960, -460, _pose())
    north, east = _offset_m(_pose(), point)
    assert abs(north - 100.0) < 1.0 and abs(east) < 1.0


def test_yaw_rotates_footprint():
    # Facing east: image "up" now points east.
    point = GEOREF.pixel_to_ground(960, -460, _pose(yaw_deg=90.0))
    north, east = _offset_m(_pose(), point)
    assert abs(east - 100.0) < 1.0 and abs(north) < 1.0


def test_oblique_45_degrees_centre_is_100m_ahead():
    point = GEOREF.pixel_to_ground(960, 540, _pose(pitch_deg=-45.0))
    north, east = _offset_m(_pose(), point)
    assert abs(north - 100.0) < 1.0 and abs(east) < 1.0


def test_horizon_ray_is_rejected():
    assert GEOREF.pixel_to_ground(960, 540, _pose(pitch_deg=0.0)) is None


def test_flood_mask_finds_new_water_only():
    rng = np.random.default_rng(0)
    pre = rng.normal(-8, 1, (60, 60))
    pre[:, :10] = rng.normal(-24, 1, (60, 10))  # river
    post = pre.copy()
    post[20:40, 20:40] = rng.normal(-24, 1, (20, 20))  # flood
    mask = flood_mask(pre, post)
    assert mask[30, 30] and not mask[30, 5] and not mask[5, 40]


def test_accuracy_report_meets_target(tmp_path):
    from types import SimpleNamespace

    from aegis.evaluation import evaluate_georeferencing

    truth = tmp_path / "gt.csv"
    truth.write_text("class_name,latitude_deg,longitude_deg\nperson,13.0000,80.0000\n")
    near = SimpleNamespace(class_name="person", latitude_deg=13.00004, longitude_deg=80.0000)  # ~4.4 m
    report = evaluate_georeferencing([near], truth)
    assert report.meets_target and 4.0 < report.mean_error_m < 5.0
