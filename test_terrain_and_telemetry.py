from aegis.georeferencing import CameraIntrinsics, Georeferencer, UavPose, haversine_distance_m
from aegis.telemetry import TelemetryTrack

K = CameraIntrinsics(1000.0, 1000.0, 960.0, 540.0)


class UphillTerrain:
    """Ground rises ~1.8 % towards the north."""

    def elevation_m(self, latitude_deg, longitude_deg):
        return (latitude_deg - 13.0827) / 0.0001 * 0.2


POSE = UavPose(0.0, 13.0827, 80.2707, 100.0, 0.0, -50.0, 0.0)


def test_terrain_changes_the_answer_and_round_trips():
    with_dem = Georeferencer(K, terrain=UphillTerrain())
    flat = Georeferencer(K)
    point = with_dem.pixel_to_ground(960, 300, POSE)
    flat_point = flat.pixel_to_ground(960, 300, POSE)
    assert haversine_distance_m(point.latitude_deg, point.longitude_deg,
                                flat_point.latitude_deg, flat_point.longitude_deg) > 1.0
    elevation = UphillTerrain().elevation_m(point.latitude_deg, point.longitude_deg)
    u, v = with_dem.ground_to_pixel(point.latitude_deg, point.longitude_deg, elevation, POSE)
    assert abs(u - 960) < 0.5 and abs(v - 300) < 0.5


def test_dji_srt_parser(tmp_path):
    srt = tmp_path / "flight.SRT"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:00,033\n[iso : 100] [latitude: 13.08270] [longitude: 80.27070] "
        "[rel_alt: 90.100 abs_alt: 100.2]\n\n"
        "2\n00:00:00,033 --> 00:00:00,066\n[iso : 100] [latitude: 13.08271] [longitude: 80.27071] "
        "[rel_alt: 90.200 abs_alt: 100.3]\n")
    track = TelemetryTrack.from_dji_srt(srt)
    pose = track.pose_at(1 / 30)
    assert abs(pose.latitude_deg - 13.08271) < 1e-6 and abs(pose.altitude_agl_m - 90.2) < 1e-6
