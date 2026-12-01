"""Full pipeline on the synthetic mission. Needs the complete requirements (pydantic, shapely, ...)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_demo_mission_runs_and_meets_accuracy_target(tmp_path):
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    demo = tmp_path / "demo"
    subprocess.run(  # noqa: S603 - fixed local script invocation
        [sys.executable, str(ROOT / "scripts/make_demo_data.py"), "--out", str(demo)],
        check=True,
        env=env,
    )
    out = tmp_path / "out"
    subprocess.run(  # noqa: S603 - fixed local CLI module invocation
        [sys.executable, "-m", "aegis.cli", "analyse", "--detector", "demo",
         "--video", str(demo / "flight.mp4"), "--telemetry", str(demo / "telemetry.csv"),
         "--flood-geojson", str(demo / "flood.geojson"), "--facilities", str(demo / "facilities.json"),
         "--resources", str(demo / "resources.json"), "--output", str(out)],
        check=True,
        env=env,
    )
    detections = json.loads((out / "detections.geojson").read_text())
    assert len(detections["features"]) >= 15
    assert json.loads((out / "plan.json").read_text())["assignments"]
    result = subprocess.run(  # noqa: S603 - fixed local CLI module invocation
        [sys.executable, "-m", "aegis.cli", "evaluate", "--detections",
         str(out / "detections.geojson"), "--ground-truth", str(demo / "ground_truth.csv")],
        env=env,
    )
    assert result.returncode == 0  # mean error <= 10 m
