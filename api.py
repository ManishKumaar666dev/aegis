"""Minimal secure HTTP API (deploy on Google Cloud Run).  UNTESTED here.

    AEGIS_API_KEY=... uvicorn aegis.api:app --host 0.0.0.0 --port 8080
Security: mandatory API key (constant-time compare), streamed upload size cap, fixed file suffixes,
random work directories, no user-controlled paths, output restricted to generated files.
"""

from __future__ import annotations

import hmac
import os
import secrets
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from .cli import main as run_cli

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
_API_KEY = os.environ.get("AEGIS_API_KEY", "")
if len(_API_KEY) < 24:
    raise RuntimeError("Set AEGIS_API_KEY to a random secret of at least 24 characters.")

app = FastAPI(title="AEGIS disaster assessment API", docs_url=None, redoc_url=None)


def require_api_key(x_api_key: str = Header(default="")) -> None:
    """Validate the X-API-Key request header using constant-time comparison."""
    if not hmac.compare_digest(x_api_key.encode(), _API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Invalid API key.")


async def _save_upload(upload: UploadFile, destination: Path) -> None:
    written = 0
    with destination.open("wb") as handle:
        while chunk := await upload.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="File too large.")
            handle.write(chunk)


@app.get("/health")
def health() -> dict[str, str]:
    """Return service liveness status."""
    return {"status": "ok"}


@app.post("/v1/analyse", dependencies=[Depends(require_api_key)])
async def analyse(
    video: Annotated[UploadFile, File()],
    telemetry: Annotated[UploadFile, File()],
) -> dict:
    """Run the AEGIS analysis pipeline on an uploaded UAV video and telemetry CSV."""
    mission_id = secrets.token_hex(8)
    work_dir = Path(tempfile.mkdtemp(prefix=f"aegis-{mission_id}-"))
    video_path, telemetry_path = work_dir / "flight.mp4", work_dir / "telemetry.csv"
    await _save_upload(video, video_path)
    await _save_upload(telemetry, telemetry_path)
    exit_code = await run_in_threadpool(run_cli, [
        "analyse", "--video", str(video_path), "--telemetry", str(telemetry_path),
        "--output", str(work_dir / "out")])
    if exit_code != 0:
        raise HTTPException(status_code=500, detail="Analysis failed.")
    return {"mission_id": mission_id, "output_dir": str(work_dir / "out")}
