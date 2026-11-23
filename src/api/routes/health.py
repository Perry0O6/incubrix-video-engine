"""Liveness and dependency-verified readiness endpoints under `/api/v1/`."""

from __future__ import annotations

import os
import shutil
import tempfile

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from api.dependencies import APIContainer, get_container
from api.schemas import HealthResponse, ReadinessCheck, ReadinessResponse

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Process liveness probe")
def health(container: APIContainer = Depends(get_container)) -> HealthResponse:  # noqa: B008
    """Report process liveness without touching external dependencies."""
    return HealthResponse(status="ok", environment=container.settings.environment)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse, "description": "Dependency check failed"}},
    summary="Dependency-verified readiness probe",
)
def readiness(container: APIContainer = Depends(get_container)) -> JSONResponse:  # noqa: B008
    """Verify storage writability and FFmpeg/FFprobe binary availability before reporting ready."""
    settings = container.settings
    checks: list[ReadinessCheck] = []

    # 1. Storage directory exists and is writable
    try:
        storage_dir = settings.storage_dir.resolve()
        storage_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=storage_dir, prefix=".ready_", delete=True) as fh:
            fh.write(b"ok")
            fh.flush()
        checks.append(ReadinessCheck(name="storage", ok=True, detail="writable"))
    except OSError:
        checks.append(ReadinessCheck(name="storage", ok=False, detail="storage not writable"))

    # 2. FFmpeg binary available and executable
    ffmpeg_found = shutil.which(settings.ffmpeg_bin)
    ffmpeg_ok = ffmpeg_found is not None and os.access(ffmpeg_found, os.X_OK)
    checks.append(
        ReadinessCheck(
            name="ffmpeg",
            ok=ffmpeg_ok,
            detail="available" if ffmpeg_ok else "ffmpeg binary not found or not executable",
        )
    )

    # 3. FFprobe binary available and executable
    ffprobe_found = shutil.which(settings.ffprobe_bin)
    ffprobe_ok = ffprobe_found is not None and os.access(ffprobe_found, os.X_OK)
    checks.append(
        ReadinessCheck(
            name="ffprobe",
            ok=ffprobe_ok,
            detail="available" if ffprobe_ok else "ffprobe binary not found or not executable",
        )
    )

    # 4. Media root check (if configured)
    if settings.media_root is not None:
        media_ok = settings.media_root.is_dir() and os.access(settings.media_root, os.R_OK)
        checks.append(
            ReadinessCheck(
                name="media_root",
                ok=media_ok,
                detail="readable" if media_ok else "configured media_root not readable",
            )
        )

    all_ok = all(c.ok for c in checks)
    payload = ReadinessResponse(status="ready" if all_ok else "not_ready", checks=checks)
    return JSONResponse(status_code=200 if all_ok else 503, content=payload.model_dump(mode="json"))
