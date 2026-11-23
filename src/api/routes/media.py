"""Thin multipart media intake route under `/api/v1/media/intake` (M8.0 Phase C)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Header, UploadFile
from fastapi.responses import JSONResponse

from api.dependencies import APIContainer, get_container
from api.idempotency import execute_idempotent
from api.schemas import MediaIntakeResponse
from api.services.media_intake import compute_intake_request_fingerprint
from shared.contracts import AppError, ErrorCode, ErrorEnvelope, TimePolicy

router = APIRouter(prefix="/api/v1/media", tags=["media"])


@router.post(
    "/intake",
    status_code=201,
    response_model=MediaIntakeResponse,
    responses={
        400: {"model": ErrorEnvelope},
        408: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        413: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Upload or fetch via URL, inspect, optionally normalize (VFR->CFR), and register source media",
)
async def intake_media(
    project_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile | None = File(default=None),  # noqa: B008
    source_url: str | None = Form(default=None),
    time_policy: TimePolicy = Form(default="current"),  # noqa: B008
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Stream upload or fetch remote media URL, inspect, normalize if VFR, and create project."""
    if file is None and (source_url is None or not source_url.strip()):
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            "Either 'file' upload or 'source_url' must be provided.",
            http_status=400,
            details={"reason": "missing_media_input"},
        )
    if file is not None and source_url is not None and source_url.strip():
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            "Cannot provide both 'file' upload and 'source_url'. Provide exactly one.",
            http_status=400,
            details={"reason": "ambiguous_media_input"},
        )

    if file is not None:
        staged = await container.media_intake_service.stage_upload(file)
    else:
        staged = await container.media_intake_service.stage_url(source_url)
    fingerprint_payload = {
        "project_id": project_id,
        "file_sha256": staged.sha256,
        "size_bytes": staged.size_bytes,
        "time_policy": time_policy,
    }
    request_fingerprint = compute_intake_request_fingerprint(
        project_id=project_id,
        file_sha256=staged.sha256,
        size_bytes=staged.size_bytes,
        time_policy=time_policy,
    )
    try:
        outcome = execute_idempotent(
            container.idempotency_store,
            scope=f"media_intake:{project_id}",
            raw_key=idempotency_key,
            required=container.settings.require_idempotency_key,
            request_payload=fingerprint_payload,
            operation=lambda: (
                201,
                container.media_intake_service.intake_staged_upload(
                    project_id=project_id,
                    staged=staged,
                    request_fingerprint=request_fingerprint,
                    time_policy=time_policy,
                ).model_dump(mode="json"),
            ),
        )
    finally:
        if staged.temp_path.exists():
            staged.temp_path.unlink(missing_ok=True)
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)
