"""Render submission, status, verified manifest, and artifact metadata routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header
from fastapi.responses import FileResponse, JSONResponse

from api.dependencies import APIContainer, get_container
from api.idempotency import execute_idempotent
from api.schemas import (
    RenderArtifactMetadataResponse,
    RenderSubmissionResponse,
    SubmitRenderRequest,
)
from renderer.manifest import VerifiedRenderManifest
from shared.contracts import ErrorEnvelope, JobStatusResponse

router = APIRouter(prefix="/api/v1/projects/{project_id}/renders", tags=["renders"])


@router.post(
    "",
    status_code=201,
    response_model=RenderSubmissionResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        413: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
        500: {"model": ErrorEnvelope},
        501: {"model": ErrorEnvelope, "description": "Async execution deferred to M9"},
    },
    summary="Execute a synchronous M5/M6 render (async execution deferred to M9)",
)
def submit_render(
    project_id: str,
    body: SubmitRenderRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Execute a real synchronous M5 render + M6 verified manifest, or reject M9 async mode."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"submit_render:{project_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            201,
            container.render_service.submit_render(project_id, body).model_dump(mode="json"),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)


@router.get(
    "/{job_id}",
    response_model=JobStatusResponse,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="Retrieve render job status",
)
def get_render_job(
    project_id: str,
    job_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JobStatusResponse:
    """Return the persisted `JobStatusResponse` for `job_id`."""
    return container.render_service.get_job(project_id, job_id)


@router.get(
    "/{job_id}/manifest",
    response_model=VerifiedRenderManifest,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="Retrieve verified M6 output manifest",
)
def get_render_manifest(
    project_id: str,
    job_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> VerifiedRenderManifest:
    """Return the verified M6 `VerifiedRenderManifest` for a succeeded render job."""
    return container.render_service.get_manifest(project_id, job_id)


@router.get(
    "/{job_id}/artifact",
    response_model=RenderArtifactMetadataResponse,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="Retrieve sanitized rendered artifact metadata",
)
def get_render_artifact_metadata(
    project_id: str,
    job_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> RenderArtifactMetadataResponse:
    """Return rendered media metadata and digests without exposing server filesystem paths."""
    return container.render_service.get_artifact_metadata(project_id, job_id)


@router.get(
    "/{job_id}/download",
    response_class=FileResponse,
    responses={
        200: {
            "content": {"video/mp4": {}},
            "description": "Download rendered MP4 video artifact",
        },
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
    },
    summary="Download completed MP4 render output",
)
def download_render_output(
    project_id: str,
    job_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> FileResponse:
    """Download the completed rendered MP4 video artifact for `job_id`."""
    file_path, filename = container.render_service.get_render_output_file(project_id, job_id)
    return FileResponse(
        path=file_path,
        media_type="video/mp4",
        filename=filename,
        content_disposition_type="attachment",
    )


jobs_router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


@jobs_router.get(
    "/{job_id}",
    response_model=JobStatusResponse,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="Retrieve asynchronous background job status (top-level alias)",
)
def get_job_by_id(
    job_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JobStatusResponse:
    """Return the persisted `JobStatusResponse` for `job_id` across projects."""
    return container.render_service.get_job_by_id(job_id)
