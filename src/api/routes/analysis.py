"""Analysis evidence snapshot routes under `/api/v1/projects/{project_id}/analysis`."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse

from api.dependencies import APIContainer, get_container
from api.idempotency import execute_idempotent
from api.schemas import (
    AnalysisSnapshotListResponse,
    AnalysisSnapshotResponse,
    CreateAnalysisSnapshotRequest,
)
from shared.contracts import ErrorEnvelope

router = APIRouter(prefix="/api/v1/projects/{project_id}/analysis", tags=["analysis"])


@router.post(
    "",
    status_code=201,
    response_model=AnalysisSnapshotResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        413: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Register immutable analysis evidence snapshot",
)
def create_analysis_snapshot(
    project_id: str,
    body: CreateAnalysisSnapshotRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Register and persist an immutable analysis evidence snapshot for a project."""
    scope_key = body.snapshot_id or "auto"
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"create_analysis_snapshot:{project_id}:{scope_key}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            201,
            container.project_service.create_analysis_snapshot(project_id, body).model_dump(
                mode="json"
            ),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)


@router.get(
    "",
    response_model=AnalysisSnapshotListResponse,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="List analysis evidence snapshots",
)
def list_analysis_snapshots(
    project_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> AnalysisSnapshotListResponse:
    """Return all registered analysis snapshots for `project_id`."""
    return container.project_service.list_analysis_snapshots(project_id)


@router.get(
    "/{snapshot_id}",
    response_model=AnalysisSnapshotResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        500: {"model": ErrorEnvelope},
    },
    summary="Retrieve an analysis evidence snapshot",
)
def get_analysis_snapshot(
    project_id: str,
    snapshot_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> AnalysisSnapshotResponse:
    """Return verified analysis snapshot by `snapshot_id`."""
    return container.project_service.get_analysis_snapshot(project_id, snapshot_id)
