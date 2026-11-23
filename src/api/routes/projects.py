"""Project/session creation and retrieval routes under `/api/v1/projects`."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse

from api.dependencies import APIContainer, get_container
from api.idempotency import execute_idempotent
from api.schemas import (
    CreateProjectRequest,
    ExecuteInstructionRequest,
    ProjectSummaryResponse,
)
from shared.contracts import ErrorEnvelope, InstructionResponse

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


@router.post(
    "",
    status_code=201,
    response_model=ProjectSummaryResponse,
    responses={
        400: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        413: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Create a deterministic timeline project/session",
)
def create_project(
    body: CreateProjectRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Create a new project initialized to its untouched M3C.2 genesis timeline state."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"create_project:{body.project_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            201,
            container.project_service.create_project(body).model_dump(mode="json"),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)


@router.get(
    "/{project_id}",
    response_model=ProjectSummaryResponse,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="Retrieve project/session summary",
)
def get_project(
    project_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> ProjectSummaryResponse:
    """Return canonical summary metadata for an existing project."""
    return container.project_service.get_project(project_id)


@router.post(
    "/{project_id}/instruction",
    response_model=InstructionResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        413: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Execute natural-language video editing instruction",
)
def execute_instruction(
    project_id: str,
    body: ExecuteInstructionRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Parse and execute a deterministic natural-language video editing instruction."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"execute_instruction:{project_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            200,
            container.project_service.execute_instruction(project_id, body).model_dump(mode="json"),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)
