"""Timeline state, history, and edit-operation routes under `/api/v1/projects/{project_id}`."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse

from api.dependencies import APIContainer, get_container
from api.idempotency import execute_idempotent
from api.schemas import (
    RestoreEventRequest,
    SubmitOperationsRequest,
    SubmitOperationsResponse,
    TimelineHistoryResponse,
    UndoRedoRequest,
)
from shared.contracts import ErrorEnvelope, TimelineState

router = APIRouter(prefix="/api/v1/projects/{project_id}/timeline", tags=["timeline"])


@router.get(
    "",
    response_model=TimelineState,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="Retrieve current canonical timeline state",
)
def get_timeline(
    project_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> TimelineState:
    """Return the complete canonical `TimelineState` for `project_id`."""
    return container.project_service.get_timeline(project_id)


@router.get(
    "/history",
    response_model=TimelineHistoryResponse,
    responses={400: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope}},
    summary="Retrieve append-only timeline history and branch cursors",
)
def get_timeline_history(
    project_id: str,
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> TimelineHistoryResponse:
    """Return branch records and immutable audit events for `project_id`."""
    return container.project_service.get_history(project_id)


@router.post(
    "/operations",
    response_model=SubmitOperationsResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        413: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Submit deterministic timeline edit operations",
)
def submit_operations(
    project_id: str,
    body: SubmitOperationsRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Validate, apply, and record operations via the M3B/M3C.1/M3C.2 timeline engine."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"submit_operations:{project_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            200,
            container.project_service.submit_operations(project_id, body).model_dump(mode="json"),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)


@router.post(
    "/undo",
    response_model=SubmitOperationsResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Undo recent timeline edits on the active branch",
)
def undo_timeline(
    project_id: str,
    body: UndoRedoRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Move the active branch cursor backward via `timeline.history.undo()`."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"undo_timeline:{project_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            200,
            container.project_service.undo_timeline(project_id, body).model_dump(mode="json"),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)


@router.post(
    "/redo",
    response_model=SubmitOperationsResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Redo undone timeline edits on the active branch",
)
def redo_timeline(
    project_id: str,
    body: UndoRedoRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Move the active branch cursor forward via `timeline.history.redo()`."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"redo_timeline:{project_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            200,
            container.project_service.redo_timeline(project_id, body).model_dump(mode="json"),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)


@router.post(
    "/restore",
    response_model=SubmitOperationsResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
    },
    summary="Restore timeline state to a prior historical event",
)
def restore_timeline(
    project_id: str,
    body: RestoreEventRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Restore timeline state to `target_event_id` via `timeline.history.restore_to_event()`."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"restore_timeline:{project_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            200,
            container.project_service.restore_timeline(project_id, body).model_dump(mode="json"),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)
