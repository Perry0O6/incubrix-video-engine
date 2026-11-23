"""Thin transcription route under `/api/v1/projects/{project_id}/transcript` (M8.1)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header
from fastapi.responses import JSONResponse

from api.dependencies import APIContainer, get_container
from api.idempotency import execute_idempotent
from api.schemas import TranscribeMediaRequest, TranscriptResponse
from shared.contracts import ErrorEnvelope

router = APIRouter(prefix="/api/v1/projects", tags=["transcription"])


@router.post(
    "/{project_id}/transcript",
    status_code=201,
    response_model=TranscriptResponse,
    responses={
        400: {"model": ErrorEnvelope},
        404: {"model": ErrorEnvelope},
        409: {"model": ErrorEnvelope},
        422: {"model": ErrorEnvelope},
        429: {"model": ErrorEnvelope},
        501: {"model": ErrorEnvelope},
        503: {"model": ErrorEnvelope},
        504: {"model": ErrorEnvelope},
    },
    summary="Transcribe registered project media and persist initial TranscriptVersion 1",
)
def transcribe_project_media(
    project_id: str,
    body: TranscribeMediaRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    container: APIContainer = Depends(get_container),  # noqa: B008
) -> JSONResponse:
    """Sync def route (threadpool-executed) delegating to `TranscriptionService`."""
    outcome = execute_idempotent(
        container.idempotency_store,
        scope=f"transcribe:{project_id}:{body.media_id}",
        raw_key=idempotency_key,
        required=container.settings.require_idempotency_key,
        request_payload=body,
        operation=lambda: (
            201,
            container.transcription_service.transcribe_project_media(project_id, body).model_dump(
                mode="json"
            ),
        ),
    )
    headers = {"Idempotency-Replayed": "true"} if outcome.replayed else {}
    return JSONResponse(status_code=outcome.status_code, content=outcome.body, headers=headers)
