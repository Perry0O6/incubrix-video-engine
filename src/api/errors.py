"""Centralized domain-error to HTTP status mapping and FastAPI exception handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.logging import request_id_ctx
from shared.contracts import AppError, ErrorCode, ErrorDetail, ErrorEnvelope

logger = logging.getLogger("incubrix.api")

ERROR_CODE_TO_HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.INVALID_TIME_RANGE: 400,
    ErrorCode.INVALID_MEDIA_FORMAT: 400,
    ErrorCode.UNSAFE_URL_BLOCKED: 400,
    ErrorCode.EMPTY_TIMELINE_REJECTED: 400,
    ErrorCode.SPEED_OUT_OF_RANGE: 400,
    ErrorCode.NO_CAPTION_EXISTS: 400,
    ErrorCode.NO_TRANSCRIPT_AVAILABLE: 400,
    ErrorCode.NO_AUDIO_STREAM: 400,
    ErrorCode.INVALID_TRANSCRIPT_CORRECTION: 400,
    ErrorCode.IMPOSSIBLE_OPERATION: 400,
    ErrorCode.NOTHING_TO_UNDO: 400,
    ErrorCode.NOTHING_TO_REDO: 400,
    ErrorCode.OVERLAPPING_REORDER_TARGET: 400,
    ErrorCode.UNAUTHORIZED: 401,
    ErrorCode.PROJECT_NOT_FOUND: 404,
    ErrorCode.JOB_NOT_FOUND: 404,
    ErrorCode.CAPTION_NOT_FOUND: 404,
    ErrorCode.SEGMENT_INSTANCE_NOT_FOUND: 404,
    ErrorCode.EVENT_NOT_FOUND: 404,
    ErrorCode.COMPENSATION_NOT_FOUND: 404,
    ErrorCode.IDEMPOTENCY_CONFLICT: 409,
    ErrorCode.VERSION_CONFLICT: 409,
    ErrorCode.DEPENDENCY_CONFLICT: 409,
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.RATE_LIMITED: 429,
    ErrorCode.RENDER_FAILED: 500,
    ErrorCode.RENDER_SYNC_FAILED: 500,
    ErrorCode.TRANSCRIPTION_FAILED: 500,
    ErrorCode.STORAGE_ERROR: 500,
    ErrorCode.MEDIA_DOWNLOAD_FAILED: 500,
    ErrorCode.INTERNAL_ERROR: 500,
    ErrorCode.WORKER_INTERRUPTED: 503,
}


def http_status_for_error_code(code: ErrorCode) -> int:
    """Return the canonical HTTP status code for a domain `ErrorCode`."""
    return ERROR_CODE_TO_HTTP_STATUS.get(code, 500)


def _sanitize_details(details: dict[str, Any]) -> dict[str, Any]:
    """Strip any filesystem path keys before returning error details to API clients."""
    blocked_keys = {"path", "output_path", "source_path", "ffmpeg_bin", "ffprobe_bin"}
    return {k: v for k, v in details.items() if k not in blocked_keys}


def error_detail_to_app_error(
    detail: ErrorDetail,
    *,
    http_status: int | None = None,
) -> AppError:
    """Convert a domain `ErrorDetail` into an `AppError` with sanitized client details."""
    status = http_status if http_status is not None else http_status_for_error_code(detail.code)
    return AppError(
        code=detail.code,
        message=detail.message,
        http_status=status,
        retryable=detail.retryable,
        details=_sanitize_details(dict(detail.details)),
    )


def _envelope_response(detail: ErrorDetail, status_code: int) -> JSONResponse:
    envelope = ErrorEnvelope(error=detail)
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(mode="json"),
        headers={"X-Request-ID": request_id_ctx.get()},
    )


def _sanitize_validation_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for item in errors:
        sanitized.append(
            {
                "loc": [str(part) for part in item.get("loc", ())],
                "msg": str(item.get("msg", "Invalid value")),
                "type": str(item.get("type", "value_error")),
            }
        )
    return sanitized


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized JSON `ErrorEnvelope` exception handlers on `app`."""

    @app.exception_handler(AppError)
    async def _handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        safe_detail = ErrorDetail(
            code=exc.detail.code,
            message=exc.detail.message,
            retryable=exc.detail.retryable,
            details=_sanitize_details(dict(exc.detail.details)),
        )
        return _envelope_response(safe_detail, exc.http_status)

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        detail = ErrorDetail(
            code=ErrorCode.INVALID_REQUEST,
            message="Request validation failed.",
            retryable=False,
            details={"validation_errors": _sanitize_validation_errors(list(exc.errors()))},
        )
        return _envelope_response(detail, 422)

    @app.exception_handler(ValidationError)
    async def _handle_pydantic_validation(request: Request, exc: ValidationError) -> JSONResponse:
        detail = ErrorDetail(
            code=ErrorCode.INVALID_REQUEST,
            message="Payload validation failed.",
            retryable=False,
            details={"validation_errors": _sanitize_validation_errors(list(exc.errors()))},
        )
        return _envelope_response(detail, 422)

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = ErrorCode.INVALID_REQUEST
        if exc.status_code == 401:
            code = ErrorCode.UNAUTHORIZED
        elif exc.status_code == 404:
            code = ErrorCode.PROJECT_NOT_FOUND
        elif exc.status_code == 413:
            code = ErrorCode.FILE_TOO_LARGE
        elif exc.status_code == 429:
            code = ErrorCode.RATE_LIMITED
        elif exc.status_code >= 500:
            code = ErrorCode.INTERNAL_ERROR
        detail = ErrorDetail(
            code=code,
            message=str(exc.detail) if exc.detail else "HTTP error.",
            retryable=exc.status_code in (429, 503),
            details={"http_status": exc.status_code},
        )
        return _envelope_response(detail, exc.status_code)

    @app.exception_handler(Exception)
    async def _handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        req_id = request_id_ctx.get()
        logger.exception(
            "Unhandled API exception",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "error_code": ErrorCode.INTERNAL_ERROR.value,
            },
        )
        detail = ErrorDetail(
            code=ErrorCode.INTERNAL_ERROR,
            message="An unexpected internal error occurred.",
            retryable=False,
            details={"request_id": req_id},
        )
        return _envelope_response(detail, 500)
