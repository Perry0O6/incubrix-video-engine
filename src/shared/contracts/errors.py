"""Standardized error codes, error envelopes, and structured warnings.

Conforms to Integration Standard #5:
{"error": {"code": "UPPER_SNAKE_CASE", "message": "...", "retryable": bool, "details": {}}}
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field

from shared.contracts.immutability import StrictContractModel


class ErrorCode(StrEnum):
    """Canonical UPPER_SNAKE_CASE error codes (listed verbatim in README.md)."""

    INVALID_REQUEST = "INVALID_REQUEST"
    INVALID_TIME_RANGE = "INVALID_TIME_RANGE"
    INVALID_MEDIA_FORMAT = "INVALID_MEDIA_FORMAT"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    UNSAFE_URL_BLOCKED = "UNSAFE_URL_BLOCKED"
    MEDIA_DOWNLOAD_FAILED = "MEDIA_DOWNLOAD_FAILED"

    EMPTY_TIMELINE_REJECTED = "EMPTY_TIMELINE_REJECTED"
    SPEED_OUT_OF_RANGE = "SPEED_OUT_OF_RANGE"
    NO_CAPTION_EXISTS = "NO_CAPTION_EXISTS"
    CAPTION_NOT_FOUND = "CAPTION_NOT_FOUND"
    SEGMENT_INSTANCE_NOT_FOUND = "SEGMENT_INSTANCE_NOT_FOUND"
    EVENT_NOT_FOUND = "EVENT_NOT_FOUND"
    COMPENSATION_NOT_FOUND = "COMPENSATION_NOT_FOUND"
    NOTHING_TO_UNDO = "NOTHING_TO_UNDO"
    NOTHING_TO_REDO = "NOTHING_TO_REDO"
    DEPENDENCY_CONFLICT = "DEPENDENCY_CONFLICT"
    OVERLAPPING_REORDER_TARGET = "OVERLAPPING_REORDER_TARGET"
    NO_TRANSCRIPT_AVAILABLE = "NO_TRANSCRIPT_AVAILABLE"
    NO_AUDIO_STREAM = "NO_AUDIO_STREAM"
    INVALID_TRANSCRIPT_CORRECTION = "INVALID_TRANSCRIPT_CORRECTION"
    IMPOSSIBLE_OPERATION = "IMPOSSIBLE_OPERATION"

    PROJECT_NOT_FOUND = "PROJECT_NOT_FOUND"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"
    VERSION_CONFLICT = "VERSION_CONFLICT"
    UNAUTHORIZED = "UNAUTHORIZED"
    RATE_LIMITED = "RATE_LIMITED"
    WORKER_INTERRUPTED = "WORKER_INTERRUPTED"
    RENDER_SYNC_FAILED = "RENDER_SYNC_FAILED"
    RENDER_FAILED = "RENDER_FAILED"
    TRANSCRIPTION_FAILED = "TRANSCRIPTION_FAILED"
    STORAGE_ERROR = "STORAGE_ERROR"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ErrorDetail(StrictContractModel):
    """Inner error payload matching Integration Standard #5."""

    code: ErrorCode
    message: str = Field(min_length=1)
    retryable: bool
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(StrictContractModel):
    """Top-level HTTP error response body."""

    error: ErrorDetail


class WarningItem(StrictContractModel):
    """Structured non-fatal warning emitted by timeline, NLP, or media stages."""

    code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{1,63}$")
    message: str = Field(min_length=1)
    target_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class AppError(Exception):
    """Domain exception carrying a canonical ErrorDetail and HTTP status."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        http_status: int = 400,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.detail = ErrorDetail(
            code=code,
            message=message,
            retryable=retryable,
            details=details or {},
        )

    def to_envelope(self) -> ErrorEnvelope:
        return ErrorEnvelope(error=self.detail)
