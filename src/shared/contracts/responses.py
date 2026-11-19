"""API response contracts: Three-Way Instruction Response, Jobs, and Output Manifest."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from shared.contracts.errors import ErrorCode, ErrorDetail, WarningItem
from shared.contracts.models import (
    ID_PATTERN,
    SHA256_PATTERN,
    StrictContractModel,
    TimePolicy,
)
from shared.contracts.operations import CanonicalOperation

InstructionStatus = Literal["applied", "needs_clarification", "rejected"]
JobStatus = Literal["queued", "running", "succeeded", "failed"]


class InstructionResponse(StrictContractModel):
    """Strict Three-Way Response contract (Must-Have #3 & #7).

    Permitted state combinations:
    - applied: len(operations) >= 1; question/options/clarification_id/rejection_*/conflicting_op_id MUST be absent.
    - needs_clarification: operations == [], before == after duration; question, >=2 options,
      clarification_id REQUIRED; rejection_*/conflicting_op_id MUST be absent.
    - rejected: operations == [], before == after duration; rejection_code & rejection_reason REQUIRED;
      conflicting_op_id optional; question/options/clarification_id MUST be absent.
    """

    status: InstructionStatus
    time_policy: TimePolicy
    operations: list[CanonicalOperation] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    before_duration_frames: int = Field(ge=0)
    after_duration_frames: int = Field(ge=0)
    duration_s: float = Field(ge=0.0)
    warnings: list[WarningItem] = Field(default_factory=list)
    question: str | None = Field(default=None, min_length=1)
    options: list[str] = Field(default_factory=list)
    clarification_id: str | None = Field(default=None, pattern=ID_PATTERN)
    rejection_code: ErrorCode | None = None
    rejection_reason: str | None = Field(default=None, min_length=1)
    conflicting_op_id: str | None = Field(default=None, pattern=ID_PATTERN)
    timeline_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _validate_three_way_invariants(self) -> InstructionResponse:
        if self.status == "applied":
            if not self.operations:
                raise ValueError("APPLIED response must include at least one applied operation.")
            if self.question is not None or self.options or self.clarification_id is not None:
                raise ValueError("APPLIED response must not contain clarification fields.")
            if (
                self.rejection_code is not None
                or self.rejection_reason is not None
                or self.conflicting_op_id is not None
            ):
                raise ValueError("APPLIED response must not contain rejection/conflict fields.")
        elif self.status == "needs_clarification":
            if self.question is None or len(self.options) < 2 or self.clarification_id is None:
                raise ValueError(
                    "NEEDS_CLARIFICATION response requires question, >=2 options, and clarification_id."
                )
            if self.operations:
                raise ValueError("NEEDS_CLARIFICATION response must not apply operations.")
            if self.before_duration_frames != self.after_duration_frames:
                raise ValueError("NEEDS_CLARIFICATION must not alter timeline duration.")
            if (
                self.rejection_code is not None
                or self.rejection_reason is not None
                or self.conflicting_op_id is not None
            ):
                raise ValueError("NEEDS_CLARIFICATION must not contain rejection/conflict fields.")
        elif self.status == "rejected":
            if self.rejection_code is None or self.rejection_reason is None:
                raise ValueError("REJECTED response requires rejection_code and rejection_reason.")
            if self.operations:
                raise ValueError("REJECTED response must not apply operations.")
            if self.before_duration_frames != self.after_duration_frames:
                raise ValueError("REJECTED response must not alter timeline duration.")
            if self.question is not None or self.options or self.clarification_id is not None:
                raise ValueError("REJECTED response must not contain clarification fields.")
        return self


class JobResultLinks(StrictContractModel):
    """S3/download URLs returned when an asynchronous job succeeds."""

    video_url: str | None = Field(default=None, min_length=1)
    timeline_url: str | None = Field(default=None, min_length=1)
    manifest_url: str | None = Field(default=None, min_length=1)
    otio_url: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_at_least_one_link(self) -> JobResultLinks:
        if all(
            v is None for v in (self.video_url, self.timeline_url, self.manifest_url, self.otio_url)
        ):
            raise ValueError("JobResultLinks must include at least one non-null URL.")
        return self


class JobStatusResponse(StrictContractModel):
    """Async background job status contract (Integration Standard #3).

    State invariants:
    - queued:    progress == 0, result is None, error is None.
    - running:   0 <= progress < 100, result is None, error is None.
    - succeeded: progress == 100, result is not None, error is None.
    - failed:    result is None, error is not None.
    """

    job_id: str = Field(pattern=ID_PATTERN)
    project_id: str = Field(pattern=ID_PATTERN)
    job_type: Literal["intake", "render"]
    status: JobStatus
    progress: int = Field(ge=0, le=100)
    result: JobResultLinks | None = None
    error: ErrorDetail | None = None

    @model_validator(mode="after")
    def _validate_status_payload(self) -> JobStatusResponse:
        if self.status == "queued":
            if self.progress != 0:
                raise ValueError("Queued job must report progress=0.")
            if self.result is not None or self.error is not None:
                raise ValueError("Queued job must not contain result or error.")
        elif self.status == "running":
            if self.progress >= 100:
                raise ValueError("Running job must report progress < 100.")
            if self.result is not None or self.error is not None:
                raise ValueError("Running job must not contain result or error.")
        elif self.status == "succeeded":
            if self.progress != 100:
                raise ValueError("Succeeded job must report progress=100.")
            if self.result is None:
                raise ValueError("Succeeded job must include a non-null result payload.")
            if self.error is not None:
                raise ValueError("Succeeded job must not include an error object.")
        elif self.status == "failed":
            if self.error is None:
                raise ValueError("Failed job must include structured error details.")
            if self.result is not None:
                raise ValueError("Failed job must not include a result payload.")
        return self


class ProviderVersionInfo(StrictContractModel):
    """Model/provider provenance entry for Integration Standard #9 manifest."""

    stage: Literal["stt", "diarization", "nlp", "renderer"]
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    licence: str = Field(min_length=1)


class RightsInfo(StrictContractModel):
    """Commercial rights and AI-generated disclosure metadata."""

    commercial_use_verified: bool
    ai_generated_media: bool
    source_media_sha256: str = Field(pattern=SHA256_PATTERN)
    attributions: list[str] = Field(default_factory=list)


class OutputManifest(StrictContractModel):
    """Required JSON output manifest (Integration Standard #9)."""

    manifest_version: Literal["1.0.0"] = "1.0.0"
    project_id: str = Field(pattern=ID_PATTERN)
    job_id: str = Field(pattern=ID_PATTERN)
    timeline_hash: str = Field(pattern=SHA256_PATTERN)
    providers: list[ProviderVersionInfo] = Field(min_length=1)
    settings: dict[str, Any] = Field(default_factory=dict)
    seed: int
    timings_ms: dict[str, int] = Field(default_factory=dict)
    cost_estimate_usd: float = Field(ge=0.0)
    warnings: list[WarningItem] = Field(default_factory=list)
    rights: RightsInfo
