"""API request and response schemas reusing frozen Step 0 and M6 contracts."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal

from pydantic import Field, model_validator

from renderer.manifest import ManifestDigests, OutputArtifactInfo
from shared.canonical import canonical_json_bytes
from shared.contracts import (
    AppError,
    AuditEvent,
    BranchRecord,
    ErrorCode,
    FrameInterval,
    JobStatusResponse,
    OperationRecord,
    OpType,
    RightsInfo,
    SourceMedia,
    TimelineState,
    TimePolicy,
    TranscriptVersion,
    WarningItem,
)
from shared.contracts.immutability import StrictContractModel
from shared.contracts.models import ID_PATTERN, SHA256_PATTERN
from timeline.validation import ValidationContext


class HealthResponse(StrictContractModel):
    """Process liveness response."""

    status: Literal["ok"] = "ok"
    service: str = "incubrix-video-engine"
    environment: str


class ReadinessCheck(StrictContractModel):
    """Single dependency readiness check result."""

    name: str = Field(min_length=1)
    ok: bool
    detail: str = Field(min_length=1)


class ReadinessResponse(StrictContractModel):
    """Application readiness response reporting verified dependency checks."""

    status: Literal["ready", "not_ready"]
    checks: list[ReadinessCheck] = Field(min_length=1)


class CreateProjectRequest(StrictContractModel):
    """Create a new deterministic timeline project/session from `SourceMedia`."""

    project_id: str = Field(pattern=ID_PATTERN)
    source: SourceMedia
    transcript_version: TranscriptVersion | None = None
    time_policy: TimePolicy = "current"


class ProjectSummaryResponse(StrictContractModel):
    """Project/session summary derived directly from canonical `TimelineState`."""

    project_id: str = Field(pattern=ID_PATTERN)
    time_policy: TimePolicy
    source: SourceMedia
    active_transcript_version: int = Field(ge=1)
    active_branch_id: str = Field(pattern=ID_PATTERN)
    event_count: int = Field(ge=0)
    duration_frames: int = Field(ge=0)
    duration_samples: int = Field(ge=0)
    timeline_hash: str = Field(pattern=SHA256_PATTERN)


class SubmitOperationsRequest(StrictContractModel):
    """Submit a batch of canonical timeline edit operations."""

    instruction_text: str = Field(min_length=1, max_length=2000)
    operations: list[OperationRecord] = Field(min_length=1)
    expected_timeline_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    analysis_snapshot_id: str | None = Field(default=None, pattern=ID_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_op_types(cls, data: Any) -> Any:
        if isinstance(data, dict) and "operations" in data and isinstance(data["operations"], list):
            copied_data = dict(data)
            new_ops: list[Any] = []
            for op in data["operations"]:
                if isinstance(op, dict):
                    op_copy = dict(op)
                    if "op_type" in op_copy and isinstance(op_copy["op_type"], str):
                        try:
                            op_copy["op_type"] = OpType(op_copy["op_type"])
                        except ValueError:
                            pass
                    new_ops.append(op_copy)
                else:
                    new_ops.append(op)
            copied_data["operations"] = new_ops
            return copied_data
        return data


class SubmitOperationsResponse(StrictContractModel):
    """Outcome of recording an immutable timeline edit or history command."""

    project_id: str = Field(pattern=ID_PATTERN)
    event_id: str | None = Field(default=None, pattern=ID_PATTERN)
    branch_id: str = Field(pattern=ID_PATTERN)
    before_duration_frames: int = Field(ge=0)
    after_duration_frames: int = Field(ge=0)
    timeline_hash: str = Field(pattern=SHA256_PATTERN)
    warnings: list[WarningItem] = Field(default_factory=list)
    timeline: TimelineState
    analysis_snapshot_id: str | None = Field(default=None, pattern=ID_PATTERN)


class TimelineHistoryResponse(StrictContractModel):
    """Branch-aware append-only history snapshot of a project timeline."""

    project_id: str = Field(pattern=ID_PATTERN)
    active_branch_id: str = Field(pattern=ID_PATTERN)
    branches: dict[str, BranchRecord]
    audit_events: dict[str, AuditEvent]
    timeline_hash: str = Field(pattern=SHA256_PATTERN)


class UndoRedoRequest(StrictContractModel):
    """Undo or redo `steps` events on the active timeline branch."""

    steps: int = Field(default=1, ge=1, le=100)
    expected_timeline_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)


class RestoreEventRequest(StrictContractModel):
    """Restore timeline state to a specific historical `target_event_id`."""

    target_event_id: str = Field(pattern=ID_PATTERN)
    expected_timeline_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)


class RenderConfigPayload(StrictContractModel):
    """Safe API subset of encoding options (never accepts binary paths or shell flags)."""

    video_codec: Literal["libx264"] = "libx264"
    video_crf: int = Field(default=18, ge=0, le=51)
    video_preset: Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium"] = (
        "medium"
    )
    pixel_format: Literal["yuv420p"] = "yuv420p"
    audio_codec: Literal["aac"] = "aac"
    audio_bitrate: Literal["128k", "192k", "256k", "320k"] = "192k"
    audio_channels: Literal[1, 2] = 2
    bleep_amplitude_db: float = Field(default=-12.0, ge=-60.0, le=0.0)
    loop_bgm: bool = True
    deterministic_metadata: bool = True


class SubmitRenderRequest(StrictContractModel):
    """Request to execute a real synchronous M5/M6 render or probe M9 async boundary."""

    job_id: str | None = Field(default=None, pattern=ID_PATTERN)
    execution_mode: Literal["sync", "async"] = "sync"
    source_media_ref: str | None = Field(default=None, min_length=1, max_length=255)
    normalized_source_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    bgm_asset_refs: dict[str, str] = Field(default_factory=dict)
    rights: RightsInfo
    seed: int
    cost_estimate_usd: float = Field(ge=0.0)
    render_config: RenderConfigPayload = Field(default_factory=RenderConfigPayload)


class RenderArtifactMetadataResponse(StrictContractModel):
    """Sanitized rendered artifact metadata without local filesystem paths."""

    project_id: str = Field(pattern=ID_PATTERN)
    job_id: str = Field(pattern=ID_PATTERN)
    timeline_hash: str = Field(pattern=SHA256_PATTERN)
    artifact: OutputArtifactInfo
    digests: ManifestDigests


class RenderSubmissionResponse(StrictContractModel):
    """Response returned when a synchronous M5/M6 render completes."""

    job: JobStatusResponse
    timeline_hash: str = Field(pattern=SHA256_PATTERN)
    render_spec_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    output_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    warnings: list[WarningItem] = Field(default_factory=list)


class CreateAnalysisSnapshotRequest(StrictContractModel):
    """Register immutable analysis evidence snapshot for a project."""

    snapshot_id: str | None = Field(default=None, pattern=ID_PATTERN)
    transcript_version: int | None = Field(default=None, ge=1)
    silence_intervals: list[FrameInterval] | None = None
    filler_word_ids: list[str] | None = None
    filler_word_ids_by_version: dict[str, list[str]] | None = None
    available_bgm_asset_ids: list[str] | None = None


class AnalysisSnapshotResponse(StrictContractModel):
    """Immutable, versioned analysis evidence snapshot response."""

    snapshot_id: str = Field(pattern=ID_PATTERN)
    project_id: str = Field(pattern=ID_PATTERN)
    transcript_version: int | None = Field(default=None, ge=1)
    silence_intervals: list[FrameInterval] | None = None
    filler_word_ids: list[str] | None = None
    filler_word_ids_by_version: dict[str, list[str]] | None = None
    available_bgm_asset_ids: list[str] | None = None
    evidence_hash: str = Field(pattern=SHA256_PATTERN)


AnalysisSnapshot = AnalysisSnapshotResponse


class AnalysisSnapshotListResponse(StrictContractModel):
    """Container response listing all analysis evidence snapshots for a project."""

    project_id: str = Field(pattern=ID_PATTERN)
    snapshots: list[AnalysisSnapshotResponse] = Field(default_factory=list)


def compute_evidence_hash(
    *,
    silence_intervals: Sequence[FrameInterval] | None = None,
    filler_word_ids_by_version: Mapping[Any, Sequence[str]] | None = None,
    available_bgm_asset_ids: Collection[str] | None = None,
) -> str:
    """Compute deterministic canonical SHA-256 digest of analysis evidence components."""
    data: dict[str, Any] = {}
    if silence_intervals is not None:
        data["silence_intervals"] = [
            {"start_frame": iv.start_frame, "end_frame": iv.end_frame}
            for iv in sorted(silence_intervals, key=lambda x: (x.start_frame, x.end_frame))
        ]
    if filler_word_ids_by_version is not None:
        data["filler_word_ids_by_version"] = {
            str(k): sorted(set(v))
            for k, v in sorted(filler_word_ids_by_version.items(), key=lambda x: int(x[0]))
        }
    if available_bgm_asset_ids is not None:
        data["available_bgm_asset_ids"] = sorted(set(available_bgm_asset_ids))
    return hashlib.sha256(canonical_json_bytes(data)).hexdigest()


def operation_requires_evidence(op: OperationRecord) -> bool:
    """Return True if the operation depends on external analysis evidence."""
    if op.op_type in (OpType.REMOVE_SILENCES, OpType.REMOVE_FILLERS, OpType.ADD_BGM_DUCKING):
        return True
    if op.op_type == OpType.CUT_RANGE:
        if isinstance(op.payload, dict):
            return bool(op.payload.get("snap_to_silence", True))
        return bool(getattr(op.payload, "snap_to_silence", True))
    return False


def snapshot_to_validation_context(snapshot: AnalysisSnapshotResponse) -> ValidationContext:
    """Convert an immutable AnalysisSnapshotResponse to timeline ValidationContext."""
    silences = tuple(snapshot.silence_intervals) if snapshot.silence_intervals is not None else None
    bgm = (
        frozenset(snapshot.available_bgm_asset_ids)
        if snapshot.available_bgm_asset_ids is not None
        else None
    )
    fillers_by_v: dict[int, frozenset[str]] | None = None
    if snapshot.filler_word_ids_by_version is not None:
        fillers_by_v = {
            int(v): frozenset(ids) for v, ids in snapshot.filler_word_ids_by_version.items()
        }
    elif snapshot.filler_word_ids is not None:
        tv = snapshot.transcript_version or 1
        fillers_by_v = {tv: frozenset(snapshot.filler_word_ids)}

    return ValidationContext(
        silence_intervals=silences,
        available_bgm_asset_ids=bgm,
        filler_word_ids_by_version=fillers_by_v,
    )


def verify_snapshot_integrity(snapshot: AnalysisSnapshotResponse) -> None:
    """Verify that an analysis snapshot matches its canonical evidence_hash."""
    expected = compute_evidence_hash(
        silence_intervals=snapshot.silence_intervals,
        filler_word_ids_by_version=snapshot.filler_word_ids_by_version,
        available_bgm_asset_ids=snapshot.available_bgm_asset_ids,
    )
    if snapshot.evidence_hash != expected:
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Analysis evidence snapshot integrity check failed: hash mismatch.",
            http_status=500,
            details={"snapshot_id": snapshot.snapshot_id, "reason": "corrupt_evidence_hash"},
        )


class MediaIntakeResponse(StrictContractModel):
    """Path-free response returned after successful or recovered media intake."""

    project: ProjectSummaryResponse
    media_id: str = Field(pattern=ID_PATTERN)
    original_sha256: str = Field(pattern=SHA256_PATTERN)
    normalized_source_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    was_vfr: bool
    status: Literal["staged", "ready", "failed"]
    recovered: bool = False


class TranscribeMediaRequest(StrictContractModel):
    """Request to transcribe registered project media and persist TranscriptVersion 1."""

    media_id: str = Field(pattern=ID_PATTERN)
    language: str | None = Field(default=None, min_length=2, max_length=16)
    execution_mode: Literal["sync", "async"] = "sync"
    expected_timeline_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)


class TranscriptResponse(StrictContractModel):
    """Path-free response returned after initial TranscriptVersion 1 persistence."""

    project_id: str = Field(pattern=ID_PATTERN)
    media_id: str = Field(pattern=ID_PATTERN)
    transcript_version: int = Field(ge=1)
    timeline_hash: str = Field(pattern=SHA256_PATTERN)
    provider_name: str = Field(min_length=1)
    provider_mode: Literal["real", "mock"]
    model_name: str = Field(min_length=1)
    language: str | None = None
    word_count: int = Field(ge=1)
    transcript: TranscriptVersion


class ExecuteInstructionRequest(StrictContractModel):
    """Natural-language video editing instruction request for M8.2."""

    instruction_text: str = Field(min_length=1, max_length=2000)
    expected_timeline_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    analysis_snapshot_id: str | None = Field(default=None, pattern=ID_PATTERN)
    clarification_id: str | None = Field(default=None, pattern=ID_PATTERN)
    clarification_response: str | None = Field(default=None, min_length=1, max_length=2000)

    @model_validator(mode="before")
    @classmethod
    def _coerce_instruction(cls, data: Any) -> Any:
        if isinstance(data, dict) and "instruction" in data and "instruction_text" not in data:
            copied = dict(data)
            copied["instruction_text"] = copied.pop("instruction")
            return copied
        return data
