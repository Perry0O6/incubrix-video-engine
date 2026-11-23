"""Data models for M9 YAML Session Runner and Assessment Test Pack."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SourceSpec(BaseModel):
    """Specification for synthetic source media generation."""

    duration_frames: int = 150  # 5 seconds at 30 fps
    fps_num: int = 30
    fps_den: int = 1
    width: int = 128
    height: int = 64
    has_audio: bool = True
    sample_rate: int = 48_000


class SpeakerSpec(BaseModel):
    """Specification for a speaker in an assessment session."""

    speaker_id: str
    display_label: str
    role: Literal["host", "guest", "speaker", "unknown"] = "unknown"


class WordSpec(BaseModel):
    """Specification for a transcript word token."""

    word_id: str
    text: str
    norm_text: str | None = None
    start_frame: int
    end_frame: int
    confidence: float = 0.95
    speaker_id: str | None = None


class TranscriptSpec(BaseModel):
    """Specification for project transcript version 1."""

    version: int = 1
    stt_provider: str = "mock"
    speakers: list[SpeakerSpec] = Field(default_factory=list)
    words: list[WordSpec] = Field(default_factory=list)


class SilenceIntervalSpec(BaseModel):
    """Specification for a silence interval in an analysis snapshot."""

    start_frame: int
    end_frame: int


class SnapshotSpec(BaseModel):
    """Specification for project analysis snapshot."""

    snapshot_id: str = "snap_default_01"
    silence_intervals: list[SilenceIntervalSpec] = Field(default_factory=list)
    filler_word_ids: list[str] = Field(default_factory=list)
    available_bgm_asset_ids: list[str] = Field(default_factory=list)


class StepSpec(BaseModel):
    """Specification for an individual instruction step within a session."""

    instruction: str
    clarification_response: str | None = None
    analysis_snapshot_id: str | None = None
    expected_timeline_hash: str | None = None
    expected_status: str  # e.g. "applied", "needs_clarification", "rejected", "409"
    expected_operations: list[str] = Field(default_factory=list)
    expected_rejection_code: str | None = None
    render: bool = False


class SessionSpec(BaseModel):
    """Specification for a scripted test session."""

    session_id: str
    description: str
    source: SourceSpec = Field(default_factory=SourceSpec)
    transcript: TranscriptSpec | None = None
    snapshot: SnapshotSpec | None = None
    steps: list[StepSpec] = Field(min_length=1)


class StepResult(BaseModel):
    """Recorded result of a single session step (Must-Have #5)."""

    step_index: int
    input_instruction: str
    expected_status: str
    actual_status: str
    operations_applied: list[str] = Field(default_factory=list)
    timeline_hash: str | None = None
    duration_frames: int | None = None
    duration: float | None = None
    render_result: dict[str, Any] | None = None
    rejection_code: str | None = None
    rejection_reason: str | None = None
    clarification_id: str | None = None
    error_message: str | None = None
    pass_status: bool = Field(alias="pass")

    model_config = ConfigDict(populate_by_name=True)


class SessionResult(BaseModel):
    """Recorded execution outcome for an entire session."""

    session_id: str
    description: str
    pass_status: bool = Field(alias="pass")
    steps: list[StepResult] = Field(default_factory=list)
    error: str | None = None

    model_config = ConfigDict(populate_by_name=True)


class RunSummary(BaseModel):
    """High-level summary of the entire test pack run."""

    total_sessions: int
    passed_sessions: int
    failed_sessions: int
    total_steps: int
    duration_seconds: float
    results_path: str


class OverallResults(BaseModel):
    """Root model for results.json."""

    summary: RunSummary
    sessions: list[SessionResult]
