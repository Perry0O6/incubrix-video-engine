"""Core canonical domain models for the deterministic timeline engine.

Standardised internal units:
- Video positions & ranges: half-open integer frame indices [start_frame, end_frame).
- Audio positions & ranges: half-open integer sample indices [start_sample, end_sample).
- Rates & speeds: exact reduced rational numbers PositiveRational(num, den).
- Content identity: stable transcript word_ids and deterministic segment_instance_ids.
- Milliseconds appear ONLY in TimeRangeMsInput at the API/NLP ingress boundary.

Boundary note:
Validating AudioSegmentTransform enforces metadata invariants (half-open intervals,
exact atempo-stage rational products, and cumulative rational frame/sample rounding
bounds). The actual cumulative sample-trim/pad DSP alignment algorithm belongs in
the Media Processing Engine (Agent 2).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from enum import StrEnum
from fractions import Fraction
from typing import Any, Literal

from pydantic import Field, model_validator

from shared.contracts.immutability import StrictContractModel

ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}$"
_ID_RE = re.compile(ID_PATTERN)
SHA256_PATTERN = r"^[a-f0-9]{64}$"

TimePolicy = Literal["current", "original"]
EventKind = Literal["EDIT", "COMPENSATE_EVENT", "REVOKE_COMPENSATION"]
OccurrenceScope = Literal["ALL_OCCURRENCES", "SPECIFIC_INSTANCE"]
AnchorStatus = Literal["BOUND", "PARTIAL", "HIDDEN_BY_CUT", "ORPHANED_BY_TRANSCRIPT"]
WordMigrationOutcome = Literal["PRESERVED", "SPLIT", "MERGED", "DELETED"]
WordCorrectionKind = Literal[
    "UNCHANGED",
    "REPLACED_TEXT",
    "SPLIT",
    "MERGED",
    "DELETED",
    "INSERTED",
]


class OpType(StrEnum):
    """Canonical enum of all 17 supported typed operations."""

    CUT_RANGE = "CUT_RANGE"
    KEEP_ONLY_RANGE = "KEEP_ONLY_RANGE"
    REORDER_SEGMENTS = "REORDER_SEGMENTS"
    DUPLICATE_SEGMENT = "DUPLICATE_SEGMENT"
    SET_SPEED = "SET_SPEED"
    MUTE_WORDS = "MUTE_WORDS"
    BLEEP_WORDS = "BLEEP_WORDS"
    ADD_CAPTION = "ADD_CAPTION"
    UPDATE_CAPTION = "UPDATE_CAPTION"
    AUTO_CAPTION = "AUTO_CAPTION"
    REMOVE_FILLERS = "REMOVE_FILLERS"
    REMOVE_SILENCES = "REMOVE_SILENCES"
    ADD_BGM_DUCKING = "ADD_BGM_DUCKING"
    UNDO = "UNDO"
    REDO = "REDO"
    COMPENSATE_EVENT = "COMPENSATE_EVENT"
    REVOKE_COMPENSATION = "REVOKE_COMPENSATION"


_OPERATION_PAYLOAD_VALIDATOR: Callable[[OpType, dict[str, Any]], None] | None = None


def register_operation_payload_validator(
    validator: Callable[[OpType, dict[str, Any]], None],
) -> None:
    """Register canonical operation payload validator (bound by operations.py at import)."""
    global _OPERATION_PAYLOAD_VALIDATOR
    _OPERATION_PAYLOAD_VALIDATOR = validator


def _validate_id_list(ids: list[str], field_name: str) -> None:
    """Ensure every ID in a list is non-empty, matches ID_PATTERN, and is unique."""
    seen: set[str] = set()
    for item in ids:
        if not item or not _ID_RE.match(item):
            raise ValueError(f"{field_name} contains invalid identifier: {item!r}.")
        if item in seen:
            raise ValueError(f"{field_name} contains duplicate identifier: {item!r}.")
        seen.add(item)


class PositiveRational(StrictContractModel):
    """Reduced positive rational number num / den (gcd(num, den) == 1)."""

    num: int = Field(gt=0)
    den: int = Field(gt=0)

    @model_validator(mode="after")
    def _must_be_reduced(self) -> PositiveRational:
        if math.gcd(self.num, self.den) != 1:
            raise ValueError(f"Rational {self.num}/{self.den} must be in lowest terms (gcd == 1).")
        return self

    def as_fraction(self) -> Fraction:
        return Fraction(self.num, self.den)


class FrameInterval(StrictContractModel):
    """Half-open integer video frame interval [start_frame, end_frame)."""

    start_frame: int = Field(ge=0)
    end_frame: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_half_open(self) -> FrameInterval:
        if self.start_frame >= self.end_frame:
            raise ValueError(
                f"Half-open FrameInterval requires start_frame < end_frame, "
                f"got [{self.start_frame}, {self.end_frame})."
            )
        return self

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame


class SampleInterval(StrictContractModel):
    """Half-open integer audio sample interval [start_sample, end_sample)."""

    start_sample: int = Field(ge=0)
    end_sample: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_half_open(self) -> SampleInterval:
        if self.start_sample >= self.end_sample:
            raise ValueError(
                f"Half-open SampleInterval requires start_sample < end_sample, "
                f"got [{self.start_sample}, {self.end_sample})."
            )
        return self

    @property
    def sample_count(self) -> int:
        return self.end_sample - self.start_sample


class TimeRangeMsInput(StrictContractModel):
    """API/NLP ingress-only half-open millisecond range [start_ms, end_ms)."""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_half_open(self) -> TimeRangeMsInput:
        if self.start_ms >= self.end_ms:
            raise ValueError(
                f"Half-open TimeRangeMsInput requires start_ms < end_ms, "
                f"got [{self.start_ms}, {self.end_ms})."
            )
        return self


class SourceMedia(StrictContractModel):
    """Immutable metadata of the untouched original uploaded media."""

    media_id: str = Field(pattern=ID_PATTERN)
    sha256: str = Field(pattern=SHA256_PATTERN)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: PositiveRational
    duration_frames: int = Field(gt=0)
    sample_rate: int = Field(gt=0, default=48000)
    duration_samples: int = Field(ge=0)
    has_audio: bool
    was_vfr: bool

    @model_validator(mode="after")
    def _validate_audio_samples(self) -> SourceMedia:
        if self.has_audio and self.duration_samples <= 0:
            raise ValueError("duration_samples must be > 0 when has_audio is True.")
        if not self.has_audio and self.duration_samples != 0:
            raise ValueError("duration_samples must be 0 when has_audio is False.")
        return self


class SpeakerInfo(StrictContractModel):
    """Speaker metadata discovered during diarization."""

    speaker_id: str = Field(pattern=ID_PATTERN)
    display_label: str = Field(min_length=1)
    role: Literal["host", "guest", "speaker", "unknown"] = "unknown"


class WordToken(StrictContractModel):
    """Immutable transcript word anchored to source frames and audio samples."""

    word_id: str = Field(pattern=ID_PATTERN)
    text: str = Field(min_length=1)
    norm_text: str = Field(min_length=1)
    src_frames: FrameInterval
    src_samples: SampleInterval | None = None
    speaker_id: str | None = Field(default=None, pattern=ID_PATTERN)
    confidence: float = Field(ge=0.0, le=1.0)
    is_filler_candidate: bool = False
    silence_before_frames: int = Field(ge=0, default=0)
    silence_after_frames: int = Field(ge=0, default=0)


class WordCorrectionEntry(StrictContractModel):
    """Explicit lineage mapping entry for a single transcript correction."""

    kind: WordCorrectionKind
    source_word_ids: list[str] = Field(default_factory=list)
    target_word_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_cardinality_and_ids(self) -> WordCorrectionEntry:
        _validate_id_list(self.source_word_ids, "source_word_ids")
        _validate_id_list(self.target_word_ids, "target_word_ids")

        src_n = len(self.source_word_ids)
        tgt_n = len(self.target_word_ids)
        if self.kind in ("UNCHANGED", "REPLACED_TEXT"):
            if src_n != 1 or tgt_n != 1 or self.source_word_ids[0] != self.target_word_ids[0]:
                raise ValueError(
                    f"{self.kind} requires exactly 1 matching source and target word_id."
                )
        elif self.kind == "SPLIT":
            if src_n != 1 or tgt_n < 2:
                raise ValueError("SPLIT requires 1 source_word_id and >= 2 target_word_ids.")
        elif self.kind == "MERGED":
            if src_n < 2 or tgt_n != 1:
                raise ValueError("MERGED requires >= 2 source_word_ids and 1 target_word_id.")
        elif self.kind == "DELETED":
            if src_n != 1 or tgt_n != 0:
                raise ValueError("DELETED requires 1 source_word_id and 0 target_word_ids.")
        elif self.kind == "INSERTED" and (src_n != 0 or tgt_n != 1):
            raise ValueError("INSERTED requires 0 source_word_ids and 1 target_word_id.")
        return self


class TranscriptVersion(StrictContractModel):
    """Immutable versioned transcript with explicit correction entries."""

    version: int = Field(ge=1)
    parent_version: int | None = Field(default=None, ge=1)
    stt_provider: str = Field(min_length=1)
    words: list[WordToken] = Field(default_factory=list)
    speakers: list[SpeakerInfo] = Field(default_factory=list)
    correction_entries: list[WordCorrectionEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_version_invariants(self) -> TranscriptVersion:
        word_ids = [w.word_id for w in self.words]
        if len(word_ids) != len(set(word_ids)):
            raise ValueError("Duplicate word_id detected within TranscriptVersion.words.")
        word_id_set = set(word_ids)

        if self.version == 1:
            if self.parent_version is not None:
                raise ValueError("Version 1 transcript must have parent_version=None.")
            if self.correction_entries:
                raise ValueError("Version 1 transcript must have empty correction_entries.")
            return self

        if self.parent_version != self.version - 1:
            raise ValueError(
                f"TranscriptVersion {self.version} must reference parent_version={self.version - 1}."
            )
        if not self.correction_entries:
            raise ValueError(
                "TranscriptVersion > 1 must include explicit correction_entries (no implicit fallback)."
            )

        mapped_targets: list[str] = []
        for entry in self.correction_entries:
            mapped_targets.extend(entry.target_word_ids)
        if len(mapped_targets) != len(set(mapped_targets)):
            raise ValueError("Duplicate target_word_id across correction_entries.")
        if set(mapped_targets) != word_id_set:
            raise ValueError(
                "Target word_ids in correction_entries must exactly match TranscriptVersion.words."
            )
        return self


class OccurrenceSlice(StrictContractModel):
    """Identifies an exact half-open source frame range on a specific segment occurrence."""

    segment_instance_id: str = Field(pattern=ID_PATTERN)
    src_frames: FrameInterval


class ContentAnchor(StrictContractModel):
    """Content-based anchor with complete per-original-word lineage and migration status."""

    anchor_id: str = Field(pattern=ID_PATTERN)
    transcript_version: int = Field(ge=1)
    word_ids: list[str] = Field(default_factory=list)
    original_word_outcomes: dict[str, WordMigrationOutcome] = Field(default_factory=dict)
    original_word_lineage: dict[str, list[str]] = Field(default_factory=dict)
    occurrence_scope: OccurrenceScope = "ALL_OCCURRENCES"
    target_segment_instance_id: str | None = Field(default=None, pattern=ID_PATTERN)
    fallback_src_frames: FrameInterval
    status: AnchorStatus = "BOUND"

    @model_validator(mode="after")
    def _validate_anchor_lineage(self) -> ContentAnchor:
        if self.occurrence_scope == "SPECIFIC_INSTANCE" and self.target_segment_instance_id is None:
            raise ValueError(
                "target_segment_instance_id is required when occurrence_scope='SPECIFIC_INSTANCE'."
            )
        if (
            self.occurrence_scope == "ALL_OCCURRENCES"
            and self.target_segment_instance_id is not None
        ):
            raise ValueError(
                "target_segment_instance_id must be None when occurrence_scope='ALL_OCCURRENCES'."
            )

        _validate_id_list(self.word_ids, "word_ids")

        orig_outcome_keys = list(self.original_word_outcomes.keys())
        orig_lineage_keys = list(self.original_word_lineage.keys())
        _validate_id_list(orig_outcome_keys, "original_word_outcomes keys")
        _validate_id_list(orig_lineage_keys, "original_word_lineage keys")

        if set(orig_outcome_keys) != set(orig_lineage_keys):
            raise ValueError(
                "original_word_outcomes and original_word_lineage must have identical original word_id keys."
            )

        if not self.original_word_outcomes:
            if self.word_ids:
                raise ValueError(
                    "word_ids must be empty when original_word_outcomes is empty (source-range fallback)."
                )
            if self.status in ("PARTIAL", "ORPHANED_BY_TRANSCRIPT"):
                raise ValueError(
                    f"status={self.status!r} requires non-empty original_word_outcomes."
                )
            return self

        derived_targets: list[str] = []
        for orig_id, outcome in self.original_word_outcomes.items():
            targets = self.original_word_lineage[orig_id]
            _validate_id_list(targets, f"original_word_lineage[{orig_id!r}]")
            if outcome == "DELETED":
                if len(targets) != 0:
                    raise ValueError(f"DELETED word {orig_id!r} must map to [].")
            elif outcome == "PRESERVED":
                if targets != [orig_id]:
                    raise ValueError(
                        f"PRESERVED word {orig_id!r} must map to [{orig_id!r}], got {targets!r}."
                    )
            elif outcome == "SPLIT":
                if len(targets) < 2:
                    raise ValueError(f"SPLIT word {orig_id!r} must map to >= 2 target word_ids.")
            elif outcome == "MERGED" and len(targets) != 1:
                raise ValueError(f"MERGED word {orig_id!r} must map to exactly 1 target word_id.")
            for tid in targets:
                if tid not in derived_targets:
                    derived_targets.append(tid)

        if set(self.word_ids) != set(derived_targets):
            raise ValueError(
                f"word_ids ({self.word_ids}) must match surviving targets derived from "
                f"original_word_lineage ({derived_targets})."
            )

        deleted_count = sum(1 for o in self.original_word_outcomes.values() if o == "DELETED")
        total_orig = len(self.original_word_outcomes)

        if deleted_count == total_orig:
            if self.status != "ORPHANED_BY_TRANSCRIPT":
                raise ValueError(
                    "When all original words are DELETED, status MUST be 'ORPHANED_BY_TRANSCRIPT'."
                )
        elif deleted_count > 0:
            if self.status not in ("PARTIAL", "HIDDEN_BY_CUT"):
                raise ValueError(
                    "When some original words are DELETED and >=1 survives, status must be "
                    "'PARTIAL' or 'HIDDEN_BY_CUT'."
                )
        else:
            if self.status not in ("BOUND", "HIDDEN_BY_CUT"):
                raise ValueError(
                    "When zero original words are DELETED, status must be 'BOUND' or 'HIDDEN_BY_CUT'."
                )
        return self


class AudioSegmentTransform(StrictContractModel):
    """Exact audio source extraction and speed-transformation contract per projected segment."""

    sample_rate: int = Field(gt=0, default=48000)
    fps: PositiveRational
    src_samples: SampleInterval
    pres_samples: SampleInterval
    output_samples: int = Field(gt=0)
    speed: PositiveRational
    atempo_stages: list[PositiveRational] = Field(min_length=1)
    alignment_policy: Literal["CUMULATIVE_RATIONAL_SAMPLE_TRIM_APAD"] = (
        "CUMULATIVE_RATIONAL_SAMPLE_TRIM_APAD"
    )

    @model_validator(mode="after")
    def _validate_audio_transform(self) -> AudioSegmentTransform:
        if self.output_samples != self.pres_samples.sample_count:
            raise ValueError(
                f"output_samples ({self.output_samples}) must equal "
                f"pres_samples.sample_count ({self.pres_samples.sample_count})."
            )
        product = Fraction(1, 1)
        for stage in self.atempo_stages:
            frac = stage.as_fraction()
            if frac < Fraction(1, 2) or frac > Fraction(2, 1):
                raise ValueError(
                    f"Each atempo stage must be in [1/2, 2/1], got {stage.num}/{stage.den}."
                )
            product *= frac
        spd = self.speed.as_fraction()
        if product != spd:
            raise ValueError(
                f"Product of atempo_stages ({product}) must equal segment speed ({spd})."
            )

        expected_rational = Fraction(self.src_samples.sample_count * self.speed.den, self.speed.num)
        delta = abs(Fraction(self.output_samples, 1) - expected_rational)
        if spd == Fraction(1, 1):
            max_delta = Fraction(1, 1)
        else:
            max_delta = Fraction(self.sample_rate * self.fps.den, self.fps.num) + Fraction(1, 1)

        if delta > max_delta:
            raise ValueError(
                f"output_samples ({self.output_samples}) deviates from ideal rational "
                f"{expected_rational} by {delta} > allowed tolerance {max_delta}."
            )
        return self


class ProjectedSegment(StrictContractModel):
    """A single projected video/audio segment occurrence on the presentation timeline."""

    segment_instance_id: str = Field(pattern=ID_PATTERN)
    lineage_root_id: str = Field(pattern=ID_PATTERN)
    src_frames: FrameInterval
    pres_frames: FrameInterval
    output_frames: int = Field(gt=0)
    speed: PositiveRational
    audio_transform: AudioSegmentTransform | None = None
    word_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_segment(self) -> ProjectedSegment:
        _validate_id_list(self.word_ids, "ProjectedSegment.word_ids")
        if self.output_frames != self.pres_frames.frame_count:
            raise ValueError(
                f"output_frames ({self.output_frames}) must equal "
                f"pres_frames.frame_count ({self.pres_frames.frame_count})."
            )
        spd = self.speed.as_fraction()
        if spd < Fraction(1, 4) or spd > Fraction(4, 1):
            raise ValueError(f"Segment speed must be in [1/4, 4/1], got {spd}.")
        if spd == Fraction(1, 1) and self.output_frames != self.src_frames.frame_count:
            raise ValueError(
                f"At speed 1:1, output_frames ({self.output_frames}) must equal "
                f"src_frames.frame_count ({self.src_frames.frame_count})."
            )
        if self.audio_transform is not None and self.audio_transform.speed != self.speed:
            raise ValueError("audio_transform.speed must match ProjectedSegment.speed.")
        return self


class CaptionStyle(StrictContractModel):
    """Styling attributes for rendered captions/overlays."""

    font_family: str = Field(min_length=1, default="DejaVu Sans")
    font_size: int = Field(ge=12, le=120, default=42)
    color_hex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$", default="#FFFFFF")
    bg_color_hex: str | None = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")
    position: Literal["bottom", "top", "center"] = "bottom"


class ProjectedCaptionCue(StrictContractModel):
    """A concrete rendered presentation instance of a CaptionItem."""

    segment_instance_id: str = Field(pattern=ID_PATTERN)
    pres_frames: FrameInterval
    word_ids: list[str] = Field(default_factory=list)


class CaptionItem(StrictContractModel):
    """Content-anchored caption/overlay with projected presentation cue instances."""

    caption_id: str = Field(pattern=ID_PATTERN)
    text: str = Field(min_length=1)
    anchor: ContentAnchor
    style: CaptionStyle = Field(default_factory=CaptionStyle)
    min_duration_frames: int = Field(ge=1)
    projected_cues: list[ProjectedCaptionCue] = Field(default_factory=list)


class AudioEffectItem(StrictContractModel):
    """Content-anchored mute or bleep audio effect."""

    effect_id: str = Field(pattern=ID_PATTERN)
    effect_kind: Literal["MUTE", "BLEEP"]
    anchor: ContentAnchor
    freq_hz: int | None = Field(default=None, ge=200, le=4000)
    projected_sample_ranges: list[SampleInterval] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_freq(self) -> AudioEffectItem:
        if self.effect_kind == "BLEEP" and self.freq_hz is None:
            raise ValueError("freq_hz is required for BLEEP audio effects.")
        if self.effect_kind == "MUTE" and self.freq_hz is not None:
            raise ValueError("freq_hz must be None for MUTE audio effects.")
        return self


class MusicTrackItem(StrictContractModel):
    """Background music track with automatic speech-ducking parameters."""

    track_id: str = Field(pattern=ID_PATTERN)
    bgm_asset_id: str = Field(pattern=ID_PATTERN)
    volume_db: float = Field(ge=-60.0, le=0.0)
    duck_db: float = Field(ge=-60.0, le=0.0)
    attack_samples: int = Field(ge=0)
    release_samples: int = Field(ge=0)


class TimelineProjection(StrictContractModel):
    """Deterministic materialized projection derived purely from active events."""

    duration_frames: int = Field(ge=0)
    duration_samples: int = Field(ge=0)
    segments: list[ProjectedSegment] = Field(default_factory=list)
    captions: list[CaptionItem] = Field(default_factory=list)
    audio_effects: list[AudioEffectItem] = Field(default_factory=list)
    music_tracks: list[MusicTrackItem] = Field(default_factory=list)


class OperationRecord(StrictContractModel):
    """Immutable persisted operation inside an AuditEvent.

    Strictly validates both `op_type` (must be one of the 17 canonical OpType
    values) and `payload` (must conform to the corresponding CanonicalOperation
    schema).
    """

    op_id: str = Field(pattern=ID_PATTERN)
    op_type: OpType
    depends_on_op_ids: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_canonical_operation(self) -> OperationRecord:
        _validate_id_list(self.depends_on_op_ids, "depends_on_op_ids")
        if _OPERATION_PAYLOAD_VALIDATOR is None:
            raise RuntimeError(
                "Canonical operation payload validator not registered; "
                "import shared.contracts.operations before instantiating OperationRecord."
            )
        _OPERATION_PAYLOAD_VALIDATOR(self.op_type, self.payload)
        return self


class CompensateEventRecord(StrictContractModel):
    """Payload of a canonical COMPENSATE_EVENT audit record."""

    compensation_id: str = Field(pattern=ID_PATTERN)
    target_event_id: str = Field(pattern=ID_PATTERN)
    target_op_ids: list[str] | None = None
    mode: Literal["SUPPRESS", "REINSTATE"]
    cascade_policy: Literal["WARN_AND_SKIP_DEPENDENTS", "REJECT_IF_DEPENDENTS"] = (
        "WARN_AND_SKIP_DEPENDENTS"
    )

    @model_validator(mode="after")
    def _validate_target_ops(self) -> CompensateEventRecord:
        if self.target_op_ids is not None:
            if not self.target_op_ids:
                raise ValueError("target_op_ids must be None or a non-empty list.")
            _validate_id_list(self.target_op_ids, "target_op_ids")
        return self


class RevokeCompensationRecord(StrictContractModel):
    """Payload of a canonical REVOKE_COMPENSATION audit record."""

    compensation_id: str = Field(pattern=ID_PATTERN)
    target_compensation_id: str = Field(pattern=ID_PATTERN)

    @model_validator(mode="after")
    def _validate_not_self(self) -> RevokeCompensationRecord:
        if self.compensation_id == self.target_compensation_id:
            raise ValueError("REVOKE_COMPENSATION cannot target its own compensation_id.")
        return self


class AuditEvent(StrictContractModel):
    """Immutable append-only event record in the timeline audit log."""

    event_id: str = Field(pattern=ID_PATTERN)
    parent_event_id: str | None = Field(default=None, pattern=ID_PATTERN)
    branch_id: str = Field(pattern=ID_PATTERN)
    event_kind: EventKind
    instruction_text: str = Field(min_length=1)
    operations: list[OperationRecord] = Field(default_factory=list)
    compensation: CompensateEventRecord | None = None
    revocation: RevokeCompensationRecord | None = None

    @model_validator(mode="after")
    def _validate_event_kind_payload(self) -> AuditEvent:
        if self.parent_event_id == self.event_id:
            raise ValueError("AuditEvent.parent_event_id cannot reference itself.")
        if self.event_kind == "EDIT":
            if not self.operations or self.compensation is not None or self.revocation is not None:
                raise ValueError(
                    "EDIT event must have non-empty operations and no compensation/revocation."
                )
            _validate_id_list([op.op_id for op in self.operations], "operations.op_id")
        elif self.event_kind == "COMPENSATE_EVENT":
            if self.operations or self.compensation is None or self.revocation is not None:
                raise ValueError(
                    "COMPENSATE_EVENT must have compensation populated and no operations/revocation."
                )
            if self.compensation.target_event_id == self.event_id:
                raise ValueError("COMPENSATE_EVENT cannot target its own event_id.")
        elif self.event_kind == "REVOKE_COMPENSATION" and (
            self.operations or self.compensation is not None or self.revocation is None
        ):
            raise ValueError(
                "REVOKE_COMPENSATION must have revocation populated and no operations/compensation."
            )
        return self


class BranchRecord(StrictContractModel):
    """Linear event lineage and undo/redo cursor for a history branch."""

    branch_id: str = Field(pattern=ID_PATTERN)
    event_ids: list[str] = Field(default_factory=list)
    cursor: int = Field(ge=-1)

    @model_validator(mode="after")
    def _validate_cursor_and_ids(self) -> BranchRecord:
        _validate_id_list(self.event_ids, "BranchRecord.event_ids")
        if self.cursor >= len(self.event_ids):
            raise ValueError(
                f"Branch cursor ({self.cursor}) cannot exceed len(event_ids) - 1 "
                f"({len(self.event_ids) - 1})."
            )
        return self

    @property
    def redo_available(self) -> bool:
        return self.cursor < len(self.event_ids) - 1


class HistoryStore(StrictContractModel):
    """Append-only audit log and branch-aware history DAG.

    Branch ownership & shared-ancestor inheritance rules:
    1. `AuditEvent.branch_id` identifies the originating branch that minted the event;
       every event MUST appear in `branches[ev.branch_id].event_ids` (no unreachable events).
    2. Shared ancestor inheritance: a forked branch `br_B` may contain an event owned by
       `br_A` ONLY when `br_B.event_ids[:idx + 1] == br_A.event_ids[:idx + 1]` (exact
       shared ancestor prefix).
    3. Parent pointers form an acyclic tree (zero cycles), and every branch's `event_ids`
       forms a contiguous root-to-head parent chain (`idx == 0 -> parent is None`,
       `idx > 0 -> parent == event_ids[idx - 1]`).
    4. Every `COMPENSATE_EVENT` / `REVOKE_COMPENSATION` target must exist strictly earlier
       in the event's own ancestor chain.
    """

    audit_events: dict[str, AuditEvent] = Field(default_factory=dict)
    branches: dict[str, BranchRecord] = Field(min_length=1)
    active_branch_id: str = Field(pattern=ID_PATTERN)

    @model_validator(mode="after")
    def _validate_graph_consistency(self) -> HistoryStore:
        if self.active_branch_id not in self.branches:
            raise ValueError(f"active_branch_id '{self.active_branch_id}' not found in branches.")

        # 1. Verify branch dict keys and event references
        for bid, branch in self.branches.items():
            if branch.branch_id != bid:
                raise ValueError(
                    f"Branch key '{bid}' does not match branch.branch_id '{branch.branch_id}'."
                )
            for eid in branch.event_ids:
                if eid not in self.audit_events:
                    raise ValueError(f"Branch '{bid}' references missing event_id '{eid}'.")

        # 2. Verify audit_events keys, originating branch membership, unique op/comp IDs
        seen_op_ids: set[str] = set()
        comp_id_to_event: dict[str, str] = {}
        rev_id_to_event: dict[str, str] = {}
        for ekey, ev in self.audit_events.items():
            if ev.event_id != ekey:
                raise ValueError(
                    f"audit_events key '{ekey}' does not match event.event_id '{ev.event_id}'."
                )
            if ev.branch_id not in self.branches:
                raise ValueError(
                    f"AuditEvent '{ekey}' references unknown branch_id '{ev.branch_id}'."
                )
            if ekey not in self.branches[ev.branch_id].event_ids:
                raise ValueError(
                    f"AuditEvent '{ekey}' declares originating branch_id='{ev.branch_id}', "
                    f"but is absent from branches['{ev.branch_id}'].event_ids."
                )
            if ev.parent_event_id is not None and ev.parent_event_id not in self.audit_events:
                raise ValueError(
                    f"AuditEvent '{ekey}' references missing parent_event_id '{ev.parent_event_id}'."
                )
            for op in ev.operations:
                if op.op_id in seen_op_ids:
                    raise ValueError(f"Duplicate op_id '{op.op_id}' across audit_events.")
                seen_op_ids.add(op.op_id)
            if ev.compensation is not None:
                cid = ev.compensation.compensation_id
                if cid in comp_id_to_event or cid in rev_id_to_event:
                    raise ValueError(f"Duplicate compensation_id '{cid}' across audit_events.")
                comp_id_to_event[cid] = ekey
            if ev.revocation is not None:
                cid = ev.revocation.compensation_id
                if cid in comp_id_to_event or cid in rev_id_to_event:
                    raise ValueError(f"Duplicate compensation_id '{cid}' across audit_events.")
                rev_id_to_event[cid] = ekey

        # 3. Detect cycles in parent_event_id chain and compute ancestors per event
        ancestors_by_event: dict[str, set[str]] = {}
        for eid in self.audit_events:
            visited: set[str] = set()
            curr: str | None = self.audit_events[eid].parent_event_id
            while curr is not None:
                if curr == eid or curr in visited:
                    raise ValueError(f"Cycle detected in parent_event_id chain involving '{eid}'.")
                visited.add(curr)
                curr = self.audit_events[curr].parent_event_id
            ancestors_by_event[eid] = visited

        # 4. Verify compensation/revocation targets exist strictly earlier in ancestor chain
        for ekey, ev in self.audit_events.items():
            ancestors = ancestors_by_event[ekey]
            if ev.compensation is not None:
                target_eid = ev.compensation.target_event_id
                if target_eid not in self.audit_events:
                    raise ValueError(
                        f"COMPENSATE_EVENT '{ekey}' targets missing event_id '{target_eid}'."
                    )
                if target_eid not in ancestors:
                    raise ValueError(
                        f"COMPENSATE_EVENT '{ekey}' target_event_id '{target_eid}' is not an ancestor."
                    )
            if ev.revocation is not None:
                target_cid = ev.revocation.target_compensation_id
                if target_cid in rev_id_to_event:
                    raise ValueError(
                        f"REVOKE_COMPENSATION '{ekey}' targets revocation '{target_cid}'; "
                        f"must target an earlier COMPENSATE_EVENT."
                    )
                if target_cid not in comp_id_to_event:
                    raise ValueError(
                        f"REVOKE_COMPENSATION '{ekey}' targets missing "
                        f"compensation_id '{target_cid}'."
                    )
                target_comp_eid = comp_id_to_event[target_cid]
                if target_comp_eid not in ancestors:
                    raise ValueError(
                        f"REVOKE_COMPENSATION '{ekey}' target '{target_cid}' "
                        f"(event '{target_comp_eid}') is not an ancestor."
                    )

        # 5. Verify branch parent chains and shared-ancestor prefix invariant
        for bid, branch in self.branches.items():
            for idx, eid in enumerate(branch.event_ids):
                ev = self.audit_events[eid]
                expected_parent = None if idx == 0 else branch.event_ids[idx - 1]
                if ev.parent_event_id != expected_parent:
                    raise ValueError(
                        f"Branch '{bid}' lineage mismatch at index {idx} ('{eid}'): "
                        f"expected parent_event_id={expected_parent!r}, got {ev.parent_event_id!r}."
                    )
                if ev.branch_id != bid:
                    owner_branch = self.branches[ev.branch_id]
                    if idx >= len(owner_branch.event_ids) or list(
                        branch.event_ids[: idx + 1]
                    ) != list(owner_branch.event_ids[: idx + 1]):
                        raise ValueError(
                            f"Branch '{bid}' includes event '{eid}' owned by '{ev.branch_id}' "
                            f"without sharing an identical ancestor prefix."
                        )
        return self


class TimelineState(StrictContractModel):
    """Canonical top-level timeline document validated by schemas/timeline.schema.json."""

    schema_version: Literal["1.1.0"] = "1.1.0"
    project_id: str = Field(pattern=ID_PATTERN)
    time_policy: TimePolicy = "current"
    source: SourceMedia
    transcript_versions: list[TranscriptVersion] = Field(min_length=1)
    active_transcript_version: int = Field(ge=1)
    history: HistoryStore
    projection: TimelineProjection
    timeline_hash: str = Field(pattern=SHA256_PATTERN)

    @model_validator(mode="after")
    def _validate_cross_document_invariants(self) -> TimelineState:
        versions_by_num = {tv.version: tv for tv in self.transcript_versions}
        if len(versions_by_num) != len(self.transcript_versions):
            raise ValueError("Duplicate transcript version numbers found.")
        expected = list(range(1, len(self.transcript_versions) + 1))
        if sorted(versions_by_num.keys()) != expected:
            raise ValueError(
                f"Transcript versions must be contiguous 1..N, got {sorted(versions_by_num)}."
            )
        if self.active_transcript_version not in versions_by_num:
            raise ValueError(
                f"active_transcript_version {self.active_transcript_version} not in transcript_versions."
            )

        for v_num in range(2, len(self.transcript_versions) + 1):
            parent_ids = {w.word_id for w in versions_by_num[v_num - 1].words}
            curr = versions_by_num[v_num]
            covered_sources: list[str] = []
            for entry in curr.correction_entries:
                covered_sources.extend(entry.source_word_ids)
            if len(covered_sources) != len(set(covered_sources)):
                raise ValueError(
                    f"TranscriptVersion {v_num} references a parent word_id more than once."
                )
            missing = parent_ids - set(covered_sources)
            extra = set(covered_sources) - parent_ids
            if missing or extra:
                raise ValueError(
                    f"TranscriptVersion {v_num} correction_entries must cover every parent word_id "
                    f"explicitly. Missing={sorted(missing)}, unknown={sorted(extra)}."
                )

        for tv in self.transcript_versions:
            for word in tv.words:
                if word.src_frames.end_frame > self.source.duration_frames:
                    raise ValueError(
                        f"Word '{word.word_id}' in TranscriptVersion {tv.version} src_frames "
                        f"[{word.src_frames.start_frame}, {word.src_frames.end_frame}) exceeds "
                        f"source.duration_frames ({self.source.duration_frames})."
                    )
                if word.src_samples is not None:
                    if not self.source.has_audio:
                        raise ValueError(
                            f"Word '{word.word_id}' in TranscriptVersion {tv.version} specifies "
                            f"src_samples but source.has_audio is False."
                        )
                    if word.src_samples.end_sample > self.source.duration_samples:
                        raise ValueError(
                            f"Word '{word.word_id}' in TranscriptVersion {tv.version} "
                            f"src_samples [{word.src_samples.start_sample}, "
                            f"{word.src_samples.end_sample}) exceeds "
                            f"source.duration_samples ({self.source.duration_samples})."
                        )

        for seg in self.projection.segments:
            if seg.src_frames.end_frame > self.source.duration_frames:
                raise ValueError(
                    f"Segment '{seg.segment_instance_id}' src_frames "
                    f"[{seg.src_frames.start_frame}, {seg.src_frames.end_frame}) exceeds "
                    f"source.duration_frames ({self.source.duration_frames})."
                )
            if self.source.has_audio and seg.audio_transform is not None:
                if seg.audio_transform.src_samples.end_sample > self.source.duration_samples:
                    raise ValueError(
                        f"Segment '{seg.segment_instance_id}' audio_transform.src_samples "
                        f"[{seg.audio_transform.src_samples.start_sample}, "
                        f"{seg.audio_transform.src_samples.end_sample}) exceeds "
                        f"source.duration_samples ({self.source.duration_samples})."
                    )
                if seg.audio_transform.fps != self.source.fps:
                    raise ValueError(
                        f"Segment '{seg.segment_instance_id}' audio_transform.fps "
                        f"must match source.fps."
                    )
                if seg.audio_transform.sample_rate != self.source.sample_rate:
                    raise ValueError(
                        f"Segment '{seg.segment_instance_id}' audio_transform.sample_rate "
                        f"must match source.sample_rate."
                    )
            if not self.source.has_audio and seg.audio_transform is not None:
                raise ValueError(
                    f"Segment '{seg.segment_instance_id}' must not have audio_transform "
                    f"when source.has_audio is False."
                )
        return self
