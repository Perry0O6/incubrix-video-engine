"""Canonical 17-operation typed catalogue (13 timeline + 4 history operations)."""

from __future__ import annotations

from fractions import Fraction
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, model_validator

from shared.contracts.immutability import StrictContractModel
from shared.contracts.models import (
    ID_PATTERN,
    CaptionStyle,
    FrameInterval,
    OccurrenceScope,
    OccurrenceSlice,
    OpType,
    PositiveRational,
    register_operation_payload_validator,
)


class CutRangeOp(StrictContractModel):
    op_type: Literal["CUT_RANGE"] = "CUT_RANGE"
    target_slices: list[OccurrenceSlice] = Field(min_length=1)
    snap_to_silence: bool = True


class KeepOnlyRangeOp(StrictContractModel):
    op_type: Literal["KEEP_ONLY_RANGE"] = "KEEP_ONLY_RANGE"
    target_slices: list[OccurrenceSlice] = Field(min_length=1)


class ReorderSegmentsOp(StrictContractModel):
    op_type: Literal["REORDER_SEGMENTS"] = "REORDER_SEGMENTS"
    move_slices: list[OccurrenceSlice] = Field(min_length=1)
    insert_before_instance_id: str | None = Field(default=None, pattern=ID_PATTERN)


class DuplicateSegmentOp(StrictContractModel):
    op_type: Literal["DUPLICATE_SEGMENT"] = "DUPLICATE_SEGMENT"
    source_slices: list[OccurrenceSlice] = Field(min_length=1)
    insert_before_instance_id: str | None = Field(default=None, pattern=ID_PATTERN)


class SetSpeedOp(StrictContractModel):
    op_type: Literal["SET_SPEED"] = "SET_SPEED"
    target_slices: list[OccurrenceSlice] = Field(min_length=1)
    speed: PositiveRational

    @model_validator(mode="after")
    def _validate_speed_bounds(self) -> SetSpeedOp:
        frac = self.speed.as_fraction()
        if frac < Fraction(1, 4) or frac > Fraction(4, 1):
            raise ValueError(f"SET_SPEED requires speed in [1/4, 4/1], got {frac}.")
        return self


class MuteWordsOp(StrictContractModel):
    op_type: Literal["MUTE_WORDS"] = "MUTE_WORDS"
    effect_id: str = Field(pattern=ID_PATTERN)
    word_ids: list[str] = Field(min_length=1)
    transcript_version: int = Field(ge=1)
    occurrence_scope: OccurrenceScope = "ALL_OCCURRENCES"
    target_segment_instance_id: str | None = Field(default=None, pattern=ID_PATTERN)
    fallback_src_frames: FrameInterval

    @model_validator(mode="after")
    def _validate_scope(self) -> MuteWordsOp:
        if self.occurrence_scope == "SPECIFIC_INSTANCE" and self.target_segment_instance_id is None:
            raise ValueError("target_segment_instance_id required for SPECIFIC_INSTANCE.")
        if (
            self.occurrence_scope == "ALL_OCCURRENCES"
            and self.target_segment_instance_id is not None
        ):
            raise ValueError("target_segment_instance_id must be None for ALL_OCCURRENCES.")
        return self


class BleepWordsOp(StrictContractModel):
    op_type: Literal["BLEEP_WORDS"] = "BLEEP_WORDS"
    effect_id: str = Field(pattern=ID_PATTERN)
    word_ids: list[str] = Field(min_length=1)
    transcript_version: int = Field(ge=1)
    occurrence_scope: OccurrenceScope = "ALL_OCCURRENCES"
    target_segment_instance_id: str | None = Field(default=None, pattern=ID_PATTERN)
    fallback_src_frames: FrameInterval
    freq_hz: int = Field(ge=200, le=4000, default=1000)

    @model_validator(mode="after")
    def _validate_scope(self) -> BleepWordsOp:
        if self.occurrence_scope == "SPECIFIC_INSTANCE" and self.target_segment_instance_id is None:
            raise ValueError("target_segment_instance_id required for SPECIFIC_INSTANCE.")
        if (
            self.occurrence_scope == "ALL_OCCURRENCES"
            and self.target_segment_instance_id is not None
        ):
            raise ValueError("target_segment_instance_id must be None for ALL_OCCURRENCES.")
        return self


class AddCaptionOp(StrictContractModel):
    op_type: Literal["ADD_CAPTION"] = "ADD_CAPTION"
    caption_id: str = Field(pattern=ID_PATTERN)
    text: str = Field(min_length=1)
    word_ids: list[str] = Field(default_factory=list)
    transcript_version: int = Field(ge=1)
    occurrence_scope: OccurrenceScope = "ALL_OCCURRENCES"
    target_segment_instance_id: str | None = Field(default=None, pattern=ID_PATTERN)
    fallback_src_frames: FrameInterval
    style: CaptionStyle = Field(default_factory=CaptionStyle)
    min_duration_frames: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_scope(self) -> AddCaptionOp:
        if self.occurrence_scope == "SPECIFIC_INSTANCE" and self.target_segment_instance_id is None:
            raise ValueError("target_segment_instance_id required for SPECIFIC_INSTANCE.")
        if (
            self.occurrence_scope == "ALL_OCCURRENCES"
            and self.target_segment_instance_id is not None
        ):
            raise ValueError("target_segment_instance_id must be None for ALL_OCCURRENCES.")
        return self


class UpdateCaptionOp(StrictContractModel):
    op_type: Literal["UPDATE_CAPTION"] = "UPDATE_CAPTION"
    caption_id: str = Field(pattern=ID_PATTERN)
    depends_on_op_ids: list[str] = Field(min_length=1)
    text: str | None = Field(default=None, min_length=1)
    font_size: int | None = Field(default=None, ge=12, le=120)
    color_hex: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    bg_color_hex: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    position: Literal["bottom", "top", "center"] | None = None

    @model_validator(mode="after")
    def _validate_non_empty_patch(self) -> UpdateCaptionOp:
        if all(
            v is None
            for v in (self.text, self.font_size, self.color_hex, self.bg_color_hex, self.position)
        ):
            raise ValueError("UPDATE_CAPTION must modify at least one field.")
        return self


class AutoCaptionOp(StrictContractModel):
    op_type: Literal["AUTO_CAPTION"] = "AUTO_CAPTION"
    transcript_version: int = Field(ge=1)
    max_words_per_cue: int = Field(ge=1, le=20, default=6)
    style: CaptionStyle = Field(default_factory=CaptionStyle)
    min_duration_frames: int = Field(ge=1)


class RemoveFillersOp(StrictContractModel):
    op_type: Literal["REMOVE_FILLERS"] = "REMOVE_FILLERS"
    word_ids: list[str] = Field(min_length=1)
    transcript_version: int = Field(ge=1)


class RemoveSilencesOp(StrictContractModel):
    op_type: Literal["REMOVE_SILENCES"] = "REMOVE_SILENCES"
    min_silence_frames: int = Field(gt=0)
    keep_pad_frames: int = Field(ge=0, default=4)


class AddBgmDuckingOp(StrictContractModel):
    op_type: Literal["ADD_BGM_DUCKING"] = "ADD_BGM_DUCKING"
    track_id: str = Field(pattern=ID_PATTERN)
    bgm_asset_id: str = Field(pattern=ID_PATTERN)
    volume_db: float = Field(ge=-60.0, le=0.0, default=-18.0)
    duck_db: float = Field(ge=-60.0, le=0.0, default=-12.0)
    attack_samples: int = Field(ge=0, default=2400)
    release_samples: int = Field(ge=0, default=14400)


class UndoOp(StrictContractModel):
    op_type: Literal["UNDO"] = "UNDO"
    steps: int = Field(ge=1, default=1)


class RedoOp(StrictContractModel):
    op_type: Literal["REDO"] = "REDO"
    steps: int = Field(ge=1, default=1)


class CompensateEventOp(StrictContractModel):
    op_type: Literal["COMPENSATE_EVENT"] = "COMPENSATE_EVENT"
    compensation_id: str = Field(pattern=ID_PATTERN)
    target_event_id: str = Field(pattern=ID_PATTERN)
    target_op_ids: list[str] | None = None
    mode: Literal["SUPPRESS", "REINSTATE"]
    cascade_policy: Literal["WARN_AND_SKIP_DEPENDENTS", "REJECT_IF_DEPENDENTS"] = (
        "WARN_AND_SKIP_DEPENDENTS"
    )


class RevokeCompensationOp(StrictContractModel):
    op_type: Literal["REVOKE_COMPENSATION"] = "REVOKE_COMPENSATION"
    compensation_id: str = Field(pattern=ID_PATTERN)
    target_compensation_id: str = Field(pattern=ID_PATTERN)


CanonicalOperation = Annotated[
    CutRangeOp
    | KeepOnlyRangeOp
    | ReorderSegmentsOp
    | DuplicateSegmentOp
    | SetSpeedOp
    | MuteWordsOp
    | BleepWordsOp
    | AddCaptionOp
    | UpdateCaptionOp
    | AutoCaptionOp
    | RemoveFillersOp
    | RemoveSilencesOp
    | AddBgmDuckingOp
    | UndoOp
    | RedoOp
    | CompensateEventOp
    | RevokeCompensationOp,
    Field(discriminator="op_type"),
]

_CANONICAL_OP_ADAPTER: TypeAdapter[CanonicalOperation] = TypeAdapter(CanonicalOperation)


def _validate_operation_payload(op_type: OpType, payload: dict[str, Any]) -> None:
    """Validate an OperationRecord's payload against its exact CanonicalOperation schema."""
    if "op_type" in payload and payload["op_type"] != op_type.value:
        raise ValueError(
            f"OperationRecord payload op_type={payload['op_type']!r} contradicts "
            f"OperationRecord.op_type={op_type.value!r}."
        )
    candidate = {**payload, "op_type": op_type.value}
    _CANONICAL_OP_ADAPTER.validate_python(candidate)


register_operation_payload_validator(_validate_operation_payload)
