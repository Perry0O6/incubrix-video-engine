"""Pure, deterministic semantic validation for canonical TimelineState operations.

This module validates state-dependent preconditions for all 17 canonical operation types
without applying operations, mutating inputs, or modifying history/branch cursors.

Design invariants:
- Pure & deterministic: zero mutation of TimelineState, OperationRecord, or ValidationContext.
- Fail closed: missing external evidence (silence intervals, BGM asset IDs, or
  version-scoped filler word IDs) yields `IMPOSSIBLE_OPERATION` with structured details.
- Single source of truth for anchor lineage: word-based operations reuse M3A
  `resolve_anchor()` and never silently fall back to `fallback_src_frames`.
- Canonical error codes only: reuses frozen `ErrorCode` values without inventing new codes.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from shared.contracts import (
    AddBgmDuckingOp,
    AddCaptionOp,
    AuditEvent,
    AutoCaptionOp,
    BleepWordsOp,
    CompensateEventOp,
    ContentAnchor,
    CutRangeOp,
    DuplicateSegmentOp,
    ErrorCode,
    ErrorDetail,
    FrameInterval,
    KeepOnlyRangeOp,
    MuteWordsOp,
    OccurrenceSlice,
    OperationRecord,
    OpType,
    ProjectedSegment,
    RedoOp,
    RemoveFillersOp,
    RemoveSilencesOp,
    ReorderSegmentsOp,
    RevokeCompensationOp,
    SetSpeedOp,
    TimelineState,
    UndoOp,
    UpdateCaptionOp,
    WarningItem,
)
from shared.ids import validate_id
from timeline.anchors import resolve_anchor
from timeline.intervals import (
    IntInterval,
    contains_interval,
    difference,
    intersect,
    split_interval,
    validate_non_overlapping,
)
from timeline.timing import MAX_PLAYBACK_SPEED, MIN_PLAYBACK_SPEED


@dataclass(frozen=True)
class ValidationContext:
    """Immutable external evidence required for state-dependent semantic validation."""

    silence_intervals: tuple[FrameInterval, ...] | None = None
    available_bgm_asset_ids: frozenset[str] | None = None
    filler_word_ids_by_version: Mapping[int, frozenset[str]] | None = None
    elided_zero_frame_segment_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.silence_intervals is not None:
            frozen_silences = tuple(self.silence_intervals)
            for item in frozen_silences:
                if not isinstance(item, FrameInterval):
                    raise TypeError(
                        f"silence_intervals must contain FrameInterval, got {type(item).__name__}."
                    )
            object.__setattr__(self, "silence_intervals", frozen_silences)

        if self.available_bgm_asset_ids is not None:
            frozen_bgm = frozenset(self.available_bgm_asset_ids)
            for asset_id in frozen_bgm:
                if not isinstance(asset_id, str):
                    raise TypeError(
                        f"available_bgm_asset_ids must contain str, got {type(asset_id).__name__}."
                    )
            object.__setattr__(self, "available_bgm_asset_ids", frozen_bgm)

        if self.filler_word_ids_by_version is not None:
            normalized_fillers: dict[int, frozenset[str]] = {}
            for version_num, word_ids in self.filler_word_ids_by_version.items():
                if isinstance(version_num, bool) or not isinstance(version_num, int):
                    raise TypeError(
                        "filler_word_ids_by_version keys must be exact int, "
                        f"got {type(version_num).__name__}."
                    )
                if version_num < 1:
                    raise ValueError(
                        f"filler_word_ids_by_version version must be >= 1, got {version_num}."
                    )
                frozen_ids = frozenset(word_ids)
                for wid in frozen_ids:
                    if not isinstance(wid, str):
                        raise TypeError(
                            f"filler_word_ids_by_version values must contain str, "
                            f"got {type(wid).__name__}."
                        )
                normalized_fillers[version_num] = frozen_ids
            object.__setattr__(
                self,
                "filler_word_ids_by_version",
                MappingProxyType(normalized_fillers),
            )

        frozen_elided = frozenset(self.elided_zero_frame_segment_ids)
        for seg_id in frozen_elided:
            if not isinstance(seg_id, str):
                raise TypeError(
                    f"elided_zero_frame_segment_ids must contain str, got {type(seg_id).__name__}."
                )
        object.__setattr__(self, "elided_zero_frame_segment_ids", frozen_elided)


@dataclass(frozen=True)
class OperationValidationResult:
    """Immutable semantic validation outcome for a single OperationRecord."""

    op_id: str
    op_type: OpType
    valid: bool
    errors: tuple[ErrorDetail, ...] = ()
    warnings: tuple[WarningItem, ...] = ()


@dataclass(frozen=True)
class BatchValidationResult:
    """Immutable semantic validation outcome for an ordered batch of operations."""

    valid: bool
    results: tuple[OperationValidationResult, ...]
    batch_errors: tuple[ErrorDetail, ...] = ()


@dataclass(frozen=True)
class _ActiveHistorySnapshot:
    active_event_ids: tuple[str, ...]
    active_events_by_id: Mapping[str, AuditEvent]
    active_ops_by_id: Mapping[str, OperationRecord]
    suppressed_op_ids: frozenset[str]
    all_existing_op_ids: frozenset[str]
    all_existing_comp_ids: frozenset[str]
    active_comp_events_by_comp_id: Mapping[str, AuditEvent]
    revoked_comp_ids: frozenset[str]


_MAX_ID_LEN = 128
_DIGEST_HEX_LEN = 16


def _err(code: ErrorCode, message: str, **details: object) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=False, details=dict(details))


def _format_validation_anchor_id(op_id: str) -> str:
    """Build a deterministic <= 128-char validation anchor_id validated by frozen validate_id."""
    direct = f"val_{op_id}"
    if len(direct) <= _MAX_ID_LEN:
        return validate_id(direct)
    digest = hashlib.sha256(f"val_|{op_id}".encode()).hexdigest()[:_DIGEST_HEX_LEN]
    avail = _MAX_ID_LEN - len("val_") - 1 - _DIGEST_HEX_LEN
    return validate_id(f"val_{op_id[:avail]}_{digest}")


def _to_int_interval(interval: FrameInterval) -> IntInterval:
    return IntInterval(start=interval.start_frame, end=interval.end_frame)


def _snapshot_active_history(state: TimelineState) -> _ActiveHistorySnapshot:
    """Derive active event ancestry, active ops, and active compensations without mutating."""
    history = state.history
    branch = history.branches[history.active_branch_id]
    active_event_ids = tuple(branch.event_ids[: branch.cursor + 1])
    active_events_by_id = {eid: history.audit_events[eid] for eid in active_event_ids}

    all_existing_op_ids: set[str] = set()
    all_existing_comp_ids: set[str] = set()
    for ev in history.audit_events.values():
        for op in ev.operations:
            all_existing_op_ids.add(op.op_id)
        if ev.compensation is not None:
            all_existing_comp_ids.add(ev.compensation.compensation_id)
        if ev.revocation is not None:
            all_existing_comp_ids.add(ev.revocation.compensation_id)

    active_comp_events: dict[str, AuditEvent] = {}
    revoked_comp_ids: set[str] = set()
    for eid in active_event_ids:
        ev = active_events_by_id[eid]
        if ev.compensation is not None:
            active_comp_events[ev.compensation.compensation_id] = ev
        if ev.revocation is not None:
            revoked_comp_ids.add(ev.revocation.target_compensation_id)

    suppressed_op_ids: set[str] = set()
    for eid in active_event_ids:
        ev = active_events_by_id[eid]
        if ev.compensation is None:
            continue
        if ev.compensation.compensation_id in revoked_comp_ids:
            continue
        target_ev = active_events_by_id.get(ev.compensation.target_event_id)
        if target_ev is None:
            continue
        target_ops = (
            list(ev.compensation.target_op_ids)
            if ev.compensation.target_op_ids is not None
            else [op.op_id for op in target_ev.operations]
        )
        if ev.compensation.mode == "SUPPRESS":
            suppressed_op_ids.update(target_ops)
        else:
            suppressed_op_ids.difference_update(target_ops)

    active_ops_by_id: dict[str, OperationRecord] = {}
    for eid in active_event_ids:
        ev = active_events_by_id[eid]
        for op in ev.operations:
            if op.op_id not in suppressed_op_ids:
                active_ops_by_id[op.op_id] = op

    return _ActiveHistorySnapshot(
        active_event_ids=active_event_ids,
        active_events_by_id=MappingProxyType(active_events_by_id),
        active_ops_by_id=MappingProxyType(active_ops_by_id),
        suppressed_op_ids=frozenset(suppressed_op_ids),
        all_existing_op_ids=frozenset(all_existing_op_ids),
        all_existing_comp_ids=frozenset(all_existing_comp_ids),
        active_comp_events_by_comp_id=MappingProxyType(active_comp_events),
        revoked_comp_ids=frozenset(revoked_comp_ids),
    )


def _segments_by_id(state: TimelineState) -> dict[str, ProjectedSegment]:
    return {seg.segment_instance_id: seg for seg in state.projection.segments}


def _validate_occurrence_slices(
    slices: Sequence[OccurrenceSlice],
    state: TimelineState,
    op_id: str,
    *,
    overlap_code: ErrorCode = ErrorCode.INVALID_TIME_RANGE,
) -> list[ErrorDetail]:
    """Validate that every slice belongs to an existing projected segment and does not overlap."""
    errors: list[ErrorDetail] = []
    segs = _segments_by_id(state)
    per_segment: dict[str, list[IntInterval]] = {}

    for sl in slices:
        seg = segs.get(sl.segment_instance_id)
        if seg is None:
            errors.append(
                _err(
                    ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
                    f"Operation '{op_id}' references missing segment instance "
                    f"'{sl.segment_instance_id}'.",
                    op_id=op_id,
                    segment_instance_id=sl.segment_instance_id,
                )
            )
            continue

        if sl.src_frames.end_frame > state.source.duration_frames:
            errors.append(
                _err(
                    ErrorCode.INVALID_TIME_RANGE,
                    f"Operation '{op_id}' slice [{sl.src_frames.start_frame}, "
                    f"{sl.src_frames.end_frame}) exceeds source duration "
                    f"{state.source.duration_frames}.",
                    op_id=op_id,
                    segment_instance_id=sl.segment_instance_id,
                    source_duration_frames=state.source.duration_frames,
                )
            )
            continue

        slice_iv = _to_int_interval(sl.src_frames)
        seg_iv = _to_int_interval(seg.src_frames)
        if not contains_interval(seg_iv, slice_iv):
            errors.append(
                _err(
                    ErrorCode.INVALID_TIME_RANGE,
                    f"Operation '{op_id}' slice [{slice_iv.start}, {slice_iv.end}) is outside "
                    f"segment '{sl.segment_instance_id}' src_frames "
                    f"[{seg_iv.start}, {seg_iv.end}).",
                    op_id=op_id,
                    segment_instance_id=sl.segment_instance_id,
                )
            )
            continue

        per_segment.setdefault(sl.segment_instance_id, []).append(slice_iv)

    for seg_id in sorted(per_segment.keys()):
        try:
            validate_non_overlapping(per_segment[seg_id])
        except ValueError as exc:
            errors.append(
                _err(
                    overlap_code,
                    f"Operation '{op_id}' has overlapping slices in segment '{seg_id}': {exc}",
                    op_id=op_id,
                    segment_instance_id=seg_id,
                )
            )
    return errors


def _remaining_frames_after_cuts(
    state: TimelineState,
    cuts_by_segment: Mapping[str, Sequence[IntInterval]],
) -> int:
    """Return total surviving source frames across all projected segments after subtracting cuts."""
    total_remaining = 0
    for seg in state.projection.segments:
        remaining: list[IntInterval] = [_to_int_interval(seg.src_frames)]
        for cut in cuts_by_segment.get(seg.segment_instance_id, ()):
            next_remaining: list[IntInterval] = []
            for piece in remaining:
                next_remaining.extend(difference(piece, cut))
            remaining = next_remaining
        total_remaining += sum(piece.length for piece in remaining)
    return total_remaining


def _validate_silence_evidence(
    context: ValidationContext | None,
    state: TimelineState,
    op_id: str,
) -> tuple[tuple[FrameInterval, ...] | None, list[ErrorDetail]]:
    if context is None or context.silence_intervals is None:
        return None, [
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"Operation '{op_id}' requires silence_intervals in ValidationContext.",
                op_id=op_id,
                missing_evidence="silence_intervals",
            )
        ]

    errors: list[ErrorDetail] = []
    intervals: list[IntInterval] = []
    for iv in context.silence_intervals:
        if iv.end_frame > state.source.duration_frames:
            errors.append(
                _err(
                    ErrorCode.INVALID_TIME_RANGE,
                    f"Silence interval [{iv.start_frame}, {iv.end_frame}) exceeds source "
                    f"duration {state.source.duration_frames}.",
                    op_id=op_id,
                    source_duration_frames=state.source.duration_frames,
                )
            )
        else:
            intervals.append(_to_int_interval(iv))

    if not errors:
        try:
            validate_non_overlapping(intervals)
        except ValueError as exc:
            errors.append(
                _err(
                    ErrorCode.INVALID_TIME_RANGE,
                    f"Overlapping silence_intervals in ValidationContext: {exc}",
                    op_id=op_id,
                )
            )

    return (None, errors) if errors else (context.silence_intervals, [])


def _resolve_op_anchor(
    *,
    op_id: str,
    word_ids: Sequence[str],
    transcript_version: int,
    occurrence_scope: str,
    target_segment_instance_id: str | None,
    fallback_src_frames: FrameInterval,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[tuple[OccurrenceSlice, ...], list[ErrorDetail], list[WarningItem]]:
    """Resolve an operation's word-based or range-based anchor via M3A `resolve_anchor()`."""
    if fallback_src_frames.end_frame > state.source.duration_frames:
        return (
            (),
            [
                _err(
                    ErrorCode.INVALID_TIME_RANGE,
                    f"Operation '{op_id}' fallback_src_frames "
                    f"[{fallback_src_frames.start_frame}, {fallback_src_frames.end_frame}) "
                    f"exceeds source duration {state.source.duration_frames}.",
                    op_id=op_id,
                    source_duration_frames=state.source.duration_frames,
                )
            ],
            [],
        )

    word_list = list(word_ids)
    if len(word_list) != len(set(word_list)):
        return (
            (),
            [
                _err(
                    ErrorCode.INVALID_REQUEST,
                    f"Operation '{op_id}' contains duplicate word_ids.",
                    op_id=op_id,
                )
            ],
            [],
        )

    try:
        anchor = ContentAnchor(
            anchor_id=_format_validation_anchor_id(op_id),
            transcript_version=transcript_version,
            word_ids=word_list,
            original_word_outcomes={wid: "PRESERVED" for wid in word_list},
            original_word_lineage={wid: [wid] for wid in word_list},
            occurrence_scope=occurrence_scope,  # type: ignore[arg-type]
            target_segment_instance_id=target_segment_instance_id,
            fallback_src_frames=fallback_src_frames,
            status="BOUND",
        )
    except ValueError as exc:
        return (
            (),
            [
                _err(
                    ErrorCode.INVALID_REQUEST,
                    f"Operation '{op_id}' has invalid anchor parameters: {exc}",
                    op_id=op_id,
                )
            ],
            [],
        )

    elided = context.elided_zero_frame_segment_ids if context is not None else frozenset()
    res = resolve_anchor(anchor, state, elided_zero_frame_segment_ids=elided)
    warnings = list(res.warnings)

    if not res.ok:
        assert res.error is not None
        return (), [res.error], warnings

    if res.status in ("ORPHANED_BY_TRANSCRIPT", "HIDDEN_BY_CUT") or not res.slices:
        return (
            (),
            [
                _err(
                    ErrorCode.IMPOSSIBLE_OPERATION,
                    f"Operation '{op_id}' anchor resolved to 0 surviving slices "
                    f"(status={res.status}).",
                    op_id=op_id,
                    anchor_status=res.status,
                    transcript_version=res.resolved_transcript_version,
                )
            ],
            warnings,
        )

    return res.slices, [], warnings


def _check_specific_instance_split_conflicts(
    op_id: str,
    fragments_by_origin: Mapping[str, Sequence[tuple[str, IntInterval]]],
    state: TimelineState,
    context: ValidationContext | None,
) -> list[ErrorDetail]:
    """Fail closed at validation time if a structural split bisects a SPECIFIC_INSTANCE anchor."""
    split_origins = {sid: frags for sid, frags in fragments_by_origin.items() if len(frags) >= 2}
    if not split_origins:
        return []

    elided = context.elided_zero_frame_segment_ids if context is not None else frozenset()
    anchors: list[ContentAnchor] = [
        *(cap.anchor for cap in state.projection.captions),
        *(fx.anchor for fx in state.projection.audio_effects),
    ]
    errors: list[ErrorDetail] = []

    for anchor in anchors:
        if anchor.occurrence_scope != "SPECIFIC_INSTANCE":
            continue
        target_id = anchor.target_segment_instance_id
        if target_id is None or target_id not in split_origins:
            continue
        res = resolve_anchor(anchor, state, elided_zero_frame_segment_ids=elided)
        if not res.ok or not res.slices:
            continue
        slice_ivs = [_to_int_interval(sl.src_frames) for sl in res.slices]
        matching_frag_ids: list[str] = []
        for frag_id, frag_iv in split_origins[target_id]:
            if any(intersect(siv, frag_iv) is not None for siv in slice_ivs):
                matching_frag_ids.append(frag_id)
        if len(matching_frag_ids) >= 2:
            errors.append(
                _err(
                    ErrorCode.IMPOSSIBLE_OPERATION,
                    f"SPECIFIC_INSTANCE anchor '{anchor.anchor_id}' targeting '{target_id}' "
                    f"would span multiple split fragments {matching_frag_ids} and cannot be "
                    f"represented under frozen ContentAnchor.",
                    op_id=op_id,
                    anchor_id=anchor.anchor_id,
                    original_segment_instance_id=target_id,
                    matching_fragment_ids=matching_frag_ids,
                    reason="specific_instance_anchor_split_across_multiple_fragments",
                )
            )
    return errors


def _fragments_after_cuts(
    state: TimelineState,
    cuts_by_segment: Mapping[str, Sequence[IntInterval]],
) -> dict[str, list[tuple[str, IntInterval]]]:
    """Compute post-cut fragment `(frag_id, interval)` lists per split segment."""
    fragments: dict[str, list[tuple[str, IntInterval]]] = {}
    for seg in state.projection.segments:
        cuts = cuts_by_segment.get(seg.segment_instance_id)
        if not cuts:
            continue
        remaining: list[IntInterval] = [_to_int_interval(seg.src_frames)]
        for cut in cuts:
            next_rem: list[IntInterval] = []
            for piece in remaining:
                next_rem.extend(difference(piece, cut))
            remaining = next_rem
        if len(remaining) >= 2:
            fragments[seg.segment_instance_id] = [
                (f"{seg.segment_instance_id}.p{idx}", piece) for idx, piece in enumerate(remaining)
            ]
    return fragments


def _validate_cut_range(
    op_id: str,
    payload: CutRangeOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors = _validate_occurrence_slices(payload.target_slices, state, op_id)
    if payload.snap_to_silence:
        _, silence_errors = _validate_silence_evidence(context, state, op_id)
        errors.extend(silence_errors)

    if not errors:
        cuts_by_seg: dict[str, list[IntInterval]] = {}
        for sl in payload.target_slices:
            cuts_by_seg.setdefault(sl.segment_instance_id, []).append(
                _to_int_interval(sl.src_frames)
            )
        if _remaining_frames_after_cuts(state, cuts_by_seg) == 0:
            errors.append(
                _err(
                    ErrorCode.EMPTY_TIMELINE_REJECTED,
                    f"CUT_RANGE '{op_id}' would remove all frames from the timeline.",
                    op_id=op_id,
                )
            )
        else:
            errors.extend(
                _check_specific_instance_split_conflicts(
                    op_id, _fragments_after_cuts(state, cuts_by_seg), state, context
                )
            )
    return errors, []


def _validate_keep_only_range(
    op_id: str,
    payload: KeepOnlyRangeOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors = _validate_occurrence_slices(payload.target_slices, state, op_id)
    if not errors and not state.projection.segments:
        errors.append(
            _err(
                ErrorCode.EMPTY_TIMELINE_REJECTED,
                f"KEEP_ONLY_RANGE '{op_id}' cannot execute on an empty projection.",
                op_id=op_id,
            )
        )
    elif not errors:
        kept_by_seg: dict[str, list[IntInterval]] = {}
        for sl in payload.target_slices:
            kept_by_seg.setdefault(sl.segment_instance_id, []).append(
                _to_int_interval(sl.src_frames)
            )
        frags = {
            sid: [(f"{sid}.k{idx}", iv) for idx, iv in enumerate(sorted(ivs))]
            for sid, ivs in kept_by_seg.items()
            if len(ivs) >= 2
        }
        errors.extend(_check_specific_instance_split_conflicts(op_id, frags, state, context))
    return errors, []


def _validate_reorder_segments(
    op_id: str,
    payload: ReorderSegmentsOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors = _validate_occurrence_slices(
        payload.move_slices,
        state,
        op_id,
        overlap_code=ErrorCode.OVERLAPPING_REORDER_TARGET,
    )
    segs = _segments_by_id(state)
    if payload.insert_before_instance_id is not None:
        target_seg = segs.get(payload.insert_before_instance_id)
        if target_seg is None:
            errors.append(
                _err(
                    ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
                    f"REORDER_SEGMENTS '{op_id}' insert_before_instance_id "
                    f"'{payload.insert_before_instance_id}' not found in projection.",
                    op_id=op_id,
                    insert_before_instance_id=payload.insert_before_instance_id,
                )
            )
        else:
            for sl in payload.move_slices:
                if (
                    sl.segment_instance_id == payload.insert_before_instance_id
                    and sl.src_frames == target_seg.src_frames
                ):
                    errors.append(
                        _err(
                            ErrorCode.OVERLAPPING_REORDER_TARGET,
                            f"REORDER_SEGMENTS '{op_id}' cannot move segment "
                            f"'{payload.insert_before_instance_id}' before itself.",
                            op_id=op_id,
                            segment_instance_id=payload.insert_before_instance_id,
                        )
                    )
                    break
    if not errors:
        move_by_seg: dict[str, list[IntInterval]] = {}
        for sl in payload.move_slices:
            move_by_seg.setdefault(sl.segment_instance_id, []).append(
                _to_int_interval(sl.src_frames)
            )
        frags: dict[str, list[tuple[str, IntInterval]]] = {}
        for seg in state.projection.segments:
            moved_ivs = move_by_seg.get(seg.segment_instance_id)
            if not moved_ivs:
                continue
            rem: list[IntInterval] = [_to_int_interval(seg.src_frames)]
            for cut in moved_ivs:
                nxt: list[IntInterval] = []
                for piece in rem:
                    nxt.extend(difference(piece, cut))
                rem = nxt
            combined = [
                *((f"{seg.segment_instance_id}.p{i}", pc) for i, pc in enumerate(rem)),
                *((f"{seg.segment_instance_id}.m{i}", mv) for i, mv in enumerate(moved_ivs)),
            ]
            if len(combined) >= 2:
                frags[seg.segment_instance_id] = combined
        errors.extend(_check_specific_instance_split_conflicts(op_id, frags, state, context))
    return errors, []


def _validate_duplicate_segment(
    op_id: str,
    payload: DuplicateSegmentOp,
    state: TimelineState,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors = _validate_occurrence_slices(payload.source_slices, state, op_id)
    segs = _segments_by_id(state)
    if (
        payload.insert_before_instance_id is not None
        and payload.insert_before_instance_id not in segs
    ):
        errors.append(
            _err(
                ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
                f"DUPLICATE_SEGMENT '{op_id}' insert_before_instance_id "
                f"'{payload.insert_before_instance_id}' not found in projection.",
                op_id=op_id,
                insert_before_instance_id=payload.insert_before_instance_id,
            )
        )
    return errors, []


def _validate_set_speed(
    op_id: str,
    payload: SetSpeedOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors: list[ErrorDetail] = []
    speed_frac: Fraction = payload.speed.as_fraction()
    if speed_frac < MIN_PLAYBACK_SPEED or speed_frac > MAX_PLAYBACK_SPEED:
        errors.append(
            _err(
                ErrorCode.SPEED_OUT_OF_RANGE,
                f"SET_SPEED '{op_id}' speed {speed_frac} outside [1/4, 4/1].",
                op_id=op_id,
            )
        )
    errors.extend(_validate_occurrence_slices(payload.target_slices, state, op_id))
    if not errors:
        targets_by_seg: dict[str, list[IntInterval]] = {}
        for sl in payload.target_slices:
            targets_by_seg.setdefault(sl.segment_instance_id, []).append(
                _to_int_interval(sl.src_frames)
            )
        frags: dict[str, list[tuple[str, IntInterval]]] = {}
        for seg in state.projection.segments:
            tivs = targets_by_seg.get(seg.segment_instance_id)
            if not tivs:
                continue
            points = [pt for iv in tivs for pt in (iv.start, iv.end)]
            pieces = split_interval(_to_int_interval(seg.src_frames), points)
            if len(pieces) >= 2:
                frags[seg.segment_instance_id] = [
                    (f"{seg.segment_instance_id}.sp{idx}", pc) for idx, pc in enumerate(pieces)
                ]
        errors.extend(_check_specific_instance_split_conflicts(op_id, frags, state, context))
    return errors, []


def _validate_mute_or_bleep(
    op_id: str,
    payload: MuteWordsOp | BleepWordsOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors: list[ErrorDetail] = []
    if not state.source.has_audio:
        errors.append(
            _err(
                ErrorCode.NO_AUDIO_STREAM,
                f"{payload.op_type} '{op_id}' requires source media with an audio stream.",
                op_id=op_id,
            )
        )
    existing_effects = {fx.effect_id for fx in state.projection.audio_effects}
    if payload.effect_id in existing_effects:
        errors.append(
            _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"{payload.op_type} '{op_id}' effect_id '{payload.effect_id}' already exists.",
                op_id=op_id,
                effect_id=payload.effect_id,
            )
        )
    _, anchor_errors, warnings = _resolve_op_anchor(
        op_id=op_id,
        word_ids=payload.word_ids,
        transcript_version=payload.transcript_version,
        occurrence_scope=payload.occurrence_scope,
        target_segment_instance_id=payload.target_segment_instance_id,
        fallback_src_frames=payload.fallback_src_frames,
        state=state,
        context=context,
    )
    errors.extend(anchor_errors)
    return errors, warnings


def _validate_add_caption(
    op_id: str,
    payload: AddCaptionOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors: list[ErrorDetail] = []
    existing_captions = {cap.caption_id for cap in state.projection.captions}
    if payload.caption_id in existing_captions:
        errors.append(
            _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"ADD_CAPTION '{op_id}' caption_id '{payload.caption_id}' already exists.",
                op_id=op_id,
                caption_id=payload.caption_id,
            )
        )
    if payload.min_duration_frames > state.source.duration_frames:
        errors.append(
            _err(
                ErrorCode.INVALID_TIME_RANGE,
                f"ADD_CAPTION '{op_id}' min_duration_frames ({payload.min_duration_frames}) "
                f"exceeds source duration ({state.source.duration_frames}).",
                op_id=op_id,
                caption_id=payload.caption_id,
            )
        )
    _, anchor_errors, warnings = _resolve_op_anchor(
        op_id=op_id,
        word_ids=payload.word_ids,
        transcript_version=payload.transcript_version,
        occurrence_scope=payload.occurrence_scope,
        target_segment_instance_id=payload.target_segment_instance_id,
        fallback_src_frames=payload.fallback_src_frames,
        state=state,
        context=context,
    )
    errors.extend(anchor_errors)
    return errors, warnings


def _validate_update_caption(
    op_id: str,
    payload: UpdateCaptionOp,
    state: TimelineState,
    available_ops: Mapping[str, OperationRecord],
    prior_batch_caption_ids: Collection[str],
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors: list[ErrorDetail] = []
    existing_captions = {cap.caption_id for cap in state.projection.captions}
    all_captions = existing_captions | set(prior_batch_caption_ids)

    if not all_captions:
        errors.append(
            _err(
                ErrorCode.NO_CAPTION_EXISTS,
                f"UPDATE_CAPTION '{op_id}' cannot execute because no captions exist.",
                op_id=op_id,
                caption_id=payload.caption_id,
            )
        )
    elif payload.caption_id not in all_captions:
        errors.append(
            _err(
                ErrorCode.CAPTION_NOT_FOUND,
                f"UPDATE_CAPTION '{op_id}' targets missing caption_id '{payload.caption_id}'.",
                op_id=op_id,
                caption_id=payload.caption_id,
            )
        )

    for dep_id in payload.depends_on_op_ids:
        if dep_id == op_id:
            errors.append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"UPDATE_CAPTION '{op_id}' cannot depend on itself in caption dependencies.",
                    op_id=op_id,
                    dependency_op_id=dep_id,
                )
            )
            continue
        dep_op = available_ops.get(dep_id)
        if dep_op is None:
            errors.append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"UPDATE_CAPTION '{op_id}' caption dependency '{dep_id}' is not active.",
                    op_id=op_id,
                    caption_id=payload.caption_id,
                    dependency_op_id=dep_id,
                )
            )
            continue
        if dep_op.op_type not in (OpType.ADD_CAPTION, OpType.UPDATE_CAPTION):
            errors.append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"UPDATE_CAPTION '{op_id}' caption dependency '{dep_id}' has non-caption "
                    f"op_type '{dep_op.op_type.value}'.",
                    op_id=op_id,
                    caption_id=payload.caption_id,
                    dependency_op_id=dep_id,
                )
            )
            continue
        if dep_op.payload.get("caption_id") != payload.caption_id:
            errors.append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"UPDATE_CAPTION '{op_id}' caption dependency '{dep_id}' belongs to "
                    f"caption '{dep_op.payload.get('caption_id')}', not '{payload.caption_id}'.",
                    op_id=op_id,
                    caption_id=payload.caption_id,
                    dependency_op_id=dep_id,
                )
            )
    return errors, []


def _validate_auto_caption(
    op_id: str,
    payload: AutoCaptionOp,
    state: TimelineState,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors: list[ErrorDetail] = []
    versions = {tv.version: tv for tv in state.transcript_versions}
    if payload.transcript_version not in versions:
        errors.append(
            _err(
                ErrorCode.NO_TRANSCRIPT_AVAILABLE,
                f"AUTO_CAPTION '{op_id}' references missing transcript_version "
                f"{payload.transcript_version}.",
                op_id=op_id,
                transcript_version=payload.transcript_version,
            )
        )
        return errors, []

    if (
        state.time_policy == "current"
        and payload.transcript_version > state.active_transcript_version
    ):
        errors.append(
            _err(
                ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                f"AUTO_CAPTION '{op_id}' transcript_version {payload.transcript_version} exceeds "
                f"active_transcript_version {state.active_transcript_version}.",
                op_id=op_id,
                transcript_version=payload.transcript_version,
            )
        )
        return errors, []

    tv = versions[payload.transcript_version]
    if not tv.words or not state.projection.segments:
        errors.append(
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"AUTO_CAPTION '{op_id}' has no transcript words or projected segments.",
                op_id=op_id,
                transcript_version=payload.transcript_version,
            )
        )
        return errors, []

    tv_word_ids = {w.word_id for w in tv.words}
    has_projected_word = any(
        wid in tv_word_ids for seg in state.projection.segments for wid in seg.word_ids
    )
    if not has_projected_word:
        errors.append(
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"AUTO_CAPTION '{op_id}' has no surviving transcript words in projection.",
                op_id=op_id,
                transcript_version=payload.transcript_version,
            )
        )
    return errors, []


def _validate_remove_fillers(
    op_id: str,
    payload: RemoveFillersOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    versions = {tv.version: tv for tv in state.transcript_versions}
    if payload.transcript_version not in versions:
        return [
            _err(
                ErrorCode.NO_TRANSCRIPT_AVAILABLE,
                f"REMOVE_FILLERS '{op_id}' references missing transcript_version "
                f"{payload.transcript_version}.",
                op_id=op_id,
                transcript_version=payload.transcript_version,
            )
        ], []

    if (
        context is None
        or context.filler_word_ids_by_version is None
        or payload.transcript_version not in context.filler_word_ids_by_version
    ):
        return [
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"REMOVE_FILLERS '{op_id}' requires filler_word_ids_by_version evidence "
                f"for transcript_version {payload.transcript_version}.",
                op_id=op_id,
                missing_evidence="filler_word_ids_by_version",
                transcript_version=payload.transcript_version,
            )
        ], []

    allowed_fillers = context.filler_word_ids_by_version[payload.transcript_version]
    non_fillers = sorted(wid for wid in payload.word_ids if wid not in allowed_fillers)
    if non_fillers:
        return [
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"REMOVE_FILLERS '{op_id}' targets words {non_fillers} not classified as fillers "
                f"in transcript_version {payload.transcript_version}.",
                op_id=op_id,
                transcript_version=payload.transcript_version,
                non_filler_word_ids=non_fillers,
            )
        ], []

    slices, anchor_errors, warnings = _resolve_op_anchor(
        op_id=op_id,
        word_ids=payload.word_ids,
        transcript_version=payload.transcript_version,
        occurrence_scope="ALL_OCCURRENCES",
        target_segment_instance_id=None,
        fallback_src_frames=FrameInterval(start_frame=0, end_frame=1),
        state=state,
        context=context,
    )
    if anchor_errors:
        return anchor_errors, warnings

    cuts_by_seg: dict[str, list[IntInterval]] = {}
    for sl in slices:
        cuts_by_seg.setdefault(sl.segment_instance_id, []).append(_to_int_interval(sl.src_frames))
    if _remaining_frames_after_cuts(state, cuts_by_seg) == 0:
        return [
            _err(
                ErrorCode.EMPTY_TIMELINE_REJECTED,
                f"REMOVE_FILLERS '{op_id}' would remove all frames from the timeline.",
                op_id=op_id,
            )
        ], warnings
    split_errs = _check_specific_instance_split_conflicts(
        op_id, _fragments_after_cuts(state, cuts_by_seg), state, context
    )
    return split_errs, warnings


def compute_silence_cut_intervals(
    silence_intervals: Sequence[FrameInterval],
    *,
    min_silence_frames: int,
    keep_pad_frames: int,
    segments: Sequence[ProjectedSegment],
) -> dict[str, list[IntInterval]]:
    """Compute segmentation-independent silence cuts per projected segment.

    1. Evaluate each full silence interval against `min_silence_frames`.
    2. Apply `keep_pad_frames` at the original silence interval boundaries.
    3. Intersect each resulting cut interval with every projected segment's `src_frames`.
    """
    global_cuts: list[IntInterval] = []
    for sil in silence_intervals:
        sil_iv = _to_int_interval(sil)
        if sil_iv.length < min_silence_frames:
            continue
        cut_start = sil_iv.start + keep_pad_frames
        cut_end = sil_iv.end - keep_pad_frames
        if cut_start < cut_end:
            global_cuts.append(IntInterval(start=cut_start, end=cut_end))

    cuts_by_seg: dict[str, list[IntInterval]] = {}
    for seg in segments:
        seg_iv = _to_int_interval(seg.src_frames)
        for cut in global_cuts:
            overlap = intersect(cut, seg_iv)
            if overlap is not None:
                cuts_by_seg.setdefault(seg.segment_instance_id, []).append(overlap)
    return cuts_by_seg


def _validate_remove_silences(
    op_id: str,
    payload: RemoveSilencesOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    silences, errors = _validate_silence_evidence(context, state, op_id)
    if errors or silences is None:
        return errors, []

    if not state.projection.segments:
        return [
            _err(
                ErrorCode.EMPTY_TIMELINE_REJECTED,
                f"REMOVE_SILENCES '{op_id}' cannot execute on an empty projection.",
                op_id=op_id,
            )
        ], []

    cuts_by_seg = compute_silence_cut_intervals(
        silences,
        min_silence_frames=payload.min_silence_frames,
        keep_pad_frames=payload.keep_pad_frames,
        segments=state.projection.segments,
    )

    if _remaining_frames_after_cuts(state, cuts_by_seg) == 0:
        return [
            _err(
                ErrorCode.EMPTY_TIMELINE_REJECTED,
                f"REMOVE_SILENCES '{op_id}' would remove all frames from the timeline.",
                op_id=op_id,
            )
        ], []
    split_errs = _check_specific_instance_split_conflicts(
        op_id, _fragments_after_cuts(state, cuts_by_seg), state, context
    )
    return split_errs, []


def _validate_add_bgm_ducking(
    op_id: str,
    payload: AddBgmDuckingOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors: list[ErrorDetail] = []
    if not state.source.has_audio:
        errors.append(
            _err(
                ErrorCode.NO_AUDIO_STREAM,
                f"ADD_BGM_DUCKING '{op_id}' requires source media with an audio stream.",
                op_id=op_id,
            )
        )
    if context is None or context.available_bgm_asset_ids is None:
        errors.append(
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"ADD_BGM_DUCKING '{op_id}' requires available_bgm_asset_ids in ValidationContext.",
                op_id=op_id,
                missing_evidence="available_bgm_asset_ids",
            )
        )
    elif payload.bgm_asset_id not in context.available_bgm_asset_ids:
        errors.append(
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"ADD_BGM_DUCKING '{op_id}' references unavailable BGM asset "
                f"'{payload.bgm_asset_id}'.",
                op_id=op_id,
                bgm_asset_id=payload.bgm_asset_id,
            )
        )
    existing_tracks = {trk.track_id for trk in state.projection.music_tracks}
    if payload.track_id in existing_tracks:
        errors.append(
            _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"ADD_BGM_DUCKING '{op_id}' track_id '{payload.track_id}' already exists.",
                op_id=op_id,
                track_id=payload.track_id,
            )
        )
    return errors, []


def _validate_undo(op_id: str, payload: UndoOp, state: TimelineState) -> list[ErrorDetail]:
    branch = state.history.branches[state.history.active_branch_id]
    undoable = branch.cursor + 1
    if undoable <= 0 or payload.steps > undoable:
        return [
            _err(
                ErrorCode.NOTHING_TO_UNDO,
                f"UNDO '{op_id}' requested {payload.steps} step(s), but only {undoable} "
                f"event(s) can be undone on branch '{branch.branch_id}'.",
                op_id=op_id,
                branch_id=branch.branch_id,
                cursor=branch.cursor,
                requested_steps=payload.steps,
            )
        ]
    return []


def _validate_redo(op_id: str, payload: RedoOp, state: TimelineState) -> list[ErrorDetail]:
    branch = state.history.branches[state.history.active_branch_id]
    redoable = (len(branch.event_ids) - 1) - branch.cursor
    if redoable <= 0 or payload.steps > redoable:
        return [
            _err(
                ErrorCode.NOTHING_TO_REDO,
                f"REDO '{op_id}' requested {payload.steps} step(s), but only {redoable} "
                f"event(s) can be redone on branch '{branch.branch_id}'.",
                op_id=op_id,
                branch_id=branch.branch_id,
                cursor=branch.cursor,
                requested_steps=payload.steps,
            )
        ]
    return []


def _validate_compensate_event(
    op_id: str,
    payload: CompensateEventOp,
    snapshot: _ActiveHistorySnapshot,
    available_ops: Mapping[str, OperationRecord],
) -> tuple[list[ErrorDetail], list[WarningItem]]:
    errors: list[ErrorDetail] = []
    warnings: list[WarningItem] = []
    if payload.compensation_id in snapshot.all_existing_comp_ids:
        errors.append(
            _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"COMPENSATE_EVENT '{op_id}' compensation_id '{payload.compensation_id}' "
                f"already exists.",
                op_id=op_id,
                compensation_id=payload.compensation_id,
            )
        )

    target_ev = snapshot.active_events_by_id.get(payload.target_event_id)
    if target_ev is None:
        errors.append(
            _err(
                ErrorCode.EVENT_NOT_FOUND,
                f"COMPENSATE_EVENT '{op_id}' target_event_id '{payload.target_event_id}' "
                f"is not in the active branch ancestry.",
                op_id=op_id,
                target_event_id=payload.target_event_id,
            )
        )
        return errors, warnings

    if target_ev.event_kind != "EDIT":
        errors.append(
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"COMPENSATE_EVENT '{op_id}' cannot target non-EDIT event "
                f"'{payload.target_event_id}' (kind={target_ev.event_kind}).",
                op_id=op_id,
                target_event_id=payload.target_event_id,
            )
        )
        return errors, warnings

    event_op_ids = {op.op_id for op in target_ev.operations}
    if payload.target_op_ids is not None:
        missing_ops = sorted(tid for tid in payload.target_op_ids if tid not in event_op_ids)
        if missing_ops:
            errors.append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"COMPENSATE_EVENT '{op_id}' target_op_ids {missing_ops} do not belong to "
                    f"event '{payload.target_event_id}'.",
                    op_id=op_id,
                    target_event_id=payload.target_event_id,
                    missing_op_ids=missing_ops,
                )
            )
            return errors, warnings
        selected_op_ids = set(payload.target_op_ids)
    else:
        selected_op_ids = event_op_ids

    if payload.mode == "SUPPRESS":
        if all(oid in snapshot.suppressed_op_ids for oid in selected_op_ids):
            errors.append(
                _err(
                    ErrorCode.IMPOSSIBLE_OPERATION,
                    f"COMPENSATE_EVENT '{op_id}' targets operations that are already suppressed.",
                    op_id=op_id,
                    target_event_id=payload.target_event_id,
                )
            )
        else:
            dependents: list[str] = []
            for active_op in available_ops.values():
                if (
                    active_op.op_id == op_id
                    or active_op.op_id in selected_op_ids
                    or active_op.op_id in snapshot.suppressed_op_ids
                ):
                    continue
                op_deps = set(active_op.depends_on_op_ids)
                if active_op.op_type == OpType.UPDATE_CAPTION:
                    op_deps.update(active_op.payload.get("depends_on_op_ids", []))
                if op_deps & selected_op_ids:
                    dependents.append(active_op.op_id)
            sorted_dependents = sorted(set(dependents))
            sorted_selected = sorted(selected_op_ids)
            if sorted_dependents:
                if payload.cascade_policy == "REJECT_IF_DEPENDENTS":
                    errors.append(
                        _err(
                            ErrorCode.DEPENDENCY_CONFLICT,
                            f"COMPENSATE_EVENT '{op_id}' rejected under REJECT_IF_DEPENDENTS "
                            f"due to active dependent operations {sorted_dependents}.",
                            op_id=op_id,
                            target_event_id=payload.target_event_id,
                            dependent_op_ids=sorted_dependents,
                            selected_op_ids=sorted_selected,
                        )
                    )
                else:
                    warnings.append(
                        WarningItem(
                            code="DEPENDENT_OPERATIONS_SKIPPED",
                            message=(
                                f"COMPENSATE_EVENT '{op_id}' suppresses {sorted_selected} in "
                                f"event '{payload.target_event_id}'; active dependent operations "
                                f"{sorted_dependents} will be skipped under "
                                f"WARN_AND_SKIP_DEPENDENTS."
                            ),
                            target_id=payload.target_event_id,
                            details={
                                "op_id": op_id,
                                "target_event_id": payload.target_event_id,
                                "selected_op_ids": sorted_selected,
                                "suppressed_op_ids": sorted_selected,
                                "dependent_op_ids": sorted_dependents,
                                "cascade_policy": payload.cascade_policy,
                            },
                        )
                    )
    else:
        if not (selected_op_ids & snapshot.suppressed_op_ids):
            errors.append(
                _err(
                    ErrorCode.IMPOSSIBLE_OPERATION,
                    f"COMPENSATE_EVENT '{op_id}' REINSTATE targets no suppressed operations.",
                    op_id=op_id,
                    target_event_id=payload.target_event_id,
                )
            )
    return errors, warnings


def _validate_revoke_compensation(
    op_id: str,
    payload: RevokeCompensationOp,
    snapshot: _ActiveHistorySnapshot,
) -> list[ErrorDetail]:
    errors: list[ErrorDetail] = []
    if payload.compensation_id in snapshot.all_existing_comp_ids:
        errors.append(
            _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"REVOKE_COMPENSATION '{op_id}' compensation_id '{payload.compensation_id}' "
                f"already exists.",
                op_id=op_id,
                compensation_id=payload.compensation_id,
            )
        )
    if payload.target_compensation_id not in snapshot.active_comp_events_by_comp_id:
        errors.append(
            _err(
                ErrorCode.COMPENSATION_NOT_FOUND,
                f"REVOKE_COMPENSATION '{op_id}' target_compensation_id "
                f"'{payload.target_compensation_id}' is not in the active branch ancestry.",
                op_id=op_id,
                target_compensation_id=payload.target_compensation_id,
            )
        )
    elif payload.target_compensation_id in snapshot.revoked_comp_ids:
        errors.append(
            _err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"REVOKE_COMPENSATION '{op_id}' target_compensation_id "
                f"'{payload.target_compensation_id}' is already revoked.",
                op_id=op_id,
                target_compensation_id=payload.target_compensation_id,
            )
        )
    return errors


def _validate_single_with_context(
    operation: OperationRecord,
    state: TimelineState,
    snapshot: _ActiveHistorySnapshot,
    context: ValidationContext | None,
    *,
    available_ops: Mapping[str, OperationRecord],
    prior_batch_caption_ids: Collection[str],
    extra_errors: Sequence[ErrorDetail] = (),
) -> OperationValidationResult:
    """Validate one OperationRecord against state, history snapshot, and optional batch context."""
    errors: list[ErrorDetail] = list(extra_errors)
    warnings: list[WarningItem] = []
    op_id = operation.op_id
    op_type = operation.op_type
    raw = {**operation.payload, "op_type": op_type.value}

    if op_type == OpType.CUT_RANGE:
        op_errs, op_warns = _validate_cut_range(
            op_id, CutRangeOp.model_validate(raw), state, context
        )
    elif op_type == OpType.KEEP_ONLY_RANGE:
        op_errs, op_warns = _validate_keep_only_range(
            op_id, KeepOnlyRangeOp.model_validate(raw), state, context
        )
    elif op_type == OpType.REORDER_SEGMENTS:
        op_errs, op_warns = _validate_reorder_segments(
            op_id, ReorderSegmentsOp.model_validate(raw), state, context
        )
    elif op_type == OpType.DUPLICATE_SEGMENT:
        op_errs, op_warns = _validate_duplicate_segment(
            op_id, DuplicateSegmentOp.model_validate(raw), state
        )
    elif op_type == OpType.SET_SPEED:
        op_errs, op_warns = _validate_set_speed(
            op_id, SetSpeedOp.model_validate(raw), state, context
        )
    elif op_type == OpType.MUTE_WORDS:
        op_errs, op_warns = _validate_mute_or_bleep(
            op_id, MuteWordsOp.model_validate(raw), state, context
        )
    elif op_type == OpType.BLEEP_WORDS:
        op_errs, op_warns = _validate_mute_or_bleep(
            op_id, BleepWordsOp.model_validate(raw), state, context
        )
    elif op_type == OpType.ADD_CAPTION:
        op_errs, op_warns = _validate_add_caption(
            op_id, AddCaptionOp.model_validate(raw), state, context
        )
    elif op_type == OpType.UPDATE_CAPTION:
        op_errs, op_warns = _validate_update_caption(
            op_id,
            UpdateCaptionOp.model_validate(raw),
            state,
            available_ops,
            prior_batch_caption_ids,
        )
    elif op_type == OpType.AUTO_CAPTION:
        op_errs, op_warns = _validate_auto_caption(op_id, AutoCaptionOp.model_validate(raw), state)
    elif op_type == OpType.REMOVE_FILLERS:
        op_errs, op_warns = _validate_remove_fillers(
            op_id, RemoveFillersOp.model_validate(raw), state, context
        )
    elif op_type == OpType.REMOVE_SILENCES:
        op_errs, op_warns = _validate_remove_silences(
            op_id, RemoveSilencesOp.model_validate(raw), state, context
        )
    elif op_type == OpType.ADD_BGM_DUCKING:
        op_errs, op_warns = _validate_add_bgm_ducking(
            op_id, AddBgmDuckingOp.model_validate(raw), state, context
        )
    elif op_type == OpType.UNDO:
        op_errs, op_warns = _validate_undo(op_id, UndoOp.model_validate(raw), state), []
    elif op_type == OpType.REDO:
        op_errs, op_warns = _validate_redo(op_id, RedoOp.model_validate(raw), state), []
    elif op_type == OpType.COMPENSATE_EVENT:
        op_errs, op_warns = _validate_compensate_event(
            op_id,
            CompensateEventOp.model_validate(raw),
            snapshot,
            available_ops,
        )
    elif op_type == OpType.REVOKE_COMPENSATION:
        op_errs, op_warns = (
            _validate_revoke_compensation(
                op_id, RevokeCompensationOp.model_validate(raw), snapshot
            ),
            [],
        )
    else:
        op_errs, op_warns = (
            [
                _err(
                    ErrorCode.INVALID_REQUEST,
                    f"Unsupported operation type '{op_type}'.",
                    op_id=op_id,
                )
            ],
            [],
        )

    errors.extend(op_errs)
    warnings.extend(op_warns)
    return OperationValidationResult(
        op_id=op_id,
        op_type=op_type,
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _find_cycle_nodes(batch_deps: Mapping[str, tuple[str, ...]]) -> set[str]:
    """Return all operation IDs participating in or reaching a directed cycle."""
    # 0=unvisited, 1=visiting, 2=visited
    state_map: dict[str, int] = {}
    in_cycle: set[str] = set()

    def dfs(node: str, path: list[str]) -> None:
        state_map[node] = 1
        path.append(node)
        for dep in batch_deps.get(node, ()):
            if dep not in batch_deps:
                continue
            dep_state = state_map.get(dep, 0)
            if dep_state == 1:
                cycle_start = path.index(dep)
                in_cycle.update(path[cycle_start:])
            elif dep_state == 0:
                dfs(dep, path)
        path.pop()
        state_map[node] = 2

    for op_id in batch_deps:
        if state_map.get(op_id, 0) == 0:
            dfs(op_id, [])
    return in_cycle


def validate_operation(
    operation: OperationRecord,
    state: TimelineState,
    *,
    context: ValidationContext | None = None,
) -> OperationValidationResult:
    """Semantically validate a single OperationRecord against a TimelineState."""
    if not isinstance(operation, OperationRecord):
        raise TypeError(f"Expected OperationRecord, got {type(operation).__name__}.")
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if context is not None and not isinstance(context, ValidationContext):
        raise TypeError(f"Expected ValidationContext or None, got {type(context).__name__}.")

    snapshot = _snapshot_active_history(state)
    dep_errors: list[ErrorDetail] = []

    if operation.op_id in snapshot.all_existing_op_ids:
        dep_errors.append(
            _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"Operation '{operation.op_id}' duplicates an existing op_id in history.",
                op_id=operation.op_id,
            )
        )

    for dep_id in operation.depends_on_op_ids:
        if dep_id == operation.op_id:
            dep_errors.append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"Operation '{operation.op_id}' cannot depend on itself.",
                    op_id=operation.op_id,
                    dependency_op_id=dep_id,
                )
            )
        elif dep_id not in snapshot.active_ops_by_id:
            dep_errors.append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"Operation '{operation.op_id}' depends on unavailable op_id '{dep_id}'.",
                    op_id=operation.op_id,
                    dependency_op_id=dep_id,
                )
            )

    return _validate_single_with_context(
        operation,
        state,
        snapshot,
        context,
        available_ops=snapshot.active_ops_by_id,
        prior_batch_caption_ids=(),
        extra_errors=dep_errors,
    )


def validate_operations(
    operations: Sequence[OperationRecord],
    state: TimelineState,
    *,
    context: ValidationContext | None = None,
) -> BatchValidationResult:
    """Semantically validate an ordered sequence of OperationRecords against a TimelineState."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if context is not None and not isinstance(context, ValidationContext):
        raise TypeError(f"Expected ValidationContext or None, got {type(context).__name__}.")

    op_list = list(operations)
    for item in op_list:
        if not isinstance(item, OperationRecord):
            raise TypeError(f"Expected OperationRecord items, got {type(item).__name__}.")

    snapshot = _snapshot_active_history(state)
    batch_errors: list[ErrorDetail] = []
    per_op_dep_errors: dict[int, list[ErrorDetail]] = {idx: [] for idx in range(len(op_list))}

    batch_index_by_id: dict[str, int] = {}
    batch_deps: dict[str, tuple[str, ...]] = {}
    for idx, op in enumerate(op_list):
        if op.op_id in snapshot.all_existing_op_ids:
            per_op_dep_errors[idx].append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"Operation '{op.op_id}' duplicates an existing op_id in history.",
                    op_id=op.op_id,
                )
            )
        if op.op_id in batch_index_by_id:
            err = _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"Duplicate op_id '{op.op_id}' within submitted batch.",
                op_id=op.op_id,
            )
            per_op_dep_errors[idx].append(err)
            batch_errors.append(err)
        else:
            batch_index_by_id[op.op_id] = idx
            batch_deps[op.op_id] = tuple(op.depends_on_op_ids)

    cycle_nodes = _find_cycle_nodes(batch_deps)
    if cycle_nodes:
        batch_errors.append(
            _err(
                ErrorCode.DEPENDENCY_CONFLICT,
                f"Dependency cycle detected among operations {sorted(cycle_nodes)}.",
                cycle_op_ids=sorted(cycle_nodes),
            )
        )

    for idx, op in enumerate(op_list):
        if op.op_id in cycle_nodes:
            per_op_dep_errors[idx].append(
                _err(
                    ErrorCode.DEPENDENCY_CONFLICT,
                    f"Operation '{op.op_id}' participates in a dependency cycle.",
                    op_id=op.op_id,
                    cycle_op_ids=sorted(cycle_nodes),
                )
            )
        for dep_id in op.depends_on_op_ids:
            if dep_id == op.op_id:
                per_op_dep_errors[idx].append(
                    _err(
                        ErrorCode.DEPENDENCY_CONFLICT,
                        f"Operation '{op.op_id}' cannot depend on itself.",
                        op_id=op.op_id,
                        dependency_op_id=dep_id,
                    )
                )
            elif dep_id in snapshot.active_ops_by_id:
                continue
            elif dep_id in batch_index_by_id:
                if batch_index_by_id[dep_id] > idx and op.op_id not in cycle_nodes:
                    per_op_dep_errors[idx].append(
                        _err(
                            ErrorCode.DEPENDENCY_CONFLICT,
                            f"Operation '{op.op_id}' depends on later batch op '{dep_id}'.",
                            op_id=op.op_id,
                            dependency_op_id=dep_id,
                        )
                    )
            else:
                per_op_dep_errors[idx].append(
                    _err(
                        ErrorCode.DEPENDENCY_CONFLICT,
                        f"Operation '{op.op_id}' depends on unavailable op_id '{dep_id}'.",
                        op_id=op.op_id,
                        dependency_op_id=dep_id,
                    )
                )

    results: list[OperationValidationResult] = []
    prior_ops: dict[str, OperationRecord] = dict(snapshot.active_ops_by_id)
    prior_caption_ids: set[str] = set()

    for idx, op in enumerate(op_list):
        op_dep_errors = list(per_op_dep_errors[idx])
        for dep_id in op.depends_on_op_ids:
            if (
                dep_id in batch_index_by_id
                and batch_index_by_id[dep_id] < idx
                and dep_id not in prior_ops
                and op.op_id not in cycle_nodes
            ):
                op_dep_errors.append(
                    _err(
                        ErrorCode.DEPENDENCY_CONFLICT,
                        f"Operation '{op.op_id}' depends on failed batch op '{dep_id}'.",
                        op_id=op.op_id,
                        dependency_op_id=dep_id,
                    )
                )

        res = _validate_single_with_context(
            op,
            state,
            snapshot,
            context,
            available_ops=prior_ops,
            prior_batch_caption_ids=prior_caption_ids,
            extra_errors=op_dep_errors,
        )
        results.append(res)
        if res.valid:
            if op.op_id not in prior_ops:
                prior_ops[op.op_id] = op
            if op.op_type == OpType.ADD_CAPTION and isinstance(op.payload.get("caption_id"), str):
                prior_caption_ids.add(op.payload["caption_id"])

    all_valid = not batch_errors and all(r.valid for r in results)
    return BatchValidationResult(
        valid=all_valid,
        results=tuple(results),
        batch_errors=tuple(batch_errors),
    )
