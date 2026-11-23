"""Branch-aware, immutable, deterministic timeline history engine (M3C.2).

This module wraps the pure stateless M3C.1 projection reducer (`timeline.reducer`) with
append-only audit-event recording, branch-aware cursor management, undo/redo, targeted
compensation/revocation, non-destructive history restoration, and deterministic replay.

Design invariants:
- Pure & non-mutating: never mutates input `TimelineState`, `HistoryStore`, `AuditEvent`,
  `BranchRecord`, or `ValidationContext`.
- Stateless reducer boundary: `timeline.reducer.apply_operation` remains completely pure.
- Append-only history: new edits after undo fork a new branch sharing the exact ancestor
  prefix, preserving the prior redo branch intact.
- Deterministic replay: identical history produces byte-identical canonical state and
  `timeline_hash`.
- Reuses frozen Step 0 contracts, M1 timing, M2 canonical hashing, M3B validation, and
  M3C.1 reduction with zero contract changes and zero new dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from shared.canonical import compute_timeline_hash
from shared.contracts import (
    AuditEvent,
    BranchRecord,
    CompensateEventRecord,
    ErrorCode,
    ErrorDetail,
    FrameInterval,
    HistoryStore,
    OccurrenceSlice,
    OperationRecord,
    OpType,
    PositiveRational,
    ProjectedSegment,
    RevokeCompensationRecord,
    TimelineProjection,
    TimelineState,
    WarningItem,
)
from timeline.reducer import apply_operation, apply_operations
from timeline.timing import (
    SegmentTimingInput,
    build_audio_segment_transforms,
    project_video_segments,
)
from timeline.validation import ValidationContext, validate_operation


@dataclass(frozen=True)
class HistoryResult:
    """Immutable outcome of a timeline history engine command."""

    ok: bool
    state: TimelineState
    event_id: str | None = None
    branch_id: str | None = None
    warnings: tuple[WarningItem, ...] = ()
    errors: tuple[ErrorDetail, ...] = ()


def _err(code: ErrorCode, message: str, **details: object) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=False, details=dict(details))


def _allocate_sequential_id(prefix: str, existing_ids: set[str]) -> str:
    """Deterministically allocate the next collision-free `<prefix>_NNNN` identifier."""
    counter = 1
    while True:
        candidate = f"{prefix}_{counter:04d}"
        if candidate not in existing_ids:
            existing_ids.add(candidate)
            return candidate
        counter += 1


def _all_compensation_ids(history: HistoryStore) -> set[str]:
    ids: set[str] = set()
    for ev in history.audit_events.values():
        if ev.compensation is not None:
            ids.add(ev.compensation.compensation_id)
        if ev.revocation is not None:
            ids.add(ev.revocation.compensation_id)
    return ids


def _all_operation_ids(history: HistoryStore) -> set[str]:
    ids: set[str] = set()
    for ev in history.audit_events.values():
        for op in ev.operations:
            ids.add(op.op_id)
    return ids


def build_genesis_state(
    state: TimelineState,
    *,
    root_segment_id: str = "seg_0001",
) -> TimelineState:
    """Construct the deterministic untouched genesis projection for `state.source`."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")

    duration_frames = state.source.duration_frames
    timing_res = project_video_segments(
        [
            SegmentTimingInput(
                segment_instance_id=root_segment_id,
                src_start_frame=0,
                src_end_frame=duration_frames,
                speed=Fraction(1, 1),
            )
        ]
    )
    row = timing_res.retained_rows[0]
    audio_transform = (
        build_audio_segment_transforms(
            timing_res.retained_rows,
            state.source.fps,
            state.source.sample_rate,
        )[0]
        if state.source.has_audio
        else None
    )

    active_tv = next(
        tv for tv in state.transcript_versions if tv.version == state.active_transcript_version
    )
    word_ids = [
        word.word_id
        for word in active_tv.words
        if word.src_frames.start_frame < duration_frames and word.src_frames.end_frame > 0
    ]

    genesis_seg = ProjectedSegment(
        segment_instance_id=root_segment_id,
        lineage_root_id=root_segment_id,
        src_frames=FrameInterval(start_frame=0, end_frame=duration_frames),
        pres_frames=FrameInterval(start_frame=row.pres_start_frame, end_frame=row.pres_end_frame),
        output_frames=row.output_frames,
        speed=PositiveRational(num=1, den=1),
        audio_transform=audio_transform,
        word_ids=word_ids,
    )
    duration_samples = audio_transform.pres_samples.end_sample if audio_transform else 0
    genesis_proj = TimelineProjection(
        duration_frames=row.output_frames,
        duration_samples=duration_samples,
        segments=[genesis_seg],
        captions=[],
        audio_effects=[],
        music_tracks=[],
    )
    empty_history = HistoryStore(
        audit_events={},
        branches={
            state.history.active_branch_id: BranchRecord(
                branch_id=state.history.active_branch_id,
                event_ids=[],
                cursor=-1,
            )
        },
        active_branch_id=state.history.active_branch_id,
    )
    unhashed = state.model_copy(update={"history": empty_history, "projection": genesis_proj})
    return unhashed.model_copy(update={"timeline_hash": compute_timeline_hash(unhashed)})


def _compute_suppressed_ops(
    active_event_ids: Sequence[str],
    audit_events: dict[str, AuditEvent],
) -> set[str]:
    """Compute the exact set of suppressed op_ids across `active_event_ids`.

    Deterministic precedence rules:
    - Only unrevoked compensations appearing within `active_event_ids` are evaluated.
    - Compensations are evaluated in chronological/causal order along the active branch.
    - An operation targeted by multiple active SUPPRESS compensations remains suppressed
      as long as at least one SUPPRESS compensation remains unrevoked.
    - A REINSTATE compensation only affects operations belonging to its `target_event_id`;
      operations outside `target_event_id` are never unsuppressed by it, preventing
      accidental cancellation of unrelated active SUPPRESS compensations.
    """
    revoked_comp_ids: set[str] = set()
    for eid in active_event_ids:
        ev = audit_events[eid]
        if ev.revocation is not None:
            revoked_comp_ids.add(ev.revocation.target_compensation_id)

    suppressed: set[str] = set()
    for eid in active_event_ids:
        ev = audit_events[eid]
        if ev.compensation is None:
            continue
        if ev.compensation.compensation_id in revoked_comp_ids:
            continue
        target_ev = audit_events.get(ev.compensation.target_event_id)
        if target_ev is None:
            continue
        event_op_ids = {op.op_id for op in target_ev.operations}
        target_ops = (
            [oid for oid in ev.compensation.target_op_ids if oid in event_op_ids]
            if ev.compensation.target_op_ids is not None
            else sorted(event_op_ids)
        )
        if ev.compensation.mode == "SUPPRESS":
            suppressed.update(target_ops)
        else:
            suppressed.difference_update(target_ops)
    return suppressed


def translate_slices_to_active_segments(
    slices: Sequence[OccurrenceSlice],
    state: TimelineState,
) -> tuple[list[OccurrenceSlice] | None, str | None]:
    """Translate occurrence slices referencing missing historical segment instances to active segments.

    Invariants:
    - If a slice's segment_instance_id exists in active projection, retain as-is.
    - Uses ProjectedSegment.lineage_root_id as authoritative lineage root.
    - Matches exact half-open source-frame intervals [start, end).
    - Splits slice across multiple active segments if needed.
    - Strictly verifies that sum of covered frames equals expected frame count. Never broadens or accepts partial coverage.
    - Handles duplicates: slices on .dup segments only match .dup segments; non-dup only match non-dup.
    - Returns (None, error_reason) if coverage is incomplete or ambiguous.
    """
    active_by_id = {s.segment_instance_id: s for s in state.projection.segments}
    translated: list[OccurrenceSlice] = []

    for sl in slices:
        if sl.segment_instance_id in active_by_id:
            active_seg = active_by_id[sl.segment_instance_id]
            if (
                sl.src_frames.start_frame >= active_seg.src_frames.start_frame
                and sl.src_frames.end_frame <= active_seg.src_frames.end_frame
            ):
                translated.append(sl)
                continue

        is_dup_target = ".dup" in sl.segment_instance_id
        root_id = sl.segment_instance_id.split(".")[0]
        slice_start = sl.src_frames.start_frame
        slice_end = sl.src_frames.end_frame
        expected_frames = slice_end - slice_start

        if expected_frames <= 0:
            return (
                None,
                f"Slice {sl.segment_instance_id} has invalid empty interval [{slice_start}, {slice_end}).",
            )

        matching_segs = [
            seg
            for seg in state.projection.segments
            if seg.lineage_root_id == root_id
            and (".dup" in seg.segment_instance_id) == is_dup_target
        ]

        if not matching_segs:
            return (
                None,
                f"No active segments found with lineage root '{root_id}' (dup={is_dup_target}).",
            )

        covered_frames = 0
        slice_parts: list[OccurrenceSlice] = []
        for seg in matching_segs:
            inter_start = max(slice_start, seg.src_frames.start_frame)
            inter_end = min(slice_end, seg.src_frames.end_frame)
            if inter_start < inter_end:
                sub_slice = OccurrenceSlice(
                    segment_instance_id=seg.segment_instance_id,
                    src_frames=FrameInterval(start_frame=inter_start, end_frame=inter_end),
                )
                slice_parts.append(sub_slice)
                covered_frames += inter_end - inter_start

        if covered_frames != expected_frames:
            return None, (
                f"Historical slice {sl.segment_instance_id} [{slice_start}, {slice_end}) "
                f"has incomplete coverage on active timeline (covered {covered_frames}/{expected_frames} frames)."
            )

        translated.extend(slice_parts)

    return translated, None


def translate_op_lineage(
    op: OperationRecord,
    state: TimelineState,
) -> tuple[OperationRecord | None, str | None]:
    """Translate operation slice references if target segments were modified by suppressed history.

    Returns:
        (translated_op, None) if cleanly resolved or no translation needed.
        (None, reason_str) if references cannot be mapped unambiguously.
    """
    if op.op_type in (OpType.SET_SPEED, OpType.CUT_RANGE, OpType.KEEP_ONLY_RANGE):
        slices_raw = op.payload.get("target_slices", [])
        if not slices_raw:
            return op, None
        slices = [
            s if isinstance(s, OccurrenceSlice) else OccurrenceSlice.model_validate(s)
            for s in slices_raw
        ]
        new_slices, err = translate_slices_to_active_segments(slices, state)
        if err is not None:
            return None, err
        if new_slices is not None and new_slices != slices:
            new_payload = dict(op.payload)
            new_payload["target_slices"] = [s.model_dump(mode="json") for s in new_slices]
            return (
                OperationRecord(
                    op_id=op.op_id,
                    op_type=op.op_type,
                    depends_on_op_ids=op.depends_on_op_ids,
                    payload=new_payload,
                ),
                None,
            )

    elif op.op_type == OpType.REORDER_SEGMENTS:
        slices_raw = op.payload.get("move_slices", [])
        if not slices_raw:
            return op, None
        slices = [
            s if isinstance(s, OccurrenceSlice) else OccurrenceSlice.model_validate(s)
            for s in slices_raw
        ]
        new_slices, err = translate_slices_to_active_segments(slices, state)
        if err is not None:
            return None, err
        if new_slices is not None and new_slices != slices:
            new_payload = dict(op.payload)
            new_payload["move_slices"] = [s.model_dump(mode="json") for s in new_slices]
            return (
                OperationRecord(
                    op_id=op.op_id,
                    op_type=op.op_type,
                    depends_on_op_ids=op.depends_on_op_ids,
                    payload=new_payload,
                ),
                None,
            )

    elif op.op_type == OpType.DUPLICATE_SEGMENT:
        slices_raw = op.payload.get("source_slices", [])
        if not slices_raw:
            return op, None
        slices = [
            s if isinstance(s, OccurrenceSlice) else OccurrenceSlice.model_validate(s)
            for s in slices_raw
        ]
        new_slices, err = translate_slices_to_active_segments(slices, state)
        if err is not None:
            return None, err
        if new_slices is not None and new_slices != slices:
            new_payload = dict(op.payload)
            new_payload["source_slices"] = [s.model_dump(mode="json") for s in new_slices]
            return (
                OperationRecord(
                    op_id=op.op_id,
                    op_type=op.op_type,
                    depends_on_op_ids=op.depends_on_op_ids,
                    payload=new_payload,
                ),
                None,
            )

    return op, None


def replay_history(
    state: TimelineState,
    *,
    genesis_state: TimelineState | None = None,
    context: ValidationContext | None = None,
) -> HistoryResult:
    """Deterministically replay the active branch up to its cursor from genesis projection."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if genesis_state is not None and not isinstance(genesis_state, TimelineState):
        raise TypeError(f"Expected TimelineState or None, got {type(genesis_state).__name__}.")
    if context is not None and not isinstance(context, ValidationContext):
        raise TypeError(f"Expected ValidationContext or None, got {type(context).__name__}.")

    base = genesis_state if genesis_state is not None else build_genesis_state(state)
    history = state.history
    branch = history.branches[history.active_branch_id]
    active_event_ids = list(branch.event_ids[: branch.cursor + 1])
    audit_events = dict(history.audit_events)
    suppressed_ops = _compute_suppressed_ops(active_event_ids, audit_events)

    replay_events: dict[str, AuditEvent] = {}
    replay_branch_ids: list[str] = []
    replay_state = state.model_copy(
        update={
            "projection": base.projection,
            "history": HistoryStore(
                audit_events={},
                branches={
                    branch.branch_id: BranchRecord(
                        branch_id=branch.branch_id,
                        event_ids=[],
                        cursor=-1,
                    )
                },
                active_branch_id=branch.branch_id,
            ),
        }
    )

    skipped_ops: set[str] = set(suppressed_ops)
    warnings: list[WarningItem] = []

    for eid in active_event_ids:
        ev = audit_events[eid]
        if ev.event_kind == "EDIT":
            for op in ev.operations:
                if op.op_id in suppressed_ops:
                    continue
                op_deps = set(op.depends_on_op_ids)
                if op.op_type == OpType.UPDATE_CAPTION:
                    op_deps.update(op.payload.get("depends_on_op_ids", []))
                blocked_deps = sorted(op_deps & skipped_ops)
                if blocked_deps:
                    skipped_ops.add(op.op_id)
                    warnings.append(
                        WarningItem(
                            code="DEPENDENT_OPERATIONS_SKIPPED",
                            message=(
                                f"Skipped operation '{op.op_id}' during replay because "
                                f"dependencies {blocked_deps} were suppressed."
                            ),
                            target_id=op.op_id,
                            details={
                                "op_id": op.op_id,
                                "event_id": eid,
                                "blocked_by_op_ids": blocked_deps,
                            },
                        )
                    )
                    continue

                translated_op, unmap_reason = translate_op_lineage(op, replay_state)
                if translated_op is None:
                    cascade_policy = "WARN_AND_SKIP_DEPENDENTS"
                    for active_eid in active_event_ids:
                        a_ev = audit_events.get(active_eid)
                        if (
                            a_ev
                            and a_ev.compensation
                            and a_ev.compensation.cascade_policy == "REJECT_IF_DEPENDENTS"
                        ):
                            cascade_policy = "REJECT_IF_DEPENDENTS"
                            break

                    if cascade_policy == "REJECT_IF_DEPENDENTS":
                        return HistoryResult(
                            ok=False,
                            state=state,
                            branch_id=branch.branch_id,
                            warnings=tuple(warnings),
                            errors=(
                                _err(
                                    ErrorCode.DEPENDENCY_CONFLICT,
                                    f"Operation '{op.op_id}' could not be safely mapped to active timeline: {unmap_reason}",
                                    op_id=op.op_id,
                                ),
                            ),
                        )
                    else:
                        skipped_ops.add(op.op_id)
                        warnings.append(
                            WarningItem(
                                code="DEPENDENT_OPERATIONS_SKIPPED",
                                message=(
                                    f"Skipped operation '{op.op_id}' during replay because "
                                    f"target source range is missing or incomplete: {unmap_reason}"
                                ),
                                target_id=op.op_id,
                                details={"op_id": op.op_id, "reason": unmap_reason},
                            )
                        )
                        continue

                step = apply_operation(translated_op, replay_state, context=context)
                warnings.extend(step.warnings)
                if not step.ok:
                    return HistoryResult(
                        ok=False,
                        state=state,
                        branch_id=branch.branch_id,
                        warnings=tuple(warnings),
                        errors=step.errors,
                    )
                replay_state = step.state

        # Advance the replay-prefix history so subsequent events see exact ancestor history.
        replay_events[eid] = ev.model_copy(update={"branch_id": branch.branch_id})
        replay_branch_ids.append(eid)
        prefix_history = HistoryStore(
            audit_events=dict(replay_events),
            branches={
                branch.branch_id: BranchRecord(
                    branch_id=branch.branch_id,
                    event_ids=list(replay_branch_ids),
                    cursor=len(replay_branch_ids) - 1,
                )
            },
            active_branch_id=branch.branch_id,
        )
        replay_state = replay_state.model_copy(update={"history": prefix_history})

    unhashed_final = state.model_copy(update={"projection": replay_state.projection})
    final_hash = compute_timeline_hash(unhashed_final)
    final_state = unhashed_final.model_copy(update={"timeline_hash": final_hash})
    return HistoryResult(
        ok=True,
        state=final_state,
        branch_id=branch.branch_id,
        warnings=tuple(warnings),
        errors=(),
    )


def _append_event_to_history(
    history: HistoryStore,
    *,
    event_kind: str,
    instruction_text: str,
    operations: Sequence[OperationRecord] = (),
    compensation: CompensateEventRecord | None = None,
    revocation: RevokeCompensationRecord | None = None,
) -> tuple[HistoryStore, str, str]:
    """Append an immutable AuditEvent, forking a new branch if the active branch has redo."""
    existing_event_ids = set(history.audit_events.keys())
    existing_branch_ids = set(history.branches.keys())
    active_branch = history.branches[history.active_branch_id]
    prefix = list(active_branch.event_ids[: active_branch.cursor + 1])
    parent_event_id = prefix[-1] if prefix else None

    if active_branch.redo_available:
        target_branch_id = _allocate_sequential_id("br", existing_branch_ids)
    else:
        target_branch_id = active_branch.branch_id

    new_event_id = _allocate_sequential_id("ev", existing_event_ids)
    new_event = AuditEvent(
        event_id=new_event_id,
        parent_event_id=parent_event_id,
        branch_id=target_branch_id,
        event_kind=event_kind,  # type: ignore[arg-type]
        instruction_text=instruction_text,
        operations=list(operations),
        compensation=compensation,
        revocation=revocation,
    )

    new_events = dict(history.audit_events)
    new_events[new_event_id] = new_event

    new_branches = dict(history.branches)
    new_branch_events = [*prefix, new_event_id]
    new_branches[target_branch_id] = BranchRecord(
        branch_id=target_branch_id,
        event_ids=new_branch_events,
        cursor=len(new_branch_events) - 1,
    )
    new_history = HistoryStore(
        audit_events=new_events,
        branches=new_branches,
        active_branch_id=target_branch_id,
    )
    return new_history, new_event_id, target_branch_id


def record_edit(
    state: TimelineState,
    operations: Sequence[OperationRecord],
    instruction_text: str,
    *,
    context: ValidationContext | None = None,
) -> HistoryResult:
    """Validate, apply, and record timeline-edit operations as a new immutable EDIT event."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if not isinstance(instruction_text, str) or not instruction_text:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            errors=(_err(ErrorCode.INVALID_REQUEST, "instruction_text must be a non-empty str."),),
        )

    op_list = list(operations)
    if not op_list:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            errors=(
                _err(ErrorCode.INVALID_REQUEST, "EDIT event requires at least one operation."),
            ),
        )

    existing_op_ids = _all_operation_ids(state.history)
    seen_batch: set[str] = set()
    for op in op_list:
        if not isinstance(op, OperationRecord):
            raise TypeError(f"Expected OperationRecord items, got {type(op).__name__}.")
        if op.op_id in existing_op_ids or op.op_id in seen_batch:
            return HistoryResult(
                ok=False,
                state=state,
                branch_id=state.history.active_branch_id,
                errors=(
                    _err(
                        ErrorCode.DEPENDENCY_CONFLICT,
                        f"Duplicate op_id '{op.op_id}' cannot be recorded.",
                        op_id=op.op_id,
                    ),
                ),
            )
        seen_batch.add(op.op_id)

    reduced = apply_operations(op_list, state, context=context)
    if not reduced.ok:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            warnings=reduced.warnings,
            errors=reduced.errors,
        )

    new_history, new_event_id, target_branch_id = _append_event_to_history(
        state.history,
        event_kind="EDIT",
        instruction_text=instruction_text,
        operations=op_list,
    )
    unhashed = reduced.state.model_copy(update={"history": new_history})
    final_state = unhashed.model_copy(update={"timeline_hash": compute_timeline_hash(unhashed)})
    return HistoryResult(
        ok=True,
        state=final_state,
        event_id=new_event_id,
        branch_id=target_branch_id,
        warnings=reduced.warnings,
        errors=(),
    )


def undo(
    state: TimelineState,
    steps: int = 1,
    *,
    genesis_state: TimelineState | None = None,
    context: ValidationContext | None = None,
) -> HistoryResult:
    """Move the active branch cursor back `steps` events and deterministically replay."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            errors=(
                _err(ErrorCode.INVALID_REQUEST, f"UNDO steps must be int >= 1, got {steps!r}."),
            ),
        )

    op_id = _allocate_sequential_id("cmd_undo", _all_operation_ids(state.history))
    val = validate_operation(
        OperationRecord(op_id=op_id, op_type=OpType.UNDO, payload={"steps": steps}),
        state,
        context=context,
    )
    if not val.valid:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            warnings=val.warnings,
            errors=val.errors,
        )

    branch = state.history.branches[state.history.active_branch_id]
    new_branch = branch.model_copy(update={"cursor": branch.cursor - steps})
    new_branches = dict(state.history.branches)
    new_branches[branch.branch_id] = new_branch
    new_history = state.history.model_copy(update={"branches": new_branches})
    cursor_state = state.model_copy(update={"history": new_history})

    replayed = replay_history(cursor_state, genesis_state=genesis_state, context=context)
    if not replayed.ok:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=branch.branch_id,
            warnings=replayed.warnings,
            errors=replayed.errors,
        )
    return replayed


def redo(
    state: TimelineState,
    steps: int = 1,
    *,
    genesis_state: TimelineState | None = None,
    context: ValidationContext | None = None,
) -> HistoryResult:
    """Move the active branch cursor forward `steps` events and deterministically replay."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            errors=(
                _err(ErrorCode.INVALID_REQUEST, f"REDO steps must be int >= 1, got {steps!r}."),
            ),
        )

    op_id = _allocate_sequential_id("cmd_redo", _all_operation_ids(state.history))
    val = validate_operation(
        OperationRecord(op_id=op_id, op_type=OpType.REDO, payload={"steps": steps}),
        state,
        context=context,
    )
    if not val.valid:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            warnings=val.warnings,
            errors=val.errors,
        )

    branch = state.history.branches[state.history.active_branch_id]
    new_branch = branch.model_copy(update={"cursor": branch.cursor + steps})
    new_branches = dict(state.history.branches)
    new_branches[branch.branch_id] = new_branch
    new_history = state.history.model_copy(update={"branches": new_branches})
    cursor_state = state.model_copy(update={"history": new_history})

    replayed = replay_history(cursor_state, genesis_state=genesis_state, context=context)
    if not replayed.ok:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=branch.branch_id,
            warnings=replayed.warnings,
            errors=replayed.errors,
        )
    return replayed


def compensate_event(
    state: TimelineState,
    target_event_id: str,
    *,
    mode: str = "SUPPRESS",
    target_op_ids: Sequence[str] | None = None,
    cascade_policy: str = "WARN_AND_SKIP_DEPENDENTS",
    instruction_text: str = "Compensate event",
    compensation_id: str | None = None,
    genesis_state: TimelineState | None = None,
    context: ValidationContext | None = None,
) -> HistoryResult:
    """Append an immutable COMPENSATE_EVENT (SUPPRESS/REINSTATE) and deterministically replay."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")

    comp_id = (
        compensation_id
        if compensation_id is not None
        else _allocate_sequential_id("comp", _all_compensation_ids(state.history))
    )
    op_id = _allocate_sequential_id("cmd_comp", _all_operation_ids(state.history))
    payload: dict[str, object] = {
        "compensation_id": comp_id,
        "target_event_id": target_event_id,
        "mode": mode,
        "cascade_policy": cascade_policy,
    }
    if target_op_ids is not None:
        payload["target_op_ids"] = list(target_op_ids)

    try:
        comp_op = OperationRecord(op_id=op_id, op_type=OpType.COMPENSATE_EVENT, payload=payload)
    except ValueError as exc:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            errors=(_err(ErrorCode.INVALID_REQUEST, str(exc)),),
        )

    val = validate_operation(comp_op, state, context=context)
    if not val.valid:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            warnings=val.warnings,
            errors=val.errors,
        )

    comp_record = CompensateEventRecord(
        compensation_id=comp_id,
        target_event_id=target_event_id,
        target_op_ids=list(target_op_ids) if target_op_ids is not None else None,
        mode=mode,  # type: ignore[arg-type]
        cascade_policy=cascade_policy,  # type: ignore[arg-type]
    )
    new_history, new_event_id, target_branch_id = _append_event_to_history(
        state.history,
        event_kind="COMPENSATE_EVENT",
        instruction_text=instruction_text,
        compensation=comp_record,
    )
    next_state = state.model_copy(update={"history": new_history})
    replayed = replay_history(next_state, genesis_state=genesis_state, context=context)
    if not replayed.ok:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            warnings=(*val.warnings, *replayed.warnings),
            errors=replayed.errors,
        )
    return HistoryResult(
        ok=True,
        state=replayed.state,
        event_id=new_event_id,
        branch_id=target_branch_id,
        warnings=(*val.warnings, *replayed.warnings),
        errors=(),
    )


def revoke_compensation(
    state: TimelineState,
    target_compensation_id: str,
    *,
    instruction_text: str = "Revoke compensation",
    compensation_id: str | None = None,
    genesis_state: TimelineState | None = None,
    context: ValidationContext | None = None,
) -> HistoryResult:
    """Append an immutable REVOKE_COMPENSATION event and deterministically replay."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")

    rev_id = (
        compensation_id
        if compensation_id is not None
        else _allocate_sequential_id("rev", _all_compensation_ids(state.history))
    )
    op_id = _allocate_sequential_id("cmd_rev", _all_operation_ids(state.history))
    try:
        rev_op = OperationRecord(
            op_id=op_id,
            op_type=OpType.REVOKE_COMPENSATION,
            payload={
                "compensation_id": rev_id,
                "target_compensation_id": target_compensation_id,
            },
        )
    except ValueError as exc:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            errors=(_err(ErrorCode.INVALID_REQUEST, str(exc)),),
        )

    val = validate_operation(rev_op, state, context=context)
    if not val.valid:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            warnings=val.warnings,
            errors=val.errors,
        )

    rev_record = RevokeCompensationRecord(
        compensation_id=rev_id,
        target_compensation_id=target_compensation_id,
    )
    new_history, new_event_id, target_branch_id = _append_event_to_history(
        state.history,
        event_kind="REVOKE_COMPENSATION",
        instruction_text=instruction_text,
        revocation=rev_record,
    )
    next_state = state.model_copy(update={"history": new_history})
    replayed = replay_history(next_state, genesis_state=genesis_state, context=context)
    if not replayed.ok:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=state.history.active_branch_id,
            warnings=(*val.warnings, *replayed.warnings),
            errors=replayed.errors,
        )
    return HistoryResult(
        ok=True,
        state=replayed.state,
        event_id=new_event_id,
        branch_id=target_branch_id,
        warnings=(*val.warnings, *replayed.warnings),
        errors=(),
    )


def restore_to_event(
    state: TimelineState,
    target_event_id: str | None,
    *,
    genesis_state: TimelineState | None = None,
    context: ValidationContext | None = None,
) -> HistoryResult:
    """Restore an earlier history state on the active branch while preserving all events.

    Architectural classification:
    - `restore_to_event` is intentionally a cursor-navigation operation, NOT an audit event.
    - It adjusts `active_branch.cursor` to point to `target_event_id` (or `-1` for genesis)
      and deterministically replays the projection from genesis up to that cursor position.
    - It preserves every existing audit event in `HistoryStore.audit_events` and `branch.event_ids`,
      so subsequent `redo()` recovers subsequent events and new edits fork a new branch
      while preserving prior branches intact.
    - Invalid and non-ancestor targets (including events residing solely on alternate branches)
      are rejected without state mutation.
    """
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")

    branch = state.history.branches[state.history.active_branch_id]
    if target_event_id is not None and (
        isinstance(target_event_id, bool)
        or not isinstance(target_event_id, str)
        or not target_event_id
    ):
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=branch.branch_id,
            errors=(
                _err(
                    ErrorCode.INVALID_REQUEST,
                    f"Restore target_event_id must be None or a non-empty str, got {target_event_id!r}.",
                    target_event_id=target_event_id,
                ),
            ),
        )

    if target_event_id is None:
        new_cursor = -1
    else:
        if target_event_id not in branch.event_ids:
            return HistoryResult(
                ok=False,
                state=state,
                branch_id=branch.branch_id,
                errors=(
                    _err(
                        ErrorCode.EVENT_NOT_FOUND,
                        f"Restore target event '{target_event_id}' not found on active "
                        f"branch '{branch.branch_id}'.",
                        target_event_id=target_event_id,
                        branch_id=branch.branch_id,
                    ),
                ),
            )
        new_cursor = branch.event_ids.index(target_event_id)

    new_branch = branch.model_copy(update={"cursor": new_cursor})
    new_branches = dict(state.history.branches)
    new_branches[branch.branch_id] = new_branch
    new_history = state.history.model_copy(update={"branches": new_branches})
    restored_cursor_state = state.model_copy(update={"history": new_history})

    replayed = replay_history(restored_cursor_state, genesis_state=genesis_state, context=context)
    if not replayed.ok:
        return HistoryResult(
            ok=False,
            state=state,
            branch_id=branch.branch_id,
            warnings=replayed.warnings,
            errors=replayed.errors,
        )
    return replayed
