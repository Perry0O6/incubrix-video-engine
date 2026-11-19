"""Pure, deterministic content-anchor resolution against a TimelineState.

This module resolves a frozen `ContentAnchor` into exact half-open `OccurrenceSlice`
results without mutating input models, touching external state, or using floating-point
frame arithmetic.

Key invariants:
- Complete transcript correction-chain integrity is validated across all versions `1..N`
  before resolving word lineage (every parent word accounted for, no unknown correction
  sources, no duplicate source/target mappings).
- Stable transcript `word_id`s and explicit `WordCorrectionEntry` chains are authoritative.
  Text similarity, fuzzy matching, and arbitrary occurrence selection are never used.
- Range-based anchors are unambiguously identified by empty `original_word_outcomes`
  (and empty `original_word_lineage` / `word_ids`) as enforced by `ContentAnchor`.
  Word-based anchors (`bool(anchor.original_word_outcomes)`) never silently fall back
  to `fallback_src_frames` on resolution failure.
- Ambiguous origin versions that yield conflicting forward resolutions fail closed with
  `INVALID_TRANSCRIPT_CORRECTION` rather than silently selecting an arbitrary candidate.
- `time_policy == "current"` resolves against `state.active_transcript_version` and
  `state.projection.segments`.
- `time_policy == "original"` preserves the anchor's `transcript_version` and original
  word `src_frames` identity while validating forward lineage to `active_transcript_version`
  and resolving only against occurrences remaining in `state.projection.segments` (never
  resurrecting cut or deleted content).
- Word-based projection resolution requires explicit `ProjectedSegment.word_ids` membership
  in addition to non-empty `src_frames` intersection.
- Zero-frame quantization elision (via `elided_zero_frame_segment_ids`) preserves the
  anchor's `BOUND`/`PARTIAL` status using `elide_anchor_for_zero_frame_segment()` and
  is never misclassified as `HIDDEN_BY_CUT`.
- A word that undergoes `SPLIT` followed by deletion of all but one descendant without
  a genuine `MERGED` correction cannot be faithfully represented by the frozen
  `WordMigrationOutcome` contract and fails deterministically with
  `INVALID_TRANSCRIPT_CORRECTION`.

Limitation note:
`ProjectedSegment` exposes `src_frames` and `word_ids`, while `WordToken` exposes
`src_frames`. When a word spans a segment boundary, the defensible exact slice is the
half-open intersection `intersect(word.src_frames, segment.src_frames)` conditioned on
word-ID membership in `segment.word_ids`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from shared.contracts import (
    AnchorStatus,
    ContentAnchor,
    ErrorCode,
    ErrorDetail,
    FrameInterval,
    OccurrenceSlice,
    ProjectedSegment,
    TimelineState,
    TimePolicy,
    TranscriptVersion,
    WarningItem,
    WordCorrectionEntry,
    WordMigrationOutcome,
    WordToken,
)
from timeline.intervals import IntInterval, intersect
from timeline.timing import elide_anchor_for_zero_frame_segment

ResolutionStatus = Literal[
    "BOUND",
    "PARTIAL",
    "HIDDEN_BY_CUT",
    "ORPHANED_BY_TRANSCRIPT",
    "FAILED",
]


@dataclass(frozen=True)
class AnchorResolutionResult:
    """Immutable structured result of deterministic anchor resolution."""

    anchor_id: str
    ok: bool
    status: ResolutionStatus
    time_policy: TimePolicy
    resolved_transcript_version: int | None
    is_range_anchor: bool
    resolved_word_ids: tuple[str, ...]
    original_word_outcomes: Mapping[str, WordMigrationOutcome]
    original_word_lineage: Mapping[str, tuple[str, ...]]
    slices: tuple[OccurrenceSlice, ...]
    warnings: tuple[WarningItem, ...] = ()
    error: ErrorDetail | None = None


def _failure_result(
    *,
    anchor: ContentAnchor,
    state: TimelineState,
    code: ErrorCode,
    message: str,
    details: dict[str, object],
    resolved_transcript_version: int | None = None,
    is_range_anchor: bool = False,
) -> AnchorResolutionResult:
    """Build a deterministic failed resolution result with canonical ErrorDetail."""
    return AnchorResolutionResult(
        anchor_id=anchor.anchor_id,
        ok=False,
        status="FAILED",
        time_policy=state.time_policy,
        resolved_transcript_version=resolved_transcript_version,
        is_range_anchor=is_range_anchor,
        resolved_word_ids=(),
        original_word_outcomes=MappingProxyType({}),
        original_word_lineage=MappingProxyType({}),
        slices=(),
        warnings=(),
        error=ErrorDetail(
            code=code,
            message=message,
            retryable=False,
            details=details,
        ),
    )


def _to_int_interval(interval: FrameInterval) -> IntInterval:
    return IntInterval(start=interval.start_frame, end=interval.end_frame)


def _words_by_id(version: TranscriptVersion) -> dict[str, WordToken]:
    return {word.word_id: word for word in version.words}


def _source_entry_map(version: TranscriptVersion) -> dict[str, WordCorrectionEntry]:
    mapping: dict[str, WordCorrectionEntry] = {}
    for entry in version.correction_entries:
        for src_id in entry.source_word_ids:
            mapping[src_id] = entry
    return mapping


def _validate_transcript_chain_integrity(
    state: TimelineState,
    anchor: ContentAnchor,
) -> ErrorDetail | None:
    """Validate complete correction-chain integrity across all transcript versions 1..N."""
    versions = state.transcript_versions
    if not versions:
        return ErrorDetail(
            code=ErrorCode.NO_TRANSCRIPT_AVAILABLE,
            message="TimelineState contains no transcript versions.",
            retryable=False,
            details={"anchor_id": anchor.anchor_id},
        )

    versions_by_num: dict[int, TranscriptVersion] = {}
    for tv in versions:
        if tv.version in versions_by_num:
            return ErrorDetail(
                code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                message=f"Duplicate transcript version {tv.version} in TimelineState.",
                retryable=False,
                details={"anchor_id": anchor.anchor_id, "transcript_version": tv.version},
            )
        versions_by_num[tv.version] = tv

    expected = list(range(1, len(versions) + 1))
    if sorted(versions_by_num.keys()) != expected:
        return ErrorDetail(
            code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
            message=(
                f"Transcript versions must be contiguous 1..{len(versions)}, "
                f"got {sorted(versions_by_num.keys())}."
            ),
            retryable=False,
            details={
                "anchor_id": anchor.anchor_id,
                "available_versions": sorted(versions_by_num.keys()),
            },
        )

    if state.active_transcript_version not in versions_by_num:
        return ErrorDetail(
            code=ErrorCode.NO_TRANSCRIPT_AVAILABLE,
            message=(
                f"active_transcript_version {state.active_transcript_version} "
                f"not present in transcript_versions."
            ),
            retryable=False,
            details={
                "anchor_id": anchor.anchor_id,
                "active_transcript_version": state.active_transcript_version,
            },
        )

    v1 = versions_by_num[1]
    if v1.parent_version is not None or v1.correction_entries:
        return ErrorDetail(
            code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
            message="TranscriptVersion 1 must have parent_version=None and empty corrections.",
            retryable=False,
            details={"anchor_id": anchor.anchor_id, "transcript_version": 1},
        )

    for v_num in range(2, len(versions) + 1):
        parent_tv = versions_by_num[v_num - 1]
        curr_tv = versions_by_num[v_num]

        if curr_tv.parent_version != v_num - 1:
            return ErrorDetail(
                code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                message=(
                    f"TranscriptVersion {v_num} has parent_version={curr_tv.parent_version}, "
                    f"expected {v_num - 1}."
                ),
                retryable=False,
                details={"anchor_id": anchor.anchor_id, "transcript_version": v_num},
            )

        if not curr_tv.correction_entries:
            return ErrorDetail(
                code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                message=f"TranscriptVersion {v_num} has empty correction_entries.",
                retryable=False,
                details={"anchor_id": anchor.anchor_id, "transcript_version": v_num},
            )

        parent_ids = {w.word_id for w in parent_tv.words}
        curr_ids = {w.word_id for w in curr_tv.words}
        covered_sources: list[str] = []
        covered_targets: list[str] = []
        for entry in curr_tv.correction_entries:
            covered_sources.extend(entry.source_word_ids)
            covered_targets.extend(entry.target_word_ids)

        if len(covered_sources) != len(set(covered_sources)):
            return ErrorDetail(
                code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                message=f"TranscriptVersion {v_num} maps a parent word_id more than once.",
                retryable=False,
                details={"anchor_id": anchor.anchor_id, "transcript_version": v_num},
            )

        missing_sources = sorted(parent_ids - set(covered_sources))
        unknown_sources = sorted(set(covered_sources) - parent_ids)
        if missing_sources or unknown_sources:
            return ErrorDetail(
                code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                message=(
                    f"TranscriptVersion {v_num} correction_entries do not match parent "
                    f"transcript version {v_num - 1}: missing={missing_sources}, "
                    f"unknown={unknown_sources}."
                ),
                retryable=False,
                details={
                    "anchor_id": anchor.anchor_id,
                    "transcript_version": v_num,
                    "missing_source_word_ids": missing_sources,
                    "unknown_source_word_ids": unknown_sources,
                },
            )

        if len(covered_targets) != len(set(covered_targets)) or set(covered_targets) != curr_ids:
            return ErrorDetail(
                code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                message=(
                    f"TranscriptVersion {v_num} correction_entries targets do not exactly "
                    f"match TranscriptVersion.words."
                ),
                retryable=False,
                details={"anchor_id": anchor.anchor_id, "transcript_version": v_num},
            )

    return None


def _trace_descendants_forward(
    orig_id: str,
    start_version: int,
    end_version: int,
    versions_by_num: Mapping[int, TranscriptVersion],
) -> tuple[tuple[str, ...], bool, bool]:
    """Trace surviving descendant IDs forward and record whether SPLIT or MERGED occurred."""
    if start_version == end_version:
        return (orig_id,), False, False

    current_ids: list[str] = [orig_id]
    saw_split = False
    saw_merge = False

    for version_num in range(start_version + 1, end_version + 1):
        entry_by_src = _source_entry_map(versions_by_num[version_num])
        next_ids: list[str] = []
        seen: set[str] = set()
        for cid in current_ids:
            entry = entry_by_src.get(cid)
            if entry is None:
                raise ValueError(
                    f"Word ID {cid!r} missing from correction_entries in version {version_num}."
                )
            if entry.kind == "SPLIT":
                saw_split = True
            elif entry.kind == "MERGED":
                saw_merge = True
            for tid in entry.target_word_ids:
                if tid not in seen:
                    seen.add(tid)
                    next_ids.append(tid)
        current_ids = next_ids

    return tuple(current_ids), saw_split, saw_merge


def _classify_word_lineage(
    orig_id: str,
    targets: tuple[str, ...],
    *,
    saw_split: bool,
    saw_merge: bool,
) -> WordMigrationOutcome:
    """Classify traced descendants under the frozen WordMigrationOutcome contract.

    Raises ValueError when a SPLIT undergoes partial descendant deletion leaving a
    single surviving descendant without a genuine MERGED correction, because no
    frozen WordMigrationOutcome value can represent that state faithfully.
    """
    if not targets:
        return "DELETED"
    if len(targets) >= 2:
        return "SPLIT"
    if targets == (orig_id,) and not saw_split and not saw_merge:
        return "PRESERVED"
    if saw_merge:
        return "MERGED"
    raise ValueError(
        f"Word {orig_id!r} underwent SPLIT followed by partial descendant deletion "
        f"leaving single descendant {targets[0]!r} without a MERGED correction; "
        f"lineage cannot be represented under the frozen WordMigrationOutcome contract."
    )


def _trace_word_forward(
    orig_id: str,
    start_version: int,
    end_version: int,
    versions_by_num: Mapping[int, TranscriptVersion],
) -> tuple[tuple[str, ...], WordMigrationOutcome]:
    """Trace a single word ID forward through explicit transcript correction entries."""
    targets, saw_split, saw_merge = _trace_descendants_forward(
        orig_id,
        start_version,
        end_version,
        versions_by_num,
    )
    outcome = _classify_word_lineage(
        orig_id,
        targets,
        saw_split=saw_split,
        saw_merge=saw_merge,
    )
    return targets, outcome


def _find_consistent_origin_versions(
    anchor: ContentAnchor,
    versions_by_num: Mapping[int, TranscriptVersion],
) -> list[int]:
    """Find all transcript versions <= anchor.transcript_version consistent with stored lineage."""
    anchor_v = anchor.transcript_version
    orig_ids = sorted(anchor.original_word_outcomes.keys())

    matching_versions: list[int] = []
    for candidate_v in range(1, anchor_v + 1):
        candidate_words = _words_by_id(versions_by_num[candidate_v])
        if not all(oid in candidate_words for oid in orig_ids):
            continue

        all_match = True
        for oid in orig_ids:
            try:
                derived_targets, derived_outcome = _trace_word_forward(
                    oid,
                    candidate_v,
                    anchor_v,
                    versions_by_num,
                )
            except ValueError:
                all_match = False
                break
            stored_targets = anchor.original_word_lineage[oid]
            stored_outcome = anchor.original_word_outcomes[oid]
            if set(derived_targets) != set(stored_targets) or derived_outcome != stored_outcome:
                all_match = False
                break

        if all_match:
            matching_versions.append(candidate_v)

    return matching_versions


def _select_candidate_segments(
    anchor: ContentAnchor,
    state: TimelineState,
) -> tuple[list[tuple[int, ProjectedSegment]], bool]:
    """Return `(projection_index, segment)` pairs respecting `occurrence_scope`.

    Returns `(segments, missing_specific_instance)`.
    """
    indexed = list(enumerate(state.projection.segments))
    if anchor.occurrence_scope == "ALL_OCCURRENCES":
        return indexed, False

    target_id = anchor.target_segment_instance_id
    matches = [(idx, seg) for idx, seg in indexed if seg.segment_instance_id == target_id]
    if not matches:
        return [], True
    return matches, False


def _sort_slices(
    indexed_slices: list[tuple[int, OccurrenceSlice]],
) -> tuple[OccurrenceSlice, ...]:
    """Deduplicate and order slices deterministically.

    Ordering key:
    1. projection segment order,
    2. source-frame start,
    3. source-frame end,
    4. segment instance ID.
    """
    unique: dict[tuple[int, int, int, str], OccurrenceSlice] = {}
    for seg_idx, item in indexed_slices:
        key = (
            seg_idx,
            item.src_frames.start_frame,
            item.src_frames.end_frame,
            item.segment_instance_id,
        )
        unique[key] = item
    return tuple(unique[key] for key in sorted(unique.keys()))


def _handle_quantization_elision(
    *,
    anchor: ContentAnchor,
    state: TimelineState,
    resolved_v: int,
    is_range_anchor: bool,
    resolved_word_ids: tuple[str, ...],
    outcomes: Mapping[str, WordMigrationOutcome],
    lineage: Mapping[str, tuple[str, ...]],
    derived_status: AnchorStatus,
    elided_segment_id: str,
) -> AnchorResolutionResult:
    """Preserve BOUND/PARTIAL status and emit ANCHOR_ELIDED_BY_QUANTIZATION."""
    if anchor.status in ("BOUND", "PARTIAL"):
        _, warning = elide_anchor_for_zero_frame_segment(anchor, elided_segment_id)
    else:
        warning = WarningItem(
            code="ANCHOR_ELIDED_BY_QUANTIZATION",
            message=(
                f"Anchor '{anchor.anchor_id}' produced no projected cues/ranges because segment "
                f"'{elided_segment_id}' quantized to 0 output frames."
            ),
            target_id=anchor.anchor_id,
            details={
                "segment_instance_id": elided_segment_id,
                "reason": "SEGMENT_ELIDED_ZERO_FRAMES",
                "preserved_status": derived_status,
            },
        )
    return AnchorResolutionResult(
        anchor_id=anchor.anchor_id,
        ok=True,
        status=derived_status,
        time_policy=state.time_policy,
        resolved_transcript_version=resolved_v,
        is_range_anchor=is_range_anchor,
        resolved_word_ids=resolved_word_ids,
        original_word_outcomes=MappingProxyType(dict(outcomes)),
        original_word_lineage=MappingProxyType(dict(lineage)),
        slices=(),
        warnings=(warning,),
        error=None,
    )


def _resolve_range_anchor(
    anchor: ContentAnchor,
    state: TimelineState,
    elided_ids: set[str],
) -> AnchorResolutionResult:
    """Resolve an explicitly range-based anchor using `fallback_src_frames`."""
    resolved_v = (
        state.active_transcript_version
        if state.time_policy == "current"
        else anchor.transcript_version
    )
    if anchor.fallback_src_frames.end_frame > state.source.duration_frames:
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.INVALID_TIME_RANGE,
            message=(
                f"Anchor '{anchor.anchor_id}' fallback_src_frames "
                f"[{anchor.fallback_src_frames.start_frame}, "
                f"{anchor.fallback_src_frames.end_frame}) exceeds source duration "
                f"{state.source.duration_frames}."
            ),
            details={
                "anchor_id": anchor.anchor_id,
                "start_frame": anchor.fallback_src_frames.start_frame,
                "end_frame": anchor.fallback_src_frames.end_frame,
                "source_duration_frames": state.source.duration_frames,
            },
            resolved_transcript_version=resolved_v,
            is_range_anchor=True,
        )

    candidates, missing_specific = _select_candidate_segments(anchor, state)
    if missing_specific:
        target_id = anchor.target_segment_instance_id
        if target_id is not None and target_id in elided_ids:
            return _handle_quantization_elision(
                anchor=anchor,
                state=state,
                resolved_v=resolved_v,
                is_range_anchor=True,
                resolved_word_ids=(),
                outcomes={},
                lineage={},
                derived_status="BOUND",
                elided_segment_id=target_id,
            )
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
            message=(
                f"Anchor '{anchor.anchor_id}' targets segment instance "
                f"'{target_id}', which does not exist in the current projection."
            ),
            details={
                "anchor_id": anchor.anchor_id,
                "target_segment_instance_id": target_id,
            },
            resolved_transcript_version=resolved_v,
            is_range_anchor=True,
        )

    fb_interval = _to_int_interval(anchor.fallback_src_frames)
    indexed_slices: list[tuple[int, OccurrenceSlice]] = []
    for seg_idx, seg in candidates:
        overlap = intersect(fb_interval, _to_int_interval(seg.src_frames))
        if overlap is not None:
            indexed_slices.append(
                (
                    seg_idx,
                    OccurrenceSlice(
                        segment_instance_id=seg.segment_instance_id,
                        src_frames=FrameInterval(
                            start_frame=overlap.start,
                            end_frame=overlap.end,
                        ),
                    ),
                )
            )

    slices = _sort_slices(indexed_slices)
    status: ResolutionStatus = "BOUND" if slices else "HIDDEN_BY_CUT"
    return AnchorResolutionResult(
        anchor_id=anchor.anchor_id,
        ok=True,
        status=status,
        time_policy=state.time_policy,
        resolved_transcript_version=resolved_v,
        is_range_anchor=True,
        resolved_word_ids=(),
        original_word_outcomes=MappingProxyType({}),
        original_word_lineage=MappingProxyType({}),
        slices=slices,
        warnings=(),
        error=None,
    )


def resolve_anchor(
    anchor: ContentAnchor,
    state: TimelineState,
    *,
    elided_zero_frame_segment_ids: Collection[str] | None = None,
) -> AnchorResolutionResult:
    """Deterministically resolve a `ContentAnchor` against a `TimelineState`.

    Args:
        anchor: Frozen `ContentAnchor` to resolve. Never mutated.
        state: Frozen `TimelineState` supplying transcript history, `time_policy`,
            source bounds, and current `projection`. Never mutated.
        elided_zero_frame_segment_ids: Optional collection of segment instance IDs
            known to have been elided by zero-frame quantization rather than cut.

    Returns:
        Immutable `AnchorResolutionResult` containing resolution status, exact
        half-open `OccurrenceSlice` tuples, lineage metadata, warnings, and any
        canonical `ErrorDetail` on failure.

    Raises:
        TypeError: If `anchor` is not a `ContentAnchor` or `state` is not a
            `TimelineState`.
    """
    if not isinstance(anchor, ContentAnchor):
        raise TypeError(f"Expected ContentAnchor, got {type(anchor).__name__}.")
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")

    elided_ids = set(elided_zero_frame_segment_ids) if elided_zero_frame_segment_ids else set()
    chain_error = _validate_transcript_chain_integrity(state, anchor)
    if chain_error is not None:
        return AnchorResolutionResult(
            anchor_id=anchor.anchor_id,
            ok=False,
            status="FAILED",
            time_policy=state.time_policy,
            resolved_transcript_version=None,
            is_range_anchor=not anchor.original_word_outcomes,
            resolved_word_ids=(),
            original_word_outcomes=MappingProxyType({}),
            original_word_lineage=MappingProxyType({}),
            slices=(),
            warnings=(),
            error=chain_error,
        )

    versions_by_num = {tv.version: tv for tv in state.transcript_versions}

    if anchor.transcript_version not in versions_by_num:
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.NO_TRANSCRIPT_AVAILABLE,
            message=(
                f"Anchor '{anchor.anchor_id}' references transcript_version "
                f"{anchor.transcript_version}, which is not present in TimelineState."
            ),
            details={
                "anchor_id": anchor.anchor_id,
                "anchor_transcript_version": anchor.transcript_version,
                "available_versions": sorted(versions_by_num.keys()),
            },
            is_range_anchor=not anchor.original_word_outcomes,
        )

    # Range-based anchor: explicitly empty original_word_outcomes (contract invariant).
    if not anchor.original_word_outcomes:
        return _resolve_range_anchor(anchor, state, elided_ids)

    # Word-based anchor: NEVER falls back to fallback_src_frames.
    anchor_v = anchor.transcript_version
    anchor_tv = versions_by_num[anchor_v]
    anchor_words = _words_by_id(anchor_tv)

    missing_targets = sorted(wid for wid in anchor.word_ids if wid not in anchor_words)
    if missing_targets:
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
            message=(
                f"Anchor '{anchor.anchor_id}' references word_ids {missing_targets} not found "
                f"in transcript version {anchor_v}."
            ),
            details={
                "anchor_id": anchor.anchor_id,
                "transcript_version": anchor_v,
                "missing_word_ids": missing_targets,
            },
            resolved_transcript_version=anchor_v,
        )

    matching_origins = _find_consistent_origin_versions(anchor, versions_by_num)
    if not matching_origins:
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
            message=(
                f"Anchor '{anchor.anchor_id}' has stored lineage/outcomes inconsistent with "
                f"transcript history up to version {anchor_v}."
            ),
            details={
                "anchor_id": anchor.anchor_id,
                "transcript_version": anchor_v,
                "original_word_ids": sorted(anchor.original_word_outcomes.keys()),
            },
            resolved_transcript_version=anchor_v,
        )

    if state.time_policy == "current":
        if anchor_v > state.active_transcript_version:
            return _failure_result(
                anchor=anchor,
                state=state,
                code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                message=(
                    f"Anchor '{anchor.anchor_id}' transcript_version {anchor_v} exceeds "
                    f"active_transcript_version {state.active_transcript_version}."
                ),
                details={
                    "anchor_id": anchor.anchor_id,
                    "anchor_transcript_version": anchor_v,
                    "active_transcript_version": state.active_transcript_version,
                },
                resolved_transcript_version=state.active_transcript_version,
            )
        resolved_v = state.active_transcript_version
    else:
        resolved_v = anchor_v

    # Evaluate forward lineage for EVERY matching origin version; fail closed on ambiguity.
    sorted_orig_ids = sorted(anchor.original_word_outcomes.keys())
    candidate_results: list[
        tuple[
            dict[str, WordMigrationOutcome] | None,
            dict[str, tuple[str, ...]] | None,
            str | None,
        ]
    ] = []

    for origin_v in matching_origins:
        cand_outcomes: dict[str, WordMigrationOutcome] = {}
        cand_lineage: dict[str, tuple[str, ...]] = {}
        err_msg: str | None = None
        for oid in sorted_orig_ids:
            try:
                targets, outcome = _trace_word_forward(oid, origin_v, resolved_v, versions_by_num)
            except ValueError as exc:
                err_msg = str(exc)
                break
            cand_outcomes[oid] = outcome
            cand_lineage[oid] = targets
        if err_msg is not None:
            candidate_results.append((None, None, err_msg))
        else:
            candidate_results.append((cand_outcomes, cand_lineage, None))

    distinct_signatures = {
        (
            tuple(sorted(out.items())) if out is not None else None,
            tuple(sorted(lin.items())) if lin is not None else None,
            err is not None,
        )
        for out, lin, err in candidate_results
    }
    if len(distinct_signatures) > 1:
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
            message=(
                f"Anchor '{anchor.anchor_id}' has ambiguous origin versions {matching_origins} "
                f"producing conflicting lineage outcomes at transcript version {resolved_v}."
            ),
            details={
                "anchor_id": anchor.anchor_id,
                "transcript_version": resolved_v,
                "matching_origin_versions": matching_origins,
                "reason": "ambiguous_origin_version",
            },
            resolved_transcript_version=resolved_v,
        )

    final_outcomes, final_lineage, first_err = candidate_results[0]
    if first_err is not None or final_outcomes is None or final_lineage is None:
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
            message=first_err or "Unrepresentable transcript lineage.",
            details={
                "anchor_id": anchor.anchor_id,
                "transcript_version": resolved_v,
                "original_word_ids": sorted_orig_ids,
            },
            resolved_transcript_version=resolved_v,
        )

    surviving_set: set[str] = set()
    for targets in final_lineage.values():
        surviving_set.update(targets)

    resolved_tv = versions_by_num[resolved_v]
    resolved_word_map = _words_by_id(resolved_tv)
    resolved_word_ids = tuple(
        word.word_id for word in resolved_tv.words if word.word_id in surviving_set
    )

    deleted_count = sum(1 for outcome in final_outcomes.values() if outcome == "DELETED")
    total_orig = len(final_outcomes)

    if deleted_count == total_orig:
        return AnchorResolutionResult(
            anchor_id=anchor.anchor_id,
            ok=True,
            status="ORPHANED_BY_TRANSCRIPT",
            time_policy=state.time_policy,
            resolved_transcript_version=resolved_v,
            is_range_anchor=False,
            resolved_word_ids=(),
            original_word_outcomes=MappingProxyType(final_outcomes),
            original_word_lineage=MappingProxyType(final_lineage),
            slices=(),
            warnings=(),
            error=None,
        )

    # Under original policy with newer active transcript, validate forward lineage to active
    # version so unrepresentable splits fail closed and deleted descendants are distinguished
    # from timeline cuts.
    membership_ids_by_word: dict[str, set[str]] = {}
    subsequent_deleted_words: set[str] = set()
    for wid in resolved_word_ids:
        if state.time_policy == "original" and resolved_v < state.active_transcript_version:
            try:
                active_targets, active_outcome = _trace_word_forward(
                    wid,
                    resolved_v,
                    state.active_transcript_version,
                    versions_by_num,
                )
            except ValueError as exc:
                return _failure_result(
                    anchor=anchor,
                    state=state,
                    code=ErrorCode.INVALID_TRANSCRIPT_CORRECTION,
                    message=str(exc),
                    details={
                        "anchor_id": anchor.anchor_id,
                        "transcript_version": resolved_v,
                        "active_transcript_version": state.active_transcript_version,
                        "word_id": wid,
                    },
                    resolved_transcript_version=resolved_v,
                )
            if active_outcome == "DELETED":
                subsequent_deleted_words.add(wid)
                membership_ids_by_word[wid] = set()
            else:
                membership_ids_by_word[wid] = set(active_targets)
        else:
            membership_ids_by_word[wid] = {wid}

    if subsequent_deleted_words and len(subsequent_deleted_words) == len(resolved_word_ids):
        return AnchorResolutionResult(
            anchor_id=anchor.anchor_id,
            ok=True,
            status="ORPHANED_BY_TRANSCRIPT",
            time_policy=state.time_policy,
            resolved_transcript_version=resolved_v,
            is_range_anchor=False,
            resolved_word_ids=resolved_word_ids,
            original_word_outcomes=MappingProxyType(final_outcomes),
            original_word_lineage=MappingProxyType(final_lineage),
            slices=(),
            warnings=(),
            error=None,
        )

    for wid in resolved_word_ids:
        word_token = resolved_word_map[wid]
        if word_token.src_frames.end_frame > state.source.duration_frames:
            return _failure_result(
                anchor=anchor,
                state=state,
                code=ErrorCode.INVALID_TIME_RANGE,
                message=(
                    f"Resolved word '{wid}' in transcript version {resolved_v} has "
                    f"src_frames [{word_token.src_frames.start_frame}, "
                    f"{word_token.src_frames.end_frame}) exceeding source duration "
                    f"{state.source.duration_frames}."
                ),
                details={
                    "anchor_id": anchor.anchor_id,
                    "transcript_version": resolved_v,
                    "word_id": wid,
                    "source_duration_frames": state.source.duration_frames,
                },
                resolved_transcript_version=resolved_v,
            )

    has_any_deleted = deleted_count > 0 or bool(subsequent_deleted_words)
    derived_surviving_status: AnchorStatus = "PARTIAL" if has_any_deleted else "BOUND"
    candidates, missing_specific = _select_candidate_segments(anchor, state)
    if missing_specific:
        target_id = anchor.target_segment_instance_id
        if target_id is not None and target_id in elided_ids:
            return _handle_quantization_elision(
                anchor=anchor,
                state=state,
                resolved_v=resolved_v,
                is_range_anchor=False,
                resolved_word_ids=resolved_word_ids,
                outcomes=final_outcomes,
                lineage=final_lineage,
                derived_status=derived_surviving_status,
                elided_segment_id=target_id,
            )
        return _failure_result(
            anchor=anchor,
            state=state,
            code=ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
            message=(
                f"Anchor '{anchor.anchor_id}' targets segment instance "
                f"'{target_id}', which does not exist in the current projection."
            ),
            details={
                "anchor_id": anchor.anchor_id,
                "transcript_version": resolved_v,
                "target_segment_instance_id": target_id,
            },
            resolved_transcript_version=resolved_v,
        )

    indexed_slices: list[tuple[int, OccurrenceSlice]] = []
    for seg_idx, seg in candidates:
        seg_word_ids = set(seg.word_ids)
        seg_interval = _to_int_interval(seg.src_frames)
        for wid in resolved_word_ids:
            if not (membership_ids_by_word[wid] & seg_word_ids):
                continue
            word_interval = _to_int_interval(resolved_word_map[wid].src_frames)
            overlap = intersect(word_interval, seg_interval)
            if overlap is not None:
                indexed_slices.append(
                    (
                        seg_idx,
                        OccurrenceSlice(
                            segment_instance_id=seg.segment_instance_id,
                            src_frames=FrameInterval(
                                start_frame=overlap.start,
                                end_frame=overlap.end,
                            ),
                        ),
                    )
                )

    slices = _sort_slices(indexed_slices)
    if has_any_deleted:
        final_status: ResolutionStatus = "PARTIAL"
    elif slices:
        final_status = "BOUND"
    else:
        final_status = "HIDDEN_BY_CUT"
    return AnchorResolutionResult(
        anchor_id=anchor.anchor_id,
        ok=True,
        status=final_status,
        time_policy=state.time_policy,
        resolved_transcript_version=resolved_v,
        is_range_anchor=False,
        resolved_word_ids=resolved_word_ids,
        original_word_outcomes=MappingProxyType(final_outcomes),
        original_word_lineage=MappingProxyType(final_lineage),
        slices=slices,
        warnings=(),
        error=None,
    )
