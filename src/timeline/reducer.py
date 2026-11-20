"""Pure, deterministic projection reducer for the 13 canonical timeline-edit operations.

This module applies structurally and semantically valid timeline-edit operations to
immutable `TimelineState` instances, producing new immutable `TimelineState` objects
with recomputed cumulative rational video timing, video-locked audio transforms,
reprojected captions/audio effects, and a fresh canonical `timeline_hash`.

Scope boundary:
- Supports the 13 timeline-edit operations only.
- Explicitly rejects the 4 history-control operations (`UNDO`, `REDO`,
  `COMPENSATE_EVENT`, `REVOKE_COMPENSATION`).
- Never mutates input state, operation records, or `ValidationContext`.
- Never modifies `source`, `transcript_versions`, `history`, branch cursors, or
  `project_id`.
- Always validates each operation against the current evolving `TimelineState` via
  `timeline.validation.validate_operation()` before applying it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from shared.canonical import compute_timeline_hash
from shared.contracts import (
    AddBgmDuckingOp,
    AddCaptionOp,
    AudioEffectItem,
    AutoCaptionOp,
    BleepWordsOp,
    CaptionItem,
    ContentAnchor,
    CutRangeOp,
    DuplicateSegmentOp,
    ErrorCode,
    ErrorDetail,
    FrameInterval,
    KeepOnlyRangeOp,
    MusicTrackItem,
    MuteWordsOp,
    OperationRecord,
    OpType,
    ProjectedCaptionCue,
    ProjectedSegment,
    RemoveFillersOp,
    RemoveSilencesOp,
    ReorderSegmentsOp,
    SampleInterval,
    SetSpeedOp,
    TimelineProjection,
    TimelineState,
    UpdateCaptionOp,
    WarningItem,
    WordToken,
)
from shared.ids import validate_id
from timeline.anchors import AnchorResolutionResult, resolve_anchor
from timeline.intervals import IntInterval, difference, intersect, split_interval
from timeline.timing import (
    ProjectedSegmentTiming,
    SegmentTimingInput,
    build_audio_segment_transforms,
    fraction_to_positive_rational,
    map_source_to_pres_frame,
    map_source_to_pres_sample_tail,
    project_video_segments,
    round_half_up,
    samples_per_frame,
)
from timeline.validation import (
    ValidationContext,
    compute_silence_cut_intervals,
    validate_operation,
)

HISTORY_CONTROL_OP_TYPES: frozenset[OpType] = frozenset(
    {
        OpType.UNDO,
        OpType.REDO,
        OpType.COMPENSATE_EVENT,
        OpType.REVOKE_COMPENSATION,
    }
)


@dataclass(frozen=True)
class ReductionResult:
    """Immutable outcome of applying one or more operations to a TimelineState."""

    ok: bool
    state: TimelineState
    applied_op_ids: tuple[str, ...] = ()
    warnings: tuple[WarningItem, ...] = ()
    errors: tuple[ErrorDetail, ...] = ()
    failed_op_id: str | None = None


@dataclass(frozen=True)
class _SegmentSpec:
    segment_instance_id: str
    lineage_root_id: str
    src_start_frame: int
    src_end_frame: int
    speed: Fraction
    word_ids: tuple[str, ...]
    origin_segment_id: str | None = None


def _err(code: ErrorCode, message: str, **details: object) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=False, details=dict(details))


def _to_int_interval(interval: FrameInterval) -> IntInterval:
    return IntInterval(start=interval.start_frame, end=interval.end_frame)


def _all_word_tokens(state: TimelineState) -> dict[str, WordToken]:
    """Build deterministic word_id -> WordToken lookup prioritizing active transcript version."""
    tokens: dict[str, WordToken] = {}
    for tv in state.transcript_versions:
        for word in tv.words:
            tokens[word.word_id] = word
    for tv in state.transcript_versions:
        if tv.version == state.active_transcript_version:
            for word in tv.words:
                tokens[word.word_id] = word
            break
    return tokens


def _filter_word_ids_for_interval(
    word_ids: Sequence[str],
    interval: IntInterval,
    word_lookup: Mapping[str, WordToken],
) -> tuple[str, ...]:
    """Retain word IDs whose source frames overlap `interval`, preserving order."""
    kept: list[str] = []
    for wid in word_ids:
        token = word_lookup.get(wid)
        if token is None:
            continue
        if intersect(_to_int_interval(token.src_frames), interval) is not None:
            kept.append(wid)
    return tuple(kept)


_MAX_ID_LEN = 128
_DIGEST_HEX_LEN = 16
_MAX_ID_COLLISION_ATTEMPTS = 10_000


def _existing_anchor_ids(state: TimelineState) -> set[str]:
    """Return all anchor_id values currently present in captions and audio effects."""
    ids = {cap.anchor.anchor_id for cap in state.projection.captions}
    ids.update(fx.anchor.anchor_id for fx in state.projection.audio_effects)
    return ids


def _reserved_segment_ids(state: TimelineState) -> set[str]:
    """Return all segment IDs in active projection, anchors, or cues to prevent reuse."""
    ids = {seg.segment_instance_id for seg in state.projection.segments}
    for cap in state.projection.captions:
        if cap.anchor.target_segment_instance_id is not None:
            ids.add(cap.anchor.target_segment_instance_id)
        for cue in cap.projected_cues:
            ids.add(cue.segment_instance_id)
    for fx in state.projection.audio_effects:
        if fx.anchor.target_segment_instance_id is not None:
            ids.add(fx.anchor.target_segment_instance_id)
    return ids


def _format_derived_id(prefix: str, source_id: str, suffix: str = "") -> str:
    """Build a deterministic identifier <= 128 chars validated by frozen `validate_id()`.

    Strategy:
    - If `f"{prefix}{source_id}{suffix}"` fits within 128 characters, preserve the exact
      readable format.
    - Otherwise, embed a 16-hex-character SHA-256 digest of `(prefix, source_id, suffix)`
      so inputs differing near the tail never collide via silent truncation.
    """
    direct = f"{prefix}{source_id}{suffix}"
    if len(direct) <= _MAX_ID_LEN:
        return validate_id(direct)

    digest = hashlib.sha256(f"{prefix}|{source_id}|{suffix}".encode()).hexdigest()[:_DIGEST_HEX_LEN]
    overhead = len(prefix) + 1 + _DIGEST_HEX_LEN + len(suffix)
    avail = _MAX_ID_LEN - overhead
    if avail < 0:
        raise ValueError(
            f"Derived identifier framing (prefix={prefix!r}, suffix={suffix!r}) "
            f"exceeds {_MAX_ID_LEN}-character limit."
        )
    if avail == 0:
        candidate = f"{prefix}{digest}{suffix}"
    else:
        candidate = f"{prefix}{source_id[:avail]}_{digest}{suffix}"
    return validate_id(candidate)


def _allocate_derived_id(
    prefix: str,
    source_id: str,
    used_ids: set[str],
    *,
    suffix: str = "",
) -> str:
    """Deterministically allocate a bounded, collision-free derived identifier."""
    candidate = _format_derived_id(prefix, source_id, suffix)
    if candidate not in used_ids:
        used_ids.add(candidate)
        return candidate
    for counter in range(1, _MAX_ID_COLLISION_ATTEMPTS + 1):
        candidate = _format_derived_id(prefix, source_id, f"{suffix}_{counter}")
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate
    raise ValueError(
        f"Unable to allocate collision-free derived ID for prefix={prefix!r}, "
        f"source_id={source_id!r}."
    )


def _format_suffixed_id(base_id: str, suffix: str) -> str:
    """Format `<base>.<suffix>` using deterministic SHA-256 disambiguation when > 128 chars."""
    return _format_derived_id("", base_id, f".{suffix}")


def _allocate_id(base_id: str, suffix: str, used_ids: set[str]) -> str:
    """Deterministically allocate a collision-free segment identifier conforming to ID_PATTERN."""
    return _allocate_derived_id("", base_id, used_ids, suffix=f".{suffix}")


def _allocate_duplicate_id(base_id: str, used_ids: set[str]) -> str:
    """Deterministically allocate a collision-free duplicate segment_instance_id."""
    for counter in range(1, _MAX_ID_COLLISION_ATTEMPTS + 1):
        candidate = _format_suffixed_id(base_id, f"dup{counter}")
        if candidate not in used_ids:
            used_ids.add(candidate)
            return candidate
    raise ValueError(f"Unable to allocate collision-free duplicate ID for {base_id!r}.")


def _segment_to_spec(seg: ProjectedSegment) -> _SegmentSpec:
    return _SegmentSpec(
        segment_instance_id=seg.segment_instance_id,
        lineage_root_id=seg.lineage_root_id,
        src_start_frame=seg.src_frames.start_frame,
        src_end_frame=seg.src_frames.end_frame,
        speed=seg.speed.as_fraction(),
        word_ids=tuple(seg.word_ids),
    )


def _subtract_cuts_with_origins(
    state: TimelineState,
    cuts_by_segment: Mapping[str, Sequence[IntInterval]],
    *,
    used_ids: set[str] | None = None,
) -> list[tuple[str, _SegmentSpec]]:
    """Subtract cut intervals and return `(origin_segment_instance_id, spec)` pairs."""
    word_lookup = _all_word_tokens(state)
    allocated = used_ids if used_ids is not None else _reserved_segment_ids(state)
    specs: list[tuple[str, _SegmentSpec]] = []

    for seg in state.projection.segments:
        cuts = cuts_by_segment.get(seg.segment_instance_id)
        if not cuts:
            specs.append((seg.segment_instance_id, _segment_to_spec(seg)))
            continue

        remaining: list[IntInterval] = [_to_int_interval(seg.src_frames)]
        for cut in cuts:
            next_rem: list[IntInterval] = []
            for piece in remaining:
                next_rem.extend(difference(piece, cut))
            remaining = next_rem

        for piece_idx, piece in enumerate(remaining):
            if (
                len(remaining) == 1
                and piece.start == seg.src_frames.start_frame
                and piece.end == seg.src_frames.end_frame
            ):
                new_id = seg.segment_instance_id
            else:
                new_id = _allocate_id(seg.segment_instance_id, f"p{piece_idx}", allocated)
            specs.append(
                (
                    seg.segment_instance_id,
                    _SegmentSpec(
                        segment_instance_id=new_id,
                        lineage_root_id=seg.lineage_root_id,
                        src_start_frame=piece.start,
                        src_end_frame=piece.end,
                        speed=seg.speed.as_fraction(),
                        word_ids=_filter_word_ids_for_interval(seg.word_ids, piece, word_lookup),
                        origin_segment_id=seg.segment_instance_id,
                    ),
                )
            )
    return specs


def _subtract_cuts_from_segments(
    state: TimelineState,
    cuts_by_segment: Mapping[str, Sequence[IntInterval]],
) -> list[_SegmentSpec]:
    """Subtract cut intervals from projected segments while preserving lineage and IDs."""
    return [spec for _, spec in _subtract_cuts_with_origins(state, cuts_by_segment)]


def _reproject_anchor_status(
    anchor: ContentAnchor,
    res_status: str,
    resolved_v: int | None,
    resolved_word_ids: tuple[str, ...],
    outcomes: Mapping[str, str],
    lineage: Mapping[str, tuple[str, ...]],
) -> ContentAnchor:
    """Return an updated immutable ContentAnchor reflecting resolved lineage and status."""
    if not anchor.original_word_outcomes:
        return anchor.model_copy(update={"status": res_status})
    return anchor.model_copy(
        update={
            "transcript_version": (
                resolved_v if resolved_v is not None else anchor.transcript_version
            ),
            "word_ids": list(resolved_word_ids),
            "original_word_outcomes": dict(outcomes),
            "original_word_lineage": {k: list(v) for k, v in lineage.items()},
            "status": res_status,
        }
    )


def _probe_elided_fragment_match(
    anchor: ContentAnchor,
    spec: _SegmentSpec,
    temp_state: TimelineState,
) -> AnchorResolutionResult:
    """Probe via M3A `resolve_anchor` whether `anchor` matches an elided fragment's source span."""
    probe_seg = ProjectedSegment(
        segment_instance_id=spec.segment_instance_id,
        lineage_root_id=spec.lineage_root_id,
        src_frames=FrameInterval(
            start_frame=spec.src_start_frame,
            end_frame=spec.src_end_frame,
        ),
        pres_frames=FrameInterval(start_frame=0, end_frame=1),
        output_frames=1,
        speed=fraction_to_positive_rational(Fraction(1, 1)),
        audio_transform=None,
        word_ids=list(spec.word_ids),
    )
    probe_projection = TimelineProjection(
        duration_frames=1,
        duration_samples=0,
        segments=[probe_seg],
    )
    probe_state = temp_state.model_copy(update={"projection": probe_projection})
    cand_anchor = anchor.model_copy(update={"target_segment_instance_id": spec.segment_instance_id})
    return resolve_anchor(cand_anchor, probe_state)


def _resolve_anchor_with_split_preservation(
    anchor: ContentAnchor,
    temp_state: TimelineState,
    seg_by_id: Mapping[str, ProjectedSegment],
    elided_seg_ids: frozenset[str],
    origin_to_fragments: Mapping[str, tuple[str, ...]],
    spec_by_id: Mapping[str, _SegmentSpec],
    removed_segment_ids: frozenset[str],
) -> tuple[ContentAnchor, AnchorResolutionResult]:
    """Resolve an anchor, deterministically rebinding SPECIFIC_INSTANCE across split fragments.

    Policy when `anchor.occurrence_scope == "SPECIFIC_INSTANCE"`:
    - If `target_segment_instance_id` still exists in `seg_by_id` (untouched, duplicated, or
      full-segment reordered) or in `elided_seg_ids`, resolve it directly without rebinding.
    - If `target_segment_instance_id` was split into in-place descendant fragments (both
      retained and zero-frame-elided rows from `timing_res.all_rows`):
      * Retained fragments are probed directly against `temp_state` via M3A `resolve_anchor()`.
      * Zero-frame-elided fragments are probed against their source `(src_frames, word_ids)` via
        `_probe_elided_fragment_match()` (never added to the real projection).
      * Exactly 1 retained matching fragment and 0 elided matching fragments -> rebind to that
        retained fragment.
      * 0 retained matching fragments and 1 elided matching fragment -> rebind to that elided
        fragment and resolve against `temp_state` with `elided_zero_frame_segment_ids` so M3A
        preserves `BOUND`/`PARTIAL` + `ANCHOR_ELIDED_BY_QUANTIZATION`.
      * >= 2 matching fragments (retained and/or elided) -> fail closed (`IMPOSSIBLE_OPERATION`).
      * 0 matching fragments with >= 1 retained fragment -> rebind to the first retained fragment
        so M3A reports `HIDDEN_BY_CUT` / `PARTIAL` / `ORPHANED_BY_TRANSCRIPT`.
    - If 0 retained fragments survive and no elided fragment matched, fail closed via M3A
      `resolve_anchor()`.
    """
    if anchor.occurrence_scope != "SPECIFIC_INSTANCE":
        return anchor, resolve_anchor(
            anchor, temp_state, elided_zero_frame_segment_ids=elided_seg_ids
        )

    target_id = anchor.target_segment_instance_id
    if target_id is None or target_id in seg_by_id or target_id in elided_seg_ids:
        return anchor, resolve_anchor(
            anchor, temp_state, elided_zero_frame_segment_ids=elided_seg_ids
        )

    fragments = origin_to_fragments.get(target_id, ())
    if not fragments:
        if target_id in removed_segment_ids or anchor.status in (
            "HIDDEN_BY_CUT",
            "PARTIAL",
            "ORPHANED_BY_TRANSCRIPT",
        ):
            empty_proj = TimelineProjection(
                duration_frames=0,
                duration_samples=0,
                segments=[],
            )
            empty_state = temp_state.model_copy(update={"projection": empty_proj})
            probe_all = anchor.model_copy(
                update={
                    "occurrence_scope": "ALL_OCCURRENCES",
                    "target_segment_instance_id": None,
                }
            )
            probe_res = resolve_anchor(probe_all, empty_state)
            return anchor, probe_res
        return anchor, resolve_anchor(
            anchor, temp_state, elided_zero_frame_segment_ids=elided_seg_ids
        )

    retained_probed: list[tuple[str, ContentAnchor, AnchorResolutionResult]] = []
    retained_matching: list[tuple[str, ContentAnchor, AnchorResolutionResult]] = []
    elided_matching: list[tuple[str, ContentAnchor]] = []

    for frag_id in fragments:
        cand_anchor = anchor.model_copy(update={"target_segment_instance_id": frag_id})
        if frag_id in elided_seg_ids:
            probe_res = _probe_elided_fragment_match(anchor, spec_by_id[frag_id], temp_state)
            if not probe_res.ok:
                return cand_anchor, probe_res
            if probe_res.slices:
                elided_matching.append((frag_id, cand_anchor))
            continue

        cand_res = resolve_anchor(
            cand_anchor, temp_state, elided_zero_frame_segment_ids=elided_seg_ids
        )
        if not cand_res.ok:
            return cand_anchor, cand_res
        retained_probed.append((frag_id, cand_anchor, cand_res))
        if cand_res.slices:
            retained_matching.append((frag_id, cand_anchor, cand_res))

    total_matches = len(retained_matching) + len(elided_matching)
    if total_matches == 1:
        if retained_matching:
            _, chosen_anchor, chosen_res = retained_matching[0]
            return chosen_anchor, chosen_res
        _, elided_anchor = elided_matching[0]
        elided_res = resolve_anchor(
            elided_anchor, temp_state, elided_zero_frame_segment_ids=elided_seg_ids
        )
        return elided_anchor, elided_res

    if total_matches >= 2:
        frag_ids = [
            fid
            for fid in fragments
            if any(fid == rf for rf, _, _ in retained_matching)
            or any(fid == ef for ef, _ in elided_matching)
        ]
        return anchor, AnchorResolutionResult(
            anchor_id=anchor.anchor_id,
            ok=False,
            status="FAILED",
            time_policy=temp_state.time_policy,
            resolved_transcript_version=None,
            is_range_anchor=not anchor.original_word_outcomes,
            resolved_word_ids=(),
            original_word_outcomes=MappingProxyType({}),
            original_word_lineage=MappingProxyType({}),
            slices=(),
            warnings=(),
            error=_err(
                ErrorCode.IMPOSSIBLE_OPERATION,
                f"SPECIFIC_INSTANCE anchor '{anchor.anchor_id}' targeting '{target_id}' spans "
                f"multiple split fragments {frag_ids} and cannot be represented under frozen "
                f"ContentAnchor.",
                anchor_id=anchor.anchor_id,
                original_segment_instance_id=target_id,
                matching_fragment_ids=frag_ids,
                reason="specific_instance_anchor_split_across_multiple_fragments",
            ),
        )

    if retained_probed:
        _, first_anchor, first_res = retained_probed[0]
        return first_anchor, first_res

    return anchor, resolve_anchor(anchor, temp_state, elided_zero_frame_segment_ids=elided_seg_ids)


def _reproject_captions(
    captions: Sequence[CaptionItem],
    temp_state: TimelineState,
    row_by_seg_id: Mapping[str, ProjectedSegmentTiming],
    seg_by_id: Mapping[str, ProjectedSegment],
    elided_seg_ids: frozenset[str],
    origin_to_fragments: Mapping[str, tuple[str, ...]],
    spec_by_id: Mapping[str, _SegmentSpec],
    removed_segment_ids: frozenset[str],
) -> tuple[list[CaptionItem], list[WarningItem], list[ErrorDetail]]:
    """Reproject all CaptionItems against updated segments using M3A and M1 timing."""
    reprojected: list[CaptionItem] = []
    warnings: list[WarningItem] = []
    errors: list[ErrorDetail] = []
    seg_order = {
        seg.segment_instance_id: idx for idx, seg in enumerate(temp_state.projection.segments)
    }

    for cap in captions:
        effective_anchor, res = _resolve_anchor_with_split_preservation(
            cap.anchor,
            temp_state,
            seg_by_id,
            elided_seg_ids,
            origin_to_fragments,
            spec_by_id,
            removed_segment_ids,
        )
        warnings.extend(res.warnings)
        if not res.ok:
            if res.error is not None:
                errors.append(res.error)
            else:
                errors.append(
                    _err(
                        ErrorCode.IMPOSSIBLE_OPERATION,
                        f"Anchor resolution failed for caption '{cap.caption_id}'.",
                        caption_id=cap.caption_id,
                        anchor_id=cap.anchor.anchor_id,
                    )
                )
            continue

        updated_anchor = _reproject_anchor_status(
            effective_anchor,
            res.status,
            res.resolved_transcript_version,
            res.resolved_word_ids,
            res.original_word_outcomes,
            res.original_word_lineage,
        )

        # Group resolved slices by segment occurrence so multi-word captions emit one cue per
        # projected segment occurrence.
        spans_by_seg: dict[str, tuple[int, int]] = {}
        for sl in res.slices:
            prev = spans_by_seg.get(sl.segment_instance_id)
            if prev is None:
                spans_by_seg[sl.segment_instance_id] = (
                    sl.src_frames.start_frame,
                    sl.src_frames.end_frame,
                )
            else:
                spans_by_seg[sl.segment_instance_id] = (
                    min(prev[0], sl.src_frames.start_frame),
                    max(prev[1], sl.src_frames.end_frame),
                )

        cues: list[ProjectedCaptionCue] = []
        for seg_id in sorted(spans_by_seg.keys(), key=lambda sid: seg_order[sid]):
            src_start, src_end = spans_by_seg[seg_id]
            row = row_by_seg_id[seg_id]
            pres_start = map_source_to_pres_frame(row, src_start)
            pres_end = map_source_to_pres_frame(row, src_end)

            if pres_end - pres_start < cap.min_duration_frames:
                pres_end = min(row.pres_end_frame, pres_start + cap.min_duration_frames)
            if pres_end - pres_start < cap.min_duration_frames:
                pres_start = max(row.pres_start_frame, pres_end - cap.min_duration_frames)
            if pres_start >= pres_end:
                continue

            seg_word_set = set(seg_by_id[seg_id].word_ids)
            cue_words = [wid for wid in res.resolved_word_ids if wid in seg_word_set]
            cues.append(
                ProjectedCaptionCue(
                    segment_instance_id=seg_id,
                    pres_frames=FrameInterval(start_frame=pres_start, end_frame=pres_end),
                    word_ids=cue_words,
                )
            )

        reprojected.append(
            cap.model_copy(
                update={
                    "anchor": updated_anchor,
                    "projected_cues": cues,
                }
            )
        )
    return reprojected, warnings, errors


def _reproject_audio_effects(
    effects: Sequence[AudioEffectItem],
    temp_state: TimelineState,
    seg_by_id: Mapping[str, ProjectedSegment],
    elided_seg_ids: frozenset[str],
    origin_to_fragments: Mapping[str, tuple[str, ...]],
    spec_by_id: Mapping[str, _SegmentSpec],
    removed_segment_ids: frozenset[str],
) -> tuple[list[AudioEffectItem], list[WarningItem], list[ErrorDetail]]:
    """Reproject all AudioEffectItems against updated segments using M3A and M1 audio mapping."""
    reprojected: list[AudioEffectItem] = []
    warnings: list[WarningItem] = []
    errors: list[ErrorDetail] = []
    spf = (
        samples_per_frame(temp_state.source.fps, temp_state.source.sample_rate)
        if temp_state.source.has_audio
        else None
    )

    for fx in effects:
        effective_anchor, res = _resolve_anchor_with_split_preservation(
            fx.anchor,
            temp_state,
            seg_by_id,
            elided_seg_ids,
            origin_to_fragments,
            spec_by_id,
            removed_segment_ids,
        )
        warnings.extend(res.warnings)
        if not res.ok:
            if res.error is not None:
                errors.append(res.error)
            else:
                errors.append(
                    _err(
                        ErrorCode.IMPOSSIBLE_OPERATION,
                        f"Anchor resolution failed for audio effect '{fx.effect_id}'.",
                        effect_id=fx.effect_id,
                        anchor_id=fx.anchor.anchor_id,
                    )
                )
            continue

        updated_anchor = _reproject_anchor_status(
            effective_anchor,
            res.status,
            res.resolved_transcript_version,
            res.resolved_word_ids,
            res.original_word_outcomes,
            res.original_word_lineage,
        )

        sample_ranges: list[SampleInterval] = []
        if spf is not None:
            seen_ranges: set[tuple[int, int]] = set()
            for sl in res.slices:
                seg = seg_by_id[sl.segment_instance_id]
                at = seg.audio_transform
                if at is None:
                    continue
                raw_src_start = round_half_up(Fraction(sl.src_frames.start_frame, 1) * spf)
                raw_src_end = round_half_up(Fraction(sl.src_frames.end_frame, 1) * spf)
                clamped_start = min(
                    at.src_samples.end_sample, max(at.src_samples.start_sample, raw_src_start)
                )
                clamped_end = min(
                    at.src_samples.end_sample, max(at.src_samples.start_sample, raw_src_end)
                )
                if clamped_start >= clamped_end:
                    continue
                pres_start = map_source_to_pres_sample_tail(
                    clamped_start,
                    src_start_sample=at.src_samples.start_sample,
                    src_end_sample=at.src_samples.end_sample,
                    pres_start_sample=at.pres_samples.start_sample,
                    pres_end_sample=at.pres_samples.end_sample,
                    speed=seg.speed.as_fraction(),
                )
                pres_end = map_source_to_pres_sample_tail(
                    clamped_end,
                    src_start_sample=at.src_samples.start_sample,
                    src_end_sample=at.src_samples.end_sample,
                    pres_start_sample=at.pres_samples.start_sample,
                    pres_end_sample=at.pres_samples.end_sample,
                    speed=seg.speed.as_fraction(),
                )
                if pres_start < pres_end and (pres_start, pres_end) not in seen_ranges:
                    seen_ranges.add((pres_start, pres_end))
                    sample_ranges.append(
                        SampleInterval(start_sample=pres_start, end_sample=pres_end)
                    )
            sample_ranges.sort(key=lambda iv: (iv.start_sample, iv.end_sample))

        reprojected.append(
            fx.model_copy(
                update={
                    "anchor": updated_anchor,
                    "projected_sample_ranges": sample_ranges,
                }
            )
        )
    return reprojected, warnings, errors


def _rebuild_state(
    state: TimelineState,
    segment_specs: Sequence[_SegmentSpec],
    captions: Sequence[CaptionItem],
    audio_effects: Sequence[AudioEffectItem],
    music_tracks: Sequence[MusicTrackItem],
    *,
    op_id: str,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    """Rebuild projection timing, audio transforms, captions, effects, and timeline_hash."""
    if not segment_specs:
        return (
            None,
            [],
            [
                _err(
                    ErrorCode.EMPTY_TIMELINE_REJECTED,
                    f"Operation '{op_id}' resulted in an empty timeline projection.",
                    op_id=op_id,
                )
            ],
        )

    timing_inputs = [
        SegmentTimingInput(
            segment_instance_id=spec.segment_instance_id,
            src_start_frame=spec.src_start_frame,
            src_end_frame=spec.src_end_frame,
            speed=spec.speed,
        )
        for spec in segment_specs
    ]
    timing_res = project_video_segments(timing_inputs)
    warnings: list[WarningItem] = list(timing_res.warnings)

    if not timing_res.retained_rows:
        return (
            None,
            warnings,
            [
                _err(
                    ErrorCode.EMPTY_TIMELINE_REJECTED,
                    f"Operation '{op_id}' quantized all segments to 0 output frames.",
                    op_id=op_id,
                )
            ],
        )

    elided_seg_ids = frozenset(row.segment_instance_id for row in timing_res.all_rows if row.elided)
    spec_by_id = {spec.segment_instance_id: spec for spec in segment_specs}
    audio_transforms = (
        build_audio_segment_transforms(
            timing_res.retained_rows,
            state.source.fps,
            state.source.sample_rate,
        )
        if state.source.has_audio
        else None
    )

    new_segments: list[ProjectedSegment] = []
    for idx, row in enumerate(timing_res.retained_rows):
        spec = spec_by_id[row.segment_instance_id]
        new_segments.append(
            ProjectedSegment(
                segment_instance_id=row.segment_instance_id,
                lineage_root_id=spec.lineage_root_id,
                src_frames=FrameInterval(
                    start_frame=row.src_start_frame,
                    end_frame=row.src_end_frame,
                ),
                pres_frames=FrameInterval(
                    start_frame=row.pres_start_frame,
                    end_frame=row.pres_end_frame,
                ),
                output_frames=row.output_frames,
                speed=fraction_to_positive_rational(row.speed),
                audio_transform=audio_transforms[idx] if audio_transforms is not None else None,
                word_ids=list(spec.word_ids),
            )
        )

    duration_samples = audio_transforms[-1].pres_samples.end_sample if audio_transforms else 0
    temp_projection = TimelineProjection(
        duration_frames=timing_res.total_output_frames,
        duration_samples=duration_samples,
        segments=new_segments,
        captions=[],
        audio_effects=[],
        music_tracks=list(music_tracks),
    )
    temp_state = state.model_copy(update={"projection": temp_projection})

    row_by_seg_id = {row.segment_instance_id: row for row in timing_res.retained_rows}
    seg_by_id = {seg.segment_instance_id: seg for seg in new_segments}
    origin_map_lists: dict[str, list[str]] = {}
    for row in timing_res.all_rows:
        spec = spec_by_id[row.segment_instance_id]
        if spec.origin_segment_id is not None:
            origin_map_lists.setdefault(spec.origin_segment_id, []).append(row.segment_instance_id)
    origin_to_fragments = {k: tuple(v) for k, v in origin_map_lists.items()}
    prior_seg_ids = {seg.segment_instance_id for seg in state.projection.segments}
    removed_segment_ids = frozenset(
        sid
        for sid in prior_seg_ids
        if sid not in seg_by_id and sid not in elided_seg_ids and sid not in origin_to_fragments
    )

    new_captions, cap_warns, cap_errs = _reproject_captions(
        captions,
        temp_state,
        row_by_seg_id,
        seg_by_id,
        elided_seg_ids,
        origin_to_fragments,
        spec_by_id,
        removed_segment_ids,
    )
    new_effects, fx_warns, fx_errs = _reproject_audio_effects(
        audio_effects,
        temp_state,
        seg_by_id,
        elided_seg_ids,
        origin_to_fragments,
        spec_by_id,
        removed_segment_ids,
    )
    warnings.extend(cap_warns)
    warnings.extend(fx_warns)
    reproj_errors = [*cap_errs, *fx_errs]
    if reproj_errors:
        return None, warnings, reproj_errors

    final_projection = TimelineProjection(
        duration_frames=timing_res.total_output_frames,
        duration_samples=duration_samples,
        segments=new_segments,
        captions=new_captions,
        audio_effects=new_effects,
        music_tracks=list(music_tracks),
    )
    unhashed_state = state.model_copy(update={"projection": final_projection})
    new_hash = compute_timeline_hash(unhashed_state)
    final_state = unhashed_state.model_copy(update={"timeline_hash": new_hash})
    return final_state, warnings, []


def _apply_cut_range(
    op_id: str,
    payload: CutRangeOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    seg_by_id = {seg.segment_instance_id: seg for seg in state.projection.segments}
    silences = (
        [_to_int_interval(iv) for iv in context.silence_intervals]
        if payload.snap_to_silence and context is not None and context.silence_intervals is not None
        else []
    )
    cuts_by_seg: dict[str, list[IntInterval]] = {}
    for sl in payload.target_slices:
        seg = seg_by_id[sl.segment_instance_id]
        start = sl.src_frames.start_frame
        end = sl.src_frames.end_frame
        if silences:
            for sil in silences:
                if sil.start < start < sil.end:
                    start = max(seg.src_frames.start_frame, sil.start)
                if sil.start < end < sil.end:
                    end = min(seg.src_frames.end_frame, sil.end)
        cuts_by_seg.setdefault(sl.segment_instance_id, []).append(IntInterval(start=start, end=end))

    specs = _subtract_cuts_from_segments(state, cuts_by_seg)
    return _rebuild_state(
        state,
        specs,
        state.projection.captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_keep_only_range(
    op_id: str,
    payload: KeepOnlyRangeOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    word_lookup = _all_word_tokens(state)
    used_ids = _reserved_segment_ids(state)
    kept_by_seg: dict[str, list[IntInterval]] = {}
    for sl in payload.target_slices:
        kept_by_seg.setdefault(sl.segment_instance_id, []).append(_to_int_interval(sl.src_frames))

    specs: list[_SegmentSpec] = []
    for seg in state.projection.segments:
        intervals = sorted(kept_by_seg.get(seg.segment_instance_id, ()))
        for idx, iv in enumerate(intervals):
            if (
                len(intervals) == 1
                and iv.start == seg.src_frames.start_frame
                and iv.end == seg.src_frames.end_frame
            ):
                new_id = seg.segment_instance_id
            else:
                new_id = _allocate_id(seg.segment_instance_id, f"k{idx}", used_ids)
            specs.append(
                _SegmentSpec(
                    segment_instance_id=new_id,
                    lineage_root_id=seg.lineage_root_id,
                    src_start_frame=iv.start,
                    src_end_frame=iv.end,
                    speed=seg.speed.as_fraction(),
                    word_ids=_filter_word_ids_for_interval(seg.word_ids, iv, word_lookup),
                    origin_segment_id=seg.segment_instance_id,
                )
            )
    return _rebuild_state(
        state,
        specs,
        state.projection.captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_reorder_segments(
    op_id: str,
    payload: ReorderSegmentsOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    word_lookup = _all_word_tokens(state)
    used_ids = _reserved_segment_ids(state)
    seg_by_id = {seg.segment_instance_id: seg for seg in state.projection.segments}

    move_by_seg: dict[str, list[IntInterval]] = {}
    for sl in payload.move_slices:
        move_by_seg.setdefault(sl.segment_instance_id, []).append(_to_int_interval(sl.src_frames))

    moved_specs: list[_SegmentSpec] = []
    for idx, sl in enumerate(payload.move_slices):
        seg = seg_by_id[sl.segment_instance_id]
        iv = _to_int_interval(sl.src_frames)
        is_full = iv.start == seg.src_frames.start_frame and iv.end == seg.src_frames.end_frame
        new_id = (
            seg.segment_instance_id
            if is_full
            else _allocate_id(seg.segment_instance_id, f"m{idx}", used_ids)
        )
        moved_specs.append(
            _SegmentSpec(
                segment_instance_id=new_id,
                lineage_root_id=seg.lineage_root_id,
                src_start_frame=iv.start,
                src_end_frame=iv.end,
                speed=seg.speed.as_fraction(),
                word_ids=_filter_word_ids_for_interval(seg.word_ids, iv, word_lookup),
                origin_segment_id=seg.segment_instance_id,
            )
        )

    stationary_with_origins = _subtract_cuts_with_origins(state, move_by_seg, used_ids=used_ids)

    if payload.insert_before_instance_id is None:
        ordered = [spec for _, spec in stationary_with_origins] + moved_specs
    else:
        ordered = []
        inserted = False
        for origin_id, spec in stationary_with_origins:
            if not inserted and (
                spec.segment_instance_id == payload.insert_before_instance_id
                or origin_id == payload.insert_before_instance_id
            ):
                ordered.extend(moved_specs)
                inserted = True
            ordered.append(spec)
        if not inserted:
            ordered.extend(moved_specs)

    return _rebuild_state(
        state,
        ordered,
        state.projection.captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_duplicate_segment(
    op_id: str,
    payload: DuplicateSegmentOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    word_lookup = _all_word_tokens(state)
    used_ids = _reserved_segment_ids(state)
    seg_by_id = {seg.segment_instance_id: seg for seg in state.projection.segments}

    dup_specs: list[_SegmentSpec] = []
    for sl in payload.source_slices:
        seg = seg_by_id[sl.segment_instance_id]
        iv = _to_int_interval(sl.src_frames)
        dup_id = _allocate_duplicate_id(seg.segment_instance_id, used_ids)
        dup_specs.append(
            _SegmentSpec(
                segment_instance_id=dup_id,
                lineage_root_id=seg.lineage_root_id,
                src_start_frame=iv.start,
                src_end_frame=iv.end,
                speed=seg.speed.as_fraction(),
                word_ids=_filter_word_ids_for_interval(seg.word_ids, iv, word_lookup),
            )
        )

    base_specs = [_segment_to_spec(seg) for seg in state.projection.segments]
    if payload.insert_before_instance_id is None:
        ordered = [*base_specs, *dup_specs]
    else:
        ordered = []
        for spec in base_specs:
            if spec.segment_instance_id == payload.insert_before_instance_id:
                ordered.extend(dup_specs)
            ordered.append(spec)

    return _rebuild_state(
        state,
        ordered,
        state.projection.captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_set_speed(
    op_id: str,
    payload: SetSpeedOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    word_lookup = _all_word_tokens(state)
    used_ids = _reserved_segment_ids(state)
    target_speed = payload.speed.as_fraction()

    targets_by_seg: dict[str, list[IntInterval]] = {}
    for sl in payload.target_slices:
        targets_by_seg.setdefault(sl.segment_instance_id, []).append(
            _to_int_interval(sl.src_frames)
        )

    specs: list[_SegmentSpec] = []
    for seg in state.projection.segments:
        target_ivs = targets_by_seg.get(seg.segment_instance_id)
        if not target_ivs:
            specs.append(_segment_to_spec(seg))
            continue

        seg_iv = _to_int_interval(seg.src_frames)
        points = [pt for iv in target_ivs for pt in (iv.start, iv.end)]
        pieces = split_interval(seg_iv, points)
        for piece_idx, piece in enumerate(pieces):
            is_targeted = any(
                piece.start >= tiv.start and piece.end <= tiv.end for tiv in target_ivs
            )
            piece_speed = target_speed if is_targeted else seg.speed.as_fraction()
            new_id = (
                seg.segment_instance_id
                if len(pieces) == 1
                else _allocate_id(seg.segment_instance_id, f"sp{piece_idx}", used_ids)
            )
            specs.append(
                _SegmentSpec(
                    segment_instance_id=new_id,
                    lineage_root_id=seg.lineage_root_id,
                    src_start_frame=piece.start,
                    src_end_frame=piece.end,
                    speed=piece_speed,
                    word_ids=_filter_word_ids_for_interval(seg.word_ids, piece, word_lookup),
                    origin_segment_id=seg.segment_instance_id,
                )
            )

    return _rebuild_state(
        state,
        specs,
        state.projection.captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_mute_or_bleep(
    op_id: str,
    payload: MuteWordsOp | BleepWordsOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    used_anchor_ids = _existing_anchor_ids(state)
    anchor_id = _allocate_derived_id("anc_", payload.effect_id, used_anchor_ids)
    anchor = ContentAnchor(
        anchor_id=anchor_id,
        transcript_version=payload.transcript_version,
        word_ids=list(payload.word_ids),
        original_word_outcomes={wid: "PRESERVED" for wid in payload.word_ids},
        original_word_lineage={wid: [wid] for wid in payload.word_ids},
        occurrence_scope=payload.occurrence_scope,
        target_segment_instance_id=payload.target_segment_instance_id,
        fallback_src_frames=payload.fallback_src_frames,
        status="BOUND",
    )
    effect_kind = "BLEEP" if isinstance(payload, BleepWordsOp) else "MUTE"
    freq_hz = payload.freq_hz if isinstance(payload, BleepWordsOp) else None
    new_effect = AudioEffectItem(
        effect_id=payload.effect_id,
        effect_kind=effect_kind,
        anchor=anchor,
        freq_hz=freq_hz,
        projected_sample_ranges=[],
    )
    specs = [_segment_to_spec(seg) for seg in state.projection.segments]
    return _rebuild_state(
        state,
        specs,
        state.projection.captions,
        [*state.projection.audio_effects, new_effect],
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_add_caption(
    op_id: str,
    payload: AddCaptionOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    word_list = list(payload.word_ids)
    used_anchor_ids = _existing_anchor_ids(state)
    anchor_id = _allocate_derived_id("anc_", payload.caption_id, used_anchor_ids)
    anchor = ContentAnchor(
        anchor_id=anchor_id,
        transcript_version=payload.transcript_version,
        word_ids=word_list,
        original_word_outcomes={wid: "PRESERVED" for wid in word_list},
        original_word_lineage={wid: [wid] for wid in word_list},
        occurrence_scope=payload.occurrence_scope,
        target_segment_instance_id=payload.target_segment_instance_id,
        fallback_src_frames=payload.fallback_src_frames,
        status="BOUND",
    )
    new_caption = CaptionItem(
        caption_id=payload.caption_id,
        text=payload.text,
        anchor=anchor,
        style=payload.style,
        min_duration_frames=payload.min_duration_frames,
        projected_cues=[],
    )
    specs = [_segment_to_spec(seg) for seg in state.projection.segments]
    return _rebuild_state(
        state,
        specs,
        [*state.projection.captions, new_caption],
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_update_caption(
    op_id: str,
    payload: UpdateCaptionOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    updated_captions: list[CaptionItem] = []
    for cap in state.projection.captions:
        if cap.caption_id != payload.caption_id:
            updated_captions.append(cap)
            continue
        style_updates: dict[str, object] = {}
        if payload.font_size is not None:
            style_updates["font_size"] = payload.font_size
        if payload.color_hex is not None:
            style_updates["color_hex"] = payload.color_hex
        if payload.bg_color_hex is not None:
            style_updates["bg_color_hex"] = payload.bg_color_hex
        if payload.position is not None:
            style_updates["position"] = payload.position
        new_style = cap.style.model_copy(update=style_updates) if style_updates else cap.style
        cap_updates: dict[str, object] = {"style": new_style}
        if payload.text is not None:
            cap_updates["text"] = payload.text
        updated_captions.append(cap.model_copy(update=cap_updates))

    specs = [_segment_to_spec(seg) for seg in state.projection.segments]
    return _rebuild_state(
        state,
        specs,
        updated_captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_auto_caption(
    op_id: str,
    payload: AutoCaptionOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    versions = {tv.version: tv for tv in state.transcript_versions}
    tv = versions[payload.transcript_version]
    word_map = {w.word_id: w for w in tv.words}
    used_cap_ids = {cap.caption_id for cap in state.projection.captions}
    used_anchor_ids = _existing_anchor_ids(state)

    new_captions: list[CaptionItem] = list(state.projection.captions)
    cue_counter = 1
    for seg in state.projection.segments:
        seg_words = sorted(
            (word_map[wid] for wid in seg.word_ids if wid in word_map),
            key=lambda w: (w.src_frames.start_frame, w.src_frames.end_frame, w.word_id),
        )
        for idx in range(0, len(seg_words), payload.max_words_per_cue):
            chunk = seg_words[idx : idx + payload.max_words_per_cue]
            if not chunk:
                continue
            chunk_ids = [w.word_id for w in chunk]
            while f"auto_cap_{cue_counter}" in used_cap_ids:
                cue_counter += 1
            cap_id = f"auto_cap_{cue_counter}"
            used_cap_ids.add(cap_id)
            cue_counter += 1
            fb = FrameInterval(
                start_frame=min(w.src_frames.start_frame for w in chunk),
                end_frame=max(w.src_frames.end_frame for w in chunk),
            )
            auto_anchor_id = _allocate_derived_id("anc_", cap_id, used_anchor_ids)
            anchor = ContentAnchor(
                anchor_id=auto_anchor_id,
                transcript_version=payload.transcript_version,
                word_ids=chunk_ids,
                original_word_outcomes={wid: "PRESERVED" for wid in chunk_ids},
                original_word_lineage={wid: [wid] for wid in chunk_ids},
                occurrence_scope="SPECIFIC_INSTANCE",
                target_segment_instance_id=seg.segment_instance_id,
                fallback_src_frames=fb,
                status="BOUND",
            )
            new_captions.append(
                CaptionItem(
                    caption_id=cap_id,
                    text=" ".join(w.text for w in chunk),
                    anchor=anchor,
                    style=payload.style,
                    min_duration_frames=payload.min_duration_frames,
                    projected_cues=[],
                )
            )

    specs = [_segment_to_spec(seg) for seg in state.projection.segments]
    return _rebuild_state(
        state,
        specs,
        new_captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_remove_fillers(
    op_id: str,
    payload: RemoveFillersOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    used_anchor_ids = _existing_anchor_ids(state)
    rf_anchor_id = _allocate_derived_id("rf_", op_id, used_anchor_ids)
    anchor = ContentAnchor(
        anchor_id=rf_anchor_id,
        transcript_version=payload.transcript_version,
        word_ids=list(payload.word_ids),
        original_word_outcomes={wid: "PRESERVED" for wid in payload.word_ids},
        original_word_lineage={wid: [wid] for wid in payload.word_ids},
        occurrence_scope="ALL_OCCURRENCES",
        target_segment_instance_id=None,
        fallback_src_frames=FrameInterval(start_frame=0, end_frame=1),
        status="BOUND",
    )
    elided = context.elided_zero_frame_segment_ids if context is not None else frozenset()
    res = resolve_anchor(anchor, state, elided_zero_frame_segment_ids=elided)
    if not res.ok:
        assert res.error is not None
        return None, list(res.warnings), [res.error]

    cuts_by_seg: dict[str, list[IntInterval]] = {}
    for sl in res.slices:
        cuts_by_seg.setdefault(sl.segment_instance_id, []).append(_to_int_interval(sl.src_frames))

    specs = _subtract_cuts_from_segments(state, cuts_by_seg)
    return _rebuild_state(
        state,
        specs,
        state.projection.captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_remove_silences(
    op_id: str,
    payload: RemoveSilencesOp,
    state: TimelineState,
    context: ValidationContext | None,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    assert context is not None and context.silence_intervals is not None
    cuts_by_seg = compute_silence_cut_intervals(
        context.silence_intervals,
        min_silence_frames=payload.min_silence_frames,
        keep_pad_frames=payload.keep_pad_frames,
        segments=state.projection.segments,
    )

    specs = _subtract_cuts_from_segments(state, cuts_by_seg)
    return _rebuild_state(
        state,
        specs,
        state.projection.captions,
        state.projection.audio_effects,
        state.projection.music_tracks,
        op_id=op_id,
    )


def _apply_add_bgm_ducking(
    op_id: str,
    payload: AddBgmDuckingOp,
    state: TimelineState,
) -> tuple[TimelineState | None, list[WarningItem], list[ErrorDetail]]:
    new_track = MusicTrackItem(
        track_id=payload.track_id,
        bgm_asset_id=payload.bgm_asset_id,
        volume_db=payload.volume_db,
        duck_db=payload.duck_db,
        attack_samples=payload.attack_samples,
        release_samples=payload.release_samples,
    )
    specs = [_segment_to_spec(seg) for seg in state.projection.segments]
    return _rebuild_state(
        state,
        specs,
        state.projection.captions,
        state.projection.audio_effects,
        [*state.projection.music_tracks, new_track],
        op_id=op_id,
    )


def apply_operation(
    operation: OperationRecord,
    state: TimelineState,
    *,
    context: ValidationContext | None = None,
) -> ReductionResult:
    """Validate and apply a single timeline-edit OperationRecord to an immutable TimelineState."""
    if not isinstance(operation, OperationRecord):
        raise TypeError(f"Expected OperationRecord, got {type(operation).__name__}.")
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if context is not None and not isinstance(context, ValidationContext):
        raise TypeError(f"Expected ValidationContext or None, got {type(context).__name__}.")

    if operation.op_type in HISTORY_CONTROL_OP_TYPES:
        return ReductionResult(
            ok=False,
            state=state,
            applied_op_ids=(),
            warnings=(),
            errors=(
                _err(
                    ErrorCode.IMPOSSIBLE_OPERATION,
                    f"History-control operation '{operation.op_type.value}' is not supported by "
                    f"the projection reducer.",
                    op_id=operation.op_id,
                    op_type=operation.op_type.value,
                    reason="history_control_op_unsupported",
                ),
            ),
            failed_op_id=operation.op_id,
        )

    val_res = validate_operation(operation, state, context=context)
    if not val_res.valid:
        return ReductionResult(
            ok=False,
            state=state,
            applied_op_ids=(),
            warnings=val_res.warnings,
            errors=val_res.errors,
            failed_op_id=operation.op_id,
        )

    op_id = operation.op_id
    op_type = operation.op_type
    raw = {**operation.payload, "op_type": op_type.value}

    try:
        if op_type == OpType.CUT_RANGE:
            next_state, warns, errs = _apply_cut_range(
                op_id, CutRangeOp.model_validate(raw), state, context
            )
        elif op_type == OpType.KEEP_ONLY_RANGE:
            next_state, warns, errs = _apply_keep_only_range(
                op_id, KeepOnlyRangeOp.model_validate(raw), state
            )
        elif op_type == OpType.REORDER_SEGMENTS:
            next_state, warns, errs = _apply_reorder_segments(
                op_id, ReorderSegmentsOp.model_validate(raw), state
            )
        elif op_type == OpType.DUPLICATE_SEGMENT:
            next_state, warns, errs = _apply_duplicate_segment(
                op_id, DuplicateSegmentOp.model_validate(raw), state
            )
        elif op_type == OpType.SET_SPEED:
            next_state, warns, errs = _apply_set_speed(op_id, SetSpeedOp.model_validate(raw), state)
        elif op_type == OpType.MUTE_WORDS:
            next_state, warns, errs = _apply_mute_or_bleep(
                op_id, MuteWordsOp.model_validate(raw), state
            )
        elif op_type == OpType.BLEEP_WORDS:
            next_state, warns, errs = _apply_mute_or_bleep(
                op_id, BleepWordsOp.model_validate(raw), state
            )
        elif op_type == OpType.ADD_CAPTION:
            next_state, warns, errs = _apply_add_caption(
                op_id, AddCaptionOp.model_validate(raw), state
            )
        elif op_type == OpType.UPDATE_CAPTION:
            next_state, warns, errs = _apply_update_caption(
                op_id, UpdateCaptionOp.model_validate(raw), state
            )
        elif op_type == OpType.AUTO_CAPTION:
            next_state, warns, errs = _apply_auto_caption(
                op_id, AutoCaptionOp.model_validate(raw), state
            )
        elif op_type == OpType.REMOVE_FILLERS:
            next_state, warns, errs = _apply_remove_fillers(
                op_id, RemoveFillersOp.model_validate(raw), state, context
            )
        elif op_type == OpType.REMOVE_SILENCES:
            next_state, warns, errs = _apply_remove_silences(
                op_id, RemoveSilencesOp.model_validate(raw), state, context
            )
        elif op_type == OpType.ADD_BGM_DUCKING:
            next_state, warns, errs = _apply_add_bgm_ducking(
                op_id, AddBgmDuckingOp.model_validate(raw), state
            )
        else:
            return ReductionResult(
                ok=False,
                state=state,
                applied_op_ids=(),
                warnings=val_res.warnings,
                errors=(
                    _err(
                        ErrorCode.INVALID_REQUEST,
                        f"Unsupported operation type '{op_type.value}'.",
                        op_id=op_id,
                    ),
                ),
                failed_op_id=op_id,
            )

    except ValueError as exc:
        return ReductionResult(
            ok=False,
            state=state,
            applied_op_ids=(),
            warnings=val_res.warnings,
            errors=(
                _err(
                    ErrorCode.IMPOSSIBLE_OPERATION,
                    f"Operation '{op_id}' failed during reducer execution: {exc}",
                    op_id=op_id,
                ),
            ),
            failed_op_id=op_id,
        )

    all_warnings = (*val_res.warnings, *warns)
    if errs or next_state is None:
        return ReductionResult(
            ok=False,
            state=state,
            applied_op_ids=(),
            warnings=all_warnings,
            errors=tuple(errs),
            failed_op_id=op_id,
        )

    return ReductionResult(
        ok=True,
        state=next_state,
        applied_op_ids=(op_id,),
        warnings=all_warnings,
        errors=(),
        failed_op_id=None,
    )


def apply_operations(
    operations: Sequence[OperationRecord],
    state: TimelineState,
    *,
    context: ValidationContext | None = None,
) -> ReductionResult:
    """Sequentially validate and apply operations against the evolving TimelineState.

    If any operation fails validation or application, stops immediately and returns the
    original supplied `state` unchanged along with structured errors.
    """
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if context is not None and not isinstance(context, ValidationContext):
        raise TypeError(f"Expected ValidationContext or None, got {type(context).__name__}.")

    op_list = list(operations)
    for item in op_list:
        if not isinstance(item, OperationRecord):
            raise TypeError(f"Expected OperationRecord items, got {type(item).__name__}.")

    current = state
    applied_ids: list[str] = []
    warnings: list[WarningItem] = []

    for op in op_list:
        step = apply_operation(op, current, context=context)
        warnings.extend(step.warnings)
        if not step.ok:
            return ReductionResult(
                ok=False,
                state=state,
                applied_op_ids=(),
                warnings=tuple(warnings),
                errors=step.errors,
                failed_op_id=step.failed_op_id,
            )
        current = step.state
        applied_ids.extend(step.applied_op_ids)

    return ReductionResult(
        ok=True,
        state=current,
        applied_op_ids=tuple(applied_ids),
        warnings=tuple(warnings),
        errors=(),
        failed_op_id=None,
    )
