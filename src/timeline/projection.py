"""Pure, deterministic source <-> presentation coordinate mapping for TimelineProjection (M4).

Coordinate domain & endpoint semantics:
- All video frame intervals are half-open `[start_frame, end_frame)`.
- Valid **frame indices** satisfy:
  - Source frame index: `seg.src_frames.start_frame <= f < seg.src_frames.end_frame`
  - Presentation frame index: `seg.pres_frames.start_frame <= f < seg.pres_frames.end_frame`
  The exclusive endpoint `end_frame` is NEVER treated as a valid frame index by frame-index
  lookup APIs (`find_segments_for_source_frame`, `map_source_frame_to_presentation`,
  `map_presentation_frame_to_source`).
- **Interval boundaries** include the exclusive endpoint:
  - Source boundary: `seg.src_frames.start_frame <= b <= seg.src_frames.end_frame`
  - Presentation boundary: `seg.pres_frames.start_frame <= b <= seg.pres_frames.end_frame`
  Handled explicitly by `map_source_boundary_to_presentation`,
  `map_presentation_boundary_to_source`, and `map_source_interval_to_presentation`.

Timing & reverse-lookup semantics:
- All arithmetic uses exact `fractions.Fraction` and `timeline.timing` (`map_source_to_pres_frame`,
  `round_half_up`). Floating-point arithmetic is never used.
- At `1/1` playback speed, forward and reverse frame-index mappings form an exact bijection
  within each segment.
- At non-unit playback speeds (`speed != 1/1`), quantization and speed scaling mean the
  mapping is not a bijection:
  - Speed > 1: multiple source frames may map to the same presentation frame.
  - Speed < 1: multiple presentation frames may map to the same source frame.
  Frame-index lookups clamp strictly into the target half-open index domain `[start, end - 1]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from shared.contracts import FrameInterval, ProjectedSegment, TimelineProjection
from timeline.intervals import IntInterval, contains_point, intersect
from timeline.timing import (
    ProjectedSegmentTiming,
    map_source_to_pres_frame,
    round_half_up,
)


@dataclass(frozen=True)
class SourceToPresentationMatch:
    """Exact mapping of a valid source frame index to one projected segment occurrence."""

    segment_instance_id: str
    lineage_root_id: str
    src_frame: int
    pres_frame: int
    segment_index: int


@dataclass(frozen=True)
class PresentationToSourceMatch:
    """Exact reverse mapping of a valid presentation frame index to its source segment."""

    segment_instance_id: str
    lineage_root_id: str
    pres_frame: int
    src_frame: int
    segment_index: int


@dataclass(frozen=True)
class ProjectedIntervalMatch:
    """Half-open presentation interval mapped from a source interval on one segment occurrence."""

    segment_instance_id: str
    lineage_root_id: str
    src_frames: FrameInterval
    pres_frames: FrameInterval
    segment_index: int


def _require_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an exact int, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
    return value


def _require_projection(projection: TimelineProjection) -> TimelineProjection:
    if not isinstance(projection, TimelineProjection):
        raise TypeError(f"Expected TimelineProjection, got {type(projection).__name__}.")
    return projection


def _require_segment(segment: ProjectedSegment) -> ProjectedSegment:
    if not isinstance(segment, ProjectedSegment):
        raise TypeError(f"Expected ProjectedSegment, got {type(segment).__name__}.")
    return segment


def _to_int_interval(interval: FrameInterval) -> IntInterval:
    return IntInterval(start=interval.start_frame, end=interval.end_frame)


def _standalone_timing_row(segment: ProjectedSegment) -> ProjectedSegmentTiming:
    """Build a timing row anchored at `segment.pres_frames.start_frame`."""
    speed = segment.speed.as_fraction()
    d_j = segment.src_frames.end_frame - segment.src_frames.start_frame
    t_start = Fraction(segment.pres_frames.start_frame, 1)
    t_end = t_start + Fraction(d_j * speed.denominator, speed.numerator)
    return ProjectedSegmentTiming(
        segment_instance_id=segment.segment_instance_id,
        src_start_frame=segment.src_frames.start_frame,
        src_end_frame=segment.src_frames.end_frame,
        speed=speed,
        t_start=t_start,
        t_end=t_end,
        pres_start_frame=segment.pres_frames.start_frame,
        pres_end_frame=segment.pres_frames.end_frame,
        output_frames=segment.output_frames,
        elided=False,
    )


def _timing_rows_for_projection(
    projection: TimelineProjection,
) -> tuple[ProjectedSegmentTiming, ...]:
    """Construct timing rows anchored to each segment's stored integer presentation boundaries.

    Mapping from a materialized `TimelineProjection` uses stored integer presentation
    boundaries directly (`pres_frames.start_frame`), rather than attempting to infer
    or reconstruct discarded fractional cumulative timing remainders from preceding
    zero-frame/elided segments that are not preserved in the projection document.
    """
    return tuple(_standalone_timing_row(seg) for seg in projection.segments)


def find_segments_for_source_frame(
    projection: TimelineProjection,
    src_frame: int,
) -> tuple[ProjectedSegment, ...]:
    """Return every projected segment occurrence containing valid source frame `src_frame`.

    Uses strict half-open membership `seg.src_frames.start_frame <= src_frame < end_frame`
    and preserves projection segment order. Returns `()` if cut away or empty projection.
    """
    _require_projection(projection)
    _require_non_negative_int(src_frame, "src_frame")
    return tuple(
        seg
        for seg in projection.segments
        if contains_point(_to_int_interval(seg.src_frames), src_frame)
    )


def map_source_boundary_to_presentation(
    segment: ProjectedSegment,
    src_boundary: int,
    *,
    timing_row: ProjectedSegmentTiming | None = None,
) -> int:
    """Map a source interval boundary in `[src_start, src_end]` to presentation boundary.

    Accepts the exclusive source endpoint `segment.src_frames.end_frame` and maps it
    deterministically to `segment.pres_frames.end_frame`.
    """
    _require_segment(segment)
    _require_non_negative_int(src_boundary, "src_boundary")
    src_start = segment.src_frames.start_frame
    src_end = segment.src_frames.end_frame
    if src_boundary < src_start or src_boundary > src_end:
        raise ValueError(
            f"src_boundary {src_boundary} outside segment '{segment.segment_instance_id}' "
            f"closed boundary range [{src_start}, {src_end}]."
        )
    if src_boundary == src_start:
        return segment.pres_frames.start_frame
    if src_boundary == src_end:
        return segment.pres_frames.end_frame

    row = timing_row if timing_row is not None else _standalone_timing_row(segment)
    mapped = map_source_to_pres_frame(row, src_boundary)
    return min(segment.pres_frames.end_frame, max(segment.pres_frames.start_frame, mapped))


def map_presentation_boundary_to_source(
    segment: ProjectedSegment,
    pres_boundary: int,
) -> int:
    """Map a presentation interval boundary in `[pres_start, pres_end]` to source boundary.

    Accepts the exclusive presentation endpoint `segment.pres_frames.end_frame` and maps it
    deterministically to `segment.src_frames.end_frame`.
    """
    _require_segment(segment)
    _require_non_negative_int(pres_boundary, "pres_boundary")
    pres_start = segment.pres_frames.start_frame
    pres_end = segment.pres_frames.end_frame
    if pres_boundary < pres_start or pres_boundary > pres_end:
        raise ValueError(
            f"pres_boundary {pres_boundary} outside segment '{segment.segment_instance_id}' "
            f"closed boundary range [{pres_start}, {pres_end}]."
        )
    if pres_boundary == pres_start:
        return segment.src_frames.start_frame
    if pres_boundary == pres_end:
        return segment.src_frames.end_frame

    speed = segment.speed.as_fraction()
    offset_pres = pres_boundary - pres_start
    mapped = segment.src_frames.start_frame + round_half_up(Fraction(offset_pres, 1) * speed)
    return min(segment.src_frames.end_frame, max(segment.src_frames.start_frame, mapped))


def map_source_frame_to_presentation(
    projection: TimelineProjection,
    src_frame: int,
) -> tuple[SourceToPresentationMatch, ...]:
    """Map a valid source frame index to every matching presentation occurrence.

    Uses strict half-open membership `[src_start, src_end)` so the exclusive end boundary
    is never treated as a valid frame index. Presentation indices are clamped into the
    segment's valid half-open index domain `[pres_start, pres_end - 1]`. Results are
    ordered deterministically by projection segment order.
    """
    _require_projection(projection)
    _require_non_negative_int(src_frame, "src_frame")
    if not projection.segments:
        return ()

    rows = _timing_rows_for_projection(projection)
    matches: list[SourceToPresentationMatch] = []
    for seg_idx, (seg, row) in enumerate(zip(projection.segments, rows, strict=True)):
        if not contains_point(_to_int_interval(seg.src_frames), src_frame):
            continue
        raw_pres = map_source_to_pres_frame(row, src_frame)
        pres_frame = min(seg.pres_frames.end_frame - 1, max(seg.pres_frames.start_frame, raw_pres))
        matches.append(
            SourceToPresentationMatch(
                segment_instance_id=seg.segment_instance_id,
                lineage_root_id=seg.lineage_root_id,
                src_frame=src_frame,
                pres_frame=pres_frame,
                segment_index=seg_idx,
            )
        )
    return tuple(matches)


def map_presentation_frame_to_source(
    projection: TimelineProjection,
    pres_frame: int,
) -> PresentationToSourceMatch:
    """Map a valid presentation frame index in `[0, duration_frames)` to its source segment.

    Raises `ValueError` if the projection is empty, if `pres_frame` is outside
    `[0, projection.duration_frames)` (including the exclusive end `duration_frames`),
    or if no projected segment covers `pres_frame`.

    Reverse mapping uses exact rational scaling `src_start + H((pres_frame - pres_start) * speed)`
    clamped into the segment's valid half-open source frame domain `[src_start, src_end - 1]`.
    At non-unit speeds, this mapping is not guaranteed to be a bijection with forward lookup:
    - Speed > 1: multiple source frames may map to the same presentation frame.
    - Speed < 1: multiple presentation frames may map to the same source frame.
    """
    _require_projection(projection)
    _require_non_negative_int(pres_frame, "pres_frame")
    if not projection.segments or pres_frame >= projection.duration_frames:
        raise ValueError(
            f"Presentation frame {pres_frame} out of range for projection "
            f"[0, {projection.duration_frames})."
        )

    for seg_idx, seg in enumerate(projection.segments):
        if not contains_point(_to_int_interval(seg.pres_frames), pres_frame):
            continue
        speed = seg.speed.as_fraction()
        offset_pres = pres_frame - seg.pres_frames.start_frame
        raw_src = seg.src_frames.start_frame + round_half_up(Fraction(offset_pres, 1) * speed)
        src_frame = min(seg.src_frames.end_frame - 1, max(seg.src_frames.start_frame, raw_src))
        return PresentationToSourceMatch(
            segment_instance_id=seg.segment_instance_id,
            lineage_root_id=seg.lineage_root_id,
            pres_frame=pres_frame,
            src_frame=src_frame,
            segment_index=seg_idx,
        )

    raise ValueError(
        f"Presentation frame {pres_frame} is not covered by any projected segment in "
        f"[0, {projection.duration_frames})."
    )


def map_source_interval_to_presentation(
    projection: TimelineProjection,
    src_interval: FrameInterval,
) -> tuple[ProjectedIntervalMatch, ...]:
    """Map a half-open source FrameInterval to every non-empty presentation interval occurrence.

    Intersects `src_interval` with each projected segment's `src_frames` and maps the
    resulting start and exclusive end boundaries via `map_source_boundary_to_presentation`.
    Zero-length quantized intervals are omitted. Ordered by projection segment order.
    """
    _require_projection(projection)
    if not isinstance(src_interval, FrameInterval):
        raise TypeError(f"Expected FrameInterval, got {type(src_interval).__name__}.")
    if not projection.segments:
        return ()

    query_iv = _to_int_interval(src_interval)
    rows = _timing_rows_for_projection(projection)
    matches: list[ProjectedIntervalMatch] = []

    for seg_idx, (seg, row) in enumerate(zip(projection.segments, rows, strict=True)):
        overlap = intersect(query_iv, _to_int_interval(seg.src_frames))
        if overlap is None:
            continue
        pres_start = map_source_boundary_to_presentation(seg, overlap.start, timing_row=row)
        pres_end = map_source_boundary_to_presentation(seg, overlap.end, timing_row=row)
        if pres_start >= pres_end:
            continue
        matches.append(
            ProjectedIntervalMatch(
                segment_instance_id=seg.segment_instance_id,
                lineage_root_id=seg.lineage_root_id,
                src_frames=FrameInterval(start_frame=overlap.start, end_frame=overlap.end),
                pres_frames=FrameInterval(start_frame=pres_start, end_frame=pres_end),
                segment_index=seg_idx,
            )
        )
    return tuple(matches)
