"""Unit tests for M4 source <-> presentation coordinate mapping (`timeline.projection`)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from shared.canonical import canonical_json_text
from shared.contracts import (
    FrameInterval,
    PositiveRational,
    ProjectedSegment,
    TimelineProjection,
)
from timeline.projection import (
    find_segments_for_source_frame,
    map_presentation_boundary_to_source,
    map_presentation_frame_to_source,
    map_source_boundary_to_presentation,
    map_source_frame_to_presentation,
    map_source_interval_to_presentation,
)
from timeline.timing import (
    SegmentTimingInput,
    map_source_to_pres_frame,
    project_video_segments,
)


def _seg(
    seg_id: str,
    src_start: int,
    src_end: int,
    pres_start: int,
    pres_end: int,
    *,
    speed: tuple[int, int] = (1, 1),
    root_id: str = "root_1",
) -> ProjectedSegment:
    return ProjectedSegment(
        segment_instance_id=seg_id,
        lineage_root_id=root_id,
        src_frames=FrameInterval(start_frame=src_start, end_frame=src_end),
        pres_frames=FrameInterval(start_frame=pres_start, end_frame=pres_end),
        output_frames=pres_end - pres_start,
        speed=PositiveRational(num=speed[0], den=speed[1]),
        audio_transform=None,
        word_ids=[],
    )


def _projection(segments: list[ProjectedSegment]) -> TimelineProjection:
    total = segments[-1].pres_frames.end_frame if segments else 0
    return TimelineProjection(duration_frames=total, duration_samples=0, segments=segments)


def test_source_frame_lookup_start_interior_and_exclusive_end_boundary() -> None:
    seg = _seg("seg_1", 10, 40, 0, 30)
    proj = _projection([seg])

    # Start boundary (10) and interior (25) are valid frame indices
    m_start = map_source_frame_to_presentation(proj, 10)
    assert len(m_start) == 1
    assert m_start[0].pres_frame == 0
    assert m_start[0].segment_instance_id == "seg_1"

    m_mid = map_source_frame_to_presentation(proj, 25)
    assert len(m_mid) == 1
    assert m_mid[0].pres_frame == 15

    # Exclusive end (40) is NOT a valid frame index -> no frame-index match
    assert find_segments_for_source_frame(proj, 40) == ()
    assert map_source_frame_to_presentation(proj, 40) == ()

    # Exclusive end (40) IS a valid interval boundary -> maps to pres exclusive end (30)
    assert map_source_boundary_to_presentation(seg, 10) == 0
    assert map_source_boundary_to_presentation(seg, 40) == 30
    assert map_presentation_boundary_to_source(seg, 0) == 10
    assert map_presentation_boundary_to_source(seg, 30) == 40

    with pytest.raises(ValueError):
        map_source_boundary_to_presentation(seg, 41)
    with pytest.raises(ValueError):
        map_presentation_boundary_to_source(seg, 31)


def test_cuts_reordered_and_duplicated_segments_deterministic_order() -> None:
    # Source [0, 30) cut away? No: [30, 50) cut away; [50, 80) reordered before [0, 30);
    # and [0, 30) duplicated at the end.
    s_late = _seg("seg_late", 50, 80, 0, 30)
    s_early = _seg("seg_early", 0, 30, 30, 60)
    s_dup = _seg("seg_early.dup1", 0, 30, 60, 90)
    proj = _projection([s_late, s_early, s_dup])

    # Cut source interval [30, 50) -> no occurrence
    assert find_segments_for_source_frame(proj, 35) == ()
    assert map_source_frame_to_presentation(proj, 35) == ()
    assert (
        map_source_interval_to_presentation(proj, FrameInterval(start_frame=30, end_frame=50)) == ()
    )

    # Reordered segment: source frame 60 maps to pres frame 10
    m_reord = map_source_frame_to_presentation(proj, 60)
    assert len(m_reord) == 1
    assert m_reord[0].segment_instance_id == "seg_late"
    assert m_reord[0].pres_frame == 10

    # Duplicated source frame 10 returns both occurrences in projection segment order
    m_dup = map_source_frame_to_presentation(proj, 10)
    assert [(m.segment_instance_id, m.pres_frame, m.segment_index) for m in m_dup] == [
        ("seg_early", 40, 1),
        ("seg_early.dup1", 70, 2),
    ]

    # Interval mapping across duplicated content returns both mapped intervals in order
    iv_matches = map_source_interval_to_presentation(
        proj, FrameInterval(start_frame=5, end_frame=15)
    )
    assert [(m.segment_instance_id, m.pres_frames) for m in iv_matches] == [
        ("seg_early", FrameInterval(start_frame=35, end_frame=45)),
        ("seg_early.dup1", FrameInterval(start_frame=65, end_frame=75)),
    ]


def test_speed_changes_exact_rational_timing_and_reverse_lookup() -> None:
    # Segment 1: [0, 5) at 3/2x -> H(10/3)=3 output frames [0, 3)
    # Segment 2: [5, 10) at 3/2x -> H(20/3)=7 -> 4 output frames [3, 7)
    # Segment 3: [10, 20) at 1/2x -> 20 output frames [7, 27)
    s1 = _seg("s1", 0, 5, 0, 3, speed=(3, 2))
    s2 = _seg("s2", 5, 10, 3, 7, speed=(3, 2))
    s3 = _seg("s3", 10, 20, 7, 27, speed=(1, 2))
    proj = _projection([s1, s2, s3])

    # Forward frame-index mapping stays strictly within half-open pres bounds
    for src_f in range(5):
        res = map_source_frame_to_presentation(proj, src_f)
        assert len(res) == 1
        assert 0 <= res[0].pres_frame < 3

    # Slow-motion 1/2x: source frame 12 -> 7 + H(2 * 2) = 11
    m_slow = map_source_frame_to_presentation(proj, 12)
    assert len(m_slow) == 1
    assert m_slow[0].pres_frame == 11

    # Reverse lookup maps presentation frame 11 back to source frame 12 on s3
    rev = map_presentation_frame_to_source(proj, 11)
    assert rev.segment_instance_id == "s3"
    assert rev.src_frame == 12
    assert rev.segment_index == 2

    # Reverse lookup on 3/2x segment stays strictly within [src_start, src_end)
    for pres_f in range(3):
        rev_fast = map_presentation_frame_to_source(proj, pres_f)
        assert rev_fast.segment_instance_id == "s1"
        assert 0 <= rev_fast.src_frame < 5

    # Explicit verification of non-bijection speed mapping properties:
    # 1. Speed > 1: multiple source frame indices may map to the same presentation frame index
    m_src1 = map_source_frame_to_presentation(proj, 1)[0].pres_frame
    m_src2 = map_source_frame_to_presentation(proj, 2)[0].pres_frame
    assert m_src1 == m_src2 == 1  # source frames 1 and 2 both map to pres frame 1

    # 2. Speed < 1: multiple presentation frame indices may map to the same source frame index
    s_slow4x = _seg("s_slow", 0, 2, 0, 8, speed=(1, 4))
    proj_slow = _projection([s_slow4x])
    rev_p0 = map_presentation_frame_to_source(proj_slow, 0).src_frame
    rev_p1 = map_presentation_frame_to_source(proj_slow, 1).src_frame
    assert rev_p0 == rev_p1 == 0  # presentation frames 0 and 1 both map to source frame 0


def test_invalid_inputs_empty_projection_immutability_and_determinism() -> None:
    empty_proj = _projection([])
    assert find_segments_for_source_frame(empty_proj, 0) == ()
    assert map_source_frame_to_presentation(empty_proj, 0) == ()
    assert (
        map_source_interval_to_presentation(empty_proj, FrameInterval(start_frame=0, end_frame=10))
        == ()
    )
    with pytest.raises(ValueError):
        map_presentation_frame_to_source(empty_proj, 0)

    proj = _projection([_seg("seg_1", 0, 20, 0, 20)])
    before = canonical_json_text(proj)

    # Negative and out-of-range frame indices rejected
    with pytest.raises(ValueError):
        map_source_frame_to_presentation(proj, -1)
    with pytest.raises(ValueError):
        map_presentation_frame_to_source(proj, -1)
    with pytest.raises(ValueError):
        map_presentation_frame_to_source(proj, 20)  # exclusive end rejected

    # Non-int / bool / float rejected with TypeError
    for bad in [True, 1.5, "0"]:
        with pytest.raises(TypeError):
            map_source_frame_to_presentation(proj, bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            map_presentation_frame_to_source(proj, bad)  # type: ignore[arg-type]

    # Repeated calls are deterministic and never mutate input models
    r1 = map_source_frame_to_presentation(proj, 5)
    r2 = map_source_frame_to_presentation(proj, 5)
    assert r1 == r2
    assert canonical_json_text(proj) == before


def test_elided_segment_fractional_remainder_not_recovered_by_endpoint_agreement() -> None:
    """Demonstrate that matching integer presentation boundaries does not establish recovery.

    Proves that matching integer endpoints do not recover the original fractional
    timing remainder left by an elided zero-frame segment.
    """
    # Original pipeline with an elided segment followed by a retained segment:
    # Segment 0: 1 frame [0, 1) at speed 3/1 (3x)
    #   t_start = 0, t_end = 1/3 -> H(0)=0, H(1/3)=0 -> output_frames = 0 (elided!)
    #   leaves cumulative rational remainder t = 1/3.
    # Segment 1: 3 frames [0, 3) at speed 3/2 (1.5x)
    #   t_start = 1/3, t_end = 1/3 + 3 * (2/3) = 7/3
    #   pres_start = H(1/3) = 0, pres_end = H(7/3) = 2 -> output_frames = 2.
    inputs_original = [
        SegmentTimingInput(
            segment_instance_id="seg_elided",
            src_start_frame=0,
            src_end_frame=1,
            speed=Fraction(3, 1),
        ),
        SegmentTimingInput(
            segment_instance_id="seg_retained",
            src_start_frame=0,
            src_end_frame=3,
            speed=Fraction(3, 2),
        ),
    ]
    orig_res = project_video_segments(inputs_original)
    assert len(orig_res.all_rows) == 2
    assert orig_res.all_rows[0].elided is True
    assert orig_res.all_rows[0].output_frames == 0
    assert len(orig_res.retained_rows) == 1
    orig_row = orig_res.retained_rows[0]
    assert orig_row.t_start == Fraction(1, 3)
    assert orig_row.pres_start_frame == 0
    assert orig_row.pres_end_frame == 2

    # Materialized projection contains ONLY the retained segment:
    seg_retained = _seg("seg_retained", 0, 3, 0, 2, speed=(3, 2))
    proj = _projection([seg_retained])

    # Attempting to reconstruct timing rows from retained segments alone:
    inputs_reconstructed = [
        SegmentTimingInput(
            segment_instance_id=seg_retained.segment_instance_id,
            src_start_frame=seg_retained.src_frames.start_frame,
            src_end_frame=seg_retained.src_frames.end_frame,
            speed=seg_retained.speed.as_fraction(),
        )
    ]
    recon_res = project_video_segments(inputs_reconstructed)
    recon_row = recon_res.retained_rows[0]

    # Integer presentation start/end endpoints match exactly: [0, 2)
    assert recon_row.pres_start_frame == seg_retained.pres_frames.start_frame == 0
    assert recon_row.pres_end_frame == seg_retained.pres_frames.end_frame == 2

    # BUT the rational timing state was NOT recovered:
    # recon_row starts at 0, discarding the 1/3 rational remainder from the elided segment.
    assert recon_row.t_start == Fraction(0, 1)
    assert orig_row.t_start == Fraction(1, 3)
    assert recon_row.t_start != orig_row.t_start

    # This difference affects interior frame mapping:
    # Under original timing (with 1/3 remainder): 1/3 + 2*(2/3) = 5/3 -> maps to pres frame 2
    # Under reconstructed timing (without remainder): 0 + 2*(2/3) = 4/3 -> maps to pres frame 1
    assert map_source_to_pres_frame(orig_row, 2) == 2
    assert map_source_to_pres_frame(recon_row, 2) == 1

    # Mapping from the materialized projection conservatively anchors to stored pres boundaries:
    matches = map_source_frame_to_presentation(proj, 2)
    assert len(matches) == 1
    assert matches[0].pres_frame == 1
