"""Milestone 1 unit and property-based tests for exact rational timing and audio alignment."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from shared.contracts import ContentAnchor, FrameInterval, PositiveRational
from timeline.timing import (
    SegmentTimingInput,
    build_audio_segment_transforms,
    canonical_atempo_stages,
    duration_multiplier,
    elide_anchor_for_zero_frame_segment,
    map_source_to_pres_frame,
    map_source_to_pres_sample_tail,
    project_video_segments,
    round_half_up,
    samples_per_frame,
)

FPS_CASES = [
    PositiveRational(num=24, den=1),
    PositiveRational(num=25, den=1),
    PositiveRational(num=30, den=1),
    PositiveRational(num=30000, den=1001),
    PositiveRational(num=24000, den=1001),
]

SPEED_CASES = [
    Fraction(1, 4),
    Fraction(1, 2),
    Fraction(1, 1),
    Fraction(3, 2),
    Fraction(2, 1),
    Fraction(4, 1),
]


# ---------------------------------------------------------------------------
# Required Regression Cases A, B, C, D
# ---------------------------------------------------------------------------
def test_case_a_half_up_versus_half_even() -> None:
    """Case A: H(1/2) == 1 and 1x segment after 1/2 tie yields exact N == 1."""
    assert round_half_up(Fraction(1, 2)) == 1
    assert round_half_up(Fraction(3, 2)) == 2
    assert round_half_up(Fraction(5, 2)) == 3

    segs = [
        SegmentTimingInput("seg_0", 0, 1, Fraction(2, 1)),  # T: 0 -> 1/2, F: 0 -> 1
        SegmentTimingInput("seg_1", 1, 2, Fraction(1, 1)),  # T: 1/2 -> 3/2, F: 1 -> 2 (N=1!)
    ]
    res = project_video_segments(segs)
    assert [r.output_frames for r in res.all_rows] == [1, 1]
    assert res.total_output_frames == 2

    # Must construct frozen AudioSegmentTransform with 0 validator errors across all 5 fps
    for fps in FPS_CASES:
        transforms = build_audio_segment_transforms(res.retained_rows, fps=fps)
        assert len(transforms) == 2


def test_case_b_cumulative_quantization_four_segments_of_three_frames_at_2x() -> None:
    """Case B: 4 segments of 3 source frames at 2x playback -> F=[2,3,5,6], N=[2,1,2,1]."""
    segs = [SegmentTimingInput(f"seg_{i}", i * 3, (i + 1) * 3, Fraction(2, 1)) for i in range(4)]
    res = project_video_segments(segs)
    assert [r.pres_end_frame for r in res.all_rows] == [2, 3, 5, 6]
    assert [r.output_frames for r in res.all_rows] == [2, 1, 2, 1]
    assert res.total_rational_frames == Fraction(6, 1)
    assert res.total_output_frames == 6


def test_case_c_long_cumulative_audio_100_one_frame_segments_at_4x_ntsc() -> None:
    """Case C: 100 one-frame segments at 4x playback, 30000/1001 fps, 48 kHz -> F=25, S=40040."""
    fps_ntsc = PositiveRational(num=30000, den=1001)
    segs = [SegmentTimingInput(f"seg_{i}", i, i + 1, Fraction(4, 1)) for i in range(100)]
    res = project_video_segments(segs)

    assert res.total_rational_frames == Fraction(25, 1)
    assert res.total_output_frames == 25
    assert len(res.retained_rows) == 25
    assert len(res.warnings) == 75
    assert all(w.code == "SEGMENT_ELIDED_ZERO_FRAMES" for w in res.warnings)

    transforms = build_audio_segment_transforms(res.retained_rows, fps=fps_ntsc)
    assert len(transforms) == 25
    assert transforms[-1].pres_samples.end_sample == 40_040
    assert sum(t.output_samples for t in transforms) == 40_040


def test_case_d_audio_tail_mapping_vs_linear_stretch() -> None:
    """Case D: Q_tail matches atempo + tail apad ([1200, 2400)), not linear stretch ([1600, 3200))."""
    start_mapped = map_source_to_pres_sample_tail(
        2400,
        src_start_sample=0,
        src_end_sample=4800,
        pres_start_sample=0,
        pres_end_sample=3200,
        speed=Fraction(2, 1),
    )
    end_mapped = map_source_to_pres_sample_tail(
        4800,
        src_start_sample=0,
        src_end_sample=4800,
        pres_start_sample=0,
        pres_end_sample=3200,
        speed=Fraction(2, 1),
    )
    assert (start_mapped, end_mapped) == (1200, 2400)


# ---------------------------------------------------------------------------
# 5 Frame Rates x 6 Playback Speeds x 100-Segment Frozen Validator Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fps", FPS_CASES)
@pytest.mark.parametrize("speed", SPEED_CASES)
def test_100_segments_across_all_fps_and_speeds_pass_frozen_audio_validator(
    fps: PositiveRational,
    speed: Fraction,
) -> None:
    segs = [SegmentTimingInput(f"seg_{i}", i * 5, i * 5 + ((i % 7) + 1), speed) for i in range(100)]
    res = project_video_segments(segs)
    assert abs(Fraction(res.total_output_frames, 1) - res.total_rational_frames) <= Fraction(1, 2)

    transforms = build_audio_segment_transforms(res.retained_rows, fps=fps)
    assert len(transforms) == len(res.retained_rows)
    spf = samples_per_frame(fps)
    expected_final_sample = round_half_up(Fraction(res.total_output_frames, 1) * spf)
    if transforms:
        assert transforms[-1].pres_samples.end_sample == expected_final_sample
        assert sum(t.output_samples for t in transforms) == expected_final_sample


@pytest.mark.parametrize("fps", FPS_CASES)
def test_mixed_speed_120_segments_zero_validator_rejections(fps: PositiveRational) -> None:
    rng = random.Random(42)
    segs: list[SegmentTimingInput] = []
    pos = 0
    for i in range(120):
        dur = rng.randint(1, 15)
        spd = rng.choice(SPEED_CASES)
        segs.append(SegmentTimingInput(f"seg_{i}", pos, pos + dur, spd))
        pos += dur

    res = project_video_segments(segs)
    assert abs(Fraction(res.total_output_frames, 1) - res.total_rational_frames) <= Fraction(1, 2)
    for row in res.all_rows:
        assert map_source_to_pres_frame(row, row.src_start_frame) == row.pres_start_frame
        assert map_source_to_pres_frame(row, row.src_end_frame) == row.pres_end_frame
        if row.speed == Fraction(1, 1):
            assert row.output_frames == row.src_end_frame - row.src_start_frame

    transforms = build_audio_segment_transforms(res.retained_rows, fps=fps)
    assert len(transforms) == len(res.retained_rows)


# ---------------------------------------------------------------------------
# atempo Decomposition & Zero-Frame Anchor Elision Policy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("speed", "expected"),
    [
        (Fraction(1, 4), [(1, 2), (1, 2)]),
        (Fraction(1, 2), [(1, 2)]),
        (Fraction(1, 1), [(1, 1)]),
        (Fraction(3, 2), [(3, 2)]),
        (Fraction(2, 1), [(2, 1)]),
        (Fraction(4, 1), [(2, 1), (2, 1)]),
        (Fraction(3, 1), [(2, 1), (3, 2)]),
        (Fraction(1, 3), [(1, 2), (2, 3)]),
    ],
)
def test_canonical_atempo_stages_exact_product(
    speed: Fraction,
    expected: list[tuple[int, int]],
) -> None:
    stages = canonical_atempo_stages(speed)
    assert [(s.num, s.den) for s in stages] == expected
    prod = Fraction(1, 1)
    for stage in stages:
        frac = stage.as_fraction()
        assert Fraction(1, 2) <= frac <= Fraction(2, 1)
        prod *= frac
    assert prod == speed


def test_zero_frame_anchor_elision_preserves_status_and_emits_warning() -> None:
    anchor = ContentAnchor(
        anchor_id="anc_001",
        transcript_version=1,
        word_ids=["w_1"],
        original_word_outcomes={"w_1": "PRESERVED"},
        original_word_lineage={"w_1": ["w_1"]},
        fallback_src_frames=FrameInterval(start_frame=0, end_frame=1),
        status="BOUND",
    )
    preserved, warning = elide_anchor_for_zero_frame_segment(anchor, "seg_0001")
    assert preserved.status == "BOUND"
    assert preserved.status != "HIDDEN_BY_CUT"
    assert warning.code == "ANCHOR_ELIDED_BY_QUANTIZATION"
    assert warning.target_id == "anc_001"


def test_rejects_floats_and_elided_rows_in_audio_builder() -> None:
    with pytest.raises(TypeError):
        round_half_up(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        duration_multiplier(Fraction(5, 1))

    res = project_video_segments([SegmentTimingInput("seg_0", 0, 1, Fraction(4, 1))])
    assert res.all_rows[0].elided is True
    with pytest.raises(ValueError):
        build_audio_segment_transforms(res.all_rows, fps=PositiveRational(num=30, den=1))


# ---------------------------------------------------------------------------
# Hypothesis Property-Based Tests
# ---------------------------------------------------------------------------
@settings(max_examples=75)
@given(
    seg_specs=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=30),
            st.sampled_from(SPEED_CASES),
        ),
        min_size=1,
        max_size=60,
    ),
    fps=st.sampled_from(FPS_CASES),
)
def test_hypothesis_cumulative_timing_invariants(
    seg_specs: list[tuple[int, Fraction]],
    fps: PositiveRational,
) -> None:
    segs: list[SegmentTimingInput] = []
    pos = 0
    for idx, (dur, spd) in enumerate(seg_specs):
        segs.append(SegmentTimingInput(f"seg_{idx}", pos, pos + dur, spd))
        pos += dur

    res = project_video_segments(segs)
    assert abs(Fraction(res.total_output_frames, 1) - res.total_rational_frames) <= Fraction(1, 2)
    assert sum(r.output_frames for r in res.retained_rows) == res.total_output_frames

    for row in res.all_rows:
        assert map_source_to_pres_frame(row, row.src_start_frame) == row.pres_start_frame
        assert map_source_to_pres_frame(row, row.src_end_frame) == row.pres_end_frame
        if row.speed == Fraction(1, 1):
            assert row.output_frames == row.src_end_frame - row.src_start_frame

    transforms = build_audio_segment_transforms(res.retained_rows, fps=fps)
    assert len(transforms) == len(res.retained_rows)
