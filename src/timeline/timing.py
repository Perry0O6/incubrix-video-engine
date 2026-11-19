"""Exact rational timing, cumulative quantization, audio mapping, and atempo decomposition.

Conventions (aligned with frozen Step 0 contracts v1.1.0):
- `speed = PositiveRational(num=p, den=q)` represents PLAYBACK RATE (e.g., 2/1 = 2x faster,
  1/2 = 0.5x slower). Duration scales by the reciprocal `q / p`.
- All quantization uses exact rational round-half-up: `H(x) = floor(x + 1/2)`.
  Floating-point arithmetic and Python's built-in half-even `round()` are never used.
- Zero-frame segments (`N_j == 0`) are elided BEFORE constructing frozen `ProjectedSegment`
  or `AudioSegmentTransform` models, while cumulative rational time `T_j` preserves their
  remainder so total drift stays strictly bounded by <= 1/2 frame.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from shared.contracts import (
    AudioSegmentTransform,
    ContentAnchor,
    PositiveRational,
    SampleInterval,
    WarningItem,
)

STANDARD_SAMPLE_RATE = 48_000
MIN_PLAYBACK_SPEED = Fraction(1, 4)
MAX_PLAYBACK_SPEED = Fraction(4, 1)
MIN_ATEMPO_STAGE = Fraction(1, 2)
MAX_ATEMPO_STAGE = Fraction(2, 1)


def _require_exact_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an exact int, got {type(value).__name__}.")
    return value


def _require_exact_rational(value: Fraction | int, name: str) -> Fraction:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a Fraction or int, got bool.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    raise TypeError(f"{name} must be a Fraction or int (never float), got {type(value).__name__}.")


def round_half_up(value: Fraction | int) -> int:
    """Exact rational round-half-up: H(x) = floor(x + 1/2)."""
    exact = _require_exact_rational(value, "value")
    return math.floor(exact + Fraction(1, 2))


def fraction_to_positive_rational(value: Fraction) -> PositiveRational:
    """Convert a strictly positive Fraction into a reduced frozen PositiveRational."""
    exact = _require_exact_rational(value, "value")
    if exact <= 0:
        raise ValueError(f"Expected strictly positive rational, got {exact}.")
    return PositiveRational(num=exact.numerator, den=exact.denominator)


def duration_multiplier(speed: Fraction) -> Fraction:
    """Return exact duration scale `q / p` for playback rate `speed = p / q` in [1/4, 4/1]."""
    exact_speed = _require_exact_rational(speed, "speed")
    if exact_speed < MIN_PLAYBACK_SPEED or exact_speed > MAX_PLAYBACK_SPEED:
        raise ValueError(
            f"Playback speed {exact_speed} outside allowed range "
            f"[{MIN_PLAYBACK_SPEED}, {MAX_PLAYBACK_SPEED}]."
        )
    return Fraction(exact_speed.denominator, exact_speed.numerator)


def samples_per_frame(
    fps: PositiveRational,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> Fraction:
    """Return exact rational audio samples per video frame: `(sample_rate * fps.den) / fps.num`."""
    _require_exact_int(sample_rate, "sample_rate")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}.")
    return Fraction(sample_rate * fps.den, fps.num)


def canonical_atempo_stages(speed: Fraction) -> tuple[PositiveRational, ...]:
    """Decompose playback speed in [1/4, 4/1] into 1 or 2 exact stages in [1/2, 2/1].

    Examples:
    - 2/1  -> (2/1,)
    - 4/1  -> (2/1, 2/1)
    - 1/4  -> (1/2, 1/2)
    """
    exact_speed = _require_exact_rational(speed, "speed")
    if exact_speed < MIN_PLAYBACK_SPEED or exact_speed > MAX_PLAYBACK_SPEED:
        raise ValueError(
            f"Playback speed {exact_speed} outside allowed range "
            f"[{MIN_PLAYBACK_SPEED}, {MAX_PLAYBACK_SPEED}]."
        )
    if MIN_ATEMPO_STAGE <= exact_speed <= MAX_ATEMPO_STAGE:
        return (fraction_to_positive_rational(exact_speed),)
    if exact_speed > MAX_ATEMPO_STAGE:
        second = exact_speed / MAX_ATEMPO_STAGE
        return (
            PositiveRational(num=2, den=1),
            fraction_to_positive_rational(second),
        )
    second = exact_speed / MIN_ATEMPO_STAGE
    return (
        PositiveRational(num=1, den=2),
        fraction_to_positive_rational(second),
    )


@dataclass(frozen=True)
class SegmentTimingInput:
    """Input descriptor for cumulative video frame projection."""

    segment_instance_id: str
    src_start_frame: int
    src_end_frame: int
    speed: Fraction

    def __post_init__(self) -> None:
        if not self.segment_instance_id:
            raise ValueError("segment_instance_id must be non-empty.")
        _require_exact_int(self.src_start_frame, "src_start_frame")
        _require_exact_int(self.src_end_frame, "src_end_frame")
        if self.src_start_frame < 0 or self.src_start_frame >= self.src_end_frame:
            raise ValueError(
                f"Invalid half-open source frame interval "
                f"[{self.src_start_frame}, {self.src_end_frame})."
            )
        duration_multiplier(self.speed)


@dataclass(frozen=True)
class ProjectedSegmentTiming:
    """Cumulative rational and quantized integer frame timing for a single segment."""

    segment_instance_id: str
    src_start_frame: int
    src_end_frame: int
    speed: Fraction
    t_start: Fraction
    t_end: Fraction
    pres_start_frame: int
    pres_end_frame: int
    output_frames: int
    elided: bool


@dataclass(frozen=True)
class TimelineTimingResult:
    """Result of cumulative rational video frame projection with zero-frame elision."""

    all_rows: tuple[ProjectedSegmentTiming, ...]
    retained_rows: tuple[ProjectedSegmentTiming, ...]
    total_rational_frames: Fraction
    total_output_frames: int
    warnings: tuple[WarningItem, ...]


def project_video_segments(segments: Sequence[SegmentTimingInput]) -> TimelineTimingResult:
    """Project ordered segments using cumulative half-up quantization.

    For segment j:
      D_j = b_j - a_j
      T_j = T_(j-1) + D_j * q_j / p_j
      F_j = H(T_j)
      N_j = F_j - F_(j-1)

    Segments with N_j == 0 are elided from `retained_rows` (with warning
    `SEGMENT_ELIDED_ZERO_FRAMES`) before constructing frozen contract models, while
    `T_j` retains their exact rational duration.
    """
    t_acc = Fraction(0, 1)
    f_prev = 0
    all_rows: list[ProjectedSegmentTiming] = []
    retained_rows: list[ProjectedSegmentTiming] = []
    warnings: list[WarningItem] = []

    for seg in segments:
        d_j = seg.src_end_frame - seg.src_start_frame
        scale = duration_multiplier(seg.speed)
        t_start = t_acc
        t_end = t_start + Fraction(d_j, 1) * scale
        f_end = round_half_up(t_end)
        n_j = f_end - f_prev
        elided = n_j == 0

        row = ProjectedSegmentTiming(
            segment_instance_id=seg.segment_instance_id,
            src_start_frame=seg.src_start_frame,
            src_end_frame=seg.src_end_frame,
            speed=seg.speed,
            t_start=t_start,
            t_end=t_end,
            pres_start_frame=f_prev,
            pres_end_frame=f_end,
            output_frames=n_j,
            elided=elided,
        )
        all_rows.append(row)
        if elided:
            warnings.append(
                WarningItem(
                    code="SEGMENT_ELIDED_ZERO_FRAMES",
                    message=(
                        f"Segment '{seg.segment_instance_id}' quantized to 0 output frames "
                        f"and was elided before projection."
                    ),
                    target_id=seg.segment_instance_id,
                    details={
                        "src_start_frame": seg.src_start_frame,
                        "src_end_frame": seg.src_end_frame,
                        "speed": f"{seg.speed.numerator}/{seg.speed.denominator}",
                    },
                )
            )
        else:
            retained_rows.append(row)

        t_acc = t_end
        f_prev = f_end

    return TimelineTimingResult(
        all_rows=tuple(all_rows),
        retained_rows=tuple(retained_rows),
        total_rational_frames=t_acc,
        total_output_frames=f_prev,
        warnings=tuple(warnings),
    )


def map_source_to_pres_frame(row: ProjectedSegmentTiming, src_frame: int) -> int:
    """Unified source-to-presentation frame mapping: P_j(x) = H(T_(j-1) + (x - a_j) * q_j / p_j)."""
    _require_exact_int(src_frame, "src_frame")
    if src_frame < row.src_start_frame or src_frame > row.src_end_frame:
        raise ValueError(
            f"src_frame {src_frame} outside segment [{row.src_start_frame}, {row.src_end_frame}]."
        )
    scale = duration_multiplier(row.speed)
    return round_half_up(row.t_start + Fraction(src_frame - row.src_start_frame, 1) * scale)


def build_audio_segment_transforms(
    retained_rows: Sequence[ProjectedSegmentTiming],
    fps: PositiveRational,
    sample_rate: int = STANDARD_SAMPLE_RATE,
) -> tuple[AudioSegmentTransform, ...]:
    """Construct validated frozen AudioSegmentTransform models for retained segments only.

    Uses video-locked cumulative sample boundaries `S_j = H(F_j * spf)` and exact
    rational `atempo_stages`. Rejects any zero-frame/elided row.
    """
    spf = samples_per_frame(fps, sample_rate)
    transforms: list[AudioSegmentTransform] = []

    for row in retained_rows:
        if row.elided or row.output_frames <= 0:
            raise ValueError(
                f"Cannot construct AudioSegmentTransform for zero-frame/elided segment "
                f"'{row.segment_instance_id}'."
            )
        src_start = round_half_up(Fraction(row.src_start_frame, 1) * spf)
        src_end = round_half_up(Fraction(row.src_end_frame, 1) * spf)
        pres_start = round_half_up(Fraction(row.pres_start_frame, 1) * spf)
        pres_end = round_half_up(Fraction(row.pres_end_frame, 1) * spf)
        output_samples = pres_end - pres_start

        transforms.append(
            AudioSegmentTransform(
                sample_rate=sample_rate,
                fps=fps,
                src_samples=SampleInterval(start_sample=src_start, end_sample=src_end),
                pres_samples=SampleInterval(start_sample=pres_start, end_sample=pres_end),
                output_samples=output_samples,
                speed=fraction_to_positive_rational(row.speed),
                atempo_stages=list(canonical_atempo_stages(row.speed)),
            )
        )

    return tuple(transforms)


def map_source_to_pres_sample_tail(
    src_sample: int,
    *,
    src_start_sample: int,
    src_end_sample: int,
    pres_start_sample: int,
    pres_end_sample: int,
    speed: Fraction,
) -> int:
    """Clamped presentation-domain audio tail mapping.

    Q_tail(x) = min(S_j, max(S_(j-1), S_(j-1) + H((x - src_start_j) * q_j / p_j)))
    """
    _require_exact_int(src_sample, "src_sample")
    _require_exact_int(src_start_sample, "src_start_sample")
    _require_exact_int(src_end_sample, "src_end_sample")
    _require_exact_int(pres_start_sample, "pres_start_sample")
    _require_exact_int(pres_end_sample, "pres_end_sample")

    if src_start_sample < 0 or src_start_sample >= src_end_sample:
        raise ValueError(f"Invalid source sample interval [{src_start_sample}, {src_end_sample}).")
    if pres_start_sample < 0 or pres_start_sample >= pres_end_sample:
        raise ValueError(
            f"Invalid presentation sample interval [{pres_start_sample}, {pres_end_sample})."
        )
    if src_sample < src_start_sample or src_sample > src_end_sample:
        raise ValueError(f"src_sample {src_sample} outside [{src_start_sample}, {src_end_sample}].")

    scale = duration_multiplier(speed)
    mapped = pres_start_sample + round_half_up(Fraction(src_sample - src_start_sample, 1) * scale)
    return min(pres_end_sample, max(pres_start_sample, mapped))


def elide_anchor_for_zero_frame_segment(
    anchor: ContentAnchor,
    segment_instance_id: str,
) -> tuple[ContentAnchor, WarningItem]:
    """Handle an anchor whose segment was elided by zero-frame quantization.

    Preserves the anchor's transcript-lineage status (`BOUND` or `PARTIAL`), never
    misclassifying quantization elision as `HIDDEN_BY_CUT`, and emits an explicit
    `ANCHOR_ELIDED_BY_QUANTIZATION` warning.
    """
    if anchor.status not in ("BOUND", "PARTIAL"):
        raise ValueError(
            f"Zero-frame quantization elision expects a surviving anchor status "
            f"('BOUND' or 'PARTIAL'), got {anchor.status!r}."
        )
    warning = WarningItem(
        code="ANCHOR_ELIDED_BY_QUANTIZATION",
        message=(
            f"Anchor '{anchor.anchor_id}' produced no projected cues/ranges because segment "
            f"'{segment_instance_id}' quantized to 0 output frames."
        ),
        target_id=anchor.anchor_id,
        details={
            "segment_instance_id": segment_instance_id,
            "reason": "SEGMENT_ELIDED_ZERO_FRAMES",
            "preserved_status": anchor.status,
        },
    )
    return anchor, warning
