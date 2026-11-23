"""Deterministic VFR-to-CFR normalization and fail-closed post-normalization verification.

Normalization & A/V Synchronization Policy:
1. Target CFR FPS selection (`select_target_cfr_fps`, exact `fractions.Fraction`):
   - Supported standard CFR ladder:
       `{24/1, 25/1, 30000/1001, 30/1, 50/1, 60000/1001, 60/1}` within `[1/1, 120/1]`.
   - If `r_frame_rate` is within `[1/1, 120/1]` and `0.5 <= avg_frame_rate / r_frame_rate <= 2.0`,
     select `r_frame_rate`.
   - Else select the nearest rate on the CFR ladder within `10%` relative distance of
     `avg_frame_rate` (ties broken toward the higher frame rate).
   - Else if `avg_frame_rate` is within `[1/1, 120/1]` and its reduced denominator `<= 1001`,
     select `avg_frame_rate`.
   - Else fail closed with `400 INVALID_MEDIA_FORMAT` (`reason="unsafe_vfr_target_fps"`).
2. Timeline origin & A/V sync preservation:
   - Before encoding, when audio is present, require
     `|t_a0 - t_v0| <= max(audio_time_base, Fraction(1, 2) * expected_frame_dur)`.
     Exceeding this fails closed (`reason="av_start_offset_exceeds_tolerance"`).
   - Exact CFR output frame count is preflighted using a bounded null-muxer pass
     (`build_vfr_preflight_command`, `-f null - -progress pipe:1`) so the audio duration
     check evaluates against the actual output frame grid rather than an independently
     rounded duration estimate.
   - Before encoding, when audio is present, require source audio duration to not be
     shorter than canonical video duration (preflight frame grid) by more than 1 video
     frame tolerance (ceil(R/F)).
     Exceeding this fails closed (`reason="audio_duration_underrun"`).
   - Video is rebased via `-vf setpts=PTS-STARTPTS -fps_mode cfr -r <num>/<den>`.
   - Audio (when present) is rebased via `-af asetpts=PTS-STARTPTS,apad` with `-shortest`
     so the canonical video stream bounds output timeline termination.
3. Post-normalization verification (fail-closed):
   - Re-inspects the normalized derivative via `MediaInspector`.
   - Verifies confirmed CFR, exact `target_fps`, exact preflight frame count match,
     valid dimensions and frame bounds, matching audio presence/sample rate, A/V
     start-offset tolerance, and audio sample count within:
       `|probed_samples - expected_samples| <= max(1024, ceil(samples_per_frame))`
     where `expected_samples = round_half_up(Fraction(N_norm, 1) * samples_per_frame)`.
"""

from __future__ import annotations

import math
import os
import uuid
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from api.config import APISettings
from api.media.inspector import MediaInspectionResult, MediaInspector
from api.media.subprocess_runner import BoundedSubprocessRunner, SubprocessRunner
from renderer.probe import compute_file_sha256
from shared.contracts import AppError, ErrorCode, PositiveRational
from timeline.timing import (
    fraction_to_positive_rational,
    round_half_up,
    samples_per_frame,
)

SUPPORTED_CFR_LADDER: tuple[Fraction, ...] = (
    Fraction(24, 1),
    Fraction(25, 1),
    Fraction(30000, 1001),
    Fraction(30, 1),
    Fraction(50, 1),
    Fraction(60000, 1001),
    Fraction(60, 1),
)
MIN_TARGET_FPS = Fraction(1, 1)
MAX_TARGET_FPS = Fraction(120, 1)
LADDER_MAX_RELATIVE_DISTANCE = Fraction(1, 10)
MAX_CUSTOM_FPS_DENOMINATOR = 1001
MIN_AUDIO_EXCESS_TOLERANCE_SAMPLES = 1024
_DEFAULT_MAX_STDOUT_BYTES = 65_536
_DEFAULT_MAX_STDERR_BYTES = 262_144


@dataclass(frozen=True)
class VFRNormalizerConfig:
    """Explicit FFmpeg execution configuration for VFR-to-CFR normalization."""

    ffmpeg_bin: str = "ffmpeg"
    timeout_seconds: float = 120.0
    max_stdout_bytes: int = _DEFAULT_MAX_STDOUT_BYTES
    max_stderr_bytes: int = _DEFAULT_MAX_STDERR_BYTES
    video_crf: int = 18
    video_preset: str = "medium"
    audio_bitrate: str = "192k"

    @classmethod
    def from_settings(cls, settings: APISettings) -> VFRNormalizerConfig:
        return cls(
            ffmpeg_bin=settings.ffmpeg_bin,
            timeout_seconds=settings.ffmpeg_normalize_timeout_seconds,
        )


@dataclass(frozen=True)
class NormalizationResult:
    """Verified temporary normalized CFR derivative ready for atomic promotion."""

    temp_path: Path
    normalized_sha256: str
    target_fps: PositiveRational
    inspection: MediaInspectionResult
    expected_audio_samples: int


def _norm_error(
    message: str,
    *,
    reason: str,
    http_status: int = 400,
    retryable: bool = False,
    **details: object,
) -> AppError:
    payload: dict[str, Any] = {"reason": reason, **details}
    return AppError(
        ErrorCode.INVALID_MEDIA_FORMAT,
        message,
        http_status=http_status,
        retryable=retryable,
        details=payload,
    )


def select_target_cfr_fps(
    r_frame_rate: Fraction | None,
    avg_frame_rate: Fraction,
) -> PositiveRational:
    """Deterministically select an exact rational target CFR frame rate."""
    if avg_frame_rate <= 0:
        raise _norm_error(
            "Cannot select target CFR frame rate from non-positive avg_frame_rate.",
            reason="unsafe_vfr_target_fps",
        )

    if (
        r_frame_rate is not None
        and MIN_TARGET_FPS <= r_frame_rate <= MAX_TARGET_FPS
        and Fraction(1, 2) <= (avg_frame_rate / r_frame_rate) <= Fraction(2, 1)
    ):
        return fraction_to_positive_rational(r_frame_rate)

    candidates: list[tuple[Fraction, Fraction]] = []
    for ladder_rate in SUPPORTED_CFR_LADDER:
        rel_dist = abs(ladder_rate - avg_frame_rate) / avg_frame_rate
        if rel_dist <= LADDER_MAX_RELATIVE_DISTANCE:
            candidates.append((rel_dist, ladder_rate))

    if candidates:
        # Minimum relative distance; ties broken deterministically toward higher FPS.
        best_dist = min(dist for dist, _ in candidates)
        best_rate = max(rate for dist, rate in candidates if dist == best_dist)
        return fraction_to_positive_rational(best_rate)

    if (
        MIN_TARGET_FPS <= avg_frame_rate <= MAX_TARGET_FPS
        and avg_frame_rate.denominator <= MAX_CUSTOM_FPS_DENOMINATOR
    ):
        return fraction_to_positive_rational(avg_frame_rate)

    raise _norm_error(
        "Unable to select a safe deterministic target CFR frame rate for VFR input.",
        reason="unsafe_vfr_target_fps",
        avg_frame_rate=f"{avg_frame_rate.numerator}/{avg_frame_rate.denominator}",
    )


def check_av_start_offset(
    inspection: MediaInspectionResult,
    target_fps: PositiveRational,
) -> None:
    """Fail closed if audio and video start timestamps diverge beyond tolerance."""
    if inspection.audio is None:
        return
    expected_frame_dur = Fraction(target_fps.den, target_fps.num)
    tolerance = max(inspection.audio.time_base, Fraction(1, 2) * expected_frame_dur)
    offset = abs(inspection.audio.start_time_seconds - inspection.video.start_time_seconds)
    if offset > tolerance:
        raise _norm_error(
            "Audio and video stream start timestamps diverge beyond allowed synchronization "
            "tolerance.",
            reason="av_start_offset_exceeds_tolerance",
            av_start_offset_seconds=f"{offset.numerator}/{offset.denominator}",
            tolerance_seconds=f"{tolerance.numerator}/{tolerance.denominator}",
        )


def check_source_audio_duration(
    inspection: MediaInspectionResult,
    target_fps: PositiveRational,
    *,
    expected_frames: int | None = None,
) -> None:
    """Fail closed if source audio is shorter than canonical video duration by > 1 frame."""
    if inspection.audio is None:
        return
    if expected_frames is None:
        video_dur = inspection.video.duration_seconds or inspection.container_duration_seconds
        if video_dur is None:
            return
        expected_frames = round_half_up(video_dur * Fraction(target_fps.num, target_fps.den))

    expected_samples = compute_expected_audio_samples(
        expected_frames, target_fps, inspection.audio.sample_rate
    )
    probed_samples = inspection.audio.duration_samples_metadata
    tol = math.ceil(samples_per_frame(target_fps, inspection.audio.sample_rate))
    if probed_samples < expected_samples - tol:
        raise _norm_error(
            "Source audio duration is shorter than video duration by more than allowed tolerance.",
            reason="audio_duration_underrun",
            http_status=400,
            probed_samples=probed_samples,
            expected_samples=expected_samples,
            max_deficit_samples=tol,
        )


def compute_expected_audio_samples(
    frame_count: int,
    fps: PositiveRational,
    sample_rate: int,
) -> int:
    """Compute exact canonical audio sample count for `frame_count` frames at `fps`."""
    return round_half_up(Fraction(frame_count, 1) * samples_per_frame(fps, sample_rate))


def max_allowed_audio_excess_samples(fps: PositiveRational, sample_rate: int) -> int:
    """Return allowed positive AAC/container audio sample excess bound."""
    spf = samples_per_frame(fps, sample_rate)
    return max(MIN_AUDIO_EXCESS_TOLERANCE_SAMPLES, math.ceil(spf))


def build_vfr_preflight_command(
    *,
    ffmpeg_bin: str,
    input_path: Path,
    target_fps: PositiveRational,
    video_stream_index: int,
) -> list[str]:
    """Construct minimal bounded FFmpeg arguments to preflight exact CFR output frame count.

    Runs decoding and CFR video filter graph to null muxer with zero video encoding,
    reporting periodic and final frame progress on stdout via `-progress pipe:1`.
    """
    fps_str = f"{target_fps.num}/{target_fps.den}"
    return [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-map",
        f"0:{video_stream_index}",
        "-vf",
        "setpts=PTS-STARTPTS",
        "-fps_mode",
        "cfr",
        "-r",
        fps_str,
        "-an",
        "-sn",
        "-dn",
        "-f",
        "null",
        "-",
        "-progress",
        "pipe:1",
    ]


def parse_preflight_frame_count(stdout_text: str) -> int:
    """Parse exact output frame count from FFmpeg `-progress pipe:1` key=value stream."""
    last_frame: int | None = None
    has_end = False
    for line in stdout_text.splitlines():
        line = line.strip()
        if line.startswith("frame="):
            val_str = line.split("=", 1)[1].strip()
            try:
                val = int(val_str)
                if val < 0:
                    raise ValueError(f"Negative frame count: {val}")
                last_frame = val
            except ValueError as err:
                raise _norm_error(
                    f"Malformed frame count in preflight progress output: {val_str}",
                    reason="vfr_preflight_malformed_progress",
                    http_status=500,
                ) from err
        elif line == "progress=end":
            has_end = True

    if not has_end or last_frame is None:
        raise _norm_error(
            "Preflight progress stream missing terminal progress=end or frame count.",
            reason="vfr_preflight_incomplete_progress",
            http_status=500,
        )
    if last_frame <= 0:
        raise _norm_error(
            "VFR CFR frame count preflight produced zero frames.",
            reason="vfr_preflight_zero_frames",
            http_status=500,
        )
    return last_frame


def build_vfr_normalize_command(
    *,
    ffmpeg_bin: str,
    input_path: Path,
    output_path: Path,
    target_fps: PositiveRational,
    inspection: MediaInspectionResult,
    video_crf: int = 18,
    video_preset: str = "medium",
    audio_bitrate: str = "192k",
) -> list[str]:
    """Construct deterministic, shell-free FFmpeg arguments for VFR-to-CFR normalization."""
    fps_str = f"{target_fps.num}/{target_fps.den}"
    argv = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-map",
        f"0:{inspection.video.stream_index}",
        "-vf",
        "setpts=PTS-STARTPTS",
        "-fps_mode",
        "cfr",
        "-r",
        fps_str,
        "-c:v",
        "libx264",
        "-crf",
        str(video_crf),
        "-preset",
        video_preset,
        "-pix_fmt",
        "yuv420p",
    ]
    if inspection.audio is not None:
        argv.extend(
            [
                "-map",
                f"0:{inspection.audio.stream_index}",
                "-af",
                "asetpts=PTS-STARTPTS,apad",
                "-c:a",
                "aac",
                "-b:a",
                audio_bitrate,
                "-ar",
                str(inspection.audio.sample_rate),
                "-ac",
                str(inspection.audio.channels),
            ]
        )
    else:
        argv.append("-an")

    argv.extend(
        [
            "-shortest",
            "-map_metadata",
            "-1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-flags:a",
            "+bitexact",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return argv


class VFRNormalizer:
    """Deterministic VFR-to-CFR normalizer with fail-closed post-normalization verification."""

    def __init__(
        self,
        config: VFRNormalizerConfig,
        inspector: MediaInspector,
        *,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self._config = config
        self._inspector = inspector
        self._runner: SubprocessRunner = runner or BoundedSubprocessRunner()

    def preflight_cfr_frame_count(
        self,
        *,
        input_path: Path,
        target_fps: PositiveRational,
        video_stream_index: int,
    ) -> int:
        """Run lightweight null preflight to determine exact CFR output frame count."""
        argv = build_vfr_preflight_command(
            ffmpeg_bin=self._config.ffmpeg_bin,
            input_path=input_path,
            target_fps=target_fps,
            video_stream_index=video_stream_index,
        )
        res = self._runner.run(
            argv,
            timeout_seconds=self._config.timeout_seconds,
            max_stdout_bytes=self._config.max_stdout_bytes,
            max_stderr_bytes=self._config.max_stderr_bytes,
            tool_name="ffmpeg",
        )
        if res.returncode != 0:
            raise _norm_error(
                "VFR CFR frame count preflight failed.",
                reason="vfr_preflight_failed",
                http_status=500,
                returncode=res.returncode,
            )
        return parse_preflight_frame_count(res.stdout.decode("utf-8", errors="replace"))

    def normalize(
        self,
        input_path: Path,
        inspection: MediaInspectionResult,
        *,
        media_root: Path,
    ) -> NormalizationResult:
        """Normalize VFR input into a verified CFR temp file under `media_root/tmp`."""
        if not inspection.is_vfr:
            raise _norm_error(
                "VFR normalization requested for media already verified as CFR.",
                reason="cfr_normalization_unnecessary",
            )
        if input_path.is_symlink() or not input_path.is_file():
            raise _norm_error(
                "Input media file is missing or not a safe regular file.",
                reason="invalid_media_file",
            )

        target_fps = select_target_cfr_fps(
            inspection.video.r_frame_rate,
            inspection.video.avg_frame_rate,
        )
        check_av_start_offset(inspection, target_fps)

        expected_cfr_frames = self.preflight_cfr_frame_count(
            input_path=input_path,
            target_fps=target_fps,
            video_stream_index=inspection.video.stream_index,
        )
        check_source_audio_duration(
            inspection,
            target_fps,
            expected_frames=expected_cfr_frames,
        )

        tmp_dir = (media_root.resolve() / "tmp").resolve()
        tmp_dir.relative_to(media_root.resolve())
        tmp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = tmp_dir / f".norm.{os.getpid()}.{uuid.uuid4().hex}.mp4"

        # Pre-create with 0o600 permissions before FFmpeg writes to it.
        fd = os.open(str(temp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)

        succeeded = False
        try:
            argv = build_vfr_normalize_command(
                ffmpeg_bin=self._config.ffmpeg_bin,
                input_path=input_path,
                output_path=temp_path,
                target_fps=target_fps,
                inspection=inspection,
                video_crf=self._config.video_crf,
                video_preset=self._config.video_preset,
                audio_bitrate=self._config.audio_bitrate,
            )
            res = self._runner.run(
                argv,
                timeout_seconds=self._config.timeout_seconds,
                max_stdout_bytes=self._config.max_stdout_bytes,
                max_stderr_bytes=self._config.max_stderr_bytes,
                tool_name="ffmpeg",
            )
            if res.returncode != 0:
                raise _norm_error(
                    "VFR-to-CFR normalization failed.",
                    reason="ffmpeg_normalize_failed",
                    http_status=500,
                    returncode=res.returncode,
                )

            norm_inspection, expected_samples = self._verify_normalized_output(
                temp_path,
                original=inspection,
                target_fps=target_fps,
                expected_frames=expected_cfr_frames,
            )
            norm_sha256 = compute_file_sha256(temp_path)
            succeeded = True
            return NormalizationResult(
                temp_path=temp_path,
                normalized_sha256=norm_sha256,
                target_fps=target_fps,
                inspection=norm_inspection,
                expected_audio_samples=expected_samples,
            )
        finally:
            if not succeeded:
                with suppress(OSError):
                    temp_path.unlink()

    def _verify_normalized_output(
        self,
        temp_path: Path,
        *,
        original: MediaInspectionResult,
        target_fps: PositiveRational,
        expected_frames: int | None = None,
    ) -> tuple[MediaInspectionResult, int]:
        norm = self._inspector.inspect(temp_path)
        if norm.is_vfr:
            raise _norm_error(
                "Normalized derivative failed CFR verification.",
                reason="normalized_output_not_cfr",
                http_status=500,
            )
        if norm.nominal_fps != target_fps:
            raise _norm_error(
                f"Normalized derivative FPS {norm.nominal_fps.num}/{norm.nominal_fps.den} "
                f"does not match target {target_fps.num}/{target_fps.den}.",
                reason="normalized_fps_mismatch",
                http_status=500,
            )
        if norm.frame_count <= 0:
            raise _norm_error(
                "Normalized derivative produced zero frames.",
                reason="normalized_zero_frames",
                http_status=500,
            )
        if expected_frames is not None and norm.frame_count != expected_frames:
            raise _norm_error(
                f"Normalized derivative frame count {norm.frame_count} "
                f"does not match expected preflight frame count {expected_frames}.",
                reason="normalized_frame_count_mismatch",
                http_status=500,
                frame_count=norm.frame_count,
                expected_frames=expected_frames,
            )
        if norm.has_audio != original.has_audio:
            raise _norm_error(
                "Normalized derivative audio stream presence does not match original media.",
                reason="normalized_audio_presence_mismatch",
                http_status=500,
            )

        if norm.audio is None:
            return norm, 0

        assert original.audio is not None
        if norm.audio.sample_rate != original.audio.sample_rate:
            raise _norm_error(
                "Normalized derivative audio sample rate does not match original media.",
                reason="normalized_sample_rate_mismatch",
                http_status=500,
            )
        check_av_start_offset(norm, target_fps)

        expected_samples = compute_expected_audio_samples(
            norm.frame_count, target_fps, norm.audio.sample_rate
        )
        probed_samples = norm.audio.duration_samples_metadata
        excess = probed_samples - expected_samples
        max_excess = max_allowed_audio_excess_samples(target_fps, norm.audio.sample_rate)

        if excess < -max_excess:
            raise _norm_error(
                "Normalized derivative audio duration is shorter than video frame grid.",
                reason="normalized_audio_underrun",
                http_status=500,
                probed_samples=probed_samples,
                expected_samples=expected_samples,
                max_deficit_samples=max_excess,
            )
        if excess > max_excess:
            raise _norm_error(
                "Normalized derivative audio duration exceeds allowed synchronization tolerance.",
                reason="normalized_audio_excess",
                http_status=500,
                probed_samples=probed_samples,
                expected_samples=expected_samples,
                max_excess_samples=max_excess,
            )
        return norm, expected_samples
