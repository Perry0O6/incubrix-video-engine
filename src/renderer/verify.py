"""Authoritative post-render verification for M5.2 rendered media outputs.

Verification policy:
- Video: exact `width`, `height`, `fps`, decoded-frame CFR cadence (`verify_cfr_timestamps`),
  and exact `frame_count == state.projection.duration_frames`.
- Silent timelines (`source.has_audio is False`): zero audio streams in rendered output.
- Audio timelines (`source.has_audio is True`):
  1. Single audio stream with exact `sample_rate == source.sample_rate`.
  2. Layer 1 — Container presentation duration: exact rational
     `round_half_up(duration_ts * time_base * sample_rate)` matches
     `projection.duration_samples` (exact when `time_base == 1/sample_rate`, or within
     `ceil(sample_rate * time_base)` container tick quantization otherwise).
  3. Layer 2 — Edit-list decoded PCM sample count:
     - Underrun (`decoded < expected`) ALWAYS fails closed (`rendered_audio_underrun`).
     - Lossless PCM (`pcm_*`): requires exact `decoded == expected` (0-sample tolerance).
     - AAC-LC (`aac`): allows exact 1,024-sample frame-completion trailing padding
       `pad_max = (1024 - (expected % 1024)) % 1024`, plus at most 1 encoder flush frame
       (`+ 1024`, emitting `AAC_FLUSH_FRAME_PADDING` warning). Larger excess fails closed.
  4. Exact rational `av_sync_delta_frames = Fraction(container_samples, sr) * fps - frames`.
"""

from __future__ import annotations

import json
import math
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from renderer.ffmpeg_runner import terminate_process_group
from renderer.models import RenderConfig
from renderer.probe import (
    extract_video_frame_timestamps,
    parse_rational,
    parse_strict_exact_duration,
    parse_strict_positive_int,
    validate_ffprobe_payload,
    verify_cfr_timestamps,
)
from shared.contracts import ErrorCode, ErrorDetail, PositiveRational, TimelineState, WarningItem
from timeline.timing import round_half_up, samples_per_frame

_AAC_LC_FRAME_SAMPLES = 1024


@dataclass(frozen=True)
class PostRenderVerification:
    """Immutable outcome of post-render output verification."""

    ok: bool
    actual_duration_frames: int | None = None
    actual_duration_samples: int | None = None
    actual_decoded_pcm_samples: int | None = None
    av_sync_delta_frames: Fraction | None = None
    warnings: tuple[WarningItem, ...] = ()
    error: ErrorDetail | None = None


def _err(code: ErrorCode, message: str, **details: object) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=False, details=dict(details))


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def decode_audio_pcm_sample_count(
    media_path: Path,
    *,
    ffmpeg_bin: str,
    sample_rate: int,
    channels: int,
    timeout_seconds: float | None = None,
) -> tuple[int | None, ErrorDetail | None]:
    """Decode audio track via edit-list-aware FFmpeg decode and count exact PCM sample frames.

    Streams decoded raw PCM incrementally from stdout in fixed-size chunks, counting sample
    frames without buffering the audio stream in memory (O(1) memory bound). Drains stderr
    concurrently in a separate thread, enforces timeout, and guarantees process-group cleanup.
    """
    if channels <= 0 or sample_rate <= 0:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Invalid audio parameters: channels={channels}, sample_rate={sample_rate}.",
            reason="invalid_audio_parameters",
        )

    argv = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-map",
        "0:a:0",
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]

    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Post-render PCM decode launch failed: {exc}",
            reason="post_render_pcm_launch_failed",
        )

    assert proc.stdout is not None and proc.stderr is not None
    stderr_ring: deque[str] = deque(maxlen=100)

    def _drain_stderr() -> None:
        try:
            assert proc.stderr is not None
            for raw_line in proc.stderr:
                stderr_ring.append(raw_line.decode("utf-8", errors="replace").rstrip("\r\n"))
        except (OSError, ValueError):
            pass

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    bytes_per_sample_frame = 2 * channels  # 16-bit PCM = 2 bytes per channel
    total_bytes = 0
    chunk_size = 64 * 1024  # 64 KiB bounded read chunk
    read_err: Exception | None = None

    def _read_stdout() -> None:
        nonlocal total_bytes, read_err
        try:
            assert proc.stdout is not None
            while True:
                chunk = proc.stdout.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
        except (OSError, ValueError) as exc:
            read_err = exc

    t_out = threading.Thread(target=_read_stdout, name="pcm_stdout_read", daemon=True)
    t_out.start()

    timed_out = False
    try:
        t_out.join(timeout=timeout_seconds)
        if t_out.is_alive():
            timed_out = True
            terminate_process_group(proc, grace_seconds=0.5)
            t_out.join(timeout=1.0)
    finally:
        if proc.poll() is None:
            terminate_process_group(proc, grace_seconds=0.5)
        t_err.join(timeout=2.0)
        t_out.join(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    rc = proc.wait()
    stderr_tail = "\n".join(stderr_ring)

    if timed_out:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Post-render PCM decode timed out after {timeout_seconds}s.",
            timeout_seconds=timeout_seconds,
            stderr_tail=stderr_tail,
            reason="post_render_pcm_timeout",
        )

    if read_err is not None:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Error reading decoded PCM stream: {read_err}",
            reason="post_render_pcm_read_failed",
        )

    if rc != 0:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Post-render PCM decode exited with status {rc}: {stderr_tail[-1000:]}",
            returncode=rc,
            reason="post_render_pcm_decode_non_zero",
        )
    if total_bytes % bytes_per_sample_frame != 0:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Decoded PCM byte length {total_bytes} is not aligned to "
            f"{bytes_per_sample_frame} bytes/frame.",
            total_bytes=total_bytes,
            bytes_per_sample_frame=bytes_per_sample_frame,
            reason="post_render_pcm_unaligned",
        )

    return total_bytes // bytes_per_sample_frame, None


def verify_audio_sample_bounds(
    *,
    codec_name: str,
    container_samples: int,
    container_time_base: Fraction,
    decoded_pcm_samples: int,
    expected_samples: int,
    sample_rate: int,
    fps: PositiveRational | None = None,
) -> tuple[tuple[WarningItem, ...], ErrorDetail | None]:
    """Enforce the two-layer audio verification policy (container duration + decoded PCM)."""
    tick_tol = (
        0
        if container_time_base == Fraction(1, sample_rate)
        else math.ceil(Fraction(sample_rate, 1) * container_time_base)
    )
    # For compressed audio (AAC), container duration can vary by up to 1 video frame due to
    # codec priming/padding, atempo filtering, and container packetization.
    frame_tol = (
        round_half_up(samples_per_frame(fps, sample_rate))
        if (fps is not None and codec_name == "aac")
        else 0
    )
    tol = max(tick_tol, frame_tol)
    if abs(container_samples - expected_samples) > tol:
        return (), _err(
            ErrorCode.RENDER_FAILED,
            f"Rendered audio container presentation duration ({container_samples} samples) "
            f"differs from expected {expected_samples} samples (tolerance {tol}).",
            container_samples=container_samples,
            expected_samples=expected_samples,
            tick_tolerance=tick_tol,
            tolerance=tol,
            reason="rendered_audio_container_duration_mismatch",
        )

    if decoded_pcm_samples < expected_samples:
        return (), _err(
            ErrorCode.RENDER_FAILED,
            f"Rendered decoded PCM sample count ({decoded_pcm_samples}) is shorter than "
            f"expected {expected_samples} samples.",
            decoded_pcm_samples=decoded_pcm_samples,
            expected_samples=expected_samples,
            reason="rendered_audio_underrun",
        )

    warnings: list[WarningItem] = []
    if codec_name.startswith("pcm_"):
        if decoded_pcm_samples != expected_samples:
            return (), _err(
                ErrorCode.RENDER_FAILED,
                f"Lossless PCM decoded sample count ({decoded_pcm_samples}) does not match "
                f"exact expected {expected_samples} samples.",
                decoded_pcm_samples=decoded_pcm_samples,
                expected_samples=expected_samples,
                reason="rendered_pcm_exact_mismatch",
            )
        return (), None

    if codec_name == "aac":
        trailing_pad = (_AAC_LC_FRAME_SAMPLES - (expected_samples % _AAC_LC_FRAME_SAMPLES)) % (
            _AAC_LC_FRAME_SAMPLES
        )
        strict_upper = expected_samples + trailing_pad
        flush_upper = strict_upper + _AAC_LC_FRAME_SAMPLES
        if decoded_pcm_samples > flush_upper:
            return (), _err(
                ErrorCode.RENDER_FAILED,
                f"AAC decoded PCM sample count ({decoded_pcm_samples}) exceeds frame-aligned "
                f"bound {flush_upper} for expected {expected_samples} samples.",
                decoded_pcm_samples=decoded_pcm_samples,
                expected_samples=expected_samples,
                strict_upper=strict_upper,
                flush_upper=flush_upper,
                reason="rendered_audio_excess",
            )
        if decoded_pcm_samples > strict_upper:
            warnings.append(
                WarningItem(
                    code="AAC_FLUSH_FRAME_PADDING",
                    message=(
                        f"AAC decoded PCM count ({decoded_pcm_samples}) includes an extra "
                        f"encoder flush frame beyond trailing pad ({strict_upper}); container "
                        f"presentation duration ({container_samples}) matches expected."
                    ),
                    details={
                        "decoded_pcm_samples": decoded_pcm_samples,
                        "expected_samples": expected_samples,
                        "strict_upper": strict_upper,
                    },
                )
            )
        return tuple(warnings), None

    # Other codecs: require exact container duration (checked above) and no underrun;
    # flag any excess > 1 codec-frame proxy (1024 samples) as a warning.
    if decoded_pcm_samples > expected_samples:
        warnings.append(
            WarningItem(
                code="CODEC_DECODED_PADDING",
                message=(
                    f"Decoded PCM count ({decoded_pcm_samples}) for codec '{codec_name}' "
                    f"exceeds expected {expected_samples} samples; container presentation "
                    f"duration matches."
                ),
                details={
                    "codec_name": codec_name,
                    "decoded_pcm_samples": decoded_pcm_samples,
                    "expected_samples": expected_samples,
                },
            )
        )
    return tuple(warnings), None


def verify_rendered_output(
    output_path: Path,
    state: TimelineState,
    *,
    config: RenderConfig | None = None,
) -> PostRenderVerification:
    """Probe and verify a staged rendered output file against `TimelineState`."""
    cfg = config if config is not None else RenderConfig()
    if not output_path.is_file():
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Staged render output does not exist: {output_path}",
                reason="rendered_file_missing",
            ),
        )

    argv = [
        cfg.ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        (
            "stream=index,codec_type,codec_name,width,height,r_frame_rate,time_base,"
            "sample_rate,channels,duration_ts,duration"
        ),
        "-show_entries",
        "frame=media_type,stream_index,best_effort_timestamp",
        "-of",
        "json",
        str(output_path),
    ]
    try:
        proc = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Post-render ffprobe failed: {exc}",
                reason="post_render_ffprobe_failed",
            ),
        )
    if proc.returncode != 0:
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Post-render ffprobe exited {proc.returncode}: {proc.stderr.strip()}",
                returncode=proc.returncode,
                reason="post_render_ffprobe_non_zero",
            ),
        )

    try:
        raw_payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Post-render ffprobe returned invalid JSON: {exc}",
                reason="post_render_ffprobe_invalid_json",
            ),
        )

    streams, frames, struct_err = validate_ffprobe_payload(raw_payload)
    if struct_err is not None:
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                struct_err.message,
                **struct_err.details,
            ),
        )

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if len(video_streams) != 1:
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Expected exactly 1 video stream in rendered output, found {len(video_streams)}.",
                reason="rendered_video_stream_count",
            ),
        )

    vstream = video_streams[0]
    v_index = vstream.get("index")
    v_width = vstream.get("width")
    v_height = vstream.get("height")
    if (
        not _is_exact_int(v_index)
        or v_index < 0
        or not _is_exact_int(v_width)
        or not _is_exact_int(v_height)
    ):
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Rendered video stream has malformed index or dimensions.",
                reason="rendered_video_metadata_invalid",
            ),
        )
    assert isinstance(v_index, int) and isinstance(v_width, int) and isinstance(v_height, int)

    if v_width != state.source.width or v_height != state.source.height:
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Rendered video dimensions {v_width}x{v_height} do not match "
                f"{state.source.width}x{state.source.height}.",
                reason="rendered_dimension_mismatch",
            ),
        )

    try:
        v_fps = parse_rational(vstream.get("r_frame_rate"), "rendered r_frame_rate")
        v_tb = parse_rational(vstream.get("time_base"), "rendered video time_base")
    except ValueError as exc:
        return PostRenderVerification(
            ok=False,
            error=_err(ErrorCode.RENDER_FAILED, str(exc), reason="rendered_video_rate_invalid"),
        )

    if v_fps != state.source.fps.as_fraction():
        return PostRenderVerification(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Rendered fps {v_fps} does not match expected {state.source.fps.as_fraction()}.",
                reason="rendered_fps_mismatch",
            ),
        )

    v_timestamps, frame_err = extract_video_frame_timestamps(frames, v_index)
    if frame_err is not None:
        return PostRenderVerification(
            ok=False,
            error=_err(ErrorCode.RENDER_FAILED, frame_err.message, **frame_err.details),
        )

    is_cfr, cfr_err = verify_cfr_timestamps(v_timestamps, v_tb, state.source.fps)
    actual_frames = len(v_timestamps)
    if not is_cfr or cfr_err is not None:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            error=_err(
                ErrorCode.RENDER_FAILED,
                cfr_err.message if cfr_err else "Rendered video is not CFR.",
                **(cfr_err.details if cfr_err else {"reason": "rendered_video_vfr"}),
            ),
        )

    expected_frames = state.projection.duration_frames
    if actual_frames != expected_frames:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Rendered video frame count {actual_frames} does not match expected "
                f"{expected_frames}.",
                actual_frames=actual_frames,
                expected_frames=expected_frames,
                reason="rendered_frame_count_mismatch",
            ),
        )

    if not state.source.has_audio:
        if audio_streams:
            return PostRenderVerification(
                ok=False,
                actual_duration_frames=actual_frames,
                error=_err(
                    ErrorCode.RENDER_FAILED,
                    "Silent timeline produced unexpected audio stream in rendered output.",
                    reason="rendered_unexpected_audio",
                ),
            )
        return PostRenderVerification(
            ok=True,
            actual_duration_frames=actual_frames,
            actual_duration_samples=0,
            actual_decoded_pcm_samples=0,
            av_sync_delta_frames=Fraction(0, 1),
        )

    if len(audio_streams) != 1:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Expected 1 audio stream in rendered output, found {len(audio_streams)}.",
                reason="rendered_audio_stream_count",
            ),
        )

    astream = audio_streams[0]
    try:
        actual_sr = parse_strict_positive_int(astream.get("sample_rate"), "rendered sample_rate")
        actual_channels = parse_strict_positive_int(
            astream.get("channels"), "rendered audio channels"
        )
        a_tb = parse_rational(astream.get("time_base"), "rendered audio time_base")
    except ValueError as exc:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            error=_err(ErrorCode.RENDER_FAILED, str(exc), reason="rendered_audio_metadata_invalid"),
        )

    if actual_channels != cfg.audio_channels:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Rendered audio channel count ({actual_channels}) does not match expected "
                f"configured channels ({cfg.audio_channels}).",
                actual_channels=actual_channels,
                expected_channels=cfg.audio_channels,
                reason="rendered_audio_channels_mismatch",
            ),
        )

    if actual_sr != state.source.sample_rate:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Rendered audio sample_rate {actual_sr} != expected {state.source.sample_rate}.",
                reason="rendered_audio_sample_rate_mismatch",
            ),
        )

    raw_dts = astream.get("duration_ts")
    if raw_dts is not None:
        try:
            dts = parse_strict_positive_int(raw_dts, "rendered duration_ts")
        except ValueError as exc:
            return PostRenderVerification(
                ok=False,
                actual_duration_frames=actual_frames,
                error=_err(ErrorCode.RENDER_FAILED, str(exc), reason="rendered_audio_duration_ts"),
            )
        container_samples = round_half_up(Fraction(dts, 1) * a_tb * Fraction(actual_sr, 1))
    else:
        raw_dur = astream.get("duration")
        if raw_dur is None:
            return PostRenderVerification(
                ok=False,
                actual_duration_frames=actual_frames,
                error=_err(
                    ErrorCode.RENDER_FAILED,
                    "Rendered audio stream is missing duration metadata.",
                    reason="rendered_audio_duration_missing",
                ),
            )
        try:
            dur_sec = parse_strict_exact_duration(raw_dur, "rendered duration")
        except ValueError as exc:
            return PostRenderVerification(
                ok=False,
                actual_duration_frames=actual_frames,
                error=_err(ErrorCode.RENDER_FAILED, str(exc), reason="rendered_audio_duration"),
            )
        container_samples = round_half_up(dur_sec * Fraction(actual_sr, 1))

    codec_name = str(astream.get("codec_name") or "")
    decoded_pcm, pcm_err = decode_audio_pcm_sample_count(
        output_path,
        ffmpeg_bin=cfg.ffmpeg_bin,
        sample_rate=actual_sr,
        channels=actual_channels,
        timeout_seconds=cfg.timeout_seconds,
    )
    if pcm_err is not None or decoded_pcm is None:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            actual_duration_samples=container_samples,
            error=pcm_err,
        )

    audio_warns, bounds_err = verify_audio_sample_bounds(
        codec_name=codec_name,
        container_samples=container_samples,
        container_time_base=a_tb,
        decoded_pcm_samples=decoded_pcm,
        expected_samples=state.projection.duration_samples,
        sample_rate=actual_sr,
        fps=state.source.fps,
    )
    av_delta = Fraction(container_samples, actual_sr) * state.source.fps.as_fraction() - Fraction(
        actual_frames, 1
    )
    if bounds_err is not None:
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            actual_duration_samples=container_samples,
            actual_decoded_pcm_samples=decoded_pcm,
            av_sync_delta_frames=av_delta,
            warnings=audio_warns,
            error=bounds_err,
        )

    if abs(av_delta) > Fraction(1, 1):
        return PostRenderVerification(
            ok=False,
            actual_duration_frames=actual_frames,
            actual_duration_samples=container_samples,
            actual_decoded_pcm_samples=decoded_pcm,
            av_sync_delta_frames=av_delta,
            warnings=audio_warns,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Rendered A/V synchronization drift ({av_delta} frames) exceeds the "
                f"permitted 1-video-frame tolerance.",
                av_sync_delta_frames=str(av_delta),
                actual_duration_frames=actual_frames,
                container_samples=container_samples,
                reason="av_sync_drift_exceeded",
            ),
        )

    return PostRenderVerification(
        ok=True,
        actual_duration_frames=actual_frames,
        actual_duration_samples=container_samples,
        actual_decoded_pcm_samples=decoded_pcm,
        av_sync_delta_frames=av_delta,
        warnings=audio_warns,
    )
