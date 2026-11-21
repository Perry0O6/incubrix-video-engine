"""Deterministic media probing, decoded-frame CFR validation, and asset hash verification.

Authoritative VFR/CFR inspection policy:
- Uses decoded-frame `best_effort_timestamp` in presentation order (via `ffprobe` JSON)
  together with the exact rational stream `time_base`.
- Only frames belonging to the selected video stream's validated `index` may contribute
  to CFR validation. Contradictory `media_type`, missing `stream_index` on video frame
  records, or malformed `stream_index` values fail closed.
- Missing (`None`), duplicate (`ts[i] <= ts[i - 1]`), or non-monotonic timestamps fail
  closed with `ErrorCode.INVALID_MEDIA_FORMAT`.
- CFR tolerance policy (engineering policy, not a claim of mathematical perfection):
  For each frame `i` in `0..N-1`, exact relative start time is
  `t_i = Fraction(ts[i] - ts[0], 1) * time_base`, and expected grid time is
  `i * Fraction(fps.den, fps.num)`. Cadence is accepted as CFR iff
  `|t_i - i * expected_dur| <= max(time_base, Fraction(1, 10) * expected_dur)` for every
  frame `i`. Because `best_effort_timestamp` measures frame start times, container tail
  rounding on the final frame's duration does not produce a false VFR rejection.
- Never silently normalizes VFR media.

Audio metadata validation policy (Strict input-acceptance sanity check):
- Validating container audio duration metadata against `SourceMedia.duration_samples`
  is a strict intake sanity check on container signaling. Container metadata does NOT
  constitute proof of decoded audio correctness or AV sync. Authoritative decoded PCM
  sample-count verification and AV sync measurement are performed during render
  execution in M5.2.
- Primary calculation uses exact rational `duration_ts * time_base * sample_rate` rounded
  via `timeline.timing.round_half_up` (zero floating-point arithmetic).
- If `duration_ts` is present but malformed, probing fails closed without silently falling
  back to `duration`.
- Fallback to `duration` (exact `Fraction` parsing) is used ONLY when `duration_ts` is
  absent (`None`).
- If both `duration_ts` and `duration` are absent (e.g. PCM in Matroska containers), stream
  duration metadata is treated as unavailable (`ProbeResult.audio_duration_samples = None`),
  not an error, deferring duration verification to M5.2 decoded PCM sample counts.
- Gross-mismatch tolerance policy:
  When container audio duration metadata is present, container/codec priming or padding
  (such as AAC in MP4) can cause slight differences between metadata and expected timeline
  samples. Probing enforces a documented gross-mismatch tolerance derived from exactly
  one video frame converted to audio samples using exact rational arithmetic:
  `tol_samples = round_half_up(samples_per_frame(fps, sample_rate))`.
  Arbitrary 1-second heuristics and universal 2,048-sample allowances are rejected.
  - Underrun (`audio_samples < expected_samples - tol_samples`): fails closed (`audio_duration_underrun`).
  - Excess (`audio_samples > expected_samples + tol_samples`): fails closed (`audio_duration_excess`).
  - Within tolerance (`|audio_samples - expected_samples| <= tol_samples`): accepted.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from renderer.models import ProbeResult, RenderAssetMap, RenderConfig
from shared.contracts import ErrorCode, ErrorDetail, PositiveRational, SourceMedia, WarningItem
from timeline.timing import round_half_up, samples_per_frame

_HASH_CHUNK_BYTES = 1 << 20


def _err(code: ErrorCode, message: str, **details: object) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=False, details=dict(details))


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_ascii_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def parse_strict_positive_int(raw: object, name: str) -> int:
    """Parse a positive exact int or digit-only ASCII string representing a positive int."""
    if _is_exact_int(raw):
        assert isinstance(raw, int)
        if raw <= 0:
            raise ValueError(f"{name} must be a positive integer, got {raw!r}.")
        return raw
    if isinstance(raw, str) and _is_ascii_digits(raw):
        parsed = int(raw)
        if parsed <= 0:
            raise ValueError(f"{name} must be a positive integer, got {raw!r}.")
        return parsed
    raise ValueError(f"Invalid positive integer for {name}: {raw!r}.")


def parse_rational(raw: object, name: str) -> Fraction:
    """Parse an FFprobe rational string (`'N/D'` or `'N'`) into an exact positive Fraction."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Invalid rational string for {name}: {raw!r}.")
    stripped = raw.strip()
    parts = stripped.split("/")
    if len(parts) == 1:
        if not _is_ascii_digits(parts[0]):
            raise ValueError(f"Malformed rational string for {name}: {raw!r}.")
        num, den = int(parts[0]), 1
    elif len(parts) == 2:
        if not _is_ascii_digits(parts[0]) or not _is_ascii_digits(parts[1]):
            raise ValueError(f"Malformed rational string for {name}: {raw!r}.")
        num, den = int(parts[0]), int(parts[1])
    else:
        raise ValueError(f"Malformed rational string for {name}: {raw!r}.")
    if num <= 0 or den <= 0:
        raise ValueError(f"Rational {name} must be strictly positive, got {raw!r}.")
    return Fraction(num, den)


def parse_strict_exact_duration(raw: object, name: str) -> Fraction:
    """Parse an exact positive duration (`int`, decimal string, or `'N/D'` rational string).

    Rejects booleans, floats, negative/zero values, NaN/Inf, signs, and malformed strings.
    """
    if _is_exact_int(raw):
        assert isinstance(raw, int)
        if raw <= 0:
            raise ValueError(f"{name} must be strictly positive, got {raw!r}.")
        return Fraction(raw, 1)
    if not isinstance(raw, str):
        raise TypeError(f"Invalid duration type for {name}: {type(raw).__name__}.")
    stripped = raw.strip()
    if not stripped or not stripped.isascii():
        raise ValueError(f"Invalid duration string for {name}: {raw!r}.")
    if "/" in stripped:
        return parse_rational(stripped, name)
    parts = stripped.split(".")
    if len(parts) == 1:
        if not _is_ascii_digits(parts[0]):
            raise ValueError(f"Malformed duration string for {name}: {raw!r}.")
    elif len(parts) == 2:
        if not _is_ascii_digits(parts[0]) or not _is_ascii_digits(parts[1]):
            raise ValueError(f"Malformed duration string for {name}: {raw!r}.")
    else:
        raise ValueError(f"Malformed duration string for {name}: {raw!r}.")
    value = Fraction(stripped)
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive, got {raw!r}.")
    return value


def validate_ffprobe_payload(
    payload: object,
) -> tuple[list[dict[str, object]], list[dict[str, object]], ErrorDetail | None]:
    """Strictly validate top-level FFprobe JSON structure before any field access."""
    if not isinstance(payload, dict):
        return (
            [],
            [],
            _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"ffprobe JSON payload must be an object, got {type(payload).__name__}.",
                reason="ffprobe_payload_not_object",
            ),
        )
    streams = payload.get("streams")
    if not isinstance(streams, list):
        return (
            [],
            [],
            _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                "ffprobe JSON payload must contain a 'streams' list.",
                reason="ffprobe_streams_invalid",
            ),
        )
    frames = payload.get("frames")
    if not isinstance(frames, list):
        return (
            [],
            [],
            _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                "ffprobe JSON payload must contain a 'frames' list.",
                reason="ffprobe_frames_invalid",
            ),
        )

    validated_streams: list[dict[str, object]] = []
    for idx, entry in enumerate(streams):
        if not isinstance(entry, dict):
            return (
                [],
                [],
                _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    f"ffprobe stream entry at index {idx} must be an object, "
                    f"got {type(entry).__name__}.",
                    stream_list_index=idx,
                    reason="ffprobe_stream_entry_invalid",
                ),
            )
        validated_streams.append(entry)

    validated_frames: list[dict[str, object]] = []
    for idx, entry in enumerate(frames):
        if not isinstance(entry, dict):
            return (
                [],
                [],
                _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    f"ffprobe frame entry at index {idx} must be an object, "
                    f"got {type(entry).__name__}.",
                    frame_list_index=idx,
                    reason="ffprobe_frame_entry_invalid",
                ),
            )
        validated_frames.append(entry)

    return validated_streams, validated_frames, None


def extract_video_frame_timestamps(
    frames: Sequence[dict[str, object]],
    selected_video_index: int,
) -> tuple[list[int | None], ErrorDetail | None]:
    """Isolate decoded timestamps belonging strictly to `selected_video_index`.

    - Rejects malformed `media_type` or `stream_index` fields on any frame record.
    - Rejects contradictory or missing `media_type` on records claiming `selected_video_index`.
    - Rejects video frame records missing `stream_index`.
    - Ignores valid frames belonging to other video or audio streams.
    """
    timestamps: list[int | None] = []
    for idx, frame in enumerate(frames):
        raw_media = frame.get("media_type")
        if raw_media is not None and not isinstance(raw_media, str):
            return [], _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Frame entry {idx} has non-string media_type: {raw_media!r}.",
                frame_entry_index=idx,
                reason="malformed_frame_media_type",
            )
        raw_sidx = frame.get("stream_index")
        if raw_sidx is not None and (not _is_exact_int(raw_sidx) or raw_sidx < 0):
            return [], _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Frame entry {idx} has malformed stream_index: {raw_sidx!r}.",
                frame_entry_index=idx,
                reason="malformed_frame_stream_index",
            )

        if raw_sidx == selected_video_index:
            if raw_media != "video":
                return [], _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    f"Frame entry {idx} claims selected video stream_index "
                    f"{selected_video_index} with contradictory media_type {raw_media!r}.",
                    frame_entry_index=idx,
                    stream_index=selected_video_index,
                    media_type=raw_media,
                    reason="contradictory_frame_media_type",
                )
            raw_ts = frame.get("best_effort_timestamp")
            if raw_ts is not None and not _is_exact_int(raw_ts):
                return [], _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    f"Frame entry {idx} has non-integer best_effort_timestamp: {raw_ts!r}.",
                    frame_entry_index=idx,
                    reason="malformed_frame_timestamp",
                )
            timestamps.append(raw_ts)
        elif raw_media == "video":
            if raw_sidx is None:
                return [], _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    f"Video frame entry {idx} is missing stream_index.",
                    frame_entry_index=idx,
                    reason="missing_video_frame_stream_index",
                )
            # Valid video frame belonging to a different video stream -> isolate/ignore.
            continue

    return timestamps, None


def validate_audio_duration_metadata(
    astream: dict[str, object],
    *,
    fps: PositiveRational | Fraction,
    sample_rate: int,
    expected_samples: int,
) -> tuple[int | None, tuple[WarningItem, ...], ErrorDetail | None]:
    """Validate audio stream duration metadata using exact rational arithmetic.

    Input-acceptance policy note:
    Validating container audio duration metadata against `SourceMedia.duration_samples`
    is a strict intake sanity check on container signaling. Container metadata does NOT
    constitute proof of decoded audio correctness or AV sync. Authoritative decoded PCM
    sample-count verification and AV sync measurement are performed during render
    execution in M5.2.

    Policy:
    - If `duration_ts` is present (not None), it MUST be a valid positive integer/digit
      string paired with a valid positive rational `time_base`; malformed `duration_ts`
      or `time_base` fails closed without falling back to `duration`.
    - Only when `duration_ts` is absent (`None`) does probing fall back to `duration`,
      parsed strictly via exact `Fraction` (no float conversion).
    - If both `duration_ts` and `duration` are absent (e.g. PCM in Matroska containers),
      stream duration metadata is treated as unavailable (`ProbeResult.audio_duration_samples = None`),
      not an error, returning `(None, (), None)`.
    - Gross-mismatch tolerance policy:
      When container audio duration metadata is present, container/codec priming or padding
      (such as AAC in MP4) can cause slight differences between metadata and expected timeline
      samples. Probing enforces a documented gross-mismatch tolerance derived from exactly
      one video frame converted to audio samples using exact rational arithmetic:
      `tol_samples = round_half_up(samples_per_frame(fps, sample_rate))`.
      Universal 2,048-sample or 1-second tolerances are rejected.
      - Underrun (`audio_samples < expected_samples - tol_samples`): fails closed (`audio_duration_underrun`).
      - Excess (`audio_samples > expected_samples + tol_samples`): fails closed (`audio_duration_excess`).
      - Within tolerance (`|audio_samples - expected_samples| <= tol_samples`): accepted without warnings.
    """
    if isinstance(fps, Fraction):
        fps_rat = PositiveRational(num=fps.numerator, den=fps.denominator)
    elif isinstance(fps, PositiveRational):
        fps_rat = fps
    else:
        raise TypeError(f"fps must be PositiveRational or Fraction, got {type(fps).__name__}.")

    raw_dur_ts = astream.get("duration_ts")
    raw_dur = astream.get("duration")
    audio_samples: int

    if raw_dur_ts is not None:
        try:
            dur_ts = parse_strict_positive_int(raw_dur_ts, "duration_ts")
        except ValueError as exc:
            return (
                None,
                (),
                _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    str(exc),
                    reason="invalid_audio_duration_ts",
                ),
            )
        try:
            audio_tb = parse_rational(astream.get("time_base"), "audio time_base")
        except ValueError as exc:
            return (
                None,
                (),
                _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    str(exc),
                    reason="invalid_audio_time_base",
                ),
            )
        audio_samples = round_half_up(Fraction(dur_ts, 1) * audio_tb * Fraction(sample_rate, 1))
    elif raw_dur is not None:
        try:
            dur_sec = parse_strict_exact_duration(raw_dur, "audio duration")
        except (ValueError, TypeError) as exc:
            return (
                None,
                (),
                _err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    str(exc),
                    reason="invalid_audio_duration",
                ),
            )
        audio_samples = round_half_up(dur_sec * Fraction(sample_rate, 1))
    else:
        # Both duration_ts and duration are absent (e.g. PCM in Matroska containers).
        # Missing optional container stream duration metadata is treated as unavailable,
        # not malformed. Decoded PCM verification during M5.2 render execution is authoritative.
        return None, (), None

    tol_samples = round_half_up(samples_per_frame(fps_rat, sample_rate))

    if audio_samples < expected_samples - tol_samples:
        return (
            audio_samples,
            (),
            _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Probed audio metadata duration ({audio_samples} samples) is shorter than "
                f"SourceMedia.duration_samples ({expected_samples} samples) by more than "
                f"one video frame tolerance ({tol_samples} samples).",
                probed_audio_samples=audio_samples,
                expected_audio_samples=expected_samples,
                tolerance_samples=tol_samples,
                reason="audio_duration_underrun",
            ),
        )

    if audio_samples > expected_samples + tol_samples:
        return (
            audio_samples,
            (),
            _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Probed audio metadata duration ({audio_samples} samples) exceeds "
                f"SourceMedia.duration_samples ({expected_samples} samples) by more than "
                f"one video frame tolerance ({tol_samples} samples).",
                probed_audio_samples=audio_samples,
                expected_audio_samples=expected_samples,
                tolerance_samples=tol_samples,
                reason="audio_duration_excess",
            ),
        )

    return audio_samples, (), None


def compute_file_sha256(path: Path, *, chunk_size: int = _HASH_CHUNK_BYTES) -> str:
    """Stream-hash a file in fixed-size chunks without loading entire media into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_source_asset_hash(
    source: SourceMedia,
    assets: RenderAssetMap,
    *,
    actual_sha256: str,
) -> ErrorDetail | None:
    """Verify the supplied rendering file's SHA-256 against the correct provenance field."""
    if source.was_vfr:
        expected = assets.normalized_source_sha256
        if expected is None:
            return _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                "SourceMedia.was_vfr is True, so RenderAssetMap.normalized_source_sha256 is "
                "required when source hash verification is enabled.",
                media_id=source.media_id,
                reason="missing_normalized_source_sha256",
            )
        if actual_sha256 != expected:
            return _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Normalized source SHA-256 mismatch for '{source.media_id}': "
                f"expected {expected}, got {actual_sha256}.",
                media_id=source.media_id,
                expected_sha256=expected,
                actual_sha256=actual_sha256,
                reason="normalized_source_sha256_mismatch",
            )
        return None

    if actual_sha256 != source.sha256:
        return _err(
            ErrorCode.INVALID_MEDIA_FORMAT,
            f"Original source SHA-256 mismatch for '{source.media_id}': "
            f"expected {source.sha256}, got {actual_sha256}.",
            media_id=source.media_id,
            expected_sha256=source.sha256,
            actual_sha256=actual_sha256,
            reason="source_sha256_mismatch",
        )
    return None


def verify_cfr_timestamps(
    timestamps: Sequence[int | None],
    time_base: Fraction,
    expected_fps: PositiveRational,
) -> tuple[bool, ErrorDetail | None]:
    """Validate decoded-frame `best_effort_timestamp` sequence against CFR tolerance policy."""
    if not timestamps:
        return False, _err(
            ErrorCode.INVALID_MEDIA_FORMAT,
            "No decoded video frame timestamps available for CFR inspection.",
            reason="empty_frame_timestamps",
        )
    if time_base <= 0:
        return False, _err(
            ErrorCode.INVALID_MEDIA_FORMAT,
            f"Video stream time_base must be > 0, got {time_base}.",
            reason="invalid_time_base",
        )

    cleaned: list[int] = []
    for idx, ts in enumerate(timestamps):
        if ts is None or not _is_exact_int(ts):
            return False, _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Frame {idx} is missing a valid integer best_effort_timestamp.",
                frame_index=idx,
                reason="missing_frame_timestamp",
            )
        assert isinstance(ts, int)
        if cleaned and ts <= cleaned[-1]:
            return False, _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Non-monotonic or duplicate frame timestamp at frame {idx}: "
                f"{ts} <= {cleaned[-1]}.",
                frame_index=idx,
                previous_timestamp=cleaned[-1],
                current_timestamp=ts,
                reason="duplicate_or_non_monotonic_timestamp",
            )
        cleaned.append(ts)

    expected_dur = Fraction(expected_fps.den, expected_fps.num)
    tolerance = max(time_base, Fraction(1, 10) * expected_dur)
    t0 = cleaned[0]

    for idx, ts in enumerate(cleaned):
        rel_time = Fraction(ts - t0, 1) * time_base
        ideal_time = Fraction(idx, 1) * expected_dur
        deviation = abs(rel_time - ideal_time)
        if deviation > tolerance:
            return False, _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Variable frame rate detected at frame {idx}: timestamp deviation "
                f"{deviation}s exceeds CFR policy tolerance {tolerance}s.",
                frame_index=idx,
                deviation_seconds=f"{deviation.numerator}/{deviation.denominator}",
                tolerance_seconds=f"{tolerance.numerator}/{tolerance.denominator}",
                reason="vfr_cadence_detected",
            )
    return True, None


def probe_source_media(
    source: SourceMedia,
    assets: RenderAssetMap,
    *,
    config: RenderConfig | None = None,
) -> ProbeResult:
    """Probe the supplied rendering source via ffprobe and validate against `SourceMedia`."""
    cfg = config if config is not None else RenderConfig()
    src_path = assets.source_video_path

    if not src_path.is_file():
        return ProbeResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Source media file does not exist: {src_path}",
                path=str(src_path),
                reason="source_file_missing",
            ),
        )

    actual_sha256: str | None = None
    if cfg.verify_source_sha256:
        actual_sha256 = compute_file_sha256(src_path)
        hash_err = verify_source_asset_hash(source, assets, actual_sha256=actual_sha256)
        if hash_err is not None:
            return ProbeResult(ok=False, sha256=actual_sha256, error=hash_err)

    argv = [
        cfg.ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        (
            "stream=index,codec_type,width,height,r_frame_rate,time_base,"
            "sample_rate,duration_ts,duration"
        ),
        "-show_entries",
        "frame=media_type,stream_index,best_effort_timestamp",
        "-of",
        "json",
        str(src_path),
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
        return ProbeResult(
            ok=False,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"ffprobe invocation failed: {exc}",
                reason="ffprobe_exec_failed",
            ),
        )

    if proc.returncode != 0:
        return ProbeResult(
            ok=False,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"ffprobe rejected media file (exit {proc.returncode}): {proc.stderr.strip()}",
                returncode=proc.returncode,
                reason="ffprobe_non_zero",
            ),
        )

    try:
        raw_payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return ProbeResult(
            ok=False,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"ffprobe returned invalid JSON: {exc}",
                reason="ffprobe_invalid_json",
            ),
        )

    streams, frames, struct_err = validate_ffprobe_payload(raw_payload)
    if struct_err is not None:
        return ProbeResult(ok=False, sha256=actual_sha256, error=struct_err)

    for idx, entry in enumerate(streams):
        ct = entry.get("codec_type")
        if ct is not None and not isinstance(ct, str):
            return ProbeResult(
                ok=False,
                sha256=actual_sha256,
                error=_err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    f"Stream entry {idx} has non-string codec_type: {ct!r}.",
                    stream_list_index=idx,
                    reason="invalid_stream_codec_type",
                ),
            )

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not video_streams:
        return ProbeResult(
            ok=False,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                "Source media contains no video stream.",
                reason="missing_video_stream",
            ),
        )

    vstream = video_streams[0]
    raw_vindex = vstream.get("index")
    if not _is_exact_int(raw_vindex) or raw_vindex < 0:
        return ProbeResult(
            ok=False,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Selected video stream has invalid index: {raw_vindex!r}.",
                reason="invalid_video_stream_index",
            ),
        )
    assert isinstance(raw_vindex, int)
    selected_video_index = raw_vindex

    raw_width = vstream.get("width")
    raw_height = vstream.get("height")
    if not _is_exact_int(raw_width) or not _is_exact_int(raw_height):
        return ProbeResult(
            ok=False,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Video stream dimensions must be exact integers, got "
                f"{raw_width!r}x{raw_height!r}.",
                reason="invalid_video_dimensions",
            ),
        )
    assert isinstance(raw_width, int) and isinstance(raw_height, int)
    if raw_width != source.width or raw_height != source.height:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Video dimensions {raw_width}x{raw_height} do not match SourceMedia "
                f"{source.width}x{source.height}.",
                reason="dimension_mismatch",
            ),
        )

    try:
        probed_fps = parse_rational(vstream.get("r_frame_rate"), "r_frame_rate")
        time_base = parse_rational(vstream.get("time_base"), "time_base")
    except ValueError as exc:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            sha256=actual_sha256,
            error=_err(ErrorCode.INVALID_MEDIA_FORMAT, str(exc), reason="invalid_stream_rate"),
        )

    if probed_fps != source.fps.as_fraction():
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            fps=probed_fps,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Video r_frame_rate {probed_fps} does not match SourceMedia.fps "
                f"{source.fps.as_fraction()}.",
                reason="fps_mismatch",
            ),
        )

    video_timestamps, frame_err = extract_video_frame_timestamps(frames, selected_video_index)
    if frame_err is not None:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            fps=probed_fps,
            sha256=actual_sha256,
            error=frame_err,
        )

    is_cfr, cfr_err = verify_cfr_timestamps(video_timestamps, time_base, source.fps)
    if not is_cfr or cfr_err is not None:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            frame_count=len(video_timestamps),
            fps=probed_fps,
            is_cfr=False,
            sha256=actual_sha256,
            error=cfr_err,
        )

    frame_count = len(video_timestamps)
    if frame_count != source.duration_frames:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            frame_count=frame_count,
            fps=probed_fps,
            is_cfr=True,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Decoded video frame count {frame_count} does not match "
                f"SourceMedia.duration_frames {source.duration_frames}.",
                reason="frame_count_mismatch",
            ),
        )

    if len(audio_streams) > 1:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            frame_count=frame_count,
            fps=probed_fps,
            is_cfr=True,
            has_audio=True,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"Source media contains {len(audio_streams)} audio streams; "
                f"at most one audio stream is supported.",
                audio_stream_count=len(audio_streams),
                reason="multiple_audio_streams",
            ),
        )

    has_audio = bool(audio_streams)
    if not source.has_audio and has_audio:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            frame_count=frame_count,
            fps=probed_fps,
            is_cfr=True,
            has_audio=True,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                "SourceMedia.has_audio is False, but probed file contains an audio stream.",
                reason="unexpected_audio_stream",
            ),
        )

    if source.has_audio and not has_audio:
        return ProbeResult(
            ok=False,
            width=raw_width,
            height=raw_height,
            frame_count=frame_count,
            fps=probed_fps,
            is_cfr=True,
            has_audio=False,
            sha256=actual_sha256,
            error=_err(
                ErrorCode.NO_AUDIO_STREAM,
                "SourceMedia.has_audio is True, but probed file has no audio stream.",
                reason="missing_audio_stream",
            ),
        )

    audio_sr: int | None = None
    audio_samples: int | None = None
    warnings: tuple[WarningItem, ...] = ()

    if has_audio:
        astream = audio_streams[0]
        try:
            audio_sr = parse_strict_positive_int(astream.get("sample_rate"), "sample_rate")
        except ValueError as exc:
            return ProbeResult(
                ok=False,
                width=raw_width,
                height=raw_height,
                frame_count=frame_count,
                fps=probed_fps,
                is_cfr=True,
                has_audio=True,
                sha256=actual_sha256,
                error=_err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    str(exc),
                    reason="invalid_audio_sample_rate",
                ),
            )

        if audio_sr != source.sample_rate:
            return ProbeResult(
                ok=False,
                width=raw_width,
                height=raw_height,
                frame_count=frame_count,
                fps=probed_fps,
                is_cfr=True,
                has_audio=True,
                audio_sample_rate=audio_sr,
                sha256=actual_sha256,
                error=_err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    f"Audio sample_rate {audio_sr} does not match "
                    f"SourceMedia.sample_rate {source.sample_rate}.",
                    probed_sample_rate=audio_sr,
                    expected_sample_rate=source.sample_rate,
                    reason="audio_sample_rate_mismatch",
                ),
            )

        audio_samples, warnings, dur_err = validate_audio_duration_metadata(
            astream,
            fps=source.fps,
            sample_rate=audio_sr,
            expected_samples=source.duration_samples,
        )
        if dur_err is not None:
            return ProbeResult(
                ok=False,
                width=raw_width,
                height=raw_height,
                frame_count=frame_count,
                fps=probed_fps,
                is_cfr=True,
                has_audio=True,
                audio_sample_rate=audio_sr,
                audio_duration_samples=audio_samples,
                sha256=actual_sha256,
                warnings=warnings,
                error=dur_err,
            )

    return ProbeResult(
        ok=True,
        width=raw_width,
        height=raw_height,
        frame_count=frame_count,
        fps=probed_fps,
        is_cfr=True,
        has_audio=has_audio,
        audio_sample_rate=audio_sr,
        audio_duration_samples=audio_samples,
        sha256=actual_sha256,
        warnings=warnings,
    )
