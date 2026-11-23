"""Bounded, defensive FFprobe media inspection and exact rational CFR/VFR classification.

Inspection pipeline:
1. Stage 1 (Header Probe): Runs `ffprobe -v error -show_format -show_streams -of json`
   under strict stdout/stderr caps and wall-clock timeout. Parses JSON with duplicate-key
   rejection and validates container, video, and optional single audio stream metadata.
2. Stage 2 (Bounded Frame Timestamp Scan): Runs
   `ffprobe -v error -select_streams v:<ordinal> -show_frames
    -show_entries frame=media_type,stream_index,best_effort_timestamp:frame_side_data=
    -of compact=p=0`
   incrementally line-by-line (never buffering all frame metadata into one large JSON
   document) with strict frame-count, byte-size, and wall-clock limits.

CFR / VFR classification policy (engineering policy, exact `fractions.Fraction`):
- Does NOT classify media as VFR solely because `avg_frame_rate != r_frame_rate`.
- Validates decoded presentation timestamps `ts[0..N-1]` against the selected video
  stream's `time_base` and candidate nominal rate (`r_frame_rate` when valid, else
  `avg_frame_rate`), using the exact M5 tolerance:
      `tolerance = max(time_base, Fraction(1, 10) * expected_frame_dur)`
  where `expected_frame_dur = Fraction(fps.den, fps.num)`.
- Distinguishes container time-base quantization (`<= time_base`) from genuine variable
  frame pacing (`> tolerance`).
- Limitations (explicitly documented):
  - Single-frame clips (`N == 1`) have no inter-frame intervals and are classified using
    header rates.
  - Very coarse container time bases (`time_base > 1/10 * expected_frame_dur`) widen
    quantization tolerance to `time_base` by design.
  - Media exceeding `max_media_frames` or `max_ffprobe_frame_bytes` is rejected fail-closed
    rather than partially scanned.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from api.config import APISettings
from api.media.subprocess_runner import BoundedSubprocessRunner, SubprocessRunner
from api.storage import _pairs_no_duplicates
from renderer.probe import (
    parse_rational,
    parse_strict_exact_duration,
    parse_strict_positive_int,
    verify_cfr_timestamps,
)
from shared.contracts import AppError, ErrorCode, PositiveRational
from timeline.timing import fraction_to_positive_rational, round_half_up

_DEFAULT_MAX_STDERR_BYTES = 65_536
_MIN_VALID_FPS = Fraction(1, 1)
_MAX_VALID_FPS = Fraction(240, 1)


@dataclass(frozen=True)
class MediaInspectionConfig:
    """Explicit resource limits and FFprobe binary configuration for inspection."""

    ffprobe_bin: str = "ffprobe"
    timeout_seconds: float = 30.0
    max_header_bytes: int = 262_144
    max_frame_bytes: int = 8_388_608
    max_stderr_bytes: int = _DEFAULT_MAX_STDERR_BYTES
    max_duration_seconds: int = 600
    max_frames: int = 36_000
    max_dimension: int = 3840

    @classmethod
    def from_settings(cls, settings: APISettings) -> MediaInspectionConfig:
        return cls(
            ffprobe_bin=settings.ffprobe_bin,
            timeout_seconds=settings.ffprobe_timeout_seconds,
            max_header_bytes=settings.max_ffprobe_header_bytes,
            max_frame_bytes=settings.max_ffprobe_frame_bytes,
            max_duration_seconds=settings.max_media_duration_seconds,
            max_frames=settings.max_media_frames,
            max_dimension=settings.max_media_dimension,
        )


@dataclass(frozen=True)
class VideoStreamMetadata:
    """Validated metadata for the primary video stream."""

    stream_index: int
    video_ordinal: int
    codec_name: str
    width: int
    height: int
    r_frame_rate: Fraction
    avg_frame_rate: Fraction
    time_base: Fraction
    duration_seconds: Fraction | None
    start_time_seconds: Fraction
    nb_frames_header: int | None
    pix_fmt: str | None
    rotation_degrees: int


@dataclass(frozen=True)
class AudioStreamMetadata:
    """Validated metadata for the optional single audio stream."""

    stream_index: int
    codec_name: str
    sample_rate: int
    channels: int
    time_base: Fraction
    duration_seconds: Fraction
    duration_samples_metadata: int
    start_time_seconds: Fraction


@dataclass(frozen=True)
class MediaInspectionResult:
    """Complete verified inspection output used by normalization and intake services."""

    format_name: str
    container_duration_seconds: Fraction | None
    video: VideoStreamMetadata
    audio: AudioStreamMetadata | None
    frame_count: int
    first_frame_pts_seconds: Fraction
    is_vfr: bool
    nominal_fps: PositiveRational
    cfr_classification_reason: str

    @property
    def has_audio(self) -> bool:
        return self.audio is not None


def _media_error(message: str, *, reason: str, **details: object) -> AppError:
    payload: dict[str, Any] = {"reason": reason, **details}
    return AppError(ErrorCode.INVALID_MEDIA_FORMAT, message, http_status=400, details=payload)


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_signed_exact_seconds(raw: object, name: str) -> Fraction:
    """Parse an exact signed decimal/integer/rational timestamp in seconds (no floats)."""
    if raw is None:
        return Fraction(0, 1)
    if _is_exact_int(raw):
        assert isinstance(raw, int)
        return Fraction(raw, 1)
    if not isinstance(raw, str):
        raise TypeError(f"Invalid {name} type: {type(raw).__name__}.")
    stripped = raw.strip()
    if not stripped or not stripped.isascii():
        raise ValueError(f"Malformed {name}: {raw!r}.")
    sign = 1
    if stripped[0] == "-":
        sign = -1
        stripped = stripped[1:]
    elif stripped[0] == "+":
        stripped = stripped[1:]
    if not stripped:
        raise ValueError(f"Malformed {name}: {raw!r}.")
    if "/" in stripped:
        parts = stripped.split("/")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            raise ValueError(f"Malformed rational {name}: {raw!r}.")
        den = int(parts[1])
        if den <= 0:
            raise ValueError(f"Non-positive denominator in {name}: {raw!r}.")
        return sign * Fraction(int(parts[0]), den)
    parts = stripped.split(".")
    if len(parts) == 1:
        if not parts[0].isdigit():
            raise ValueError(f"Malformed decimal {name}: {raw!r}.")
    elif len(parts) == 2:
        if not (parts[0].isdigit() and parts[1].isdigit()):
            raise ValueError(f"Malformed decimal {name}: {raw!r}.")
    else:
        raise ValueError(f"Malformed decimal {name}: {raw!r}.")
    return sign * Fraction(stripped)


def _extract_rotation_degrees(vstream: dict[str, Any]) -> int:
    tags = vstream.get("tags")
    if isinstance(tags, dict) and tags.get("rotate") is not None:
        raw_rot = tags["rotate"]
        try:
            return int(str(raw_rot).strip()) % 360
        except ValueError as exc:
            raise _media_error(
                "Video stream has malformed rotation tag.",
                reason="invalid_video_rotation",
            ) from exc
    side_data = vstream.get("side_data_list")
    if isinstance(side_data, list):
        for item in side_data:
            if isinstance(item, dict) and item.get("rotation") is not None:
                try:
                    return int(str(item["rotation"]).strip()) % 360
                except ValueError as exc:
                    raise _media_error(
                        "Video stream has malformed display matrix rotation.",
                        reason="invalid_video_rotation",
                    ) from exc
    return 0


def _is_attached_pic(stream: dict[str, Any]) -> bool:
    disp = stream.get("disposition")
    return isinstance(disp, dict) and disp.get("attached_pic") == 1


def _parse_stream_duration_seconds(
    stream: dict[str, Any],
    time_base: Fraction,
    *,
    stream_label: str,
    required: bool,
) -> Fraction | None:
    raw_dur_ts = stream.get("duration_ts")
    if raw_dur_ts is not None:
        try:
            dur_ts = parse_strict_positive_int(raw_dur_ts, f"{stream_label} duration_ts")
        except ValueError as exc:
            raise _media_error(str(exc), reason=f"invalid_{stream_label}_duration_ts") from exc
        return Fraction(dur_ts, 1) * time_base

    raw_dur = stream.get("duration")
    if raw_dur is not None:
        try:
            return parse_strict_exact_duration(raw_dur, f"{stream_label} duration")
        except ValueError as exc:
            raise _media_error(str(exc), reason=f"invalid_{stream_label}_duration") from exc

    if required:
        raise _media_error(
            f"{stream_label.capitalize()} stream is missing duration metadata.",
            reason=f"missing_{stream_label}_duration",
        )
    return None


def _parse_video_stream(
    vstream: dict[str, Any],
    video_ordinal: int,
    config: MediaInspectionConfig,
) -> VideoStreamMetadata:
    raw_idx = vstream.get("index")
    if not _is_exact_int(raw_idx) or raw_idx < 0:
        raise _media_error("Video stream has invalid index.", reason="invalid_video_stream_index")
    assert isinstance(raw_idx, int)

    codec_name = vstream.get("codec_name")
    if not isinstance(codec_name, str) or not codec_name.strip():
        raise _media_error("Video stream is missing codec_name.", reason="missing_video_codec")

    raw_w, raw_h = vstream.get("width"), vstream.get("height")
    if not _is_exact_int(raw_w) or not _is_exact_int(raw_h):
        raise _media_error(
            "Video stream dimensions must be exact integers.",
            reason="invalid_video_dimensions",
        )
    assert isinstance(raw_w, int) and isinstance(raw_h, int)
    if raw_w <= 0 or raw_h <= 0 or raw_w > config.max_dimension or raw_h > config.max_dimension:
        raise _media_error(
            f"Video dimensions {raw_w}x{raw_h} are outside supported bounds "
            f"(1..{config.max_dimension}).",
            reason="video_dimensions_out_of_bounds",
            width=raw_w,
            height=raw_h,
        )

    try:
        r_fps = parse_rational(vstream.get("r_frame_rate"), "r_frame_rate")
        avg_fps = parse_rational(vstream.get("avg_frame_rate"), "avg_frame_rate")
        time_base = parse_rational(vstream.get("time_base"), "video time_base")
    except ValueError as exc:
        raise _media_error(str(exc), reason="invalid_video_rate_metadata") from exc

    if not (_MIN_VALID_FPS <= avg_fps <= _MAX_VALID_FPS):
        raise _media_error(
            f"Video avg_frame_rate {avg_fps} is outside supported bounds.",
            reason="video_fps_out_of_bounds",
        )

    dur_sec = _parse_stream_duration_seconds(
        vstream, time_base, stream_label="video", required=False
    )
    try:
        start_sec = _parse_signed_exact_seconds(vstream.get("start_time"), "video start_time")
    except (TypeError, ValueError) as exc:
        raise _media_error(str(exc), reason="invalid_video_start_time") from exc

    nb_frames_header: int | None = None
    if vstream.get("nb_frames") is not None:
        try:
            nb_frames_header = parse_strict_positive_int(vstream.get("nb_frames"), "nb_frames")
        except ValueError as exc:
            raise _media_error(str(exc), reason="invalid_video_nb_frames") from exc

    raw_pix = vstream.get("pix_fmt")
    pix_fmt = raw_pix.strip() if isinstance(raw_pix, str) and raw_pix.strip() else None
    rotation = _extract_rotation_degrees(vstream)

    return VideoStreamMetadata(
        stream_index=raw_idx,
        video_ordinal=video_ordinal,
        codec_name=codec_name.strip(),
        width=raw_w,
        height=raw_h,
        r_frame_rate=r_fps,
        avg_frame_rate=avg_fps,
        time_base=time_base,
        duration_seconds=dur_sec,
        start_time_seconds=start_sec,
        nb_frames_header=nb_frames_header,
        pix_fmt=pix_fmt,
        rotation_degrees=rotation,
    )


def _parse_audio_stream(astream: dict[str, Any]) -> AudioStreamMetadata:
    raw_idx = astream.get("index")
    if not _is_exact_int(raw_idx) or raw_idx < 0:
        raise _media_error("Audio stream has invalid index.", reason="invalid_audio_stream_index")
    assert isinstance(raw_idx, int)

    codec_name = astream.get("codec_name")
    if not isinstance(codec_name, str) or not codec_name.strip():
        raise _media_error("Audio stream is missing codec_name.", reason="missing_audio_codec")

    try:
        sample_rate = parse_strict_positive_int(astream.get("sample_rate"), "audio sample_rate")
        channels = parse_strict_positive_int(astream.get("channels"), "audio channels")
        time_base = parse_rational(astream.get("time_base"), "audio time_base")
    except ValueError as exc:
        raise _media_error(str(exc), reason="invalid_audio_metadata") from exc

    dur_sec = _parse_stream_duration_seconds(
        astream, time_base, stream_label="audio", required=True
    )
    assert dur_sec is not None
    dur_samples = round_half_up(dur_sec * Fraction(sample_rate, 1))
    if dur_samples <= 0:
        raise _media_error(
            "Audio stream duration must be strictly positive.",
            reason="invalid_audio_duration",
        )

    try:
        start_sec = _parse_signed_exact_seconds(astream.get("start_time"), "audio start_time")
    except (TypeError, ValueError) as exc:
        raise _media_error(str(exc), reason="invalid_audio_start_time") from exc

    return AudioStreamMetadata(
        stream_index=raw_idx,
        codec_name=codec_name.strip(),
        sample_rate=sample_rate,
        channels=channels,
        time_base=time_base,
        duration_seconds=dur_sec,
        duration_samples_metadata=dur_samples,
        start_time_seconds=start_sec,
    )


def _parse_compact_frame_line(
    raw_line: bytes,
    *,
    expected_stream_index: int,
    line_number: int,
) -> int | None:
    """Parse one `compact=p=0` frame line and return `best_effort_timestamp` if valid."""
    text = raw_line.decode("utf-8", errors="strict").strip()
    if not text:
        return None
    fields: dict[str, str] = {}
    for token in text.rstrip("|").split("|"):
        if "=" not in token:
            raise _media_error(
                f"Malformed ffprobe frame record on line {line_number}.",
                reason="malformed_frame_line",
                line_number=line_number,
            )
        k, v = token.split("=", 1)
        if k in fields:
            raise _media_error(
                f"Duplicate field '{k}' in ffprobe frame record on line {line_number}.",
                reason="duplicate_frame_field",
                line_number=line_number,
            )
        fields[k] = v

    media_type = fields.get("media_type")
    if media_type != "video":
        raise _media_error(
            f"Unexpected frame media_type {media_type!r} on line {line_number}.",
            reason="contradictory_frame_media_type",
            line_number=line_number,
        )

    raw_sidx = fields.get("stream_index")
    if raw_sidx is None or not (raw_sidx.isascii() and raw_sidx.isdigit()):
        raise _media_error(
            f"Malformed or missing stream_index on frame line {line_number}.",
            reason="malformed_frame_stream_index",
            line_number=line_number,
        )
    if int(raw_sidx) != expected_stream_index:
        raise _media_error(
            f"Frame stream_index {raw_sidx} does not match selected video stream "
            f"{expected_stream_index}.",
            reason="unexpected_frame_stream_index",
            line_number=line_number,
        )

    raw_ts = fields.get("best_effort_timestamp")
    if raw_ts is None or raw_ts == "N/A":
        raise _media_error(
            f"Frame on line {line_number} is missing best_effort_timestamp.",
            reason="missing_frame_timestamp",
            line_number=line_number,
        )
    try:
        return int(raw_ts)
    except ValueError as exc:
        raise _media_error(
            f"Non-integer best_effort_timestamp {raw_ts!r} on line {line_number}.",
            reason="malformed_frame_timestamp",
            line_number=line_number,
        ) from exc


class MediaInspector:
    """Bounded two-stage FFprobe inspector with exact rational CFR/VFR classification."""

    def __init__(
        self,
        config: MediaInspectionConfig,
        *,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self._config = config
        self._runner: SubprocessRunner = runner or BoundedSubprocessRunner()

    @property
    def config(self) -> MediaInspectionConfig:
        return self._config

    def inspect(self, media_path: Path) -> MediaInspectionResult:
        """Inspect a regular local media file and classify CFR vs VFR deterministically."""
        if media_path.is_symlink() or not media_path.is_file():
            raise _media_error(
                "Media file does not exist or is not a safe regular file.",
                reason="invalid_media_file",
            )

        header = self._probe_header(media_path)
        fmt_name, container_dur, video, audio = self._parse_header(header)
        self._enforce_header_bounds(container_dur, video)
        timestamps = self._scan_video_timestamps(media_path, video)
        return self._classify(fmt_name, container_dur, video, audio, timestamps)

    def _probe_header(self, media_path: Path) -> dict[str, Any]:
        argv = [
            self._config.ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(media_path),
        ]
        result = self._runner.run(
            argv,
            timeout_seconds=self._config.timeout_seconds,
            max_stdout_bytes=self._config.max_header_bytes,
            max_stderr_bytes=self._config.max_stderr_bytes,
            tool_name="ffprobe",
        )
        if result.returncode != 0:
            raise _media_error(
                "Uploaded media could not be parsed by ffprobe.",
                reason="ffprobe_header_failed",
                returncode=result.returncode,
            )
        try:
            text = result.stdout.decode("utf-8", errors="strict")
            parsed = json.loads(text, object_pairs_hook=_pairs_no_duplicates)
        except (UnicodeDecodeError, ValueError) as exc:
            raise _media_error(
                "ffprobe returned malformed header JSON.",
                reason="ffprobe_invalid_json",
            ) from exc
        if not isinstance(parsed, dict):
            raise _media_error(
                "ffprobe header JSON root must be an object.",
                reason="ffprobe_payload_not_object",
            )
        return parsed

    def _parse_header(
        self, payload: dict[str, Any]
    ) -> tuple[str, Fraction | None, VideoStreamMetadata, AudioStreamMetadata | None]:
        fmt = payload.get("format")
        if not isinstance(fmt, dict):
            raise _media_error(
                "ffprobe header JSON is missing 'format' metadata.",
                reason="missing_format_metadata",
            )
        raw_fmt_name = fmt.get("format_name")
        if not isinstance(raw_fmt_name, str) or not raw_fmt_name.strip():
            raise _media_error(
                "ffprobe format metadata is missing format_name.",
                reason="missing_format_name",
            )

        container_dur: Fraction | None = None
        if fmt.get("duration") is not None:
            try:
                container_dur = parse_strict_exact_duration(fmt.get("duration"), "format duration")
            except ValueError as exc:
                raise _media_error(str(exc), reason="invalid_format_duration") from exc

        streams = payload.get("streams")
        if not isinstance(streams, list) or not all(isinstance(s, dict) for s in streams):
            raise _media_error(
                "ffprobe header JSON must contain a valid 'streams' list.",
                reason="ffprobe_streams_invalid",
            )

        video_streams = [
            s for s in streams if s.get("codec_type") == "video" and not _is_attached_pic(s)
        ]
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

        if not video_streams:
            raise _media_error("Media file contains no valid video stream.", reason="missing_video")
        if len(audio_streams) > 1:
            raise _media_error(
                f"Media file contains {len(audio_streams)} audio streams; "
                f"at most one is supported.",
                reason="multiple_audio_streams",
                audio_stream_count=len(audio_streams),
            )

        video = _parse_video_stream(video_streams[0], 0, self._config)
        audio = _parse_audio_stream(audio_streams[0]) if audio_streams else None
        return raw_fmt_name.strip(), container_dur, video, audio

    def _enforce_header_bounds(
        self,
        container_dur: Fraction | None,
        video: VideoStreamMetadata,
    ) -> None:
        max_dur = Fraction(self._config.max_duration_seconds, 1)
        effective_dur = video.duration_seconds or container_dur
        if effective_dur is not None and effective_dur > max_dur:
            raise _media_error(
                f"Media duration exceeds maximum allowed limit of "
                f"{self._config.max_duration_seconds} seconds.",
                reason="media_duration_exceeded",
                max_duration_seconds=self._config.max_duration_seconds,
            )
        if video.nb_frames_header is not None and video.nb_frames_header > self._config.max_frames:
            raise _media_error(
                f"Media frame count exceeds maximum allowed limit of "
                f"{self._config.max_frames} frames.",
                reason="media_frames_exceeded",
                max_frames=self._config.max_frames,
            )

    def _scan_video_timestamps(self, media_path: Path, video: VideoStreamMetadata) -> list[int]:
        argv = [
            self._config.ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            f"v:{video.video_ordinal}",
            "-show_frames",
            "-show_entries",
            "frame=media_type,stream_index,best_effort_timestamp:frame_side_data=",
            "-of",
            "compact=p=0",
            str(media_path),
        ]
        timestamps: list[int] = []
        line_no = 0

        def _on_line(raw_line: bytes) -> None:
            nonlocal line_no
            line_no += 1
            try:
                ts = _parse_compact_frame_line(
                    raw_line,
                    expected_stream_index=video.stream_index,
                    line_number=line_no,
                )
            except UnicodeDecodeError as exc:
                raise _media_error(
                    f"Non-UTF-8 ffprobe frame output on line {line_no}.",
                    reason="malformed_frame_line",
                    line_number=line_no,
                ) from exc
            if ts is None:
                return
            if timestamps and ts <= timestamps[-1]:
                raise _media_error(
                    f"Non-monotonic or duplicate video frame timestamp at frame "
                    f"{len(timestamps)}: {ts} <= {timestamps[-1]}.",
                    reason="duplicate_or_non_monotonic_timestamp",
                    frame_index=len(timestamps),
                )
            timestamps.append(ts)
            if len(timestamps) > self._config.max_frames:
                raise _media_error(
                    f"Decoded video frame count exceeds maximum allowed limit of "
                    f"{self._config.max_frames} frames.",
                    reason="media_frames_exceeded",
                    max_frames=self._config.max_frames,
                )

        rc = self._runner.run_line_stream(
            argv,
            timeout_seconds=self._config.timeout_seconds,
            max_stdout_bytes=self._config.max_frame_bytes,
            max_stderr_bytes=self._config.max_stderr_bytes,
            tool_name="ffprobe",
            on_line=_on_line,
        )
        if rc != 0:
            raise _media_error(
                "ffprobe frame timestamp scan failed.",
                reason="ffprobe_frame_scan_failed",
                returncode=rc,
            )
        if not timestamps:
            raise _media_error(
                "Media file produced zero decoded video frames.",
                reason="empty_frame_timestamps",
            )
        return timestamps

    def _classify(
        self,
        format_name: str,
        container_dur: Fraction | None,
        video: VideoStreamMetadata,
        audio: AudioStreamMetadata | None,
        timestamps: list[int],
    ) -> MediaInspectionResult:
        nominal_fps = fraction_to_positive_rational(video.r_frame_rate)
        first_pts_sec = Fraction(timestamps[0], 1) * video.time_base

        # Duration sanity check using decoded span vs max_duration_seconds
        span_sec = Fraction(timestamps[-1] - timestamps[0], 1) * video.time_base
        if span_sec > Fraction(self._config.max_duration_seconds, 1):
            raise _media_error(
                f"Decoded video timestamp span exceeds maximum allowed duration of "
                f"{self._config.max_duration_seconds} seconds.",
                reason="media_duration_exceeded",
                max_duration_seconds=self._config.max_duration_seconds,
            )

        is_cfr, cfr_err = verify_cfr_timestamps(timestamps, video.time_base, nominal_fps)
        if is_cfr:
            return MediaInspectionResult(
                format_name=format_name,
                container_duration_seconds=container_dur,
                video=video,
                audio=audio,
                frame_count=len(timestamps),
                first_frame_pts_seconds=first_pts_sec,
                is_vfr=False,
                nominal_fps=nominal_fps,
                cfr_classification_reason="verified_cfr_timestamps",
            )

        reason = (
            str(cfr_err.details.get("reason", "vfr_cadence_detected"))
            if cfr_err is not None
            else "vfr_cadence_detected"
        )
        if reason != "vfr_cadence_detected":
            raise _media_error(
                cfr_err.message if cfr_err is not None else "Invalid video frame timestamps.",
                reason=reason,
            )

        return MediaInspectionResult(
            format_name=format_name,
            container_duration_seconds=container_dur,
            video=video,
            audio=audio,
            frame_count=len(timestamps),
            first_frame_pts_seconds=first_pts_sec,
            is_vfr=True,
            nominal_fps=nominal_fps,
            cfr_classification_reason="vfr_cadence_detected",
        )
