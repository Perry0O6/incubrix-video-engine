"""Bounded audio extraction and preparation for speech-to-text providers (M8.1).

Responsibilities:
- Verifies that the registry-resolved media file is a safe regular file with exactly one
  audio stream (no silent multi-stream guessing).
- Enforces A/V start-offset alignment tolerance (`<= max(audio_time_base, 0.5 * frame_dur)`)
  for CFR media so extracted WAV time origin `0` aligns with the video timeline origin `0`.
  (Normalized VFR derivatives are already origin-rebased to `0` by Phase C `VFRNormalizer`.)
- Extracts 16 kHz mono 16-bit PCM WAV into a `0o600` temp file under `media_root/tmp/`
  using `BoundedSubprocessRunner` (no shell, explicit timeout, bounded stdout/stderr,
  PGID cleanup on timeout/cancellation).
- Guarantees temp-file cleanup via context manager.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from api.config import APISettings
from api.media.inspector import MediaInspectionResult, MediaInspector
from api.media.normalizer import check_av_start_offset
from api.media.subprocess_runner import BoundedSubprocessRunner, SubprocessRunner
from shared.contracts import AppError, ErrorCode, SourceMedia

STT_SAMPLE_RATE = 16_000
STT_CHANNELS = 1
_DEFAULT_MAX_STDOUT_BYTES = 65_536
_DEFAULT_MAX_STDERR_BYTES = 262_144


@dataclass(frozen=True)
class AudioPreparationConfig:
    """Explicit FFmpeg execution limits for audio extraction."""

    ffmpeg_bin: str = "ffmpeg"
    timeout_seconds: float = 60.0
    max_stdout_bytes: int = _DEFAULT_MAX_STDOUT_BYTES
    max_stderr_bytes: int = _DEFAULT_MAX_STDERR_BYTES

    @classmethod
    def from_settings(cls, settings: APISettings) -> AudioPreparationConfig:
        return cls(
            ffmpeg_bin=settings.ffmpeg_bin,
            timeout_seconds=min(settings.ffmpeg_normalize_timeout_seconds, 120.0),
        )


@dataclass(frozen=True)
class PreparedAudio:
    """Metadata for a temporary 16 kHz mono PCM WAV ready for STT inference."""

    wav_path: Path
    sample_rate: int
    channels: int
    inspection: MediaInspectionResult


def build_audio_extract_command(
    *,
    ffmpeg_bin: str,
    input_path: Path,
    output_wav_path: Path,
    audio_stream_index: int,
) -> list[str]:
    """Build deterministic, shell-free FFmpeg args for 16 kHz mono PCM WAV extraction."""
    return [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-sn",
        "-dn",
        "-map",
        f"0:{audio_stream_index}",
        "-af",
        "asetpts=PTS-STARTPTS",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(STT_SAMPLE_RATE),
        "-ac",
        str(STT_CHANNELS),
        "-f",
        "wav",
        str(output_wav_path),
    ]


class AudioPreparer:
    """Extracts bounded, origin-aligned 16 kHz mono WAV audio from verified media."""

    def __init__(
        self,
        config: AudioPreparationConfig,
        inspector: MediaInspector,
        *,
        runner: SubprocessRunner | None = None,
    ) -> None:
        self._config = config
        self._inspector = inspector
        self._runner: SubprocessRunner = runner or BoundedSubprocessRunner()

    @contextmanager
    def prepare_for_transcription(
        self,
        media_path: Path,
        *,
        source: SourceMedia,
        media_root: Path,
    ) -> Iterator[PreparedAudio]:
        """Validate audio stream, extract temp WAV, yield it, and clean up unconditionally."""
        if not source.has_audio:
            raise AppError(
                ErrorCode.NO_AUDIO_STREAM,
                "Source media has no audio stream available for transcription.",
                http_status=400,
                details={"media_id": source.media_id, "reason": "no_audio_stream"},
            )
        if media_path.is_symlink() or not media_path.is_file():
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Resolved media file is missing or not a safe regular file.",
                http_status=500,
                details={"media_id": source.media_id, "reason": "invalid_media_file"},
            )

        inspection = self._inspector.inspect(media_path)
        if inspection.audio is None:
            raise AppError(
                ErrorCode.NO_AUDIO_STREAM,
                "Verified media file contains no audio stream.",
                http_status=400,
                details={"media_id": source.media_id, "reason": "no_audio_stream"},
            )

        # Ensure audio stream origin is aligned with video timeline origin within tolerance.
        check_av_start_offset(inspection, source.fps)

        tmp_dir = (media_root.resolve() / "tmp").resolve()
        tmp_dir.relative_to(media_root.resolve())
        tmp_dir.mkdir(parents=True, exist_ok=True)
        wav_path = tmp_dir / f".stt.{os.getpid()}.{uuid.uuid4().hex}.wav"

        fd = os.open(str(wav_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)

        try:
            argv = build_audio_extract_command(
                ffmpeg_bin=self._config.ffmpeg_bin,
                input_path=media_path,
                output_wav_path=wav_path,
                audio_stream_index=inspection.audio.stream_index,
            )
            res = self._runner.run(
                argv,
                timeout_seconds=self._config.timeout_seconds,
                max_stdout_bytes=self._config.max_stdout_bytes,
                max_stderr_bytes=self._config.max_stderr_bytes,
                tool_name="ffmpeg",
            )
            if res.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
                raise AppError(
                    ErrorCode.TRANSCRIPTION_FAILED,
                    "Failed to extract audio stream for transcription.",
                    http_status=500,
                    retryable=False,
                    details={
                        "media_id": source.media_id,
                        "returncode": res.returncode,
                        "reason": "audio_extraction_failed",
                    },
                )
            yield PreparedAudio(
                wav_path=wav_path,
                sample_rate=STT_SAMPLE_RATE,
                channels=STT_CHANNELS,
                inspection=inspection,
            )
        finally:
            with suppress(OSError):
                wav_path.unlink()
