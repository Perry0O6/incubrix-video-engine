"""Exact rational timestamp conversion and `TranscriptVersion(version=1)` builder (M8.1).

Timestamp conversion policy (zero floating-point frame-boundary math):
1. Parse provider `start_seconds` and `end_seconds` via exact `Fraction(str(val))` (reject
   non-finite, negative, malformed, or `end < start`).
2. Convert independently into video frames AND audio samples (never deriving `src_samples`
   from already-quantized `src_frames`):
   - `start_frame = round_half_up(t_start * fps)`
   - `end_frame = round_half_up(t_end * fps)`
   - `start_sample = round_half_up(t_start * sample_rate)`
   - `end_sample = round_half_up(t_end * sample_rate)`
3. Media-end rounding tolerance (`frame_dur = Fraction(fps.den, fps.num)`):
   - If `0 < t_end - media_dur <= frame_dur` and `t_start < media_dur`, bound `end_frame`
     to `source.duration_frames` and `end_sample` to `source.duration_samples`.
   - If `t_end - media_dur > frame_dur` or `t_start >= media_dur`, fail closed
     (`out_of_range_timestamp`).
4. Zero-duration vs sub-frame positive-duration words:
   - Literal zero-duration (`t_end == t_start`) fails closed (`zero_duration_word`).
   - Strictly positive duration (`t_end > t_start`) whose endpoints round to the same frame
     uses minimal 1-frame half-open containment `[floor(t_start * fps), floor(t_start * fps) + 1)`
     while keeping `src_samples` unshifted at exact sample coordinates.
5. Chronological ordering & overlapping words (never silently shift timestamps):
   - Strictly backwards start (`curr.t_start < prev.t_start`) fails closed.
   - Legitimate overlap `<= frame_dur` preserves unshifted coordinates (`silence_before_frames`
     clamped to `0`). Gross overlap `> frame_dur` fails closed (`overlapping_word_timestamps`).
6. Confidence & speaker policy:
   - Frozen `WordToken.confidence` requires a finite `float` in `[0.0, 1.0]`. Missing or
     invalid confidence fails closed (never fabricated).
   - `speaker_id` is preserved only if supplied and valid (`ID_PATTERN`); never invented.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from fractions import Fraction

from pydantic import ValidationError

from api.media.providers.base import RawTranscriptionResult, RawWordTiming
from shared.contracts import (
    AppError,
    ErrorCode,
    FrameInterval,
    SampleInterval,
    SourceMedia,
    TranscriptVersion,
    WordToken,
)
from shared.ids import validate_id
from timeline.timing import round_half_up

_NORM_STRIP_RE = re.compile(r"[^\w']+", flags=re.UNICODE)


def _tx_error(message: str, *, reason: str, **details: object) -> AppError:
    return AppError(
        ErrorCode.TRANSCRIPTION_FAILED,
        message,
        http_status=422,
        retryable=False,
        details={"reason": reason, **details},
    )


def _parse_exact_seconds(raw: object, *, field: str, word_index: int) -> Fraction:
    if isinstance(raw, bool) or raw is None:
        raise _tx_error(
            f"Word {word_index} is missing valid {field} timestamp.",
            reason="invalid_provider_timestamps",
            word_index=word_index,
        )
    if isinstance(raw, int):
        val = Fraction(raw, 1)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            raise _tx_error(
                f"Word {word_index} has non-finite {field} timestamp.",
                reason="invalid_provider_timestamps",
                word_index=word_index,
            )
        val = Fraction(str(raw))
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise _tx_error(
                f"Word {word_index} has empty {field} timestamp.",
                reason="invalid_provider_timestamps",
                word_index=word_index,
            )
        try:
            val = Fraction(stripped)
        except ValueError as exc:
            raise _tx_error(
                f"Word {word_index} has malformed {field} timestamp.",
                reason="invalid_provider_timestamps",
                word_index=word_index,
            ) from exc
    else:
        raise _tx_error(
            f"Word {word_index} has unsupported {field} timestamp type.",
            reason="invalid_provider_timestamps",
            word_index=word_index,
        )
    if val < 0:
        raise _tx_error(
            f"Word {word_index} has negative {field} timestamp.",
            reason="invalid_provider_timestamps",
            word_index=word_index,
        )
    return val


def _validate_confidence(raw: object, *, word_index: int) -> float:
    if raw is None:
        raise _tx_error(
            f"Word {word_index} is missing required provider confidence score.",
            reason="missing_word_confidence",
            word_index=word_index,
        )
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _tx_error(
            f"Word {word_index} has non-numeric confidence score.",
            reason="invalid_word_confidence",
            word_index=word_index,
        )
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise _tx_error(
            f"Word {word_index} confidence {val!r} is outside [0.0, 1.0].",
            reason="invalid_word_confidence",
            word_index=word_index,
        )
    return val


def _normalize_word_text(text: str) -> str:
    cleaned = _NORM_STRIP_RE.sub("", text.strip().lower())
    return cleaned if cleaned else text.strip().lower()


def convert_words_to_tokens(
    raw_words: Sequence[RawWordTiming],
    source: SourceMedia,
) -> list[WordToken]:
    """Convert raw provider word timings into validated `WordToken`s on `source`'s grid."""
    if not raw_words:
        raise _tx_error(
            "Speech-to-text provider returned an empty transcription.",
            reason="empty_transcription",
        )

    fps = source.fps.as_fraction()
    frame_dur = Fraction(source.fps.den, source.fps.num)
    media_dur = Fraction(source.duration_frames, 1) / fps
    sample_rate = Fraction(source.sample_rate, 1)

    parsed_entries: list[
        tuple[str, str, Fraction, Fraction, float, str | None, FrameInterval, SampleInterval | None]
    ] = []
    prev_start: Fraction | None = None
    prev_end: Fraction | None = None

    for idx, raw in enumerate(raw_words):
        text = raw.text.strip()
        if not text:
            raise _tx_error(
                f"Word {idx} has empty text.",
                reason="invalid_word_token",
                word_index=idx,
            )
        norm_text = _normalize_word_text(text)
        t_start = _parse_exact_seconds(raw.start_seconds, field="start_seconds", word_index=idx)
        t_end = _parse_exact_seconds(raw.end_seconds, field="end_seconds", word_index=idx)
        confidence = _validate_confidence(raw.confidence, word_index=idx)

        speaker_id: str | None = None
        if raw.speaker_id is not None:
            try:
                speaker_id = validate_id(raw.speaker_id)
            except (TypeError, ValueError) as exc:
                raise _tx_error(
                    f"Word {idx} has invalid speaker_id.",
                    reason="invalid_word_token",
                    word_index=idx,
                ) from exc

        if t_end < t_start:
            raise _tx_error(
                f"Word {idx} has end_seconds < start_seconds.",
                reason="invalid_provider_timestamps",
                word_index=idx,
            )
        if t_end == t_start:
            raise _tx_error(
                f"Word {idx} has zero duration (start_seconds == end_seconds).",
                reason="zero_duration_word",
                word_index=idx,
            )

        if prev_start is not None and t_start < prev_start:
            raise _tx_error(
                f"Word {idx} is out of chronological order (start < previous start).",
                reason="invalid_provider_timestamps",
                word_index=idx,
            )
        if prev_end is not None and (prev_end - t_start) > frame_dur:
            raise _tx_error(
                f"Word {idx} overlaps previous word by more than one video frame.",
                reason="overlapping_word_timestamps",
                word_index=idx,
            )

        if t_start >= media_dur or (t_end - media_dur) > frame_dur:
            raise _tx_error(
                f"Word {idx} timestamps exceed source media duration.",
                reason="out_of_range_timestamp",
                word_index=idx,
            )

        # 1. Independent video-frame conversion
        start_frame = round_half_up(t_start * fps)
        end_frame = min(source.duration_frames, round_half_up(t_end * fps))

        if start_frame == end_frame:
            # Sub-frame positive-duration word -> minimal 1-frame half-open containment.
            start_frame = math.floor(t_start * fps)
            if start_frame >= source.duration_frames:
                raise _tx_error(
                    f"Word {idx} falls beyond final source video frame.",
                    reason="out_of_range_timestamp",
                    word_index=idx,
                )
            end_frame = min(source.duration_frames, start_frame + 1)

        if start_frame < 0 or start_frame >= end_frame or end_frame > source.duration_frames:
            raise _tx_error(
                f"Word {idx} produced invalid frame interval [{start_frame}, {end_frame}).",
                reason="out_of_range_timestamp",
                word_index=idx,
            )
        src_frames = FrameInterval(start_frame=start_frame, end_frame=end_frame)

        # 2. Independent audio-sample conversion (never derived from quantized src_frames)
        src_samples: SampleInterval | None = None
        if source.has_audio:
            start_sample = round_half_up(t_start * sample_rate)
            end_sample = min(source.duration_samples, round_half_up(t_end * sample_rate))
            if start_sample >= end_sample:
                raise _tx_error(
                    f"Word {idx} duration is shorter than one audio sample.",
                    reason="zero_duration_word",
                    word_index=idx,
                )
            src_samples = SampleInterval(start_sample=start_sample, end_sample=end_sample)

        parsed_entries.append(
            (text, norm_text, t_start, t_end, confidence, speaker_id, src_frames, src_samples)
        )
        prev_start = t_start
        prev_end = t_end

    tokens: list[WordToken] = []
    total = len(parsed_entries)
    for idx, entry in enumerate(parsed_entries):
        text, norm_text, _ts, _te, confidence, speaker_id, src_frames, src_samples = entry
        prev_end_frame = parsed_entries[idx - 1][6].end_frame if idx > 0 else 0
        next_start_frame = (
            parsed_entries[idx + 1][6].start_frame if idx + 1 < total else source.duration_frames
        )
        silence_before = max(0, src_frames.start_frame - prev_end_frame)
        silence_after = max(0, next_start_frame - src_frames.end_frame)
        try:
            tokens.append(
                WordToken(
                    word_id=f"w_{idx + 1:06d}",
                    text=text,
                    norm_text=norm_text,
                    src_frames=src_frames,
                    src_samples=src_samples,
                    speaker_id=speaker_id,
                    confidence=confidence,
                    is_filler_candidate=False,
                    silence_before_frames=silence_before,
                    silence_after_frames=silence_after,
                )
            )
        except ValidationError as exc:
            raise _tx_error(
                f"Word {idx} failed WordToken contract validation.",
                reason="invalid_word_token",
                word_index=idx,
            ) from exc
    return tokens


def build_initial_transcript_version(
    result: RawTranscriptionResult,
    source: SourceMedia,
) -> TranscriptVersion:
    """Build a contract-validated `TranscriptVersion(version=1)` from provider output."""
    words = convert_words_to_tokens(result.words, source)
    try:
        return TranscriptVersion(
            version=1,
            parent_version=None,
            stt_provider=result.stt_provider_label,
            words=words,
            speakers=[],
            correction_entries=[],
        )
    except ValidationError as exc:
        raise _tx_error(
            "Constructed TranscriptVersion failed contract validation.",
            reason="invalid_transcript_version",
        ) from exc
