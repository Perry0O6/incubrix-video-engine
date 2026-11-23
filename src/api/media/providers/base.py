"""Core provider-agnostic transcription data types and protocol (M8.1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

ProviderMode = Literal["real", "mock"]


@dataclass(frozen=True)
class RawWordTiming:
    """Raw word-level output returned by an STT provider prior to rational conversion.

    Timestamps are numeric seconds (`float | int | str`) relative to extracted audio
    origin `0`. Confidence must be supplied by the provider (`None` fails closed in
    `transcript.py` because frozen `WordToken.confidence` is required and never fabricated).
    """

    text: str
    start_seconds: float | int | str
    end_seconds: float | int | str
    confidence: float | None = None
    speaker_id: str | None = None


@dataclass(frozen=True)
class RawTranscriptionResult:
    """Raw provider transcription output with explicit real-vs-mock provenance."""

    provider_name: str
    provider_mode: ProviderMode
    model_name: str
    stt_provider_label: str
    language: str | None
    words: tuple[RawWordTiming, ...]


class TranscriptionProvider(Protocol):
    """Pluggable speech-to-text provider interface independent of HTTP and persistence."""

    @property
    def provider_name(self) -> str: ...

    @property
    def provider_mode(self) -> ProviderMode: ...

    @property
    def model_name(self) -> str: ...

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        timeout_seconds: float | None = None,
    ) -> RawTranscriptionResult: ...

    def close(self) -> None: ...
