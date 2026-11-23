"""Deterministic mock transcription provider for automated testing (M8.1)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from api.media.providers.base import (
    ProviderMode,
    RawTranscriptionResult,
    RawWordTiming,
)


class DeterministicMockProvider:
    """Explicitly labeled mock STT provider for fast, offline, deterministic tests.

    Never masquerades as real STT (`provider_mode="mock"`, `stt_provider_label="mock"`).
    Supports static word lists or custom callables to inject timeouts, errors, empty
    outputs, or boundary timestamps in tests.
    """

    def __init__(
        self,
        words: Sequence[RawWordTiming] | None = None,
        *,
        language: str | None = "en",
        handler: Callable[[Path, str | None, float | None], RawTranscriptionResult] | None = None,
    ) -> None:
        self._words: tuple[RawWordTiming, ...] = (
            tuple(words)
            if words is not None
            else (
                RawWordTiming(
                    text="Hello", start_seconds="0.00", end_seconds="0.40", confidence=0.98
                ),
                RawWordTiming(
                    text="world", start_seconds="0.45", end_seconds="0.90", confidence=0.96
                ),
            )
        )
        self._language = language
        self._handler = handler
        self.calls: list[tuple[Path, str | None, float | None]] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def provider_mode(self) -> ProviderMode:
        return "mock"

    @property
    def model_name(self) -> str:
        return "deterministic-mock-v1"

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        timeout_seconds: float | None = None,
    ) -> RawTranscriptionResult:
        self.calls.append((audio_path, language, timeout_seconds))
        if self._handler is not None:
            return self._handler(audio_path, language, timeout_seconds)
        return RawTranscriptionResult(
            provider_name=self.provider_name,
            provider_mode=self.provider_mode,
            model_name=self.model_name,
            stt_provider_label="mock",
            language=language or self._language,
            words=self._words,
        )

    def close(self) -> None:
        return None
