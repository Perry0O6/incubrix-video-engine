"""Speech-to-text provider abstraction and implementations (M8.1)."""

from api.media.providers.base import (
    ProviderMode,
    RawTranscriptionResult,
    RawWordTiming,
    TranscriptionProvider,
)
from api.media.providers.faster_whisper import (
    FasterWhisperConfig,
    FasterWhisperProvider,
)
from api.media.providers.mock import DeterministicMockProvider

__all__ = [
    "DeterministicMockProvider",
    "FasterWhisperConfig",
    "FasterWhisperProvider",
    "ProviderMode",
    "RawTranscriptionResult",
    "RawWordTiming",
    "TranscriptionProvider",
]
