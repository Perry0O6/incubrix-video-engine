"""Media intake, inspection, normalization, and registry package (M8.0 Phases B–C)."""

from api.media.audio import (
    STT_CHANNELS,
    STT_SAMPLE_RATE,
    AudioPreparationConfig,
    AudioPreparer,
    PreparedAudio,
    build_audio_extract_command,
)
from api.media.inspector import (
    AudioStreamMetadata,
    MediaInspectionConfig,
    MediaInspectionResult,
    MediaInspector,
    VideoStreamMetadata,
)
from api.media.normalizer import (
    SUPPORTED_CFR_LADDER,
    NormalizationResult,
    VFRNormalizer,
    VFRNormalizerConfig,
    build_vfr_normalize_command,
    check_av_start_offset,
    compute_expected_audio_samples,
    max_allowed_audio_excess_samples,
    select_target_cfr_fps,
)
from api.media.providers import (
    DeterministicMockProvider,
    FasterWhisperConfig,
    FasterWhisperProvider,
    ProviderMode,
    RawTranscriptionResult,
    RawWordTiming,
    TranscriptionProvider,
)
from api.media.registry import (
    FileSystemMediaRegistry,
    MediaAssetRecord,
    MediaAssetRegistry,
    MediaIntakeStatus,
    compute_deterministic_media_id,
)
from api.media.subprocess_runner import (
    BoundedSubprocessRunner,
    SubprocessResult,
    SubprocessRunner,
    terminate_process_group,
)
from api.media.transcript import (
    build_initial_transcript_version,
    convert_words_to_tokens,
)
from api.media.upload import (
    AsyncChunkReader,
    StagedUpload,
    promote_temp_media_file,
    stream_upload_to_temp,
)

__all__ = [
    "STT_CHANNELS",
    "STT_SAMPLE_RATE",
    "SUPPORTED_CFR_LADDER",
    "AsyncChunkReader",
    "AudioPreparationConfig",
    "AudioPreparer",
    "AudioStreamMetadata",
    "BoundedSubprocessRunner",
    "DeterministicMockProvider",
    "FasterWhisperConfig",
    "FasterWhisperProvider",
    "FileSystemMediaRegistry",
    "MediaAssetRecord",
    "MediaAssetRegistry",
    "MediaInspectionConfig",
    "MediaInspectionResult",
    "MediaInspector",
    "MediaIntakeStatus",
    "NormalizationResult",
    "PreparedAudio",
    "ProviderMode",
    "RawTranscriptionResult",
    "RawWordTiming",
    "StagedUpload",
    "SubprocessResult",
    "SubprocessRunner",
    "TranscriptionProvider",
    "VFRNormalizer",
    "VFRNormalizerConfig",
    "VideoStreamMetadata",
    "build_audio_extract_command",
    "build_initial_transcript_version",
    "build_vfr_normalize_command",
    "check_av_start_offset",
    "compute_deterministic_media_id",
    "compute_expected_audio_samples",
    "convert_words_to_tokens",
    "max_allowed_audio_excess_samples",
    "promote_temp_media_file",
    "select_target_cfr_fps",
    "stream_upload_to_temp",
    "terminate_process_group",
]
