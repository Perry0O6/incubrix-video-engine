"""Immutable data contracts for the M5 FFmpeg rendering engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from shared.contracts import ErrorDetail, WarningItem
from shared.ids import validate_sha256

AudioSpanAction = Literal["PASSTHROUGH", "MUTE", "BLEEP"]


@dataclass(frozen=True)
class RenderAssetMap:
    """Read-only local asset path mapping required by the renderer.

    `SourceMedia.sha256` identifies the untouched original upload. When
    `SourceMedia.was_vfr` is `True`, the file passed to the renderer is the
    normalized CFR asset, whose digest must be provided via
    `normalized_source_sha256` whenever hash verification is enabled.
    """

    source_video_path: Path
    bgm_asset_paths: Mapping[str, Path] = field(default_factory=lambda: MappingProxyType({}))
    normalized_source_sha256: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_video_path", Path(self.source_video_path))
        normalized_bgm: dict[str, Path] = {}
        for asset_id, raw_path in self.bgm_asset_paths.items():
            if not isinstance(asset_id, str) or not asset_id:
                raise ValueError(f"Invalid bgm_asset_id key: {asset_id!r}.")
            normalized_bgm[asset_id] = Path(raw_path)
        object.__setattr__(self, "bgm_asset_paths", MappingProxyType(normalized_bgm))
        if self.normalized_source_sha256 is not None:
            validate_sha256(self.normalized_source_sha256)


@dataclass(frozen=True)
class RenderConfig:
    """Deterministic FFmpeg encoding, verification, and safety configuration."""

    video_codec: str = "libx264"
    video_crf: int = 18
    video_preset: str = "medium"
    pixel_format: str = "yuv420p"
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    audio_channels: int = 2
    bleep_amplitude_db: float = -12.0
    loop_bgm: bool = True
    verify_source_sha256: bool = True
    verify_timeline_hash: bool = True
    deterministic_metadata: bool = True
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.audio_channels not in (1, 2):
            raise ValueError(f"audio_channels must be 1 or 2, got {self.audio_channels}.")
        if self.video_crf < 0 or self.video_crf > 51:
            raise ValueError(f"video_crf must be in [0, 51], got {self.video_crf}.")
        if self.bleep_amplitude_db > 0.0 or self.bleep_amplitude_db < -60.0:
            raise ValueError(
                f"bleep_amplitude_db must be in [-60.0, 0.0], got {self.bleep_amplitude_db}."
            )
        if self.timeout_seconds is not None and self.timeout_seconds <= 0.0:
            raise ValueError(f"timeout_seconds must be > 0, got {self.timeout_seconds}.")

    @property
    def channel_layout(self) -> str:
        return "stereo" if self.audio_channels == 2 else "mono"


@dataclass(frozen=True)
class ProbeResult:
    """Immutable result of probing and validating the supplied rendering source asset."""

    ok: bool
    width: int | None = None
    height: int | None = None
    frame_count: int | None = None
    fps: Fraction | None = None
    is_cfr: bool = False
    has_audio: bool = False
    audio_sample_rate: int | None = None
    audio_duration_samples: int | None = None
    sha256: str | None = None
    warnings: tuple[WarningItem, ...] = ()
    error: ErrorDetail | None = None


@dataclass(frozen=True)
class AudioEffectSpan:
    """Disjoint half-open presentation sample span `[start_sample, end_sample)` for audio FX."""

    start_sample: int
    end_sample: int
    action: AudioSpanAction
    effect_id: str | None = None
    freq_hz: int | None = None


@dataclass(frozen=True)
class FilterGraphPlan:
    """Pure, deterministic FFmpeg filtergraph and subtitle plan (no subprocess execution)."""

    ok: bool
    filter_script: str = ""
    ass_subtitle_text: str | None = None
    audio_effect_spans: tuple[AudioEffectSpan, ...] = ()
    has_audio: bool = False
    input_paths: tuple[Path, ...] = ()
    warnings: tuple[WarningItem, ...] = ()
    error: ErrorDetail | None = None


@dataclass(frozen=True)
class RenderResult:
    """Immutable outcome of a timeline render execution (used by M5.2 engine)."""

    ok: bool
    output_path: Path | None
    timeline_hash: str
    actual_duration_frames: int | None = None
    actual_duration_samples: int | None = None
    av_sync_delta_frames: Fraction | None = None
    warnings: tuple[WarningItem, ...] = ()
    error: ErrorDetail | None = None
