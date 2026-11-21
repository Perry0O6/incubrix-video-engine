"""M6 — Verification & Output Manifest (Three-Digest Provenance & Atomic Canonical Serialization).

Builds strictly on top of M5 (`probe.py`, `verify.py`, `models.py`) and frozen Step 0 contracts
(`OutputManifest`, `RightsInfo`, `ProviderVersionInfo`) without modifying any M1–M5 or Step 0
file:
- Three explicitly linked SHA-256 digests:
  1. `render_spec_sha256`: canonical SHA-256 of the portable logical render specification
     (timeline hash, explicit output-affecting RenderConfig + derived channel_layout,
     renderer pipeline policies, source/normalized/BGM content hashes, seed).
  2. `renderer_environment_sha256`: canonical SHA-256 of the runtime FFmpeg build identity
     (version, build-configuration-based licence classification, configuration flags,
     libav* library versions, CPU architecture).
  3. `output_sha256`: TOCTOU-safe SHA-256 computed directly from the actual final output
     file bytes via `O_RDONLY | O_NOFOLLOW` + pre/post `fstat`/`lstat` identity checks.
- Single canonical JSON policy via `shared.canonical.canonical_json_text()` and
  `canonical_json_bytes()` with atomic same-filesystem `os.replace()`.
- Fail-closed gate: a failed, cancelled, unverified, or tampered render can NEVER produce a
  `VerifiedRenderManifest`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import platform
import re
import stat
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from renderer.models import RenderAssetMap, RenderConfig, RenderResult
from renderer.probe import (
    parse_rational,
    parse_strict_positive_int,
    validate_ffprobe_payload,
)
from renderer.verify import PostRenderVerification, verify_rendered_output
from shared.canonical import (
    canonical_json_bytes,
    canonical_json_text,
    canonical_sha256,
    verify_timeline_hash,
)
from shared.contracts import (
    ErrorCode,
    ErrorDetail,
    OutputManifest,
    ProviderVersionInfo,
    RightsInfo,
    TimelineState,
    WarningItem,
)
from shared.contracts.immutability import StrictContractModel
from shared.contracts.models import ID_PATTERN, SHA256_PATTERN

_HASH_CHUNK_BYTES = 1 << 20
_RATIONAL_RE = re.compile(r"^-?[0-9]+/[1-9][0-9]*$")
_POS_RATIONAL_RE = re.compile(r"^[1-9][0-9]*/[1-9][0-9]*$")
_ISO_UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
_LIB_VERSION_RE = re.compile(r"^(lib[a-z0-9]+)\s+([0-9]+\.\s*[0-9]+\.\s*[0-9]+)")

# Renderer pipeline policy constants (frozen M5.2 Option C2 behavior)
FRAME_SELECTION_POLICY = "option_c2_exact_m4_rawvideo_yuv420p"
AUDIO_RESAMPLING_POLICY = "aresample_async0_fltp"
AUDIO_EFFECT_OVERLAP_POLICY = "bleep_over_mute_lowest_effect_id"
BLEEP_GENERATOR_POLICY = "sine_1024spf"
BGM_DUCKING_POLICY = "sidechaincompress_t0.02_m1_ratio_from_duck_db"
SUBTITLE_POLICY = "ass_v4plus_centisecond_round_half_up"
CONTAINER_MUX_POLICY = "mp4_faststart"

OriginalHashVerification = Literal["VERIFIED_ON_DISK", "INHERITED_FROM_SOURCE_MEDIA"]


def _err(
    code: ErrorCode,
    message: str,
    *,
    retryable: bool = False,
    **details: object,
) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=retryable, details=dict(details))


def _is_exact_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


# ---------------------------------------------------------------------------
# Typed M6 Manifest Envelope Models (StrictContractModel: frozen, extra=forbid)
# ---------------------------------------------------------------------------
class FFmpegBuildInfo(StrictContractModel):
    """Parsed FFmpeg runtime version and build-configuration-based licence classification.

    Note: `licence_classification` is inferred solely from FFmpeg's `configuration:` build
    flags (`--enable-gpl`, `--enable-version3`, `--enable-nonfree`) and is NOT a complete
    legal audit of dynamically linked third-party libraries.
    """

    version: str = Field(min_length=1)
    licence_classification: str = Field(min_length=1)
    configuration_flags: list[str] = Field(default_factory=list)
    library_versions: dict[str, str] = Field(default_factory=dict)
    cpu_arch: str = Field(min_length=1)


class SourceProvenance(StrictContractModel):
    """Original and optional VFR-normalized source media provenance."""

    media_id: str = Field(pattern=ID_PATTERN)
    original_sha256: str = Field(pattern=SHA256_PATTERN)
    original_hash_verification: OriginalHashVerification
    was_vfr: bool
    normalized_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    normalized_hash_verified_on_disk: bool

    @model_validator(mode="after")
    def _validate_vfr_consistency(self) -> SourceProvenance:
        if self.was_vfr:
            if self.normalized_sha256 is None:
                raise ValueError("normalized_sha256 is required when was_vfr is True.")
            if not self.normalized_hash_verified_on_disk:
                raise ValueError(
                    "normalized_hash_verified_on_disk must be True when was_vfr is True."
                )
        else:
            if self.normalized_sha256 is not None:
                raise ValueError("normalized_sha256 must be None when was_vfr is False.")
            if self.normalized_hash_verified_on_disk:
                raise ValueError(
                    "normalized_hash_verified_on_disk must be False when was_vfr is False."
                )
            if self.original_hash_verification != "VERIFIED_ON_DISK":
                raise ValueError(
                    "Non-VFR source requires original_hash_verification='VERIFIED_ON_DISK'."
                )
        return self


class ExternalAssetProvenance(StrictContractModel):
    """Verified provenance for an external asset (e.g., BGM) referenced by the projection."""

    asset_kind: Literal["bgm"]
    asset_id: str = Field(pattern=ID_PATTERN)
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(gt=0)


class OutputArtifactInfo(StrictContractModel):
    """Actual probed metadata and cryptographic identity of the final rendered video file."""

    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: str = Field(pattern=_POS_RATIONAL_RE.pattern)
    duration_frames: int = Field(gt=0)
    has_audio: bool
    sample_rate: int | None = Field(default=None, gt=0)
    duration_samples: int = Field(ge=0)
    decoded_pcm_samples: int | None = Field(default=None, ge=0)
    video_codec: str = Field(min_length=1)
    pixel_format: str = Field(min_length=1)
    audio_codec: str | None = Field(default=None, min_length=1)
    audio_channels: int | None = Field(default=None, ge=1, le=2)

    @model_validator(mode="after")
    def _validate_audio_fields(self) -> OutputArtifactInfo:
        if not self.has_audio:
            if (
                self.audio_codec is not None
                or self.audio_channels is not None
                or self.sample_rate is not None
            ):
                raise ValueError(
                    "audio_codec, audio_channels, and sample_rate must be None when "
                    "has_audio is False."
                )
            if self.duration_samples != 0:
                raise ValueError("duration_samples must be 0 when has_audio is False.")
            if self.decoded_pcm_samples not in (None, 0):
                raise ValueError("decoded_pcm_samples must be None or 0 when has_audio is False.")
        else:
            if self.audio_codec is None or self.audio_channels is None or self.sample_rate is None:
                raise ValueError(
                    "audio_codec, audio_channels, and sample_rate are required when "
                    "has_audio is True."
                )
            if self.duration_samples <= 0:
                raise ValueError("duration_samples must be > 0 when has_audio is True.")
            if self.decoded_pcm_samples is None or self.decoded_pcm_samples < self.duration_samples:
                raise ValueError(
                    "decoded_pcm_samples must be >= duration_samples when has_audio is True."
                )
        return self


class VerificationSummary(StrictContractModel):
    """Typed summary of M5 post-render verification results (strictly verified=True)."""

    verified: Literal[True] = True
    cfr_verified: Literal[True] = True
    actual_duration_frames: int = Field(gt=0)
    actual_duration_samples: int = Field(ge=0)
    actual_decoded_pcm_samples: int | None = Field(default=None, ge=0)
    av_sync_delta_frames: str = Field(pattern=_RATIONAL_RE.pattern)
    warnings: list[WarningItem] = Field(default_factory=list)


class ManifestCreationMetadata(StrictContractModel):
    """Runtime creation timestamp and FFmpeg environment provenance."""

    created_at_utc: str = Field(pattern=_ISO_UTC_RE.pattern)
    ffmpeg_version: str = Field(min_length=1)
    ffmpeg_licence_classification: str = Field(min_length=1)
    ffmpeg_configuration_flags: list[str] = Field(default_factory=list)
    ffmpeg_library_versions: dict[str, str] = Field(default_factory=dict)
    cpu_arch: str = Field(min_length=1)


class ManifestDigests(StrictContractModel):
    """Three explicitly linked SHA-256 digests separating spec, environment, and bytes."""

    render_spec_sha256: str = Field(pattern=SHA256_PATTERN)
    renderer_environment_sha256: str = Field(pattern=SHA256_PATTERN)
    output_sha256: str = Field(pattern=SHA256_PATTERN)


class VerifiedRenderManifest(StrictContractModel):
    """Top-level typed M6 manifest envelope preserving frozen Step 0 `OutputManifest`."""

    envelope_version: Literal["1.0.0"] = "1.0.0"
    base_manifest: OutputManifest
    source_provenance: SourceProvenance
    external_assets: list[ExternalAssetProvenance] = Field(default_factory=list)
    output_artifact: OutputArtifactInfo
    verification: VerificationSummary
    creation_metadata: ManifestCreationMetadata
    digests: ManifestDigests

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> VerifiedRenderManifest:
        if self.base_manifest.rights.source_media_sha256 != self.source_provenance.original_sha256:
            raise ValueError(
                "base_manifest.rights.source_media_sha256 must equal "
                "source_provenance.original_sha256."
            )
        if self.digests.output_sha256 != self.output_artifact.sha256:
            raise ValueError("digests.output_sha256 must equal output_artifact.sha256.")
        if self.output_artifact.duration_frames != self.verification.actual_duration_frames:
            raise ValueError(
                "output_artifact.duration_frames must equal verification.actual_duration_frames."
            )
        if self.output_artifact.duration_samples != self.verification.actual_duration_samples:
            raise ValueError(
                "output_artifact.duration_samples must equal verification.actual_duration_samples."
            )
        if self.output_artifact.decoded_pcm_samples != self.verification.actual_decoded_pcm_samples:
            raise ValueError(
                "output_artifact.decoded_pcm_samples must equal "
                "verification.actual_decoded_pcm_samples."
            )

        keys = [(a.asset_kind, a.asset_id) for a in self.external_assets]
        if len(keys) != len(set(keys)):
            raise ValueError("external_assets must not contain duplicate (asset_kind, asset_id).")
        if keys != sorted(keys):
            raise ValueError("external_assets must be sorted by (asset_kind, asset_id).")
        if not self.output_artifact.has_audio and any(
            a.asset_kind == "bgm" for a in self.external_assets
        ):
            raise ValueError("external_assets must not contain BGM when has_audio is False.")
        return self


@dataclass(frozen=True)
class ManifestBuildResult:
    """Immutable result of building a verified M6 render manifest."""

    ok: bool
    manifest: VerifiedRenderManifest | None = None
    error: ErrorDetail | None = None


@dataclass(frozen=True)
class ManifestWriteResult:
    """Immutable result of atomically writing a verified M6 manifest to disk."""

    ok: bool
    manifest_path: Path | None = None
    bytes_written: int | None = None
    error: ErrorDetail | None = None


@dataclass(frozen=True)
class _FileHashSnapshot:
    sha256: str
    size_bytes: int
    dev: int
    ino: int
    mtime_ns: int


# ---------------------------------------------------------------------------
# TOCTOU-Safe File Hashing & FFprobe Output Metadata Inspection
# ---------------------------------------------------------------------------
def _hash_regular_file_toctou_safe(
    path: Path,
    *,
    role: str,
    reject_symlink: bool = True,
) -> tuple[_FileHashSnapshot | None, ErrorDetail | None]:
    """Hash a regular file via an open fd and verify identity/size/mtime before and after."""
    flags = os.O_RDONLY | (os.O_NOFOLLOW if reject_symlink and hasattr(os, "O_NOFOLLOW") else 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if reject_symlink and path.is_symlink():
            return None, _err(
                ErrorCode.INVALID_REQUEST,
                f"{role} path must not be a symlink: {path}",
                path=str(path),
                reason=f"{role}_is_symlink",
            )
        return None, _err(
            ErrorCode.INVALID_MEDIA_FORMAT,
            f"Unable to open {role} file '{path}': {exc}",
            path=str(path),
            reason=f"{role}_unreadable",
        )

    try:
        st_before = os.fstat(fd)
        if not stat.S_ISREG(st_before.st_mode):
            return None, _err(
                ErrorCode.INVALID_REQUEST,
                f"{role} path is not a regular file: {path}",
                path=str(path),
                reason=f"{role}_not_regular_file",
            )
        if st_before.st_size <= 0:
            return None, _err(
                ErrorCode.INVALID_MEDIA_FORMAT,
                f"{role} file is empty: {path}",
                path=str(path),
                reason=f"{role}_empty_file",
            )

        digest = hashlib.sha256()
        bytes_hashed = 0
        with os.fdopen(fd, "rb", closefd=False) as fh:
            while True:
                chunk = fh.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                digest.update(chunk)
                bytes_hashed += len(chunk)

        st_after = os.fstat(fd)
        try:
            st_path = os.lstat(path) if reject_symlink else os.stat(path)
        except OSError as exc:
            return None, _err(
                ErrorCode.RENDER_FAILED,
                f"{role} file disappeared during hashing: {exc}",
                path=str(path),
                reason=f"{role}_changed_during_hashing",
            )

        if (
            bytes_hashed != st_before.st_size
            or st_before.st_size != st_after.st_size
            or st_path.st_size != st_after.st_size
            or (st_before.st_dev, st_before.st_ino) != (st_after.st_dev, st_after.st_ino)
            or (st_before.st_dev, st_before.st_ino) != (st_path.st_dev, st_path.st_ino)
            or st_before.st_mtime_ns != st_after.st_mtime_ns
            or st_before.st_mtime_ns != st_path.st_mtime_ns
            or not stat.S_ISREG(st_path.st_mode)
        ):
            return None, _err(
                ErrorCode.RENDER_FAILED,
                f"{role} file changed during hashing: {path}",
                path=str(path),
                reason=f"{role}_changed_during_hashing",
            )

        return (
            _FileHashSnapshot(
                sha256=digest.hexdigest(),
                size_bytes=st_after.st_size,
                dev=st_after.st_dev,
                ino=st_after.st_ino,
                mtime_ns=st_after.st_mtime_ns,
            ),
            None,
        )
    finally:
        os.close(fd)


def _probe_output_stream_metadata(
    output_path: Path,
    *,
    ffprobe_bin: str,
    expected_has_audio: bool,
    timeout_seconds: float | None = 15.0,
) -> tuple[dict[str, Any] | None, ErrorDetail | None]:
    """Probe actual rendered video/audio metadata via ffprobe without inventing values."""
    argv = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "stream=index,codec_type,codec_name,pix_fmt,width,height,r_frame_rate,sample_rate,channels",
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
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Manifest ffprobe metadata inspection failed: {exc}",
            reason="manifest_ffprobe_failed",
        )
    if proc.returncode != 0:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Manifest ffprobe exited {proc.returncode}: {proc.stderr.strip()}",
            returncode=proc.returncode,
            reason="manifest_ffprobe_non_zero",
        )
    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Manifest ffprobe returned invalid JSON: {exc}",
            reason="manifest_ffprobe_invalid_json",
        )
    if isinstance(raw, dict) and "frames" not in raw:
        raw = dict(raw)
        raw["frames"] = []
    streams, _, struct_err = validate_ffprobe_payload(raw)
    if struct_err is not None:
        return None, _err(ErrorCode.RENDER_FAILED, struct_err.message, **struct_err.details)

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if len(video_streams) != 1:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Expected 1 video stream in final output, found {len(video_streams)}.",
            reason="manifest_output_video_stream_count",
        )
    v = video_streams[0]
    w, h = v.get("width"), v.get("height")
    v_codec, pix_fmt = v.get("codec_name"), v.get("pix_fmt")
    if (
        not _is_exact_int(w)
        or not _is_exact_int(h)
        or not isinstance(v_codec, str)
        or not v_codec
        or not isinstance(pix_fmt, str)
        or not pix_fmt
    ):
        return None, _err(
            ErrorCode.RENDER_FAILED,
            "Final output video stream metadata is incomplete or malformed.",
            reason="manifest_output_video_metadata_invalid",
        )
    try:
        fps = parse_rational(v.get("r_frame_rate"), "output r_frame_rate")
    except ValueError as exc:
        return None, _err(
            ErrorCode.RENDER_FAILED, str(exc), reason="manifest_output_video_rate_invalid"
        )

    if not expected_has_audio:
        if audio_streams:
            return None, _err(
                ErrorCode.RENDER_FAILED,
                "Unexpected audio stream in final output of silent timeline.",
                reason="manifest_output_unexpected_audio",
            )
        return {
            "width": w,
            "height": h,
            "fps": _format_fraction(fps),
            "video_codec": v_codec,
            "pixel_format": pix_fmt,
            "audio_codec": None,
            "audio_channels": None,
            "sample_rate": None,
        }, None

    if len(audio_streams) != 1:
        return None, _err(
            ErrorCode.RENDER_FAILED,
            f"Expected 1 audio stream in final output, found {len(audio_streams)}.",
            reason="manifest_output_audio_stream_count",
        )
    a = audio_streams[0]
    a_codec = a.get("codec_name")
    a_ch = a.get("channels")
    try:
        a_sr = parse_strict_positive_int(a.get("sample_rate"), "output sample_rate")
    except ValueError as exc:
        return None, _err(
            ErrorCode.RENDER_FAILED, str(exc), reason="manifest_output_audio_rate_invalid"
        )
    if not isinstance(a_codec, str) or not a_codec or not _is_exact_int(a_ch) or a_ch not in (1, 2):
        return None, _err(
            ErrorCode.RENDER_FAILED,
            "Final output audio stream metadata is incomplete or malformed.",
            reason="manifest_output_audio_metadata_invalid",
        )
    return {
        "width": w,
        "height": h,
        "fps": _format_fraction(fps),
        "video_codec": v_codec,
        "pixel_format": pix_fmt,
        "audio_codec": a_codec,
        "audio_channels": a_ch,
        "sample_rate": a_sr,
    }, None


# ---------------------------------------------------------------------------
# FFmpeg Build-Configuration Parser & Environment Fingerprint
# ---------------------------------------------------------------------------
def _classify_ffmpeg_licence(flags: Sequence[str], *, has_config_line: bool) -> str:
    """Build-configuration-based FFmpeg licence classification (NOT a full legal audit)."""
    if not has_config_line:
        return "unknown"
    flag_set = set(flags)
    if "--enable-nonfree" in flag_set:
        return "nonfree-unredistributable"
    has_gpl = "--enable-gpl" in flag_set
    has_v3 = "--enable-version3" in flag_set
    if has_gpl and has_v3:
        return "GPL-3.0-or-later"
    if has_gpl:
        return "GPL-2.0-or-later"
    if has_v3:
        return "LGPL-3.0-or-later"
    return "LGPL-2.1-or-later"


def parse_ffmpeg_version_output(
    stdout_text: str, *, cpu_arch: str | None = None
) -> FFmpegBuildInfo:
    """Parse `ffmpeg -version` stdout into a structured `FFmpegBuildInfo`."""
    lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    version = "unknown"
    config_flags: list[str] = []
    has_config_line = False
    lib_versions: dict[str, str] = {}

    for line in lines:
        if version == "unknown" and line.startswith("ffmpeg version "):
            rest = line[len("ffmpeg version ") :].strip()
            if rest:
                version = rest.split()[0]
        elif line.startswith("configuration:"):
            has_config_line = True
            raw_flags = line[len("configuration:") :].strip().split()
            config_flags = sorted(set(raw_flags))
        else:
            m = _LIB_VERSION_RE.match(line)
            if m is not None:
                lib_name = m.group(1)
                lib_ver = re.sub(r"\s+", "", m.group(2))
                lib_versions[lib_name] = lib_ver

    licence = _classify_ffmpeg_licence(config_flags, has_config_line=has_config_line)
    arch = cpu_arch if cpu_arch else (platform.machine() or "unknown")
    return FFmpegBuildInfo(
        version=version,
        licence_classification=licence,
        configuration_flags=config_flags,
        library_versions=dict(sorted(lib_versions.items())),
        cpu_arch=arch,
    )


def probe_ffmpeg_build_info(
    ffmpeg_bin: str = "ffmpeg",
    *,
    timeout_seconds: float | None = 10.0,
) -> tuple[FFmpegBuildInfo, WarningItem | None]:
    """Probe `ffmpeg -version`; fall back to `unknown` + warning if probing fails."""
    arch = platform.machine() or "unknown"
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            FFmpegBuildInfo(
                version="unknown",
                licence_classification="unknown",
                configuration_flags=[],
                library_versions={},
                cpu_arch=arch,
            ),
            WarningItem(
                code="FFMPEG_VERSION_PROBE_FAILED",
                message=f"Failed to probe FFmpeg version for '{ffmpeg_bin}': {exc}",
                details={"ffmpeg_bin": ffmpeg_bin},
            ),
        )

    if proc.returncode != 0 or not proc.stdout.strip():
        return (
            FFmpegBuildInfo(
                version="unknown",
                licence_classification="unknown",
                configuration_flags=[],
                library_versions={},
                cpu_arch=arch,
            ),
            WarningItem(
                code="FFMPEG_VERSION_PROBE_FAILED",
                message=f"FFmpeg version probe returned exit code {proc.returncode}.",
                details={"ffmpeg_bin": ffmpeg_bin, "returncode": proc.returncode},
            ),
        )

    info = parse_ffmpeg_version_output(proc.stdout, cpu_arch=arch)
    warn: WarningItem | None = None
    if info.version == "unknown" or info.licence_classification == "unknown":
        warn = WarningItem(
            code="FFMPEG_VERSION_PROBE_FAILED",
            message="FFmpeg version or configuration flags could not be fully parsed.",
            details={
                "version": info.version,
                "licence_classification": info.licence_classification,
            },
        )
    return info, warn


# ---------------------------------------------------------------------------
# Three-Digest Computation & Canonical JSON Serialization
# ---------------------------------------------------------------------------
def build_render_spec_payload(
    state: TimelineState,
    source_provenance: SourceProvenance,
    external_assets: Sequence[ExternalAssetProvenance],
    *,
    config: RenderConfig,
    seed: int,
    pipeline_policies: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Construct the canonical deterministic RenderSpecPayload dictionary."""
    if not isinstance(config, RenderConfig):
        raise TypeError(f"Expected RenderConfig, got {type(config).__name__}.")
    if not _is_exact_int(seed):
        raise TypeError(f"seed must be an exact int, got {type(seed).__name__}.")

    policies = {
        "frame_selection_policy": FRAME_SELECTION_POLICY,
        "audio_resampling_policy": AUDIO_RESAMPLING_POLICY,
        "audio_effect_overlap_policy": AUDIO_EFFECT_OVERLAP_POLICY,
        "bleep_generator_policy": BLEEP_GENERATOR_POLICY,
        "bgm_ducking_policy": BGM_DUCKING_POLICY,
        "subtitle_policy": SUBTITLE_POLICY,
        "container_mux_policy": CONTAINER_MUX_POLICY,
    }
    if pipeline_policies is not None:
        policies.update(pipeline_policies)

    sorted_ext = sorted(external_assets, key=lambda a: (a.asset_kind, a.asset_id))
    has_subtitles = any(bool(cap.projected_cues) for cap in state.projection.captions)
    fps = state.source.fps

    return {
        "spec_version": "1.0.0",
        "project_id": state.project_id,
        "timeline_hash": state.timeline_hash,
        "seed": seed,
        "source_media_id": source_provenance.media_id,
        "original_source_sha256": source_provenance.original_sha256,
        "was_vfr": source_provenance.was_vfr,
        "normalized_source_sha256": source_provenance.normalized_sha256,
        "external_assets": [
            {
                "asset_kind": item.asset_kind,
                "asset_id": item.asset_id,
                "sha256": item.sha256,
            }
            for item in sorted_ext
        ],
        "output_width": state.source.width,
        "output_height": state.source.height,
        "output_fps": f"{fps.num}/{fps.den}",
        "has_audio": state.source.has_audio,
        "audio_sample_rate": state.source.sample_rate if state.source.has_audio else None,
        "has_subtitles": has_subtitles,
        "render_config": {
            "video_codec": config.video_codec,
            "video_crf": config.video_crf,
            "video_preset": config.video_preset,
            "pixel_format": config.pixel_format,
            "audio_codec": config.audio_codec,
            "audio_bitrate": config.audio_bitrate,
            "audio_channels": config.audio_channels,
            "channel_layout": config.channel_layout,
            "bleep_amplitude_db": config.bleep_amplitude_db,
            "loop_bgm": config.loop_bgm,
            "deterministic_metadata": config.deterministic_metadata,
        },
        "pipeline_policies": policies,
    }


def compute_render_spec_sha256(
    state: TimelineState,
    source_provenance: SourceProvenance,
    external_assets: Sequence[ExternalAssetProvenance],
    *,
    config: RenderConfig,
    seed: int,
) -> str:
    """Compute canonical SHA-256 over the portable deterministic render specification."""
    payload = build_render_spec_payload(
        state,
        source_provenance,
        external_assets,
        config=config,
        seed=seed,
    )
    return canonical_sha256(payload)


def compute_renderer_environment_sha256(build_info: FFmpegBuildInfo) -> str:
    """Compute canonical SHA-256 over the runtime FFmpeg build environment fingerprint."""
    return canonical_sha256(build_info)


def serialize_verified_manifest(manifest: VerifiedRenderManifest) -> str:
    """Serialize `VerifiedRenderManifest` using the project's single canonical JSON policy."""
    if not isinstance(manifest, VerifiedRenderManifest):
        raise TypeError(f"Expected VerifiedRenderManifest, got {type(manifest).__name__}.")
    return canonical_json_text(manifest)


# ---------------------------------------------------------------------------
# Fail-Closed Manifest Builder & Atomic Canonical Writer
# ---------------------------------------------------------------------------
def build_verified_manifest(
    state: TimelineState,
    assets: RenderAssetMap,
    render_result: RenderResult,
    verification: PostRenderVerification,
    *,
    config: RenderConfig,
    job_id: str,
    rights: RightsInfo,
    seed: int,
    cost_estimate_usd: float,
    timings_ms: Mapping[str, int] | None = None,
    extra_providers: Sequence[ProviderVersionInfo] = (),
    original_source_path: Path | None = None,
    created_at_utc: str | None = None,
) -> ManifestBuildResult:
    """Build a fail-closed, cryptographically verified M6 `VerifiedRenderManifest`."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if not isinstance(assets, RenderAssetMap):
        raise TypeError(f"Expected RenderAssetMap, got {type(assets).__name__}.")
    if not isinstance(render_result, RenderResult):
        raise TypeError(f"Expected RenderResult, got {type(render_result).__name__}.")
    if not isinstance(verification, PostRenderVerification):
        raise TypeError(f"Expected PostRenderVerification, got {type(verification).__name__}.")
    if not isinstance(config, RenderConfig):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "Explicit RenderConfig is required to compute render_spec_sha256.",
                reason="missing_required_render_config",
            ),
        )
    if not isinstance(rights, RightsInfo):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "Explicit RightsInfo is required; rights metadata is never invented.",
                reason="missing_required_rights",
            ),
        )
    if not _is_exact_int(seed):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "Explicit integer seed is required; seed is never silently defaulted.",
                reason="missing_required_seed",
            ),
        )
    if isinstance(cost_estimate_usd, bool) or not isinstance(cost_estimate_usd, (int, float)):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "Explicit non-negative cost_estimate_usd is required.",
                reason="missing_required_cost_estimate",
            ),
        )
    _cost_float = float(cost_estimate_usd)
    if math.isnan(_cost_float) or math.isinf(_cost_float):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"cost_estimate_usd must be finite, got {cost_estimate_usd!r}.",
                reason="invalid_cost_estimate",
            ),
        )
    if _cost_float < 0.0:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"cost_estimate_usd must be >= 0.0, got {cost_estimate_usd!r}.",
                reason="invalid_cost_estimate",
            ),
        )

    # 1. Fail closed on failed render, failed verification, or invalid timeline hash
    if not render_result.ok or render_result.error is not None or render_result.output_path is None:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Cannot build verified manifest for a failed or incomplete render.",
                reason="render_not_successful",
            ),
        )
    if not verification.ok or verification.error is not None:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Cannot build verified manifest when post-render verification failed.",
                reason="verification_not_successful",
            ),
        )
    if not verify_timeline_hash(state):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "TimelineState.timeline_hash does not match canonical digest.",
                reason="timeline_hash_mismatch",
            ),
        )
    if render_result.timeline_hash != state.timeline_hash:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "RenderResult.timeline_hash does not match TimelineState.timeline_hash.",
                reason="render_result_timeline_hash_mismatch",
            ),
        )
    if rights.source_media_sha256 != state.source.sha256:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "RightsInfo.source_media_sha256 must match SourceMedia.sha256.",
                reason="rights_source_sha256_mismatch",
            ),
        )

    # 2. Live cryptographic verification of source (and normalized/original VFR) files
    input_inodes: set[tuple[int, int]] = set()
    src_snap, src_err = _hash_regular_file_toctou_safe(
        assets.source_video_path, role="source_video", reject_symlink=False
    )
    if src_err is not None or src_snap is None:
        return ManifestBuildResult(ok=False, error=src_err)
    input_inodes.add((src_snap.dev, src_snap.ino))

    if not state.source.was_vfr:
        if assets.normalized_source_sha256 is not None:
            return ManifestBuildResult(
                ok=False,
                error=_err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    "normalized_source_sha256 must not be set when SourceMedia.was_vfr is False.",
                    reason="unexpected_normalized_source_sha256",
                ),
            )
        if src_snap.sha256 != state.source.sha256:
            return ManifestBuildResult(
                ok=False,
                error=_err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    "Source video SHA-256 on disk does not match SourceMedia.sha256.",
                    expected_sha256=state.source.sha256,
                    actual_sha256=src_snap.sha256,
                    reason="source_sha256_mismatch",
                ),
            )
        source_prov = SourceProvenance(
            media_id=state.source.media_id,
            original_sha256=state.source.sha256,
            original_hash_verification="VERIFIED_ON_DISK",
            was_vfr=False,
            normalized_sha256=None,
            normalized_hash_verified_on_disk=False,
        )
    else:
        if assets.normalized_source_sha256 is None:
            return ManifestBuildResult(
                ok=False,
                error=_err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    "normalized_source_sha256 is required when SourceMedia.was_vfr is True.",
                    reason="missing_normalized_source_sha256",
                ),
            )
        if src_snap.sha256 != assets.normalized_source_sha256:
            return ManifestBuildResult(
                ok=False,
                error=_err(
                    ErrorCode.INVALID_MEDIA_FORMAT,
                    "Normalized source SHA-256 on disk does not match "
                    "RenderAssetMap.normalized_source_sha256.",
                    expected_sha256=assets.normalized_source_sha256,
                    actual_sha256=src_snap.sha256,
                    reason="normalized_source_sha256_mismatch",
                ),
            )
        orig_status: OriginalHashVerification = "INHERITED_FROM_SOURCE_MEDIA"
        if original_source_path is not None:
            orig_snap, orig_err = _hash_regular_file_toctou_safe(
                Path(original_source_path), role="original_source", reject_symlink=False
            )
            if orig_err is not None or orig_snap is None:
                return ManifestBuildResult(ok=False, error=orig_err)
            input_inodes.add((orig_snap.dev, orig_snap.ino))
            if orig_snap.sha256 != state.source.sha256:
                return ManifestBuildResult(
                    ok=False,
                    error=_err(
                        ErrorCode.INVALID_MEDIA_FORMAT,
                        "Original VFR source file SHA-256 does not match SourceMedia.sha256.",
                        expected_sha256=state.source.sha256,
                        actual_sha256=orig_snap.sha256,
                        reason="original_vfr_source_sha256_mismatch",
                    ),
                )
            orig_status = "VERIFIED_ON_DISK"
        source_prov = SourceProvenance(
            media_id=state.source.media_id,
            original_sha256=state.source.sha256,
            original_hash_verification=orig_status,
            was_vfr=True,
            normalized_sha256=src_snap.sha256,
            normalized_hash_verified_on_disk=True,
        )

    # 3. Live cryptographic verification of every referenced BGM asset (sorted, deduplicated)
    referenced_bgm_ids = sorted({t.bgm_asset_id for t in state.projection.music_tracks})
    external_assets: list[ExternalAssetProvenance] = []
    for bgm_id in referenced_bgm_ids:
        bgm_path = assets.bgm_asset_paths.get(bgm_id)
        if bgm_path is None:
            return ManifestBuildResult(
                ok=False,
                error=_err(
                    ErrorCode.INVALID_REQUEST,
                    f"Referenced BGM asset '{bgm_id}' is missing from RenderAssetMap.",
                    bgm_asset_id=bgm_id,
                    reason="missing_bgm_asset_path",
                ),
            )
        bgm_snap, bgm_err = _hash_regular_file_toctou_safe(
            bgm_path, role=f"bgm_{bgm_id}", reject_symlink=False
        )
        if bgm_err is not None or bgm_snap is None:
            return ManifestBuildResult(ok=False, error=bgm_err)
        input_inodes.add((bgm_snap.dev, bgm_snap.ino))
        external_assets.append(
            ExternalAssetProvenance(
                asset_kind="bgm",
                asset_id=bgm_id,
                sha256=bgm_snap.sha256,
                size_bytes=bgm_snap.size_bytes,
            )
        )

    # 4. TOCTOU-safe hashing + FFprobe inspection of actual final output file
    final_output_path = Path(render_result.output_path)
    out_snap, out_err = _hash_regular_file_toctou_safe(
        final_output_path, role="output_file", reject_symlink=True
    )
    if out_err is not None or out_snap is None:
        return ManifestBuildResult(ok=False, error=out_err)
    if (out_snap.dev, out_snap.ino) in input_inodes:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                "Final output file shares an inode with a source or BGM input asset.",
                output_path=str(final_output_path),
                reason="output_shares_input_inode",
            ),
        )

    probed_meta, probe_err = _probe_output_stream_metadata(
        final_output_path,
        ffprobe_bin=config.ffprobe_bin,
        expected_has_audio=state.source.has_audio,
        timeout_seconds=config.timeout_seconds,
    )
    if probe_err is not None or probed_meta is None:
        return ManifestBuildResult(ok=False, error=probe_err)

    # Confirm output file did not change between hashing and FFprobe inspection
    try:
        st_post_probe = os.lstat(final_output_path)
    except OSError as exc:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Output file disappeared after probing: {exc}",
                reason="output_file_changed_during_hashing",
            ),
        )
    if (
        (st_post_probe.st_dev, st_post_probe.st_ino) != (out_snap.dev, out_snap.ino)
        or st_post_probe.st_size != out_snap.size_bytes
        or st_post_probe.st_mtime_ns != out_snap.mtime_ns
        or not stat.S_ISREG(st_post_probe.st_mode)
    ):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Final output file changed between hashing and metadata verification.",
                reason="output_file_changed_during_hashing",
            ),
        )

    if verification.actual_duration_frames is None or verification.actual_duration_samples is None:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "PostRenderVerification is missing verified frame or sample duration.",
                reason="verification_incomplete",
            ),
        )

    # 4b. Verification binding: perform fresh M5 verification against the exact output file
    # to ensure the supplied verification object belongs to this specific output, not a stale
    # or mismatched result from a different render.
    fresh_ver = verify_rendered_output(final_output_path, state, config=config)
    if not fresh_ver.ok or fresh_ver.error is not None:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Fresh M5 verification of output file failed during manifest build; "
                "the output may have been mutated or is not a valid render of this timeline.",
                reason="fresh_verification_failed",
            ),
        )
    # Cross-check supplied verification metrics against fresh verification to detect stale/mismatched objects
    if fresh_ver.actual_duration_frames != verification.actual_duration_frames:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Supplied verification duration_frames ({verification.actual_duration_frames}) "
                f"does not match fresh verification ({fresh_ver.actual_duration_frames}). "
                "The supplied verification object may belong to a different output.",
                supplied_duration_frames=verification.actual_duration_frames,
                fresh_duration_frames=fresh_ver.actual_duration_frames,
                reason="verification_output_mismatch",
            ),
        )
    if fresh_ver.actual_duration_samples != verification.actual_duration_samples:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Supplied verification duration_samples ({verification.actual_duration_samples}) "
                f"does not match fresh verification ({fresh_ver.actual_duration_samples}). "
                "The supplied verification object may belong to a different output.",
                supplied_duration_samples=verification.actual_duration_samples,
                fresh_duration_samples=fresh_ver.actual_duration_samples,
                reason="verification_output_mismatch",
            ),
        )
    if (
        verification.actual_decoded_pcm_samples is not None
        or fresh_ver.actual_decoded_pcm_samples is not None
    ) and (fresh_ver.actual_decoded_pcm_samples != verification.actual_decoded_pcm_samples):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Supplied verification decoded_pcm_samples ({verification.actual_decoded_pcm_samples}) "
                f"does not match fresh verification ({fresh_ver.actual_decoded_pcm_samples}). "
                "The supplied verification object may belong to a different output.",
                supplied_decoded_pcm_samples=verification.actual_decoded_pcm_samples,
                fresh_decoded_pcm_samples=fresh_ver.actual_decoded_pcm_samples,
                reason="verification_output_mismatch",
            ),
        )
    if (
        verification.av_sync_delta_frames is not None or fresh_ver.av_sync_delta_frames is not None
    ) and (fresh_ver.av_sync_delta_frames != verification.av_sync_delta_frames):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Supplied verification av_sync_delta_frames ({verification.av_sync_delta_frames}) "
                f"does not match fresh verification ({fresh_ver.av_sync_delta_frames}). "
                "The supplied verification object may belong to a different output.",
                supplied_av_sync_delta_frames=_format_fraction(verification.av_sync_delta_frames)
                if verification.av_sync_delta_frames is not None
                else None,
                fresh_av_sync_delta_frames=_format_fraction(fresh_ver.av_sync_delta_frames)
                if fresh_ver.av_sync_delta_frames is not None
                else None,
                reason="verification_output_mismatch",
            ),
        )

    # 4c. Re-hash output file via TOCTOU-safe fd and confirm content SHA-256 and file identity
    # did not change during metadata probing and fresh verification.
    out_snap_post, rehash_err = _hash_regular_file_toctou_safe(
        final_output_path, role="output_file", reject_symlink=True
    )
    if rehash_err is not None or out_snap_post is None:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Failed to re-hash output file after verification: {rehash_err.message if rehash_err else 'unknown error'}",
                reason="output_file_changed_during_hashing",
            ),
        )
    if (
        (out_snap_post.dev, out_snap_post.ino) != (out_snap.dev, out_snap.ino)
        or out_snap_post.size_bytes != out_snap.size_bytes
        or out_snap_post.mtime_ns != out_snap.mtime_ns
        or out_snap_post.sha256 != out_snap.sha256
    ):
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Final output file content or identity changed between initial snapshot and post-verification re-hashing.",
                initial_sha256=out_snap.sha256,
                post_sha256=out_snap_post.sha256,
                reason="output_file_changed_during_hashing",
            ),
        )
    # Use fresh verification metrics and post-verified snapshot as the authoritative source
    # (they are guaranteed to belong to this exact file at this exact inode/mtime/content)
    bound_duration_frames = fresh_ver.actual_duration_frames
    bound_duration_samples = fresh_ver.actual_duration_samples
    bound_decoded_pcm_samples = fresh_ver.actual_decoded_pcm_samples
    bound_av_sync_delta = fresh_ver.av_sync_delta_frames

    # 5. FFmpeg runtime build & licence classification
    build_info, ff_warn = probe_ffmpeg_build_info(
        config.ffmpeg_bin, timeout_seconds=config.timeout_seconds or 10.0
    )
    all_warnings: list[WarningItem] = list(render_result.warnings)
    for w in verification.warnings:
        if w not in all_warnings:
            all_warnings.append(w)
    if ff_warn is not None:
        all_warnings.append(ff_warn)

    renderer_provider = ProviderVersionInfo(
        stage="renderer",
        provider="ffmpeg",
        model_id=probed_meta["video_codec"],
        version=build_info.version,
        licence=build_info.licence_classification,
    )
    providers = [*extra_providers, renderer_provider]

    ts_utc = (
        created_at_utc
        if created_at_utc is not None
        else datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    render_spec_sha = compute_render_spec_sha256(
        state,
        source_prov,
        external_assets,
        config=config,
        seed=seed,
    )
    env_sha = compute_renderer_environment_sha256(build_info)

    try:
        base_manifest = OutputManifest(
            project_id=state.project_id,
            job_id=job_id,
            timeline_hash=state.timeline_hash,
            providers=providers,
            settings={
                "video_codec": config.video_codec,
                "video_crf": config.video_crf,
                "video_preset": config.video_preset,
                "pixel_format": config.pixel_format,
                "audio_codec": config.audio_codec,
                "audio_bitrate": config.audio_bitrate,
                "audio_channels": config.audio_channels,
                "channel_layout": config.channel_layout,
                "bleep_amplitude_db": config.bleep_amplitude_db,
                "loop_bgm": config.loop_bgm,
                "deterministic_metadata": config.deterministic_metadata,
            },
            seed=seed,
            timings_ms=dict(timings_ms) if timings_ms is not None else {},
            cost_estimate_usd=float(cost_estimate_usd),
            warnings=all_warnings,
            rights=rights,
        )
        output_artifact = OutputArtifactInfo(
            sha256=out_snap_post.sha256,
            size_bytes=out_snap_post.size_bytes,
            width=probed_meta["width"],
            height=probed_meta["height"],
            fps=probed_meta["fps"],
            duration_frames=bound_duration_frames,
            has_audio=state.source.has_audio,
            sample_rate=probed_meta["sample_rate"],
            duration_samples=bound_duration_samples,
            decoded_pcm_samples=bound_decoded_pcm_samples,
            video_codec=probed_meta["video_codec"],
            pixel_format=probed_meta["pixel_format"],
            audio_codec=probed_meta["audio_codec"],
            audio_channels=probed_meta["audio_channels"],
        )
        ver_summary = VerificationSummary(
            verified=True,
            cfr_verified=True,
            actual_duration_frames=bound_duration_frames,
            actual_duration_samples=bound_duration_samples,
            actual_decoded_pcm_samples=bound_decoded_pcm_samples,
            av_sync_delta_frames=_format_fraction(
                bound_av_sync_delta if bound_av_sync_delta is not None else Fraction(0, 1)
            ),
            warnings=list(fresh_ver.warnings),
        )
        creation_meta = ManifestCreationMetadata(
            created_at_utc=ts_utc,
            ffmpeg_version=build_info.version,
            ffmpeg_licence_classification=build_info.licence_classification,
            ffmpeg_configuration_flags=build_info.configuration_flags,
            ffmpeg_library_versions=build_info.library_versions,
            cpu_arch=build_info.cpu_arch,
        )
        digests = ManifestDigests(
            render_spec_sha256=render_spec_sha,
            renderer_environment_sha256=env_sha,
            output_sha256=out_snap_post.sha256,
        )
        envelope = VerifiedRenderManifest(
            base_manifest=base_manifest,
            source_provenance=source_prov,
            external_assets=external_assets,
            output_artifact=output_artifact,
            verification=ver_summary,
            creation_metadata=creation_meta,
            digests=digests,
        )
    except ValueError as exc:
        return ManifestBuildResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"Manifest validation failed: {exc}",
                reason="manifest_validation_failed",
            ),
        )

    return ManifestBuildResult(ok=True, manifest=envelope, error=None)


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_verified_manifest(
    manifest: VerifiedRenderManifest,
    manifest_path: Path | str,
    *,
    assets: RenderAssetMap | None = None,
    video_output_path: Path | None = None,
) -> ManifestWriteResult:
    """Atomically write canonical JSON bytes of `VerifiedRenderManifest` to `manifest_path`."""
    if not isinstance(manifest, VerifiedRenderManifest):
        raise TypeError(f"Expected VerifiedRenderManifest, got {type(manifest).__name__}.")

    target = Path(manifest_path)
    if target.is_dir():
        return ManifestWriteResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"Manifest path is an existing directory: {target}",
                path=str(target),
                reason="manifest_path_is_directory",
            ),
        )
    if target.is_symlink():
        return ManifestWriteResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"Manifest path must not be a symlink: {target}",
                path=str(target),
                reason="manifest_path_is_symlink",
            ),
        )

    parent_dir = target.parent.resolve()
    if not parent_dir.is_dir():
        return ManifestWriteResult(
            ok=False,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"Manifest parent directory does not exist: {parent_dir}",
                path=str(target),
                reason="manifest_parent_missing",
            ),
        )

    resolved_target = parent_dir / target.name
    protected: list[Path] = []
    if video_output_path is not None:
        protected.append(Path(video_output_path))
    if assets is not None:
        protected.append(assets.source_video_path)
        protected.extend(assets.bgm_asset_paths.values())

    for p in protected:
        if resolved_target == p.resolve():
            return ManifestWriteResult(
                ok=False,
                error=_err(
                    ErrorCode.INVALID_REQUEST,
                    f"Manifest path collides with protected media path: {p}",
                    path=str(target),
                    reason="manifest_path_collision",
                ),
            )
        if resolved_target.exists() and p.exists():
            try:
                if resolved_target.samefile(p):
                    return ManifestWriteResult(
                        ok=False,
                        error=_err(
                            ErrorCode.INVALID_REQUEST,
                            f"Manifest path shares an inode with protected media path: {p}",
                            path=str(target),
                            reason="manifest_path_collision",
                        ),
                    )
            except OSError:
                pass

    payload_bytes = canonical_json_bytes(manifest)
    staged_path = parent_dir / f".incubrix-manifest.{os.getpid()}.{uuid.uuid4().hex}.tmp.json"
    committed = False
    try:
        fd = os.open(str(staged_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb", closefd=False) as fh:
                fh.write(payload_bytes)
                fh.flush()
            os.fsync(fd)
        finally:
            os.close(fd)

        os.replace(staged_path, resolved_target)
        committed = True
        _fsync_dir(parent_dir)
        return ManifestWriteResult(
            ok=True,
            manifest_path=resolved_target,
            bytes_written=len(payload_bytes),
            error=None,
        )
    except OSError as exc:
        return ManifestWriteResult(
            ok=False,
            error=_err(
                ErrorCode.STORAGE_ERROR,
                f"Atomic manifest write failed: {exc}",
                path=str(resolved_target),
                reason="manifest_atomic_write_failed",
            ),
        )
    finally:
        if not committed and staged_path.exists():
            try:
                staged_path.unlink()
            except OSError:
                pass
