"""Environment-driven Pydantic Settings configuration for the M7/M8.0 API layer."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AppEnvironment = Literal["development", "test", "staging", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class APISettings(BaseSettings):
    """Validated runtime configuration for the FastAPI application.

    Loaded from environment variables prefixed with `INCUBRIX_` (or passed explicitly in
    tests). Never stores secrets, credentials, or hardcoded absolute paths.
    """

    model_config = SettingsConfigDict(
        env_prefix="INCUBRIX_",
        extra="forbid",
        frozen=True,
    )

    environment: AppEnvironment = "development"
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    max_request_bytes: int = Field(default=1_048_576, ge=1024, le=104_857_600)
    max_upload_bytes: int = Field(default=52_428_800, ge=4096, le=2_147_483_648)
    upload_chunk_bytes: int = Field(default=65_536, ge=1024, le=4_194_304)
    storage_dir: Path = Field(default=Path(".incubrix_data"))
    media_root: Path | None = None
    log_level: LogLevel = "INFO"
    cors_origins: list[str] = Field(default_factory=list)
    idempotency_ttl_seconds: int = Field(default=86_400, ge=1, le=2_592_000)
    require_idempotency_key: bool = True
    allow_legacy_source_media_refs: bool = Field(default=False)
    ffmpeg_bin: str = Field(default="ffmpeg", min_length=1)
    ffprobe_bin: str = Field(default="ffprobe", min_length=1)
    render_timeout_seconds: float | None = Field(default=300.0, gt=0.0)
    ffprobe_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    ffmpeg_normalize_timeout_seconds: float = Field(default=120.0, gt=0.0, le=1800.0)
    max_media_duration_seconds: int = Field(default=600, ge=1, le=7200)
    max_media_frames: int = Field(default=36_000, ge=1, le=432_000)
    max_media_dimension: int = Field(default=3840, ge=16, le=8192)
    max_ffprobe_header_bytes: int = Field(default=262_144, ge=4096, le=4_194_304)
    max_ffprobe_frame_bytes: int = Field(default=8_388_608, ge=4096, le=67_108_864)
    stt_provider: Literal["faster_whisper", "mock"] = "faster_whisper"
    stt_model_size: str = Field(default="base", min_length=1, max_length=64)
    stt_device: Literal["cpu", "cuda"] = "cpu"
    stt_compute_type: str = Field(default="int8", min_length=1, max_length=32)
    stt_language: str | None = Field(default=None, min_length=2, max_length=16)
    stt_timeout_seconds: float = Field(default=120.0, gt=0.0, le=1800.0)
    stt_download_root: Path | None = None
    stt_local_files_only: bool = False
    s3_enabled: bool = False
    s3_endpoint_url: str | None = None
    s3_bucket_name: str = Field(default="incubrix-renders", min_length=3, max_length=63)
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_region: str = "us-east-1"
    s3_presigned_url_ttl_seconds: int = Field(default=3600, ge=60, le=604800)
    s3_public_url_base: str | None = None

    @property
    def effective_media_root(self) -> Path:
        """Return configured `media_root` or safe default under `storage_dir / 'media'`."""
        if self.media_root is not None:
            return self.media_root
        return self.storage_dir / "media"

    @model_validator(mode="after")
    def _validate_security_and_paths(self) -> APISettings:
        for origin in self.cors_origins:
            if not origin or not origin.strip():
                raise ValueError("cors_origins must not contain empty strings.")
            if origin == "*":
                if self.environment == "production":
                    raise ValueError(
                        "Wildcard CORS origin '*' is forbidden when environment='production'."
                    )
                continue
            if not origin.startswith(("http://", "https://")):
                raise ValueError(
                    f"CORS origin must start with 'http://' or 'https://', got {origin!r}."
                )

        if self.environment == "production" and self.allow_legacy_source_media_refs:
            raise ValueError(
                "allow_legacy_source_media_refs cannot be enabled when environment='production'."
            )

        if self.storage_dir.exists() and not self.storage_dir.is_dir():
            raise ValueError(f"storage_dir must be a directory, not a file: {self.storage_dir}.")
        if (
            self.media_root is not None
            and self.media_root.exists()
            and not self.media_root.is_dir()
        ):
            raise ValueError(f"media_root must be a directory, not a file: {self.media_root}.")
        return self
