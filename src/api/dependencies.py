"""FastAPI dependency injection container for M7/M8.0/M8.1 services and stores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import Request

from api.config import APISettings
from api.idempotency import FileBackedIdempotencyStore, IdempotencyStore
from api.media import (
    AudioPreparationConfig,
    AudioPreparer,
    DeterministicMockProvider,
    FasterWhisperConfig,
    FasterWhisperProvider,
    FileSystemMediaRegistry,
    MediaAssetRegistry,
    MediaInspectionConfig,
    MediaInspector,
    TranscriptionProvider,
    VFRNormalizer,
    VFRNormalizerConfig,
)
from api.services.media_intake import MediaIntakeService
from api.services.projects import ProjectTimelineService
from api.services.renders import RenderService
from api.services.transcription import TranscriptionService
from api.storage import (
    FileSystemProjectStore,
    FileSystemRenderStore,
    ProjectStore,
    RenderStore,
)
from api.storage_s3 import S3StorageService


@dataclass(frozen=True)
class APIContainer:
    """Application-scoped dependency container stored on `app.state.container`."""

    settings: APISettings
    project_store: ProjectStore
    render_store: RenderStore
    idempotency_store: IdempotencyStore
    project_service: ProjectTimelineService
    render_service: RenderService
    media_registry: MediaAssetRegistry
    media_inspector: MediaInspector
    media_normalizer: VFRNormalizer
    media_intake_service: MediaIntakeService
    audio_preparer: AudioPreparer
    transcription_provider: TranscriptionProvider
    transcription_service: TranscriptionService
    s3_storage: S3StorageService

    def close(self) -> None:
        """Release managed provider resources (such as the spawned STT worker)."""
        self.transcription_provider.close()


def _build_default_stt_provider(settings: APISettings) -> TranscriptionProvider:
    if settings.stt_provider == "mock":
        return DeterministicMockProvider(language=settings.stt_language or "en")
    return FasterWhisperProvider(FasterWhisperConfig.from_settings(settings))


def build_container(
    settings: APISettings,
    *,
    project_store: ProjectStore | None = None,
    render_store: RenderStore | None = None,
    idempotency_store: IdempotencyStore | None = None,
    media_registry: MediaAssetRegistry | None = None,
    media_inspector: MediaInspector | None = None,
    media_normalizer: VFRNormalizer | None = None,
    audio_preparer: AudioPreparer | None = None,
    transcription_provider: TranscriptionProvider | None = None,
    prompt_provider: Any | None = None,
    s3_storage: Any | None = None,
) -> APIContainer:
    """Construct the application dependency container from validated `APISettings`."""
    p_store = project_store or FileSystemProjectStore(settings.storage_dir)
    r_store = render_store or FileSystemRenderStore(settings.storage_dir)
    i_store = idempotency_store or FileBackedIdempotencyStore(
        settings.storage_dir, ttl_seconds=settings.idempotency_ttl_seconds
    )
    p_service = ProjectTimelineService(p_store, prompt_provider=prompt_provider)
    m_registry = media_registry or FileSystemMediaRegistry(settings.effective_media_root)
    m_inspector = media_inspector or MediaInspector(MediaInspectionConfig.from_settings(settings))
    m_normalizer = media_normalizer or VFRNormalizer(
        VFRNormalizerConfig.from_settings(settings), m_inspector
    )
    m_intake = MediaIntakeService(
        settings,
        registry=m_registry,
        inspector=m_inspector,
        normalizer=m_normalizer,
        project_store=p_store,
        project_service=p_service,
    )
    a_preparer = audio_preparer or AudioPreparer(
        AudioPreparationConfig.from_settings(settings), m_inspector
    )
    stt_provider = transcription_provider or _build_default_stt_provider(settings)
    t_service = TranscriptionService(
        settings,
        registry=m_registry,
        audio_preparer=a_preparer,
        provider=stt_provider,
        project_store=p_store,
        project_service=p_service,
    )
    s3_svc = s3_storage or S3StorageService(settings)
    return APIContainer(
        settings=settings,
        project_store=p_store,
        render_store=r_store,
        idempotency_store=i_store,
        project_service=p_service,
        render_service=RenderService(
            settings, p_store, r_store, media_registry=m_registry, s3_storage=s3_svc
        ),
        media_registry=m_registry,
        media_inspector=m_inspector,
        media_normalizer=m_normalizer,
        media_intake_service=m_intake,
        audio_preparer=a_preparer,
        transcription_provider=stt_provider,
        transcription_service=t_service,
        s3_storage=s3_svc,
    )


def get_container(request: Request) -> APIContainer:
    """FastAPI dependency returning the application's `APIContainer`."""
    container: APIContainer = request.app.state.container
    return container
