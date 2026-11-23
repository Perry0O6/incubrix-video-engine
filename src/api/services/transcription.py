"""HTTP-independent transcription orchestration service (M8.1 Phase C).

Coordinates:
1. Registry-backed media resolution and SHA-256 verification (`MediaAssetRegistry`).
2. Pre-flight eligibility checks on project state (no audio, already transcribed,
   already edited -> fail fast before invoking STT).
3. Bounded 16 kHz mono WAV audio preparation (`AudioPreparer`).
4. Pluggable speech-to-text inference (`TranscriptionProvider`; never falls back to mock).
5. Independent exact rational timestamp conversion & token validation (`transcript.py`).
6. Transaction-safe atomic genesis transcript attachment
   (`ProjectTimelineService.attach_initial_transcript`).

Designed to be invoked synchronously in M8.1 (`execution_mode='sync'`) and directly by
M9 background workers without rewriting transcription logic.
"""

from __future__ import annotations

from api.config import APISettings
from api.media.audio import AudioPreparer
from api.media.providers.base import TranscriptionProvider
from api.media.registry import MediaAssetRegistry
from api.media.transcript import build_initial_transcript_version
from api.schemas import TranscribeMediaRequest, TranscriptResponse
from api.services.projects import ProjectTimelineService
from api.storage import ProjectStore
from shared.contracts import AppError, ErrorCode
from shared.ids import validate_id


class TranscriptionService:
    """Orchestrates end-to-end registry-backed transcription and transcript persistence."""

    def __init__(
        self,
        settings: APISettings,
        *,
        registry: MediaAssetRegistry,
        audio_preparer: AudioPreparer,
        provider: TranscriptionProvider,
        project_store: ProjectStore,
        project_service: ProjectTimelineService,
    ) -> None:
        self._settings = settings
        self._media_root = settings.effective_media_root.resolve()
        self._registry = registry
        self._audio_preparer = audio_preparer
        self._provider = provider
        self._project_store = project_store
        self._project_service = project_service

    def transcribe_project_media(
        self,
        project_id: str,
        request: TranscribeMediaRequest,
    ) -> TranscriptResponse:
        """Transcribe registered project media and atomically attach TranscriptVersion 1."""
        try:
            validate_id(project_id)
            validate_id(request.media_id)
        except ValueError as exc:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid identifier: {exc}",
                http_status=400,
                details={"reason": "invalid_identifier"},
            ) from exc

        if request.execution_mode == "async":
            raise AppError(
                ErrorCode.IMPOSSIBLE_OPERATION,
                "Asynchronous background transcription execution is deferred to M9 workflow "
                "orchestration; use execution_mode='sync' in M8.1.",
                http_status=501,
                retryable=False,
                details={"reason": "async_execution_deferred_to_m9"},
            )

        state = self._project_store.get(project_id)
        if state is None:
            raise AppError(
                ErrorCode.PROJECT_NOT_FOUND,
                f"Project '{project_id}' was not found.",
                http_status=404,
                details={"project_id": project_id},
            )

        # Pre-flight check: reject already-edited or already-transcribed projects before STT.
        self._project_service.verify_initial_transcript_eligible(
            state,
            expected_timeline_hash=request.expected_timeline_hash,
        )

        record = self._registry.get(request.media_id)
        if record is None:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Registered media '{request.media_id}' was not found.",
                http_status=404,
                details={"media_id": request.media_id, "reason": "media_not_found"},
            )
        if record.project_id != project_id or state.source.media_id != request.media_id:
            raise AppError(
                ErrorCode.VERSION_CONFLICT,
                f"Media '{request.media_id}' does not belong to project '{project_id}'.",
                http_status=409,
                details={
                    "project_id": project_id,
                    "media_id": request.media_id,
                    "reason": "media_project_mismatch",
                },
            )
        if record.status != "ready":
            raise AppError(
                ErrorCode.VERSION_CONFLICT,
                f"Media '{request.media_id}' is not ready for transcription "
                f"(status={record.status!r}).",
                http_status=409,
                details={
                    "media_id": request.media_id,
                    "status": record.status,
                    "reason": "media_not_ready",
                },
            )
        if not self._registry.verify_stored_files(record):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Stored media files for '{request.media_id}' failed SHA-256 verification.",
                http_status=500,
                details={"media_id": request.media_id, "reason": "stored_media_hash_mismatch"},
            )
        if not state.source.has_audio:
            raise AppError(
                ErrorCode.NO_AUDIO_STREAM,
                f"Source media '{request.media_id}' has no audio stream to transcribe.",
                http_status=400,
                details={"media_id": request.media_id, "reason": "no_audio_stream"},
            )

        # Resolves normalized CFR derivative when was_vfr=True, original when was_vfr=False.
        media_path, _norm_sha = self._registry.resolve_render_paths(record)

        with self._audio_preparer.prepare_for_transcription(
            media_path,
            source=state.source,
            media_root=self._media_root,
        ) as prepared:
            raw_result = self._provider.transcribe(
                prepared.wav_path,
                language=request.language,
                timeout_seconds=self._settings.stt_timeout_seconds,
            )

        transcript_v1 = build_initial_transcript_version(raw_result, state.source)

        updated_state = self._project_service.attach_initial_transcript(
            project_id,
            transcript_v1,
            expected_timeline_hash=request.expected_timeline_hash,
        )
        return TranscriptResponse(
            project_id=project_id,
            media_id=request.media_id,
            transcript_version=transcript_v1.version,
            timeline_hash=updated_state.timeline_hash,
            provider_name=raw_result.provider_name,
            provider_mode=raw_result.provider_mode,
            model_name=raw_result.model_name,
            language=raw_result.language,
            word_count=len(transcript_v1.words),
            transcript=transcript_v1,
        )
