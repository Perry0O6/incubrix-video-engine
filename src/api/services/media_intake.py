"""HTTP-independent media intake orchestration with deterministic crash recovery (Phase C).

Coordinates:
1. Phase B bounded streaming upload & atomic promotion (`api.media.upload`)
2. Phase B deterministic media identity & locking (`api.media.registry`)
3. Bounded two-stage FFprobe inspection (`api.media.inspector`)
4. Deterministic VFR-to-CFR normalization & verification (`api.media.normalizer`)
5. M7.1 project genesis creation (`api.services.projects.ProjectTimelineService`)

Recovery guarantees (serialized inside `registry.intake_lock(project_id)`):
- State 1 (Pre-registry crash after file promotion): Reconciles deterministic target
  `originals/<media_id>.mp4` if its SHA-256 matches the staged upload without clobbering
  unrelated files.
- State 2 (Crash after `staged` record, before project creation): Verifies stored files,
  reuses staged record, creates project, promotes to `ready`.
- State 3 (Crash after project creation, before registry promotion): Verifies stored files
  and `project.source == record.source_media`, promotes to `ready`, recovers response.
- State 4 (Crash after `ready` promotion, before idempotency completion): Verifies stored
  files and project match, returns recovered response without creating duplicates.
- State 5 (Conflicting fingerprint / existing different project): Fails closed with
  `409 VERSION_CONFLICT` without mutating or clobbering existing media.
- State 6 (Concurrent retries): Serialized by `intake_lock(project_id)`.
"""

from __future__ import annotations

import hashlib
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from api.config import APISettings
from api.media.inspector import MediaInspectionResult, MediaInspector
from api.media.normalizer import (
    VFRNormalizer,
    compute_expected_audio_samples,
    max_allowed_audio_excess_samples,
)
from api.media.registry import (
    MediaAssetRecord,
    MediaAssetRegistry,
    compute_deterministic_media_id,
)
from api.media.upload import (
    AsyncChunkReader,
    StagedUpload,
    promote_temp_media_file,
    stream_upload_to_temp,
    stream_url_to_temp,
)
from api.schemas import CreateProjectRequest, MediaIntakeResponse, ProjectSummaryResponse
from api.services.projects import ProjectTimelineService
from api.storage import ProjectStore, resolve_safe_child_path
from renderer.probe import compute_file_sha256
from shared.canonical import canonical_json_bytes
from shared.contracts import AppError, ErrorCode, SourceMedia, TimePolicy
from shared.ids import validate_id


def compute_intake_request_fingerprint(
    *,
    project_id: str,
    file_sha256: str,
    size_bytes: int,
    time_policy: TimePolicy = "current",
) -> str:
    """Compute canonical SHA-256 fingerprint for a media intake request."""
    payload = {
        "project_id": project_id,
        "file_sha256": file_sha256,
        "size_bytes": size_bytes,
        "time_policy": time_policy,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_cfr_source_media(
    media_id: str,
    original_sha256: str,
    inspection: MediaInspectionResult,
) -> SourceMedia:
    """Build frozen Step 0 `SourceMedia` from verified CFR inspection output."""
    if inspection.audio is None:
        return SourceMedia(
            media_id=media_id,
            sha256=original_sha256,
            width=inspection.video.width,
            height=inspection.video.height,
            fps=inspection.nominal_fps,
            duration_frames=inspection.frame_count,
            sample_rate=48_000,
            duration_samples=0,
            has_audio=False,
            was_vfr=False,
        )

    expected_samples = compute_expected_audio_samples(
        inspection.frame_count,
        inspection.nominal_fps,
        inspection.audio.sample_rate,
    )
    probed_samples = inspection.audio.duration_samples_metadata
    excess = probed_samples - expected_samples
    if excess < 0:
        raise AppError(
            ErrorCode.INVALID_MEDIA_FORMAT,
            "CFR source audio duration is shorter than video frame grid.",
            http_status=400,
            details={
                "reason": "audio_duration_underrun",
                "probed_samples": probed_samples,
                "expected_samples": expected_samples,
            },
        )
    max_excess = max_allowed_audio_excess_samples(
        inspection.nominal_fps, inspection.audio.sample_rate
    )
    # Allow up to M5's 1-second container metadata excess bound for original CFR uploads
    if excess > max(max_excess, inspection.audio.sample_rate):
        raise AppError(
            ErrorCode.INVALID_MEDIA_FORMAT,
            "CFR source audio duration exceeds allowed container mismatch bound.",
            http_status=400,
            details={
                "reason": "audio_duration_excess",
                "probed_samples": probed_samples,
                "expected_samples": expected_samples,
            },
        )

    return SourceMedia(
        media_id=media_id,
        sha256=original_sha256,
        width=inspection.video.width,
        height=inspection.video.height,
        fps=inspection.nominal_fps,
        duration_frames=inspection.frame_count,
        sample_rate=inspection.audio.sample_rate,
        duration_samples=expected_samples,
        has_audio=True,
        was_vfr=False,
    )


def _build_vfr_source_media(
    media_id: str,
    original_sha256: str,
    norm_inspection: MediaInspectionResult,
    expected_audio_samples: int,
) -> SourceMedia:
    """Build frozen Step 0 `SourceMedia` for VFR input using normalized editing frame grid."""
    return SourceMedia(
        media_id=media_id,
        sha256=original_sha256,
        width=norm_inspection.video.width,
        height=norm_inspection.video.height,
        fps=norm_inspection.nominal_fps,
        duration_frames=norm_inspection.frame_count,
        sample_rate=(
            norm_inspection.audio.sample_rate if norm_inspection.audio is not None else 48_000
        ),
        duration_samples=expected_audio_samples if norm_inspection.has_audio else 0,
        has_audio=norm_inspection.has_audio,
        was_vfr=True,
    )


class MediaIntakeService:
    """Orchestrates media intake, inspection, normalization, registry, and project creation."""

    def __init__(
        self,
        settings: APISettings,
        *,
        registry: MediaAssetRegistry,
        inspector: MediaInspector,
        normalizer: VFRNormalizer,
        project_store: ProjectStore,
        project_service: ProjectTimelineService,
    ) -> None:
        self._settings = settings
        self._media_root = settings.effective_media_root.resolve()
        self._registry = registry
        self._inspector = inspector
        self._normalizer = normalizer
        self._project_store = project_store
        self._project_service = project_service

    async def stage_upload(self, upload: AsyncChunkReader) -> StagedUpload:
        """Stream an incoming upload to a bounded `0o600` temp file with incremental SHA-256."""
        return await stream_upload_to_temp(
            upload,
            self._media_root,
            max_upload_bytes=self._settings.max_upload_bytes,
            chunk_bytes=self._settings.upload_chunk_bytes,
        )

    async def stage_url(self, url: str) -> StagedUpload:
        """Stream a remote media URL to a bounded `0o600` temp file with incremental SHA-256 and SSRF checks."""
        return await stream_url_to_temp(
            url,
            self._media_root,
            max_upload_bytes=self._settings.max_upload_bytes,
            chunk_bytes=self._settings.upload_chunk_bytes,
        )

    def intake_staged_upload(
        self,
        *,
        project_id: str,
        staged: StagedUpload,
        request_fingerprint: str | None = None,
        time_policy: TimePolicy = "current",
    ) -> MediaIntakeResponse:
        """Execute recoverable media intake for a staged upload under `intake_lock(project_id)`."""
        try:
            validate_id(project_id)
        except ValueError as exc:
            with suppress(OSError):
                staged.temp_path.unlink()
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid project_id: {exc}",
                http_status=400,
                details={"reason": "invalid_project_id"},
            ) from exc

        fingerprint = request_fingerprint or compute_intake_request_fingerprint(
            project_id=project_id,
            file_sha256=staged.sha256,
            size_bytes=staged.size_bytes,
            time_policy=time_policy,
        )
        media_id = compute_deterministic_media_id(project_id, fingerprint)

        try:
            with self._registry.intake_lock(project_id):
                return self._intake_locked(
                    project_id=project_id,
                    media_id=media_id,
                    fingerprint=fingerprint,
                    staged=staged,
                    time_policy=time_policy,
                )
        finally:
            # Clean up incoming temp upload if it was not promoted (e.g., replay/error).
            if staged.temp_path.exists():
                with suppress(OSError):
                    staged.temp_path.unlink()

    def _intake_locked(
        self,
        *,
        project_id: str,
        media_id: str,
        fingerprint: str,
        staged: StagedUpload,
        time_policy: TimePolicy,
    ) -> MediaIntakeResponse:
        existing = self._registry.find_matching(
            project_id=project_id,
            request_fingerprint=fingerprint,
            media_id=media_id,
        )
        if existing is not None:
            return self._recover_existing_record(
                existing,
                project_id=project_id,
                time_policy=time_policy,
            )

        # Reject if project already has another media record or already exists independently.
        other_records = [
            rec for rec in self._registry.find_by_project(project_id) if rec.media_id != media_id
        ]
        if other_records or self._project_store.get(project_id) is not None:
            raise AppError(
                ErrorCode.VERSION_CONFLICT,
                f"Project '{project_id}' already exists with different media.",
                http_status=409,
                details={"project_id": project_id, "reason": "media_intake_conflict"},
            )

        original_relpath = f"originals/{media_id}.mp4"
        original_path = self._promote_or_reconcile_file(
            staged.temp_path,
            subdir="originals",
            server_filename=f"{media_id}.mp4",
            expected_sha256=staged.sha256,
        )

        inspection = self._inspector.inspect(original_path)
        normalized_relpath: str | None = None
        normalized_sha256: str | None = None

        if inspection.is_vfr:
            norm_res = self._normalizer.normalize(
                original_path,
                inspection,
                media_root=self._media_root,
            )
            normalized_relpath = f"normalized/{media_id}.mp4"
            normalized_sha256 = norm_res.normalized_sha256
            try:
                norm_dest = self._promote_or_reconcile_file(
                    norm_res.temp_path,
                    subdir="normalized",
                    server_filename=f"{media_id}.mp4",
                    expected_sha256=norm_res.normalized_sha256,
                )
            finally:
                if norm_res.temp_path.exists():
                    with suppress(OSError):
                        norm_res.temp_path.unlink()

            if compute_file_sha256(norm_dest) != normalized_sha256:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Stored normalized media SHA-256 verification failed after promotion.",
                    http_status=500,
                    details={"media_id": media_id, "reason": "normalized_hash_mismatch"},
                )
            source_media = _build_vfr_source_media(
                media_id,
                staged.sha256,
                norm_res.inspection,
                norm_res.expected_audio_samples,
            )
        else:
            source_media = _build_cfr_source_media(media_id, staged.sha256, inspection)

        staged_record = MediaAssetRecord(
            media_id=media_id,
            project_id=project_id,
            request_fingerprint=fingerprint,
            status="staged",
            original_relpath=original_relpath,
            original_sha256=staged.sha256,
            normalized_relpath=normalized_relpath,
            normalized_sha256=normalized_sha256,
            was_vfr=inspection.is_vfr,
            source_media=source_media,
            created_at_utc=_utc_now_iso(),
        )
        self._registry.save(staged_record)

        summary = self._project_service.create_project(
            CreateProjectRequest(
                project_id=project_id,
                source=source_media,
                time_policy=time_policy,
            )
        )
        ready_record = self._registry.promote_to_ready(media_id)
        return self._to_response(ready_record, summary, recovered=False)

    def _promote_or_reconcile_file(
        self,
        temp_path: Path,
        *,
        subdir: str,
        server_filename: str,
        expected_sha256: str,
    ) -> Path:
        """Promote temp file atomically with no-clobber protection and pre-registry recovery."""
        dest = resolve_safe_child_path(
            self._media_root, f"{subdir}/{server_filename}", field_name=subdir
        )
        if dest.exists():
            if dest.is_symlink() or not dest.is_file():
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Existing media destination is not a safe regular file.",
                    http_status=500,
                    details={"reason": "unsafe_media_destination"},
                )
            if compute_file_sha256(dest) == expected_sha256:
                return dest
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Destination media file already exists with different content.",
                http_status=500,
                details={"reason": "no_clobber_media_conflict"},
            )
        return promote_temp_media_file(
            temp_path,
            self._media_root,
            subdir=subdir,
            server_filename=server_filename,
            expected_sha256=expected_sha256,
        )

    def _recover_existing_record(
        self,
        record: MediaAssetRecord,
        *,
        project_id: str,
        time_policy: TimePolicy,
    ) -> MediaIntakeResponse:
        if record.status == "failed":
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Media intake record '{record.media_id}' is in failed state.",
                http_status=500,
                details={"media_id": record.media_id, "reason": "media_record_failed"},
            )

        if not self._registry.verify_stored_files(record):
            if record.status == "staged":
                self._registry.mark_failed(record.media_id)
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Stored media files for '{record.media_id}' failed integrity verification.",
                http_status=500,
                details={"media_id": record.media_id, "reason": "stored_media_hash_mismatch"},
            )

        existing_project = self._project_store.get(project_id)
        if record.status == "ready":
            if existing_project is None or existing_project.source != record.source_media:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Ready media record '{record.media_id}' is inconsistent with project store.",
                    http_status=500,
                    details={"media_id": record.media_id, "reason": "ready_project_mismatch"},
                )
            summary = self._project_service.get_project(project_id)
            return self._to_response(record, summary, recovered=True)

        # record.status == "staged"
        if existing_project is not None:
            if existing_project.source != record.source_media:
                raise AppError(
                    ErrorCode.VERSION_CONFLICT,
                    f"Existing project '{project_id}' source metadata conflicts with staged media.",
                    http_status=409,
                    details={"project_id": project_id, "reason": "staged_project_mismatch"},
                )
            ready = self._registry.promote_to_ready(record.media_id)
            summary = self._project_service.get_project(project_id)
            return self._to_response(ready, summary, recovered=True)

        summary = self._project_service.create_project(
            CreateProjectRequest(
                project_id=project_id,
                source=record.source_media,
                time_policy=time_policy,
            )
        )
        ready = self._registry.promote_to_ready(record.media_id)
        return self._to_response(ready, summary, recovered=True)

    @staticmethod
    def _to_response(
        record: MediaAssetRecord,
        summary: ProjectSummaryResponse,
        *,
        recovered: bool,
    ) -> MediaIntakeResponse:
        return MediaIntakeResponse(
            project=summary,
            media_id=record.media_id,
            original_sha256=record.original_sha256,
            normalized_source_sha256=record.normalized_sha256,
            was_vfr=record.was_vfr,
            status=record.status,
            recovered=recovered,
        )
