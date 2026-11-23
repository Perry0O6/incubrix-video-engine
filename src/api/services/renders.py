"""Domain integration service connecting API render endpoints to M5 renderer and M6 manifest."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any

from api.config import APISettings
from api.errors import error_detail_to_app_error
from api.media import FileSystemMediaRegistry, MediaAssetRegistry
from api.schemas import (
    RenderArtifactMetadataResponse,
    RenderSubmissionResponse,
    SubmitRenderRequest,
)
from api.storage import ProjectStore, RenderStore, resolve_safe_child_path
from renderer.engine import render_timeline
from renderer.manifest import VerifiedRenderManifest, build_verified_manifest
from renderer.models import RenderAssetMap, RenderConfig
from renderer.verify import verify_rendered_output
from shared.contracts import (
    AppError,
    ErrorCode,
    ErrorDetail,
    JobResultLinks,
    JobStatusResponse,
)
from shared.ids import validate_id


class RenderService:
    """Integrates `/api/v1/projects/{project_id}/renders` with real M5/M6 execution.

    Async background job execution is deferred to M9 workflow orchestration. In M7:
    - `execution_mode='async'` explicitly returns HTTP 501 (`async_execution_deferred_to_m9`)
      instead of faking a background worker or claiming completion.
    - `execution_mode='sync'` executes the real M5 `render_timeline()`, M5
      `verify_rendered_output()`, and M6 `build_verified_manifest()` pipeline.
    """

    def __init__(
        self,
        settings: APISettings,
        project_store: ProjectStore,
        render_store: RenderStore,
        media_registry: MediaAssetRegistry | None = None,
        s3_storage: Any | None = None,
    ) -> None:
        self._settings = settings
        self._projects = project_store
        self._renders = render_store
        self._media_registry = (
            media_registry
            if media_registry is not None
            else FileSystemMediaRegistry(settings.effective_media_root)
        )
        self._s3_storage = s3_storage

    def _validate_ids(self, project_id: str, job_id: str | None = None) -> None:
        try:
            validate_id(project_id)
            if job_id is not None:
                validate_id(job_id)
        except ValueError as exc:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid identifier: {exc}",
                http_status=400,
            ) from exc

    def _media_root(self) -> Path:
        if self._settings.media_root is not None:
            return self._settings.media_root
        return self._settings.effective_media_root

    def submit_render(
        self, project_id: str, request: SubmitRenderRequest
    ) -> RenderSubmissionResponse:
        self._validate_ids(project_id, request.job_id)
        state = self._projects.get(project_id)
        if state is None:
            raise AppError(
                ErrorCode.PROJECT_NOT_FOUND,
                f"Project '{project_id}' was not found.",
                http_status=404,
                details={"project_id": project_id},
            )

        if request.execution_mode == "async":
            raise AppError(
                ErrorCode.IMPOSSIBLE_OPERATION,
                "Asynchronous background render execution is deferred to M9 workflow "
                "orchestration; use execution_mode='sync' in M7.",
                http_status=501,
                retryable=False,
                details={"reason": "async_execution_deferred_to_m9"},
            )

        # ------------------------------------------------------------------
        # Registry-backed source resolution (M8.0 -> M5/M6 integration)
        # ------------------------------------------------------------------
        source_media_id = state.source.media_id
        record = self._media_registry.get(source_media_id)

        if record is not None:
            # 5. Verify record.project_id == project_id
            if record.project_id != project_id:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Media asset '{record.media_id}' belongs to project '{record.project_id}', not '{project_id}'.",
                    http_status=403,
                    details={
                        "media_id": record.media_id,
                        "project_id": project_id,
                        "record_project_id": record.project_id,
                        "reason": "project_id_mismatch",
                    },
                )
            # 6. Verify record.media_id == state.source.media_id
            if record.media_id != source_media_id:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Media asset ID '{record.media_id}' does not match timeline source ID '{source_media_id}'.",
                    http_status=400,
                    details={
                        "media_id": record.media_id,
                        "expected_media_id": source_media_id,
                        "reason": "media_id_mismatch",
                    },
                )
            # 7. Verify record.original_sha256 == state.source.sha256
            if record.original_sha256 != state.source.sha256:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Media asset '{record.media_id}' original SHA-256 does not match timeline source SHA-256.",
                    http_status=400,
                    details={
                        "media_id": record.media_id,
                        "reason": "original_sha256_mismatch",
                        "expected_sha256": state.source.sha256,
                        "actual_sha256": record.original_sha256,
                    },
                )
            # 8. Verify record.was_vfr == state.source.was_vfr
            if record.was_vfr != state.source.was_vfr:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Media asset '{record.media_id}' VFR status does not match timeline source VFR status.",
                    http_status=400,
                    details={
                        "media_id": record.media_id,
                        "reason": "was_vfr_mismatch",
                        "record_was_vfr": record.was_vfr,
                        "timeline_was_vfr": state.source.was_vfr,
                    },
                )
            # 9. Verify the registry's record.source_media exactly matches the project's state.source
            if record.source_media != state.source:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Media asset '{record.media_id}' source metadata does not match project timeline source.",
                    http_status=400,
                    details={"media_id": record.media_id, "reason": "source_media_mismatch"},
                )
            # 10. Require record.status == "ready"
            if record.status != "ready":
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    f"Media asset '{record.media_id}' is not ready for rendering (status='{record.status}').",
                    http_status=409 if record.status == "staged" else 400,
                    details={
                        "media_id": record.media_id,
                        "status": record.status,
                        "reason": f"media_asset_{record.status}",
                    },
                )
            # 11-13. Call resolve_render_paths(record)
            src_path, norm_sha256 = self._media_registry.resolve_render_paths(record)
        else:
            # Missing registry record
            if not self._settings.allow_legacy_source_media_refs:
                if request.source_media_ref is not None:
                    raise AppError(
                        ErrorCode.INVALID_REQUEST,
                        "Legacy source_media_ref rendering is disabled on this server; media assets must be registered via intake.",
                        http_status=400,
                        details={
                            "project_id": project_id,
                            "media_id": source_media_id,
                            "reason": "legacy_source_media_ref_disabled",
                        },
                    )
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Media asset '{source_media_id}' was not found in media registry.",
                    http_status=404,
                    details={
                        "project_id": project_id,
                        "media_id": source_media_id,
                        "reason": "media_asset_not_found",
                    },
                )
            if request.source_media_ref is None:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    "source_media_ref is required for unregistered legacy media.",
                    http_status=400,
                    details={"project_id": project_id, "reason": "missing_source_media_ref"},
                )
            media_root = self._media_root()
            src_path = resolve_safe_child_path(
                media_root, request.source_media_ref, field_name="source_media_ref"
            )
            norm_sha256 = request.normalized_source_sha256

        bgm_paths: dict[str, Path] = {}
        if request.bgm_asset_refs:
            media_root = self._media_root()
            for asset_id, rel_ref in request.bgm_asset_refs.items():
                try:
                    validate_id(asset_id)
                except ValueError as exc:
                    raise AppError(
                        ErrorCode.INVALID_REQUEST,
                        f"Invalid bgm asset_id '{asset_id}': {exc}",
                        http_status=400,
                    ) from exc
                bgm_paths[asset_id] = resolve_safe_child_path(
                    media_root, rel_ref, field_name=f"bgm_asset_refs[{asset_id}]"
                )

        job_id = request.job_id or f"job_{uuid.uuid4().hex[:16]}"
        with self._renders.job_reservation(project_id, job_id) as reservation:
            existing = self._renders.get_job(project_id, job_id)
            if existing is not None:
                if existing.status == "running" and not self._renders.is_job_active(
                    project_id, job_id, current_reservation=reservation
                ):
                    # Stale running job from prior crash: persist failed state so record reflects reality
                    crashed_job = JobStatusResponse(
                        job_id=job_id,
                        project_id=project_id,
                        job_type="render",
                        status="failed",
                        progress=0,
                        result=None,
                        error=ErrorDetail(
                            code=ErrorCode.INTERNAL_ERROR,
                            message="Prior render process terminated unexpectedly before completing.",
                            retryable=False,
                            details={"reason": "process_crashed"},
                        ),
                    )
                    self._renders.save_job(crashed_job)
                raise AppError(
                    ErrorCode.VERSION_CONFLICT,
                    f"Render job '{job_id}' already exists for project '{project_id}'.",
                    http_status=409,
                    details={"job_id": job_id, "reason": "job_already_exists"},
                )

            # Persist running job state before invoking FFmpeg
            running_job = JobStatusResponse(
                job_id=job_id,
                project_id=project_id,
                job_type="render",
                status="running",
                progress=0,
                result=None,
                error=None,
            )
            self._renders.save_job(running_job)

            assets = RenderAssetMap(
                source_video_path=src_path,
                bgm_asset_paths=bgm_paths,
                normalized_source_sha256=norm_sha256,
            )
            rc = request.render_config
            cfg = RenderConfig(
                video_codec=rc.video_codec,
                video_crf=rc.video_crf,
                video_preset=rc.video_preset,
                pixel_format=rc.pixel_format,
                audio_codec=rc.audio_codec,
                audio_bitrate=rc.audio_bitrate,
                audio_channels=rc.audio_channels,
                bleep_amplitude_db=rc.bleep_amplitude_db,
                loop_bgm=rc.loop_bgm,
                deterministic_metadata=rc.deterministic_metadata,
                ffmpeg_bin=self._settings.ffmpeg_bin,
                ffprobe_bin=self._settings.ffprobe_bin,
                timeout_seconds=self._settings.render_timeout_seconds,
            )

            output_path = self._renders.render_output_path(project_id, job_id)
            try:
                t0 = time.monotonic()
                render_res = render_timeline(state, assets, output_path, config=cfg)
                render_ms = int((time.monotonic() - t0) * 1000)

                if not render_res.ok or render_res.output_path is None:
                    err = render_res.error
                    assert err is not None
                    failed_job = JobStatusResponse(
                        job_id=job_id,
                        project_id=project_id,
                        job_type="render",
                        status="failed",
                        progress=0,
                        result=None,
                        error=err,
                    )
                    self._renders.save_job(failed_job)
                    raise error_detail_to_app_error(err)

                t1 = time.monotonic()
                ver = verify_rendered_output(render_res.output_path, state, config=cfg)
                verify_ms = int((time.monotonic() - t1) * 1000)

                if not ver.ok:
                    assert ver.error is not None
                    failed_job = JobStatusResponse(
                        job_id=job_id,
                        project_id=project_id,
                        job_type="render",
                        status="failed",
                        progress=0,
                        result=None,
                        error=ver.error,
                    )
                    self._renders.save_job(failed_job)
                    raise error_detail_to_app_error(ver.error)

                man_res = build_verified_manifest(
                    state,
                    assets,
                    render_res,
                    ver,
                    config=cfg,
                    job_id=job_id,
                    rights=request.rights,
                    seed=request.seed,
                    cost_estimate_usd=request.cost_estimate_usd,
                    timings_ms={
                        "render_ms": render_ms,
                        "verify_ms": verify_ms,
                        "total_ms": render_ms + verify_ms,
                    },
                )
                if not man_res.ok or man_res.manifest is None:
                    assert man_res.error is not None
                    failed_job = JobStatusResponse(
                        job_id=job_id,
                        project_id=project_id,
                        job_type="render",
                        status="failed",
                        progress=0,
                        result=None,
                        error=man_res.error,
                    )
                    self._renders.save_job(failed_job)
                    raise error_detail_to_app_error(man_res.error)

                self._renders.save_manifest(project_id, job_id, man_res.manifest)
                base_url = f"/api/v1/projects/{project_id}/renders/{job_id}"
                video_url = f"{base_url}/download"
                manifest_url = f"{base_url}/manifest"

                if self._s3_storage is not None and getattr(self._s3_storage, "enabled", False):
                    v_up = self._s3_storage.upload_render_artifact(
                        project_id, job_id, render_res.output_path, content_type="video/mp4"
                    )
                    if v_up:
                        video_url = v_up.download_url

                    m_path = self._renders.manifest_path(project_id, job_id)
                    m_up = self._s3_storage.upload_render_artifact(
                        project_id, job_id, m_path, content_type="application/json"
                    )
                    if m_up:
                        manifest_url = m_up.download_url

                succeeded_job = JobStatusResponse(
                    job_id=job_id,
                    project_id=project_id,
                    job_type="render",
                    status="succeeded",
                    progress=100,
                    result=JobResultLinks(
                        video_url=video_url,
                        timeline_url=f"/api/v1/projects/{project_id}/timeline",
                        manifest_url=manifest_url,
                    ),
                    error=None,
                )
                self._renders.save_job(succeeded_job)
                return RenderSubmissionResponse(
                    job=succeeded_job,
                    timeline_hash=state.timeline_hash,
                    render_spec_sha256=man_res.manifest.digests.render_spec_sha256,
                    output_sha256=man_res.manifest.digests.output_sha256,
                    warnings=list(man_res.manifest.base_manifest.warnings),
                )
            except Exception as exc:
                if not isinstance(exc, AppError):
                    failed_job = JobStatusResponse(
                        job_id=job_id,
                        project_id=project_id,
                        job_type="render",
                        status="failed",
                        progress=0,
                        result=None,
                        error=ErrorDetail(
                            code=ErrorCode.INTERNAL_ERROR,
                            message=f"Render execution failed: {exc}",
                            retryable=False,
                            details={"error_type": type(exc).__name__},
                        ),
                    )
                    self._renders.save_job(failed_job)
                raise

    def get_job(self, project_id: str, job_id: str) -> JobStatusResponse:
        self._validate_ids(project_id, job_id)
        job = self._renders.get_job(project_id, job_id)
        if job is None:
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                f"Render job '{job_id}' was not found for project '{project_id}'.",
                http_status=404,
                details={"project_id": project_id, "job_id": job_id},
            )
        if job.status == "running" and not self._renders.is_job_active(project_id, job_id):
            failed_job = JobStatusResponse(
                job_id=job_id,
                project_id=project_id,
                job_type="render",
                status="failed",
                progress=0,
                result=None,
                error=ErrorDetail(
                    code=ErrorCode.INTERNAL_ERROR,
                    message="Render process terminated unexpectedly before completing.",
                    retryable=False,
                    details={"reason": "process_crashed"},
                ),
            )
            self._renders.save_job(failed_job)
            return failed_job
        return job

    def get_job_by_id(self, job_id: str) -> JobStatusResponse:
        try:
            validate_id(job_id)
        except ValueError as exc:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid job_id '{job_id}': {exc}",
                http_status=400,
                details={"job_id": job_id, "reason": "invalid_id"},
            ) from exc

        job = self._renders.find_job(job_id)
        if job is None:
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                f"Job '{job_id}' was not found.",
                http_status=404,
                details={"job_id": job_id},
            )
        if job.status == "running" and not self._renders.is_job_active(job.project_id, job_id):
            failed_job = JobStatusResponse(
                job_id=job.job_id,
                project_id=job.project_id,
                job_type=job.job_type,
                status="failed",
                progress=0,
                result=None,
                error=ErrorDetail(
                    code=ErrorCode.INTERNAL_ERROR,
                    message="Render process terminated unexpectedly before completing.",
                    retryable=False,
                    details={"reason": "process_crashed"},
                ),
            )
            self._renders.save_job(failed_job)
            return failed_job
        return job

    def get_manifest(self, project_id: str, job_id: str) -> VerifiedRenderManifest:
        self._validate_ids(project_id, job_id)
        job = self.get_job(project_id, job_id)
        if job.status != "succeeded":
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                f"Verified manifest is unavailable because render job '{job_id}' has "
                f"status '{job.status}'.",
                http_status=404,
                details={"project_id": project_id, "job_id": job_id, "status": job.status},
            )
        manifest = self._renders.get_manifest(project_id, job_id)
        if manifest is None:
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                f"Manifest for render job '{job_id}' was not found.",
                http_status=404,
                details={"project_id": project_id, "job_id": job_id},
            )
        return manifest

    def get_artifact_metadata(self, project_id: str, job_id: str) -> RenderArtifactMetadataResponse:
        manifest = self.get_manifest(project_id, job_id)
        return RenderArtifactMetadataResponse(
            project_id=manifest.base_manifest.project_id,
            job_id=manifest.base_manifest.job_id,
            timeline_hash=manifest.base_manifest.timeline_hash,
            artifact=manifest.output_artifact,
            digests=manifest.digests,
        )

    def get_render_output_file(self, project_id: str, job_id: str) -> tuple[Path, str]:
        """Validate ownership, status, and path safety, returning (output_path, safe_filename)."""
        self._validate_ids(project_id, job_id)

        # 1. Verify project exists
        state = self._projects.get(project_id)
        if state is None:
            raise AppError(
                ErrorCode.PROJECT_NOT_FOUND,
                f"Project '{project_id}' was not found.",
                http_status=404,
                details={"project_id": project_id},
            )

        # 2. Verify job exists and belongs to this project
        job = self._renders.get_job(project_id, job_id)
        if job is None:
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                f"Render job '{job_id}' was not found for project '{project_id}'.",
                http_status=404,
                details={"project_id": project_id, "job_id": job_id},
            )

        if job.project_id != project_id:
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                f"Render job '{job_id}' does not belong to project '{project_id}'.",
                http_status=404,
                details={"project_id": project_id, "job_id": job_id},
            )

        # 3. Check job status
        if job.status in ("queued", "running"):
            if job.status == "running" and not self._renders.is_job_active(project_id, job_id):
                failed_job = JobStatusResponse(
                    job_id=job_id,
                    project_id=project_id,
                    job_type="render",
                    status="failed",
                    progress=0,
                    result=None,
                    error=ErrorDetail(
                        code=ErrorCode.INTERNAL_ERROR,
                        message="Render process terminated unexpectedly before completing.",
                        retryable=False,
                        details={"reason": "process_crashed"},
                    ),
                )
                self._renders.save_job(failed_job)
                raise AppError(
                    ErrorCode.RENDER_FAILED,
                    f"Render job '{job_id}' failed: process crashed unexpectedly.",
                    http_status=409,
                    details={"project_id": project_id, "job_id": job_id, "status": "failed"},
                )

            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Render output is not available yet because render job '{job_id}' is '{job.status}'.",
                http_status=409,
                retryable=True,
                details={"project_id": project_id, "job_id": job_id, "status": job.status},
            )

        if job.status == "failed":
            err_msg = job.error.message if job.error else "Unknown render failure."
            raise AppError(
                ErrorCode.RENDER_FAILED,
                f"Render output is unavailable because render job '{job_id}' failed: {err_msg}",
                http_status=409,
                retryable=False,
                details={"project_id": project_id, "job_id": job_id, "status": "failed"},
            )

        if job.status != "succeeded":
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Render output is unavailable for job '{job_id}' in state '{job.status}'.",
                http_status=409,
                details={"project_id": project_id, "job_id": job_id, "status": job.status},
            )

        # 4. Resolve and verify output file
        output_path = self._renders.render_output_path(project_id, job_id)

        # Defense-in-depth: containment check against base storage
        if hasattr(self._renders, "_base_dir"):
            base_dir = self._renders._base_dir.resolve()
            try:
                resolved = output_path.resolve()
                resolved.relative_to(base_dir)
            except ValueError as exc:
                raise AppError(
                    ErrorCode.INVALID_REQUEST,
                    "Access denied: Path traversal detected.",
                    http_status=400,
                    details={"reason": "path_traversal"},
                ) from exc

        if not output_path.is_file():
            raise AppError(
                ErrorCode.JOB_NOT_FOUND,
                f"Render output file for job '{job_id}' was not found on storage.",
                http_status=404,
                details={
                    "project_id": project_id,
                    "job_id": job_id,
                    "reason": "output_file_missing",
                },
            )

        safe_filename = re.sub(r"[^a-zA-Z0-9_.-]", "_", f"{project_id}_{job_id}.mp4")
        return output_path, safe_filename
