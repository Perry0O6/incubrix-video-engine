"""Path-free-API Media Asset Registry with deterministic staged-media recovery (Phase B).

Persistence & concurrency guarantees (single-host POSIX filesystem):
- `compute_deterministic_media_id(project_id, request_fingerprint)` derives a deterministic
  `med_<24-hex>` identifier so interrupted retries locate the exact prior staged record
  and promoted files without generating orphan UUIDs.
- All mutations run under per-project and per-media `fcntl.flock` locks + thread locks.
- Writes use M7.1's `_atomic_write_bytes()` (fsync + `os.replace` + `_fsync_dir`).
- Corrupt or duplicate-key registry JSON fails closed with `500 STORAGE_ERROR` without
  overwriting the corrupt file.
- Raw filesystem paths are never exposed in API response models.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field, ValidationError, model_validator

from api.storage import _atomic_write_bytes, _pairs_no_duplicates
from shared.canonical import canonical_json_bytes
from shared.contracts import (
    AppError,
    ErrorCode,
    SourceMedia,
)
from shared.contracts.immutability import StrictContractModel
from shared.contracts.models import ID_PATTERN, SHA256_PATTERN
from shared.ids import validate_id

MediaIntakeStatus = Literal["staged", "ready", "failed"]


def compute_deterministic_media_id(project_id: str, request_fingerprint: str) -> str:
    """Derive a deterministic `med_<24-hex>` ID from `(project_id, request_fingerprint)`."""
    validate_id(project_id)
    digest = hashlib.sha256(f"{project_id}\x00{request_fingerprint}".encode()).hexdigest()[:24]
    return f"med_{digest}"


class MediaAssetRecord(StrictContractModel):
    """Persisted media asset registry entry linking `media_id` to storage references."""

    media_id: str = Field(pattern=ID_PATTERN)
    project_id: str = Field(pattern=ID_PATTERN)
    request_fingerprint: str = Field(pattern=SHA256_PATTERN)
    status: MediaIntakeStatus
    original_relpath: str = Field(min_length=1)
    original_sha256: str = Field(pattern=SHA256_PATTERN)
    normalized_relpath: str | None = Field(default=None, min_length=1)
    normalized_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    was_vfr: bool
    source_media: SourceMedia
    created_at_utc: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_provenance_invariants(self) -> MediaAssetRecord:
        if self.source_media.media_id != self.media_id:
            raise ValueError("source_media.media_id must equal MediaAssetRecord.media_id.")
        if self.source_media.sha256 != self.original_sha256:
            raise ValueError("source_media.sha256 must equal original_sha256.")
        if self.source_media.was_vfr != self.was_vfr:
            raise ValueError("source_media.was_vfr must equal MediaAssetRecord.was_vfr.")
        if self.was_vfr:
            if self.normalized_relpath is None or self.normalized_sha256 is None:
                raise ValueError(
                    "VFR media record requires both normalized_relpath and normalized_sha256."
                )
        else:
            if self.normalized_relpath is not None or self.normalized_sha256 is not None:
                raise ValueError(
                    "CFR media record must not set normalized_relpath or normalized_sha256."
                )
        return self


class MediaAssetRegistry(Protocol):
    """Storage protocol for media asset provenance and staged/ready lifecycle."""

    @contextmanager
    def intake_lock(self, project_id: str) -> Iterator[None]: ...
    def get(self, media_id: str) -> MediaAssetRecord | None: ...
    def find_by_project(self, project_id: str) -> list[MediaAssetRecord]: ...
    def find_matching(
        self,
        *,
        project_id: str,
        request_fingerprint: str,
        media_id: str | None = None,
        status: MediaIntakeStatus | None = None,
    ) -> MediaAssetRecord | None: ...
    def save(self, record: MediaAssetRecord) -> None: ...
    def promote_to_ready(self, media_id: str) -> MediaAssetRecord: ...
    def mark_failed(self, media_id: str) -> MediaAssetRecord | None: ...
    def resolve_render_paths(self, record: MediaAssetRecord) -> tuple[Path, str | None]: ...
    def verify_stored_files(self, record: MediaAssetRecord) -> bool: ...


class FileSystemMediaRegistry:
    """Single-host atomic JSON media registry under `media_root / 'registry'`."""

    def __init__(self, media_root: Path) -> None:
        # Validate original media_root path before resolving to avoid hiding symlinks
        original_root = Path(media_root)
        if os.path.lexists(original_root):
            st = os.lstat(original_root)
            if stat.S_ISLNK(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media root must not be a symlink.",
                    http_status=500,
                    details={"reason": "media_storage_symlink_blocked"},
                )
            if not stat.S_ISDIR(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media root must be a directory.",
                    http_status=500,
                    details={"reason": "unsafe_media_storage_path"},
                )
        else:
            try:
                os.makedirs(str(original_root), mode=0o700, exist_ok=True)
            except OSError as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Failed to create media root: {exc.strerror}",
                    http_status=500,
                    details={"reason": "media_storage_root_creation_failed"},
                ) from exc
            st = os.lstat(original_root)
            if stat.S_ISLNK(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media root must not be a symlink.",
                    http_status=500,
                    details={"reason": "media_storage_symlink_blocked"},
                )
            if not stat.S_ISDIR(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Media root must be a directory.",
                    http_status=500,
                    details={"reason": "unsafe_media_storage_path"},
                )

        self._media_root = original_root.resolve()
        self._registry_dir = self._init_sub_dir("registry")
        self._locks_dir = self._init_sub_dir("locks")
        self._guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}

    def _init_sub_dir(self, name: str) -> Path:
        sub = self._media_root / name
        reason = "symlink_blocked" if name == "locks" else "media_storage_symlink_blocked"
        if os.path.lexists(sub):
            st = os.lstat(sub)
            if stat.S_ISLNK(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"{name.capitalize()} directory must not be a symlink.",
                    http_status=500,
                    details={"reason": reason},
                )
            if not stat.S_ISDIR(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"{name.capitalize()} directory is not a directory.",
                    http_status=500,
                    details={"reason": "unsafe_media_storage_path"},
                )
        else:
            try:
                os.mkdir(str(sub), 0o700)
            except FileExistsError:
                pass
            st = os.lstat(sub)
            if stat.S_ISLNK(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"{name.capitalize()} directory must not be a symlink.",
                    http_status=500,
                    details={"reason": reason},
                )
            if not stat.S_ISDIR(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"{name.capitalize()} directory is not a directory.",
                    http_status=500,
                    details={"reason": "unsafe_media_storage_path"},
                )

        try:
            sub.resolve().relative_to(self._media_root)
        except ValueError as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"{name.capitalize()} directory escapes media root.",
                http_status=500,
                details={"reason": "unsafe_media_storage_path"},
            ) from exc

        return sub

    def _safe_child_path(self, relpath: str, *, field_name: str) -> Path:
        """Validate and resolve relative reference strictly inside `media_root` without symlinks."""
        if not relpath or "\x00" in relpath or "\\" in relpath:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Invalid {field_name} reference.",
                http_status=500,
                details={"field": field_name, "reason": "invalid_asset_reference"},
            )
        rel = Path(relpath)
        if rel.is_absolute() or ".." in rel.parts:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"{field_name} must be a relative reference without path traversal.",
                http_status=500,
                details={"field": field_name, "reason": "path_traversal_blocked"},
            )
        current = self._media_root
        for part in rel.parts:
            if part in ("", "."):
                continue
            current = current / part
            try:
                current.resolve().relative_to(self._media_root)
            except ValueError as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"{field_name} resolves outside the configured media root.",
                    http_status=500,
                    details={"field": field_name, "reason": "path_traversal_blocked"},
                ) from exc
            if os.path.lexists(current):
                st = os.lstat(current)
                if stat.S_ISLNK(st.st_mode):
                    raise AppError(
                        ErrorCode.STORAGE_ERROR,
                        f"{field_name} component must not be a symlink.",
                        http_status=500,
                        details={"field": field_name, "reason": "media_storage_symlink_blocked"},
                    )
        return current

    def _record_path(self, media_id: str) -> Path:
        validate_id(media_id)
        if os.path.lexists(self._registry_dir) and stat.S_ISLNK(
            os.lstat(self._registry_dir).st_mode
        ):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Registry directory must not be a symlink.",
                http_status=500,
                details={"reason": "media_storage_symlink_blocked"},
            )
        candidate = self._registry_dir / f"{media_id}.json"
        try:
            candidate.resolve().relative_to(self._registry_dir.resolve())
        except ValueError as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Registry record path escapes registry directory.",
                http_status=500,
                details={"reason": "path_traversal_blocked"},
            ) from exc
        return candidate

    def _corrupt_error(self, media_id: str) -> AppError:
        return AppError(
            ErrorCode.STORAGE_ERROR,
            "Persisted media registry record is corrupt or unreadable.",
            http_status=500,
            details={"media_id": media_id, "reason": "corrupt_media_registry_record"},
        )

    def _load_strict(self, path: Path, media_id: str) -> MediaAssetRecord:
        if not os.path.lexists(path) or stat.S_ISLNK(os.lstat(path).st_mode):
            raise self._corrupt_error(media_id)
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), open_flags)
        except OSError as exc:
            raise self._corrupt_error(media_id) from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise self._corrupt_error(media_id)
            with os.fdopen(fd, "r", encoding="utf-8", closefd=False) as fh:
                raw_text = fh.read()
            parsed = json.loads(raw_text, object_pairs_hook=_pairs_no_duplicates)
            return MediaAssetRecord.model_validate(parsed)
        except (OSError, UnicodeDecodeError, ValueError, ValidationError) as exc:
            raise self._corrupt_error(media_id) from exc
        finally:
            os.close(fd)

    @contextmanager
    def intake_lock(self, project_id: str) -> Iterator[None]:
        validate_id(project_id)
        if os.path.lexists(self._locks_dir) and stat.S_ISLNK(os.lstat(self._locks_dir).st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Media locks directory must not be a symlink.",
                http_status=500,
                details={"reason": "symlink_blocked"},
            )
        with self._guard:
            tlock = self._thread_locks.setdefault(project_id, threading.Lock())
        lock_file = self._locks_dir / f".intake.{project_id}.lock"

        with tlock:
            if os.path.lexists(lock_file) and stat.S_ISLNK(os.lstat(lock_file).st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Intake lock file must not be a symlink.",
                    http_status=500,
                    details={"project_id": project_id, "reason": "symlink_blocked"},
                )
            open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(str(lock_file), open_flags, 0o600)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.EMLINK):
                    raise AppError(
                        ErrorCode.STORAGE_ERROR,
                        "Intake lock file is a symlink.",
                        http_status=500,
                        details={"project_id": project_id, "reason": "symlink_blocked"},
                    ) from exc
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Failed to open intake lock file: {exc.strerror}",
                    http_status=500,
                    details={"project_id": project_id, "reason": "lock_open_failed"},
                ) from exc
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise AppError(
                        ErrorCode.STORAGE_ERROR,
                        "Intake lock file is not a regular file.",
                        http_status=500,
                        details={"project_id": project_id, "reason": "unsafe_lock_file"},
                    )
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                finally:
                    os.close(fd)

    def get(self, media_id: str) -> MediaAssetRecord | None:
        path = self._record_path(media_id)
        if not os.path.lexists(path):
            return None
        return self._load_strict(path, media_id)

    def find_by_project(self, project_id: str) -> list[MediaAssetRecord]:
        validate_id(project_id)
        matches: list[MediaAssetRecord] = []
        for entry in sorted(self._registry_dir.glob("*.json")):
            if entry.name.startswith("."):
                continue
            mid = entry.stem
            rec = self._load_strict(entry, mid)
            if rec.project_id == project_id:
                matches.append(rec)
        return matches

    def find_matching(
        self,
        *,
        project_id: str,
        request_fingerprint: str,
        media_id: str | None = None,
        status: MediaIntakeStatus | None = None,
    ) -> MediaAssetRecord | None:
        validate_id(project_id)
        target_id = media_id or compute_deterministic_media_id(project_id, request_fingerprint)
        rec = self.get(target_id)
        if rec is None:
            return None
        if rec.project_id != project_id or rec.request_fingerprint != request_fingerprint:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Media registry record identity mismatch for deterministic media_id.",
                http_status=500,
                details={"media_id": target_id, "reason": "media_registry_identity_mismatch"},
            )
        if status is not None and rec.status != status:
            return None
        return rec

    def save(self, record: MediaAssetRecord) -> None:
        path = self._record_path(record.media_id)
        if os.path.lexists(path):
            existing = self._load_strict(path, record.media_id)
            # Enforce immutability of identity and provenance fields
            if (
                existing.media_id != record.media_id
                or existing.project_id != record.project_id
                or existing.request_fingerprint != record.request_fingerprint
                or existing.original_sha256 != record.original_sha256
                or existing.original_relpath != record.original_relpath
                or existing.was_vfr != record.was_vfr
                or existing.normalized_sha256 != record.normalized_sha256
                or existing.normalized_relpath != record.normalized_relpath
                or existing.source_media != record.source_media
            ):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Conflicting media registry record cannot overwrite existing record '{record.media_id}'.",
                    http_status=500,
                    details={"media_id": record.media_id, "reason": "conflicting_media_record"},
                )

            # Enforce state transitions:
            # staged -> ready: allowed
            # staged -> failed: allowed
            # staged -> staged: allowed idempotently
            # ready -> ready: allowed idempotently
            # failed -> failed: allowed idempotently
            # ready -> staged / failed: forbidden
            # failed -> ready / staged: forbidden
            if existing.status == "ready" and record.status != "ready":
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Forbidden media status transition from 'ready' to '{record.status}' for record '{record.media_id}'.",
                    http_status=500,
                    details={
                        "media_id": record.media_id,
                        "current_status": existing.status,
                        "target_status": record.status,
                        "reason": "invalid_media_status_transition",
                    },
                )
            if existing.status == "failed" and record.status != "failed":
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Forbidden media status transition from 'failed' to '{record.status}' for record '{record.media_id}'.",
                    http_status=500,
                    details={
                        "media_id": record.media_id,
                        "current_status": existing.status,
                        "target_status": record.status,
                        "reason": "invalid_media_status_transition",
                    },
                )

        _atomic_write_bytes(path, canonical_json_bytes(record))

    def promote_to_ready(self, media_id: str) -> MediaAssetRecord:
        existing = self.get(media_id)
        if existing is None:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Cannot promote missing media registry record '{media_id}'.",
                http_status=500,
                details={"media_id": media_id, "reason": "media_registry_missing"},
            )
        if existing.status == "failed":
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Cannot promote failed media registry record '{media_id}' to ready.",
                http_status=500,
                details={
                    "media_id": media_id,
                    "current_status": "failed",
                    "target_status": "ready",
                    "reason": "invalid_media_status_transition",
                },
            )
        if existing.status == "ready":
            return existing
        promoted = existing.model_copy(update={"status": "ready"})
        self.save(promoted)
        return promoted

    def mark_failed(self, media_id: str) -> MediaAssetRecord | None:
        existing = self.get(media_id)
        if existing is None:
            return None
        if existing.status == "ready":
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Cannot mark ready media registry record '{media_id}' as failed.",
                http_status=500,
                details={
                    "media_id": media_id,
                    "current_status": "ready",
                    "target_status": "failed",
                    "reason": "invalid_media_status_transition",
                },
            )
        if existing.status == "failed":
            return existing
        failed = existing.model_copy(update={"status": "failed"})
        self.save(failed)
        return failed

    def resolve_render_paths(self, record: MediaAssetRecord) -> tuple[Path, str | None]:
        """Verify render-readiness and return `(render_video_path, normalized_source_sha256)`.

        Enforces:
        - Record status must be 'ready' (rejects 'staged' and 'failed').
        - Original file exists, is a regular non-symlink file, and matches `original_sha256`.
        - For VFR records, normalized derivative exists, is regular non-symlink, and matches `normalized_sha256`.
        - Never returns paths before verification completes.
        """
        if record.status != "ready":
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Media asset '{record.media_id}' is not in 'ready' status (status='{record.status}').",
                http_status=500,
                details={
                    "media_id": record.media_id,
                    "status": record.status,
                    "reason": "media_asset_not_ready",
                },
            )

        orig_path = self._safe_child_path(record.original_relpath, field_name="original_relpath")
        orig_sha = self._verify_file_descriptor(orig_path, record.media_id, "original")
        if orig_sha != record.original_sha256:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"Original media file for '{record.media_id}' SHA-256 mismatch.",
                http_status=500,
                details={
                    "media_id": record.media_id,
                    "reason": "media_sha256_mismatch",
                    "expected_sha256": record.original_sha256,
                    "actual_sha256": orig_sha,
                },
            )

        if record.was_vfr:
            if record.normalized_relpath is None or record.normalized_sha256 is None:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"VFR media asset '{record.media_id}' is missing normalized derivative metadata.",
                    http_status=500,
                    details={"media_id": record.media_id, "reason": "missing_normalized_metadata"},
                )
            norm_path = self._safe_child_path(
                record.normalized_relpath, field_name="normalized_relpath"
            )
            norm_sha = self._verify_file_descriptor(norm_path, record.media_id, "normalized")
            if norm_sha != record.normalized_sha256:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Normalized media file for '{record.media_id}' SHA-256 mismatch.",
                    http_status=500,
                    details={
                        "media_id": record.media_id,
                        "reason": "media_sha256_mismatch",
                        "expected_sha256": record.normalized_sha256,
                        "actual_sha256": norm_sha,
                    },
                )
            return norm_path, record.normalized_sha256

        return orig_path, None

    def _verify_file_descriptor(self, path: Path, media_id: str, label: str) -> str:
        """Open with O_NOFOLLOW, verify regular file via fstat, and return SHA-256."""
        if not os.path.lexists(path) or stat.S_ISLNK(os.lstat(path).st_mode):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"{label.capitalize()} media file for '{media_id}' is missing or a symlink.",
                http_status=500,
                details={"media_id": media_id, "reason": "media_file_unreadable"},
            )
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(path), open_flags)
        except OSError as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                f"{label.capitalize()} media file for '{media_id}' cannot be opened safely.",
                http_status=500,
                details={"media_id": media_id, "reason": "media_file_unreadable"},
            ) from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"{label.capitalize()} media file for '{media_id}' is not a regular file.",
                    http_status=500,
                    details={"media_id": media_id, "reason": "unsafe_media_file"},
                )
            digest = hashlib.sha256()
            with os.fdopen(fd, "rb", closefd=False) as fh:
                while chunk := fh.read(65_536):
                    digest.update(chunk)
            return digest.hexdigest()
        finally:
            os.close(fd)

    def verify_stored_files(self, record: MediaAssetRecord) -> bool:
        """Verify that stored original (and normalized if VFR) files exist and match SHA-256."""
        try:
            orig_path = self._safe_child_path(
                record.original_relpath, field_name="original_relpath"
            )
            orig_sha = self._verify_file_descriptor(orig_path, record.media_id, "original")
            if orig_sha != record.original_sha256:
                return False
            if record.was_vfr:
                if record.normalized_relpath is None or record.normalized_sha256 is None:
                    return False
                norm_path = self._safe_child_path(
                    record.normalized_relpath, field_name="normalized_relpath"
                )
                norm_sha = self._verify_file_descriptor(norm_path, record.media_id, "normalized")
                if norm_sha != record.normalized_sha256:
                    return False
            return True
        except (AppError, OSError):
            return False
