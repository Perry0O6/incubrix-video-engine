"""Explicit persistence interfaces and safe local filesystem store for M7 development/testing.

Note on durability:
`FileSystemProjectStore` and `FileSystemRenderStore` use atomic same-directory `os.replace()`
writes and advisory `fcntl.flock` locks on local disk. They are safe for single-host
development and automated testing, and are NOT a distributed multi-node database.
Production deployments should plug in a durable database/object-store implementation
satisfying the `ProjectStore` and `RenderStore` protocols.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from api.schemas import AnalysisSnapshotResponse
from renderer.manifest import VerifiedRenderManifest, write_verified_manifest
from shared.canonical import canonical_json_bytes
from shared.contracts import (
    AppError,
    ErrorCode,
    JobStatusResponse,
    TimelineState,
)
from shared.ids import validate_id, validate_sha256

_UNSUPPORTED_FSYNC_ERRNOS = frozenset(
    err
    for err in (
        getattr(errno, "EINVAL", None),
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
    )
    if err is not None
)


def _fsync_dir(path: Path) -> None:
    """Directory fsync ensuring directory entry updates are durable."""
    open_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(path), open_flags)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_FSYNC_ERRNOS:
            return
        raise
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_FSYNC_ERRNOS:
            return
        raise
    finally:
        os.close(fd)


class PostReplacementError(OSError):
    """Raised when an error occurs after atomic replacement has committed the target file."""

    def __init__(
        self,
        message: str,
        *,
        target: Path,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.target = target
        self.cause = cause


def _pairs_no_duplicates(pairs: list[tuple[Any, Any]]) -> dict[Any, Any]:
    res: dict[Any, Any] = {}
    for k, v in pairs:
        if k in res:
            raise ValueError("Duplicate key detected in JSON object")
        res[k] = v
    return res


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    parent = target.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    staged = parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    committed = False
    try:
        fd = os.open(str(staged), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb", closefd=False) as fh:
                fh.write(payload)
                fh.flush()
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(staged, target)
        committed = True
    finally:
        if not committed and staged.exists():
            with suppress(OSError):
                staged.unlink()

    try:
        _fsync_dir(parent)
    except OSError as exc:
        raise PostReplacementError(
            f"Directory fsync failed after replacing '{target.name}'.",
            target=target,
            cause=exc,
        ) from exc


def resolve_safe_child_path(base_dir: Path, relative_ref: str, *, field_name: str) -> Path:
    """Resolve a user-supplied relative asset reference strictly inside `base_dir`."""
    if not relative_ref or "\x00" in relative_ref:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"Invalid {field_name} reference.",
            http_status=400,
            details={"field": field_name, "reason": "invalid_asset_reference"},
        )
    rel = Path(relative_ref)
    if rel.is_absolute() or ".." in rel.parts:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"{field_name} must be a relative reference without path traversal.",
            http_status=400,
            details={"field": field_name, "reason": "path_traversal_blocked"},
        )
    root = base_dir.resolve()
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            f"{field_name} resolves outside the configured media root.",
            http_status=400,
            details={"field": field_name, "reason": "path_traversal_blocked"},
        ) from exc
    return candidate


def validate_event_evidence_mapping(raw_data: Any, *, project_id: str) -> dict[str, str]:
    """Validate that raw data is a strict JSON object mapping valid event IDs to valid snapshot IDs."""
    if not isinstance(raw_data, dict):
        raise AppError(
            ErrorCode.STORAGE_ERROR,
            "Event evidence mapping is corrupt: root is not a dictionary.",
            http_status=500,
            details={"project_id": project_id, "reason": "corrupt_event_evidence_mapping"},
        )
    mapping: dict[str, str] = {}
    for idx, (k, v) in enumerate(raw_data.items()):
        if not isinstance(k, str) or not isinstance(v, str):
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Event evidence mapping is corrupt: keys and values must be strings.",
                http_status=500,
                details={
                    "project_id": project_id,
                    "reason": "corrupt_event_evidence_mapping",
                    "entry_index": min(idx, 10000),
                },
            )
        try:
            validate_id(k)
        except (TypeError, ValueError) as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Event evidence mapping is corrupt: invalid event identifier format.",
                http_status=500,
                details={
                    "project_id": project_id,
                    "reason": "corrupt_event_evidence_mapping",
                    "entry_index": min(idx, 10000),
                },
            ) from exc
        try:
            validate_id(v)
        except (TypeError, ValueError) as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Event evidence mapping is corrupt: invalid snapshot identifier format.",
                http_status=500,
                details={
                    "project_id": project_id,
                    "reason": "corrupt_event_evidence_mapping",
                    "entry_index": min(idx, 10000),
                },
            ) from exc
        mapping[k] = v
    return mapping


@dataclass(frozen=True)
class JobReservation:
    """Explicit reservation token held by the current caller."""

    project_id: str
    job_id: str
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    owner_thread_id: int = field(default_factory=threading.get_ident)


class ReservationState(str, Enum):
    CURRENT_RESERVATION = "current_reservation"
    OTHER_THREAD = "other_thread"
    OTHER_PROCESS = "other_process"
    INACTIVE = "inactive"


class ProjectStore(Protocol):
    """Persistence interface for canonical `TimelineState` project records."""

    def create(self, state: TimelineState) -> None: ...
    def get(self, project_id: str) -> TimelineState | None: ...
    def save(self, state: TimelineState) -> None: ...
    def save_project_edit(
        self,
        state: TimelineState,
        *,
        event_id: str | None = None,
        snapshot_id: str | None = None,
        already_locked: bool = False,
        prev_timeline_hash: str | None = None,
    ) -> None: ...
    @contextmanager
    def project_lock(self, project_id: str) -> Iterator[None]: ...
    def save_analysis_snapshot(self, snapshot: AnalysisSnapshotResponse) -> None: ...
    def get_analysis_snapshot(
        self, project_id: str, snapshot_id: str
    ) -> AnalysisSnapshotResponse | None: ...
    def list_analysis_snapshots(self, project_id: str) -> list[AnalysisSnapshotResponse]: ...
    def save_event_evidence(
        self,
        project_id: str,
        event_id: str,
        snapshot_id: str,
        *,
        already_locked: bool = False,
    ) -> None: ...
    def get_event_evidence(self, project_id: str, event_id: str) -> str | None: ...
    def get_all_event_evidence(self, project_id: str) -> dict[str, str]: ...


class RenderStore(Protocol):
    """Persistence interface for render job statuses and verified M6 manifests."""

    def save_job(self, job: JobStatusResponse) -> None: ...
    def get_job(self, project_id: str, job_id: str) -> JobStatusResponse | None: ...
    def find_job(self, job_id: str) -> JobStatusResponse | None: ...
    def save_manifest(
        self, project_id: str, job_id: str, manifest: VerifiedRenderManifest
    ) -> Path: ...
    def get_manifest(self, project_id: str, job_id: str) -> VerifiedRenderManifest | None: ...
    def manifest_path(self, project_id: str, job_id: str) -> Path: ...
    def render_output_path(self, project_id: str, job_id: str) -> Path: ...
    @contextmanager
    def job_reservation(self, project_id: str, job_id: str) -> Iterator[JobReservation]: ...
    def is_job_active(
        self,
        project_id: str,
        job_id: str,
        *,
        current_reservation: JobReservation | None = None,
    ) -> bool: ...
    def reservation_state(
        self,
        project_id: str,
        job_id: str,
        *,
        current_reservation: JobReservation | None = None,
    ) -> ReservationState: ...


class FileSystemProjectStore:
    """Single-host atomic JSON project store backed by `storage_dir / 'projects'`."""

    def __init__(self, storage_dir: Path) -> None:
        self._base_dir = storage_dir.resolve() / "projects"
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}
        self._local = threading.local()

    def _held_locks(self) -> set[str]:
        held = getattr(self._local, "held_projects", None)
        if held is None:
            held = set()
            self._local.held_projects = held
        return held

    def _safe_project_dir(self, project_id: str) -> Path:
        validate_id(project_id)
        candidate = (self._base_dir / project_id).resolve()
        candidate.relative_to(self._base_dir)
        return candidate

    def _state_path(self, project_id: str) -> Path:
        return self._safe_project_dir(project_id) / "timeline.json"

    def _journal_path(self, project_id: str) -> Path:
        return self._safe_project_dir(project_id) / ".journal.json"

    def _event_evidence_path(self, project_id: str) -> Path:
        return self._safe_project_dir(project_id) / "event_evidence.json"

    def _analysis_dir(self, project_id: str) -> Path:
        pdir = self._safe_project_dir(project_id)
        adir = (pdir / "analysis").resolve()
        adir.mkdir(parents=True, exist_ok=True)
        return adir

    def _load_and_validate_evidence_file(self, project_id: str, epath: Path) -> dict[str, str]:
        try:
            raw = json.loads(
                epath.read_text(encoding="utf-8"),
                object_pairs_hook=_pairs_no_duplicates,
            )
        except Exception as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Failed to read event evidence mapping.",
                http_status=500,
                details={"project_id": project_id, "reason": "corrupt_event_evidence_mapping"},
            ) from exc
        return validate_event_evidence_mapping(raw, project_id=project_id)

    def _recover_pending_journal(self, project_id: str) -> None:
        jpath = self._journal_path(project_id)
        if not jpath.is_file():
            return
        try:
            raw = json.loads(
                jpath.read_text(encoding="utf-8"),
                object_pairs_hook=_pairs_no_duplicates,
            )
            if not isinstance(raw, dict):
                raise TypeError("Journal root must be a dict")
            target_hash = raw.get("target_timeline_hash")
            if not isinstance(target_hash, str):
                raise TypeError("target_timeline_hash must be a str")
            if not target_hash:
                raise ValueError("target_timeline_hash must be a non-empty str")
            validate_sha256(target_hash)
            prev_hash = raw.get("prev_timeline_hash")
            if prev_hash is not None:
                if not isinstance(prev_hash, str) or not prev_hash:
                    raise ValueError("prev_timeline_hash must be a non-empty str")
                validate_sha256(prev_hash)
            event_id = raw.get("event_id")
            snapshot_id = raw.get("snapshot_id")
            if (event_id is None) != (snapshot_id is None):
                raise ValueError("event_id and snapshot_id must both be present or both None")
            if event_id is not None:
                validate_id(event_id)
            if snapshot_id is not None:
                validate_id(snapshot_id)
        except Exception as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Transaction journal file is corrupt or unreadable.",
                http_status=500,
                details={"project_id": project_id, "reason": "corrupt_journal_file"},
            ) from exc

        state_path = self._state_path(project_id)
        curr_hash: str | None = None
        if state_path.is_file():
            try:
                curr_state = TimelineState.model_validate_json(state_path.read_bytes())
                curr_hash = curr_state.timeline_hash
            except Exception as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to read timeline state during journal recovery.",
                    http_status=500,
                    details={"project_id": project_id, "reason": "corrupt_timeline_state"},
                ) from exc

        if curr_hash == target_hash:
            # Step 2 committed before crash. Roll forward.
            if event_id is not None and snapshot_id is not None:
                self._save_event_evidence_locked(project_id, event_id, snapshot_id)
            try:
                jpath.unlink()
                _fsync_dir(jpath.parent)
            except OSError as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to remove transaction journal after roll forward.",
                    http_status=500,
                    details={"project_id": project_id, "reason": "journal_cleanup_failed"},
                ) from exc
        elif prev_hash is not None:
            if curr_hash == prev_hash:
                # Step 2 did not commit before crash (state matches prev). Roll back.
                try:
                    jpath.unlink()
                    _fsync_dir(jpath.parent)
                except OSError as exc:
                    raise AppError(
                        ErrorCode.STORAGE_ERROR,
                        "Failed to remove transaction journal during rollback.",
                        http_status=500,
                        details={"project_id": project_id, "reason": "journal_cleanup_failed"},
                    ) from exc
            else:
                # Matches neither target nor prev: state mismatch! Keep journal and fail closed.
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Transaction journal state mismatch.",
                    http_status=500,
                    details={"project_id": project_id, "reason": "journal_state_mismatch"},
                )
        else:
            # Legacy journal without prev_timeline_hash: rollback.
            try:
                jpath.unlink()
                _fsync_dir(jpath.parent)
            except OSError as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to remove transaction journal during rollback.",
                    http_status=500,
                    details={"project_id": project_id, "reason": "journal_cleanup_failed"},
                ) from exc

    def _recover_if_journal_present(self, project_id: str) -> None:
        try:
            validate_id(project_id)
            jpath = self._journal_path(project_id)
        except (TypeError, ValueError, AppError):
            return
        if jpath.is_file():
            held = self._held_locks()
            if project_id in held:
                self._recover_pending_journal(project_id)
            else:
                with self.project_lock(project_id):
                    pass

    @contextmanager
    def project_lock(self, project_id: str) -> Iterator[None]:
        pdir = self._safe_project_dir(project_id)
        pdir.mkdir(parents=True, exist_ok=True)
        held = self._held_locks()
        if project_id in held:
            # Re-entrant: do NOT acquire another threading lock or flock.
            yield
            return

        with self._locks_guard:
            tlock = self._thread_locks.setdefault(project_id, threading.Lock())
        lock_file = pdir / ".project.lock"
        with tlock:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                held.add(project_id)
                try:
                    self._recover_pending_journal(project_id)
                    yield
                finally:
                    held.discard(project_id)
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)

    def create(self, state: TimelineState) -> None:
        path = self._state_path(state.project_id)
        if path.exists():
            raise AppError(
                ErrorCode.VERSION_CONFLICT,
                f"Project '{state.project_id}' already exists.",
                http_status=409,
                details={"project_id": state.project_id, "reason": "project_already_exists"},
            )
        _atomic_write_bytes(path, canonical_json_bytes(state))

    def get(self, project_id: str) -> TimelineState | None:
        validate_id(project_id)
        self._recover_if_journal_present(project_id)
        path = self._state_path(project_id)
        if not path.is_file():
            return None
        return TimelineState.model_validate_json(path.read_bytes())

    def _save_project_edit_locked(
        self,
        state: TimelineState,
        *,
        event_id: str | None = None,
        snapshot_id: str | None = None,
        prev_timeline_hash: str | None = None,
    ) -> None:
        validate_id(state.project_id)
        if (event_id is None) != (snapshot_id is None):
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                "Both event_id and snapshot_id must be provided together or both None.",
                http_status=400,
                details={"project_id": state.project_id, "reason": "mismatched_evidence_params"},
            )
        if event_id is not None and snapshot_id is not None:
            validate_id(event_id)
            validate_id(snapshot_id)

            # C1 PREFLIGHT: Load and validate existing mapping BEFORE any file write
            epath = self._event_evidence_path(state.project_id)
            existing_mapping: dict[str, str] = {}
            if epath.is_file():
                existing_mapping = self._load_and_validate_evidence_file(state.project_id, epath)

            prev_hash = prev_timeline_hash
            state_path = self._state_path(state.project_id)
            if prev_hash is None and state_path.is_file():
                with suppress(ValueError, OSError):
                    prev_state = TimelineState.model_validate_json(state_path.read_bytes())
                    prev_hash = prev_state.timeline_hash

            jpath = self._journal_path(state.project_id)
            journal_data: dict[str, Any] = {
                "version": 1,
                "project_id": state.project_id,
                "event_id": event_id,
                "snapshot_id": snapshot_id,
                "target_timeline_hash": state.timeline_hash,
            }
            if prev_hash is not None:
                journal_data["prev_timeline_hash"] = prev_hash
            journal_payload = canonical_json_bytes(journal_data)

            # Step 1: Write journal intent
            try:
                _atomic_write_bytes(jpath, journal_payload)
            except OSError as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to write transaction journal.",
                    http_status=500,
                    details={"project_id": state.project_id, "reason": "journal_write_failed"},
                ) from exc

            # Step 2: Write timeline state
            try:
                _atomic_write_bytes(state_path, canonical_json_bytes(state))
            except PostReplacementError as exc:
                # Replacement has already occurred! Do not delete the transaction journal.
                # Propagate the storage error. On the next recovery, the journal will be
                # inspected: target_timeline_hash matches, so recovery will roll forward
                # and complete the evidence mapping.
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Timeline state replaced but directory fsync failed.",
                    http_status=500,
                    details={
                        "project_id": state.project_id,
                        "reason": "post_replacement_durability_failure",
                    },
                ) from exc
            except Exception as exc:
                # Timeline write failed BEFORE replacement; abort and clean up journal
                try:
                    jpath.unlink()
                    _fsync_dir(jpath.parent)
                except OSError as cleanup_exc:
                    raise AppError(
                        ErrorCode.STORAGE_ERROR,
                        "Failed to remove transaction journal after write failure.",
                        http_status=500,
                        details={
                            "project_id": state.project_id,
                            "reason": "journal_cleanup_failed",
                        },
                    ) from cleanup_exc
                if isinstance(exc, AppError):
                    raise
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to write timeline state.",
                    http_status=500,
                    details={
                        "project_id": state.project_id,
                        "reason": "timeline_write_failed",
                    },
                ) from exc

            # Step 3: Write event evidence mapping using preflighted map
            self._save_event_evidence_locked(
                state.project_id,
                event_id,
                snapshot_id,
                existing_mapping=existing_mapping,
            )

            # Step 4: Remove journal intent
            try:
                jpath.unlink()
                _fsync_dir(jpath.parent)
            except OSError as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to remove transaction journal.",
                    http_status=500,
                    details={"project_id": state.project_id, "reason": "journal_cleanup_failed"},
                ) from exc
        else:
            try:
                _atomic_write_bytes(self._state_path(state.project_id), canonical_json_bytes(state))
            except OSError as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to write timeline state.",
                    http_status=500,
                    details={"project_id": state.project_id, "reason": "timeline_write_failed"},
                ) from exc

    def save_project_edit(
        self,
        state: TimelineState,
        *,
        event_id: str | None = None,
        snapshot_id: str | None = None,
        already_locked: bool = False,
        prev_timeline_hash: str | None = None,
    ) -> None:
        if already_locked:
            if state.project_id not in self._held_locks():
                raise RuntimeError(
                    f"Thread does not hold project_lock for project '{state.project_id}'"
                )
            self._save_project_edit_locked(
                state,
                event_id=event_id,
                snapshot_id=snapshot_id,
                prev_timeline_hash=prev_timeline_hash,
            )
        else:
            with self.project_lock(state.project_id):
                self._save_project_edit_locked(
                    state,
                    event_id=event_id,
                    snapshot_id=snapshot_id,
                    prev_timeline_hash=prev_timeline_hash,
                )

    def save(self, state: TimelineState) -> None:
        self.save_project_edit(state)

    def save_analysis_snapshot(self, snapshot: AnalysisSnapshotResponse) -> None:
        validate_id(snapshot.snapshot_id)
        validate_id(snapshot.project_id)
        pdir = self._safe_project_dir(snapshot.project_id)
        if not (pdir / "timeline.json").is_file():
            raise AppError(
                ErrorCode.PROJECT_NOT_FOUND,
                f"Project '{snapshot.project_id}' was not found.",
                http_status=404,
                details={"project_id": snapshot.project_id},
            )
        adir = self._analysis_dir(snapshot.project_id)
        spath = adir / f"{snapshot.snapshot_id}.json"
        with self.project_lock(snapshot.project_id):
            if spath.is_file():
                try:
                    existing = AnalysisSnapshotResponse.model_validate_json(spath.read_bytes())
                except Exception as exc:
                    raise AppError(
                        ErrorCode.STORAGE_ERROR,
                        "Failed to read existing analysis snapshot.",
                        http_status=500,
                        details={
                            "snapshot_id": snapshot.snapshot_id,
                            "reason": "corrupt_evidence_file",
                        },
                    ) from exc
                if existing.evidence_hash != snapshot.evidence_hash:
                    raise AppError(
                        ErrorCode.VERSION_CONFLICT,
                        f"Analysis snapshot '{snapshot.snapshot_id}' already exists with different evidence content.",
                        http_status=409,
                        details={
                            "snapshot_id": snapshot.snapshot_id,
                            "reason": "analysis_snapshot_conflict",
                            "existing_hash": existing.evidence_hash,
                            "attempted_hash": snapshot.evidence_hash,
                        },
                    )
                return
            _atomic_write_bytes(spath, canonical_json_bytes(snapshot))

    def get_analysis_snapshot(
        self, project_id: str, snapshot_id: str
    ) -> AnalysisSnapshotResponse | None:
        validate_id(project_id)
        validate_id(snapshot_id)
        spath = self._safe_project_dir(project_id) / "analysis" / f"{snapshot_id}.json"
        if not spath.is_file():
            return None
        try:
            return AnalysisSnapshotResponse.model_validate_json(spath.read_bytes())
        except Exception as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Analysis evidence snapshot file is corrupt or unreadable.",
                http_status=500,
                details={"snapshot_id": snapshot_id, "reason": "corrupt_evidence_file"},
            ) from exc

    def list_analysis_snapshots(self, project_id: str) -> list[AnalysisSnapshotResponse]:
        validate_id(project_id)
        pdir = self._safe_project_dir(project_id)
        if not (pdir / "timeline.json").is_file():
            raise AppError(
                ErrorCode.PROJECT_NOT_FOUND,
                f"Project '{project_id}' was not found.",
                http_status=404,
                details={"project_id": project_id},
            )
        adir = pdir / "analysis"
        if not adir.is_dir():
            return []
        snapshots: list[AnalysisSnapshotResponse] = []
        for p in sorted(adir.glob("*.json")):
            try:
                snapshots.append(AnalysisSnapshotResponse.model_validate_json(p.read_bytes()))
            except Exception as exc:
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    f"Corrupt snapshot file '{p.name}'.",
                    http_status=500,
                    details={"file": p.name, "reason": "corrupt_evidence_file"},
                ) from exc
        return snapshots

    def _save_event_evidence_locked(
        self,
        project_id: str,
        event_id: str,
        snapshot_id: str,
        *,
        existing_mapping: dict[str, str] | None = None,
    ) -> None:
        validate_id(project_id)
        validate_id(event_id)
        validate_id(snapshot_id)
        epath = self._event_evidence_path(project_id)
        if existing_mapping is not None:
            mapping = dict(existing_mapping)
        else:
            mapping = {}
            if epath.is_file():
                mapping = self._load_and_validate_evidence_file(project_id, epath)
        mapping[event_id] = snapshot_id
        try:
            _atomic_write_bytes(
                epath, json.dumps(mapping, sort_keys=True, indent=2).encode("utf-8")
            )
        except OSError as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Failed to write event evidence mapping.",
                http_status=500,
                details={"project_id": project_id, "reason": "evidence_write_failed"},
            ) from exc

    def save_event_evidence(
        self,
        project_id: str,
        event_id: str,
        snapshot_id: str,
        *,
        already_locked: bool = False,
    ) -> None:
        if already_locked:
            if project_id not in self._held_locks():
                raise RuntimeError(f"Thread does not hold project_lock for project '{project_id}'")
            self._save_event_evidence_locked(project_id, event_id, snapshot_id)
        else:
            with self.project_lock(project_id):
                self._save_event_evidence_locked(project_id, event_id, snapshot_id)

    def get_event_evidence(self, project_id: str, event_id: str) -> str | None:
        validate_id(event_id)
        mapping = self.get_all_event_evidence(project_id)
        return mapping.get(event_id)

    def get_all_event_evidence(self, project_id: str) -> dict[str, str]:
        validate_id(project_id)
        self._recover_if_journal_present(project_id)
        epath = self._event_evidence_path(project_id)
        if not epath.is_file():
            return {}
        return self._load_and_validate_evidence_file(project_id, epath)


class FileSystemRenderStore:
    """Single-host atomic JSON render-job and verified-manifest store."""

    def __init__(self, storage_dir: Path) -> None:
        self._base_dir = storage_dir.resolve() / "renders"
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._thread_locks: dict[tuple[str, str], threading.Lock] = {}
        self._reservation_owners: dict[tuple[str, str], JobReservation] = {}

    def _job_dir(self, project_id: str, job_id: str) -> Path:
        validate_id(project_id)
        validate_id(job_id)
        candidate = (self._base_dir / project_id / job_id).resolve()
        candidate.relative_to(self._base_dir)
        return candidate

    def _lock_path(self, project_id: str, job_id: str) -> Path:
        jdir = self._job_dir(project_id, job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        return jdir / ".job.lock"

    def reservation_state(
        self,
        project_id: str,
        job_id: str,
        *,
        current_reservation: JobReservation | None = None,
    ) -> ReservationState:
        """Distinguish reservation state among CURRENT_RESERVATION, OTHER_THREAD, OTHER_PROCESS, INACTIVE."""
        with self._locks_guard:
            active_owner = self._reservation_owners.get((project_id, job_id))

        if active_owner is not None:
            if current_reservation is not None:
                if active_owner == current_reservation:
                    return ReservationState.CURRENT_RESERVATION
                return ReservationState.OTHER_THREAD
            if active_owner.owner_thread_id == threading.get_ident():
                return ReservationState.CURRENT_RESERVATION
            return ReservationState.OTHER_THREAD

        try:
            lpath = self._job_dir(project_id, job_id) / ".job.lock"
        except (ValueError, AppError):
            return ReservationState.INACTIVE

        open_flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(lpath), open_flags, 0o600)
        except FileNotFoundError:
            return ReservationState.INACTIVE
        except OSError as exc:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                "Failed to inspect render reservation lock state.",
                http_status=500,
                retryable=True,
                details={"job_id": job_id, "reason": "lock_inspection_failed"},
            ) from exc

        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                return ReservationState.INACTIVE
            except (BlockingIOError, OSError) as exc:
                if isinstance(exc, BlockingIOError) or getattr(exc, "errno", None) in (
                    errno.EWOULDBLOCK,
                    errno.EAGAIN,
                ):
                    return ReservationState.OTHER_PROCESS
                raise AppError(
                    ErrorCode.STORAGE_ERROR,
                    "Failed to probe render reservation lock state.",
                    http_status=500,
                    retryable=True,
                    details={"job_id": job_id, "reason": "lock_probe_failed"},
                ) from exc
        finally:
            os.close(fd)

    def is_job_active(
        self,
        project_id: str,
        job_id: str,
        *,
        current_reservation: JobReservation | None = None,
    ) -> bool:
        """Return True if an external active process or another thread holds the reservation."""
        state = self.reservation_state(project_id, job_id, current_reservation=current_reservation)
        return state in (ReservationState.OTHER_THREAD, ReservationState.OTHER_PROCESS)

    @contextmanager
    def job_reservation(self, project_id: str, job_id: str) -> Iterator[JobReservation]:
        """Atomic cross-process and cross-thread reservation for (project_id, job_id)."""
        with self._locks_guard:
            tlock = self._thread_locks.setdefault((project_id, job_id), threading.Lock())

        if not tlock.acquire(blocking=False):
            raise AppError(
                ErrorCode.VERSION_CONFLICT,
                f"Render job '{job_id}' is currently running or locked.",
                http_status=409,
                retryable=True,
                details={"job_id": job_id, "reason": "job_in_progress"},
            )

        reservation = JobReservation(
            project_id=project_id,
            job_id=job_id,
            owner_thread_id=threading.get_ident(),
        )
        fd: int | None = None
        flocked = False
        try:
            with self._locks_guard:
                self._reservation_owners[(project_id, job_id)] = reservation

            lpath = self._lock_path(project_id, job_id)
            open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(lpath), open_flags, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                flocked = True
            except (BlockingIOError, OSError) as exc:
                raise AppError(
                    ErrorCode.VERSION_CONFLICT,
                    f"Render job '{job_id}' is currently running or locked by another process.",
                    http_status=409,
                    retryable=True,
                    details={"job_id": job_id, "reason": "job_in_progress"},
                ) from exc
            yield reservation
        finally:
            try:
                if flocked and fd is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
            finally:
                try:
                    if fd is not None:
                        os.close(fd)
                finally:
                    with self._locks_guard:
                        self._reservation_owners.pop((project_id, job_id), None)
                    tlock.release()

    def render_output_path(self, project_id: str, job_id: str) -> Path:
        jdir = self._job_dir(project_id, job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        return jdir / "output.mp4"

    def save_job(self, job: JobStatusResponse) -> None:
        jdir = self._job_dir(job.project_id, job.job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        path = jdir / "job.json"
        _atomic_write_bytes(path, canonical_json_bytes(job))

    def get_job(self, project_id: str, job_id: str) -> JobStatusResponse | None:
        path = self._job_dir(project_id, job_id) / "job.json"
        if not path.is_file():
            return None
        return JobStatusResponse.model_validate_json(path.read_bytes())

    def find_job(self, job_id: str) -> JobStatusResponse | None:
        validate_id(job_id)
        if not self._base_dir.is_dir():
            return None
        for pdir in self._base_dir.iterdir():
            if pdir.is_dir():
                job_file = pdir / job_id / "job.json"
                if job_file.is_file():
                    with suppress(OSError, ValueError):
                        return JobStatusResponse.model_validate_json(job_file.read_bytes())
        return None

    def save_manifest(self, project_id: str, job_id: str, manifest: VerifiedRenderManifest) -> Path:
        jdir = self._job_dir(project_id, job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        mpath = jdir / "manifest.json"
        wr = write_verified_manifest(
            manifest,
            mpath,
            video_output_path=jdir / "output.mp4",
        )
        if not wr.ok or wr.manifest_path is None:
            raise AppError(
                ErrorCode.STORAGE_ERROR,
                wr.error.message if wr.error else "Failed to persist verified manifest.",
                http_status=500,
                details={"reason": "manifest_persist_failed"},
            )
        return wr.manifest_path

    def get_manifest(self, project_id: str, job_id: str) -> VerifiedRenderManifest | None:
        path = self._job_dir(project_id, job_id) / "manifest.json"
        if not path.is_file():
            return None
        return VerifiedRenderManifest.model_validate_json(path.read_bytes())

    def manifest_path(self, project_id: str, job_id: str) -> Path:
        return self._job_dir(project_id, job_id) / "manifest.json"
