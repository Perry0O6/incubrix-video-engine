"""Cross-process scoped idempotency handling with fail-closed persistence.

Cross-process reservation & stale-recovery design:
- `FileBackedIdempotencyStore` uses a kernel-managed exclusive advisory lock
  (`fcntl.flock(fd, LOCK_EX | LOCK_NB)`) on a per-slot lock file `.<slot>.lock` that is
  **held open for the entire duration of the protected operation** (`begin()` -> `complete()`
  or `abort()`).
- Because each `os.open()` creates an independent open file description on Linux/POSIX,
  `flock(LOCK_EX | LOCK_NB)` mutually excludes BOTH concurrent threads within one worker
  AND concurrent Uvicorn worker processes targeting the same `storage_dir`.
- Stale-reservation recovery after worker crash (`SIGKILL`, crash, power loss):
  - While a worker is alive, the OS kernel holds the `flock`, so a live slow operation is
    **never** falsely treated as expired.
  - The instant a worker terminates (even via `SIGKILL`), the OS kernel automatically closes
    its file descriptors and releases the `flock`, allowing the next request to safely
    acquire the slot without PID-reuse races or heuristic timeouts.
- Fail-closed corrupt record policy:
  - Any existing `<slot>.json` that contains malformed JSON, non-object payload, missing/
    invalid `fingerprint`, `status_code`, `body`, or `expires_at` raises HTTP 500
    `ErrorCode.STORAGE_ERROR` (`corrupt_idempotency_record`) without executing the operation,
    without overwriting the corrupt file, and without exposing filesystem paths or contents.
- Filesystem assumptions & limitations:
  - Requires a local POSIX filesystem with working `fcntl.flock` and atomic same-directory
    `os.replace()` (e.g., ext4/xfs/WSL2 local disk). It is a single-host development/test
    store and is NOT safe across distributed multi-node deployments or NFS mounts lacking
    working `flock` semantics.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from shared.canonical import canonical_sha256
from shared.contracts import AppError, ErrorCode

_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


def validate_idempotency_key(raw_key: str | None, *, required: bool) -> str | None:
    """Validate the `Idempotency-Key` header format and presence."""
    if raw_key is None:
        if required:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                "Missing required 'Idempotency-Key' header.",
                http_status=400,
                details={"header": "Idempotency-Key", "reason": "missing_idempotency_key"},
            )
        return None
    stripped = raw_key.strip()
    if not stripped or stripped != raw_key or not _IDEMPOTENCY_KEY_RE.match(stripped):
        raise AppError(
            ErrorCode.INVALID_REQUEST,
            "Malformed 'Idempotency-Key' header; must match ^[A-Za-z0-9._:-]{1,128}$.",
            http_status=400,
            details={"header": "Idempotency-Key", "reason": "malformed_idempotency_key"},
        )
    return stripped


@dataclass(frozen=True)
class IdempotencyOutcome:
    """Result of executing a mutating operation under idempotency protection."""

    status_code: int
    body: dict[str, Any]
    replayed: bool


@dataclass(frozen=True)
class _Reservation:
    state: Literal["ACQUIRED", "REPLAY"]
    status_code: int | None = None
    body: dict[str, Any] | None = None


class IdempotencyStore(Protocol):
    """Storage interface for scoped idempotency reservations and replayed responses."""

    def begin(self, scope: str, key: str, fingerprint: str) -> _Reservation: ...
    def complete(
        self, scope: str, key: str, fingerprint: str, status_code: int, body: dict[str, Any]
    ) -> None: ...
    def abort(self, scope: str, key: str) -> None: ...


def _corrupt_record_error() -> AppError:
    return AppError(
        ErrorCode.STORAGE_ERROR,
        "Persisted idempotency record is corrupt or unreadable.",
        http_status=500,
        retryable=False,
        details={"reason": "corrupt_idempotency_record"},
    )


def _validate_persisted_record(data: object) -> dict[str, Any]:
    """Validate required fields and types of a persisted idempotency record (fail closed)."""
    if not isinstance(data, dict):
        raise _corrupt_record_error()

    fingerprint = data.get("fingerprint")
    if not isinstance(fingerprint, str) or not _SHA256_RE.match(fingerprint):
        raise _corrupt_record_error()

    status_code = data.get("status_code")
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        raise _corrupt_record_error()
    if status_code < 200 or status_code >= 300:
        raise _corrupt_record_error()

    body = data.get("body")
    if not isinstance(body, dict):
        raise _corrupt_record_error()

    expires_at = data.get("expires_at")
    if (
        isinstance(expires_at, bool)
        or not isinstance(expires_at, (int, float))
        or not math.isfinite(float(expires_at))
        or float(expires_at) <= 0.0
    ):
        raise _corrupt_record_error()

    return data


class FileBackedIdempotencyStore:
    """Single-host cross-process file-backed idempotency store with held `flock` reservations."""

    def __init__(self, storage_dir: Path, *, ttl_seconds: int = 86_400) -> None:
        self._dir = storage_dir.resolve() / "idempotency"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._ttl_seconds = ttl_seconds
        self._guard = threading.Lock()
        self._held_fds: dict[str, int] = {}

    def _slot_id(self, scope: str, key: str) -> str:
        return hashlib.sha256(f"{scope}\x00{key}".encode()).hexdigest()

    def _record_path(self, slot_id: str) -> Path:
        return self._dir / f"{slot_id}.json"

    def _lock_path(self, slot_id: str) -> Path:
        return self._dir / f".{slot_id}.lock"

    def _read_existing_strict(self, path: Path) -> dict[str, Any] | None:
        """Read and strictly validate a persisted record; fail closed on any corruption."""
        if not path.exists():
            return None
        if not path.is_file() or path.is_symlink():
            raise _corrupt_record_error()
        try:
            raw_text = path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _corrupt_record_error() from exc

        validated = _validate_persisted_record(parsed)
        if time.time() > float(validated["expires_at"]):
            try:
                path.unlink()
            except OSError:
                pass
            return None
        return validated

    def _release_fd(self, fd: int) -> None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def begin(self, scope: str, key: str, fingerprint: str) -> _Reservation:
        slot = self._slot_id(scope, key)
        rec_path = self._record_path(slot)
        lock_path = self._lock_path(slot)

        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AppError(
                    ErrorCode.IDEMPOTENCY_CONFLICT,
                    "A request with this Idempotency-Key is currently in progress.",
                    http_status=409,
                    retryable=True,
                    details={"reason": "idempotency_request_in_progress"},
                ) from exc

            existing = self._read_existing_strict(rec_path)
            if existing is not None:
                if existing["fingerprint"] != fingerprint:
                    raise AppError(
                        ErrorCode.IDEMPOTENCY_CONFLICT,
                        "Idempotency-Key was already used with a different request payload.",
                        http_status=409,
                        retryable=False,
                        details={"reason": "idempotency_payload_mismatch"},
                    )
                self._release_fd(fd)
                return _Reservation(
                    state="REPLAY",
                    status_code=int(existing["status_code"]),
                    body=dict(existing["body"]),
                )

            # Record diagnostic owner metadata into the held lock file and KEEP fd locked.
            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                meta = f'{{"pid":{os.getpid()},"started_at":{time.time():.6f}}}\n'.encode()
                os.write(fd, meta)
            except OSError:
                pass

            with self._guard:
                self._held_fds[slot] = fd
            return _Reservation(state="ACQUIRED")
        except BaseException:
            self._release_fd(fd)
            raise

    def complete(
        self, scope: str, key: str, fingerprint: str, status_code: int, body: dict[str, Any]
    ) -> None:
        slot = self._slot_id(scope, key)
        rec_path = self._record_path(slot)
        with self._guard:
            fd = self._held_fds.pop(slot, None)

        payload = json.dumps(
            {
                "fingerprint": fingerprint,
                "status_code": status_code,
                "body": body,
                "expires_at": time.time() + self._ttl_seconds,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

        try:
            staged = self._dir / f".{slot}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            committed = False
            try:
                sfd = os.open(str(staged), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                try:
                    with os.fdopen(sfd, "wb", closefd=False) as fh:
                        fh.write(payload)
                        fh.flush()
                    os.fsync(sfd)
                finally:
                    os.close(sfd)
                os.replace(staged, rec_path)
                committed = True
            finally:
                if not committed and staged.exists():
                    try:
                        staged.unlink()
                    except OSError:
                        pass
        finally:
            if fd is not None:
                self._release_fd(fd)

    def abort(self, scope: str, key: str) -> None:
        slot = self._slot_id(scope, key)
        with self._guard:
            fd = self._held_fds.pop(slot, None)
        if fd is not None:
            self._release_fd(fd)


def execute_idempotent(
    store: IdempotencyStore,
    *,
    scope: str,
    raw_key: str | None,
    required: bool,
    request_payload: object,
    operation: Callable[[], tuple[int, dict[str, Any]]],
) -> IdempotencyOutcome:
    """Run `operation` with scoped idempotency, replaying successes and never caching failures."""
    key = validate_idempotency_key(raw_key, required=required)
    if key is None:
        status_code, body = operation()
        return IdempotencyOutcome(status_code=status_code, body=body, replayed=False)

    fingerprint = canonical_sha256(request_payload)
    reservation = store.begin(scope, key, fingerprint)
    if reservation.state == "REPLAY":
        assert reservation.status_code is not None and reservation.body is not None
        return IdempotencyOutcome(
            status_code=reservation.status_code,
            body=reservation.body,
            replayed=True,
        )

    try:
        status_code, body = operation()
    except BaseException:
        store.abort(scope, key)
        raise

    if 200 <= status_code < 300:
        store.complete(scope, key, fingerprint, status_code, body)
    else:
        store.abort(scope, key)
    return IdempotencyOutcome(status_code=status_code, body=body, replayed=False)
