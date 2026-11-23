"""Unit and ASGI middleware tests for M8.0 Phase B (upload streaming & media registry)."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import multiprocessing
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from api.app import _RequestSizeLimitMiddleware
from api.config import APISettings
from api.media import (
    FileSystemMediaRegistry,
    MediaAssetRecord,
    compute_deterministic_media_id,
    promote_temp_media_file,
    stream_upload_to_temp,
)
from shared.contracts import AppError, ErrorCode, PositiveRational, SourceMedia


class _FakeUpload:
    """In-memory async chunk reader recording requested chunk sizes."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._offset = 0
        self.read_sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        if self._offset >= len(self._payload):
            return b""
        if size is None or size < 0:
            chunk = self._payload[self._offset :]
            self._offset = len(self._payload)
            return chunk
        chunk = self._payload[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


def _make_source_media(
    media_id: str,
    sha256: str,
    *,
    was_vfr: bool = False,
    duration_frames: int = 120,
) -> SourceMedia:
    return SourceMedia(
        media_id=media_id,
        sha256=sha256,
        width=128,
        height=64,
        fps=PositiveRational(num=30, den=1),
        duration_frames=duration_frames,
        sample_rate=48_000,
        duration_samples=duration_frames * 1600,
        has_audio=True,
        was_vfr=was_vfr,
    )


def _make_record(
    project_id: str,
    fingerprint: str,
    original_sha256: str,
    *,
    status: str = "staged",
    was_vfr: bool = False,
    normalized_sha256: str | None = None,
) -> MediaAssetRecord:
    media_id = compute_deterministic_media_id(project_id, fingerprint)
    return MediaAssetRecord(
        media_id=media_id,
        project_id=project_id,
        request_fingerprint=fingerprint,
        status=status,  # type: ignore[arg-type]
        original_relpath=f"originals/{media_id}.mp4",
        original_sha256=original_sha256,
        normalized_relpath=f"normalized/{media_id}.mp4" if was_vfr else None,
        normalized_sha256=normalized_sha256 if was_vfr else None,
        was_vfr=was_vfr,
        source_media=_make_source_media(media_id, original_sha256, was_vfr=was_vfr),
        created_at_utc="2026-01-01T00:00:00Z",
    )


# -------------------------------------------------------------------------
# Streaming Upload & Atomic Promotion
# -------------------------------------------------------------------------
def test_stream_upload_bounded_chunks_sha256_and_permissions(tmp_path: Path) -> None:
    payload = b"A" * 10_000 + b"B" * 5_555
    upload = _FakeUpload(payload)
    media_root = tmp_path / "media"

    staged = asyncio.run(
        stream_upload_to_temp(
            upload,
            media_root,
            max_upload_bytes=32_768,
            chunk_bytes=4096,
        )
    )

    assert staged.size_bytes == len(payload)
    assert staged.sha256 == hashlib.sha256(payload).hexdigest()
    assert staged.temp_path.is_file()
    assert staged.temp_path.read_bytes() == payload
    assert all(sz == 4096 for sz in upload.read_sizes)
    assert len(upload.read_sizes) >= 4
    mode = stat.S_IMODE(staged.temp_path.stat().st_mode)
    assert mode == 0o600


def test_stream_upload_rejects_empty_and_cleans_temp(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    with pytest.raises(AppError) as exc_info:
        asyncio.run(
            stream_upload_to_temp(
                _FakeUpload(b""),
                media_root,
                max_upload_bytes=4096,
                chunk_bytes=1024,
            )
        )
    assert exc_info.value.http_status == 400
    assert exc_info.value.detail.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert list((media_root / "tmp").glob("*")) == []


def test_stream_upload_rejects_oversize_early_and_cleans_temp(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    upload = _FakeUpload(b"X" * 20_000)
    with pytest.raises(AppError) as exc_info:
        asyncio.run(
            stream_upload_to_temp(
                upload,
                media_root,
                max_upload_bytes=5000,
                chunk_bytes=2048,
            )
        )
    assert exc_info.value.http_status == 413
    assert len(upload.read_sizes) == 3  # Stopped on 3rd chunk (6144 > 5000)
    assert exc_info.value.detail.code == ErrorCode.FILE_TOO_LARGE
    assert list((media_root / "tmp").glob("*")) == []


def test_promote_temp_media_file_and_traversal_symlink_guards(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    staged = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(b"video-bytes"),
            media_root,
            max_upload_bytes=4096,
            chunk_bytes=1024,
        )
    )

    for bad_name in ("", "../escape.mp4", "nested/file.mp4", "a\\b.mp4", ".."):
        with pytest.raises(AppError) as exc_info:
            promote_temp_media_file(
                staged.temp_path,
                media_root,
                subdir="originals",
                server_filename=bad_name,
            )
        assert exc_info.value.http_status == 400
        assert exc_info.value.detail.code == ErrorCode.INVALID_REQUEST

    originals_dir = media_root / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    symlink_dest = originals_dir / "med_sym.mp4"
    symlink_dest.symlink_to(outside)
    with pytest.raises(AppError) as sym_exc:
        promote_temp_media_file(
            staged.temp_path,
            media_root,
            subdir="originals",
            server_filename="med_sym.mp4",
        )
    assert sym_exc.value.http_status == 400
    assert sym_exc.value.detail.code == ErrorCode.INVALID_REQUEST

    dir_dest = originals_dir / "med_dir.mp4"
    dir_dest.mkdir()
    with pytest.raises(AppError) as dir_exc:
        promote_temp_media_file(
            staged.temp_path,
            media_root,
            subdir="originals",
            server_filename="med_dir.mp4",
        )
    assert dir_exc.value.http_status == 500
    assert dir_exc.value.detail.code == ErrorCode.STORAGE_ERROR
    assert dir_exc.value.detail.code == ErrorCode.STORAGE_ERROR

    promoted = promote_temp_media_file(
        staged.temp_path,
        media_root,
        subdir="originals",
        server_filename="med_clean_1.mp4",
    )
    assert promoted == originals_dir.resolve() / "med_clean_1.mp4"
    assert promoted.read_bytes() == b"video-bytes"
    assert not staged.temp_path.exists()


def test_atomic_no_clobber_promotion_concurrent_and_conflict(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    payload_a = b"content-alpha"
    payload_b = b"content-beta-conflicting"

    # Stage upload 1
    staged_1 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(payload_a),
            media_root,
            max_upload_bytes=4096,
            chunk_bytes=1024,
        )
    )
    # Promote to destination
    p1 = promote_temp_media_file(
        staged_1.temp_path,
        media_root,
        subdir="originals",
        server_filename="med_target.mp4",
        expected_sha256=staged_1.sha256,
    )
    assert p1.read_bytes() == payload_a
    assert not staged_1.temp_path.exists()

    # Stage upload 2 with IDENTICAL content (concurrent or duplicate retry)
    staged_2 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(payload_a),
            media_root,
            max_upload_bytes=4096,
            chunk_bytes=1024,
        )
    )
    # Promoting identical content reuses existing destination and cleans up temp
    p2 = promote_temp_media_file(
        staged_2.temp_path,
        media_root,
        subdir="originals",
        server_filename="med_target.mp4",
        expected_sha256=staged_2.sha256,
    )
    assert p2 == p1
    assert p2.read_bytes() == payload_a
    assert not staged_2.temp_path.exists()

    # Stage upload 3 with CONFLICTING content
    staged_3 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(payload_b),
            media_root,
            max_upload_bytes=4096,
            chunk_bytes=1024,
        )
    )
    with pytest.raises(AppError) as exc_info:
        promote_temp_media_file(
            staged_3.temp_path,
            media_root,
            subdir="originals",
            server_filename="med_target.mp4",
            expected_sha256=staged_3.sha256,
        )
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.code == ErrorCode.STORAGE_ERROR
    assert exc_info.value.detail.details.get("reason") == "conflicting_existing_media_content"
    # Destination must NOT be clobbered or deleted
    assert p1.read_bytes() == payload_a


def test_promote_temp_rejects_escaping_or_symlink_temp_source(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    tmp_dir = media_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Escaping temp file
    outside = tmp_path / "outside_temp.mp4"
    outside.write_bytes(b"outside")
    with pytest.raises(AppError) as esc_exc:
        promote_temp_media_file(
            outside,
            media_root,
            subdir="originals",
            server_filename="med_esc.mp4",
        )
    assert esc_exc.value.http_status == 500
    assert esc_exc.value.detail.code == ErrorCode.STORAGE_ERROR

    # 2. Symlink temp file inside tmp pointing outside
    sym_temp = tmp_dir / ".upload.sym.tmp"
    sym_temp.symlink_to(outside)
    with pytest.raises(AppError) as sym_exc:
        promote_temp_media_file(
            sym_temp,
            media_root,
            subdir="originals",
            server_filename="med_sym2.mp4",
        )
    assert sym_exc.value.http_status == 500
    assert sym_exc.value.detail.code == ErrorCode.STORAGE_ERROR
    assert sym_exc.value.detail.details.get("reason") == "unsafe_temp_file"


# -------------------------------------------------------------------------
# Correction A — Symlink-Safe Root Validation Tests
# -------------------------------------------------------------------------
def test_root_validation_symlink_rejected(tmp_path: Path) -> None:
    real_media = tmp_path / "real_media"
    real_media.mkdir()
    sym_media = tmp_path / "sym_media"
    sym_media.symlink_to(real_media)

    with pytest.raises(AppError) as exc_info:
        FileSystemMediaRegistry(sym_media)
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.details.get("reason") == "media_storage_symlink_blocked"

    with pytest.raises(AppError) as exc_upload:
        asyncio.run(
            stream_upload_to_temp(_FakeUpload(b"content"), sym_media, max_upload_bytes=1000)
        )
    assert exc_upload.value.http_status == 500
    assert exc_upload.value.detail.details.get("reason") == "media_storage_symlink_blocked"


def test_registry_dir_symlink_rejected(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    media_root.mkdir()
    outside = tmp_path / "outside_reg"
    outside.mkdir()
    (media_root / "registry").symlink_to(outside)

    with pytest.raises(AppError) as exc_info:
        FileSystemMediaRegistry(media_root)
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.details.get("reason") == "media_storage_symlink_blocked"


def test_locks_dir_symlink_rejected(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    media_root.mkdir()
    outside = tmp_path / "outside_locks"
    outside.mkdir()
    (media_root / "locks").symlink_to(outside)

    with pytest.raises(AppError) as exc_info:
        FileSystemMediaRegistry(media_root)
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.details.get("reason") == "symlink_blocked"


def test_temp_dir_symlink_rejected(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    media_root.mkdir()
    outside = tmp_path / "outside_tmp"
    outside.mkdir()
    (media_root / "tmp").symlink_to(outside)

    with pytest.raises(AppError) as exc_info:
        asyncio.run(
            stream_upload_to_temp(_FakeUpload(b"payload"), media_root, max_upload_bytes=1000)
        )
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.details.get("reason") == "media_storage_symlink_blocked"


def test_nonexistent_root_safely_created(tmp_path: Path) -> None:
    root = tmp_path / "deep" / "nonexistent" / "media"
    assert not root.exists()
    registry = FileSystemMediaRegistry(root)
    assert root.is_dir()
    assert (root / "registry").is_dir()
    assert (root / "locks").is_dir()
    assert registry._media_root == root.resolve()


def test_existing_regular_directory_accepted(tmp_path: Path) -> None:
    root = tmp_path / "valid_media"
    root.mkdir()
    registry = FileSystemMediaRegistry(root)
    assert registry._media_root == root.resolve()


def test_existing_regular_file_used_as_root_rejected(tmp_path: Path) -> None:
    file_root = tmp_path / "file_as_root"
    file_root.write_bytes(b"not a directory")

    with pytest.raises(AppError) as exc_info:
        FileSystemMediaRegistry(file_root)
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.details.get("reason") == "unsafe_media_storage_path"

    with pytest.raises(AppError) as exc_upload:
        asyncio.run(
            stream_upload_to_temp(_FakeUpload(b"payload"), file_root, max_upload_bytes=1000)
        )
    assert exc_upload.value.http_status == 500
    assert exc_upload.value.detail.details.get("reason") == "unsafe_media_storage_path"


def test_path_traversal_attempts_rejected(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)

    for bad in ("../escape", "a/../../escape", "/etc/passwd", ".."):
        with pytest.raises(AppError) as exc_info:
            registry._safe_child_path(bad, field_name="test_field")
        assert exc_info.value.http_status == 500
        assert exc_info.value.detail.details.get("reason") == "path_traversal_blocked"


# -------------------------------------------------------------------------
# Correction B — Durability and fsync Tests
# -------------------------------------------------------------------------
def test_promote_file_fsync_io_failure_propagates(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    payload = b"durable-content"
    staged = asyncio.run(
        stream_upload_to_temp(_FakeUpload(payload), media_root, max_upload_bytes=4096)
    )

    def _faulty_fsync(fd: int) -> None:
        raise OSError(errno.EIO, "Simulated disk I/O error during file fsync")

    with patch("os.fsync", side_effect=_faulty_fsync):
        with pytest.raises(OSError) as exc_info:
            promote_temp_media_file(
                staged.temp_path,
                media_root,
                subdir="originals",
                server_filename="med_fail_fsync.mp4",
                expected_sha256=staged.sha256,
            )
        assert exc_info.value.errno == errno.EIO

    # Temp file must NOT have been unlinked because durable promotion did NOT succeed
    assert staged.temp_path.exists()
    assert staged.temp_path.read_bytes() == payload


def test_promote_directory_fsync_io_failure_propagates(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    payload = b"durable-content-dir"
    staged = asyncio.run(
        stream_upload_to_temp(_FakeUpload(payload), media_root, max_upload_bytes=4096)
    )

    with patch(
        "api.media.upload._fsync_dir",
        side_effect=OSError(errno.EIO, "Simulated directory fsync failure"),
    ):
        with pytest.raises(OSError) as exc_info:
            promote_temp_media_file(
                staged.temp_path,
                media_root,
                subdir="originals",
                server_filename="med_fail_dir_fsync.mp4",
                expected_sha256=staged.sha256,
            )
        assert exc_info.value.errno == errno.EIO

    assert staged.temp_path.exists()


def test_promote_directory_fsync_unsupported_errors_tolerated(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    payload = b"tolerated-dir-fsync"
    staged = asyncio.run(
        stream_upload_to_temp(_FakeUpload(payload), media_root, max_upload_bytes=4096)
    )

    real_fsync = os.fsync

    def _fsync_dispatch(fd: int) -> None:
        # Check if fd is a directory
        try:
            mode = os.fstat(fd).st_mode
            if stat.S_ISDIR(mode):
                raise OSError(errno.ENOTSUP, "Operation not supported on directory")
        except OSError:
            pass
        real_fsync(fd)

    with patch("os.fsync", side_effect=_fsync_dispatch):
        promoted = promote_temp_media_file(
            staged.temp_path,
            media_root,
            subdir="originals",
            server_filename="med_tolerated.mp4",
            expected_sha256=staged.sha256,
        )
    assert promoted.is_file()
    assert promoted.read_bytes() == payload
    assert not staged.temp_path.exists()


def test_post_link_durability_failure_retry_reconciles(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    payload = b"retry-after-link-payload"
    staged = asyncio.run(
        stream_upload_to_temp(_FakeUpload(payload), media_root, max_upload_bytes=4096)
    )

    # 1. First attempt fails during destination file fsync
    first_call = True
    real_fsync = os.fsync

    def _fail_first_dest_fsync(fd: int) -> None:
        nonlocal first_call
        if first_call:
            first_call = False
            raise OSError(errno.EIO, "Interrupted I/O during first link fsync")
        real_fsync(fd)

    with patch("os.fsync", side_effect=_fail_first_dest_fsync):
        with pytest.raises(OSError) as exc_info:
            promote_temp_media_file(
                staged.temp_path,
                media_root,
                subdir="originals",
                server_filename="med_reconciled.mp4",
                expected_sha256=staged.sha256,
            )
        assert exc_info.value.errno == errno.EIO

    # File was linked on disk, but operation failed durability, temp preserved
    dest_path = media_root / "originals" / "med_reconciled.mp4"
    assert dest_path.is_file()
    assert staged.temp_path.is_file()

    # 2. Retry succeeds, detects existing destination, validates hash, flushes durability, cleans temp
    promoted = promote_temp_media_file(
        staged.temp_path,
        media_root,
        subdir="originals",
        server_filename="med_reconciled.mp4",
        expected_sha256=staged.sha256,
    )
    assert promoted == dest_path.resolve()
    assert promoted.read_bytes() == payload
    assert not staged.temp_path.exists()


# -------------------------------------------------------------------------
# Deterministic Media ID & FileSystemMediaRegistry
# -------------------------------------------------------------------------
def test_deterministic_media_id_stability_and_uniqueness() -> None:
    fp1 = hashlib.sha256(b"req-1").hexdigest()
    fp2 = hashlib.sha256(b"req-2").hexdigest()
    id_a = compute_deterministic_media_id("proj_alpha", fp1)
    id_b = compute_deterministic_media_id("proj_alpha", fp1)
    id_c = compute_deterministic_media_id("proj_alpha", fp2)
    id_d = compute_deterministic_media_id("proj_beta", fp1)

    assert id_a == id_b
    assert id_a.startswith("med_")
    assert len(id_a) == 28
    assert id_a != id_c
    assert id_a != id_d

    with pytest.raises(ValueError):
        compute_deterministic_media_id("../bad", fp1)


def test_media_asset_record_invariants() -> None:
    fp = hashlib.sha256(b"inv-fp").hexdigest()
    orig_sha = hashlib.sha256(b"orig-bytes").hexdigest()
    norm_sha = hashlib.sha256(b"norm-bytes").hexdigest()
    mid = compute_deterministic_media_id("proj_inv", fp)

    # VFR without normalized fields rejected
    with pytest.raises(ValidationError):
        MediaAssetRecord(
            media_id=mid,
            project_id="proj_inv",
            request_fingerprint=fp,
            status="staged",
            original_relpath=f"originals/{mid}.mp4",
            original_sha256=orig_sha,
            normalized_relpath=None,
            normalized_sha256=None,
            was_vfr=True,
            source_media=_make_source_media(mid, orig_sha, was_vfr=True),
            created_at_utc="2026-01-01T00:00:00Z",
        )

    # CFR with normalized fields rejected
    with pytest.raises(ValidationError):
        MediaAssetRecord(
            media_id=mid,
            project_id="proj_inv",
            request_fingerprint=fp,
            status="staged",
            original_relpath=f"originals/{mid}.mp4",
            original_sha256=orig_sha,
            normalized_relpath=f"normalized/{mid}.mp4",
            normalized_sha256=norm_sha,
            was_vfr=False,
            source_media=_make_source_media(mid, orig_sha, was_vfr=False),
            created_at_utc="2026-01-01T00:00:00Z",
        )


def test_registry_lifecycle_lookup_verify_and_render_paths(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)

    fp = hashlib.sha256(b"cfr-req").hexdigest()
    orig_bytes = b"cfr-media-payload"
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    rec = _make_record("proj_cfr", fp, orig_sha, status="staged", was_vfr=False)

    orig_file = media_root / rec.original_relpath
    orig_file.parent.mkdir(parents=True, exist_ok=True)
    orig_file.write_bytes(orig_bytes)

    registry.save(rec)
    assert registry.get(rec.media_id) == rec
    assert registry.find_by_project("proj_cfr") == [rec]
    assert registry.find_matching(project_id="proj_cfr", request_fingerprint=fp) == rec
    assert (
        registry.find_matching(project_id="proj_cfr", request_fingerprint=fp, status="staged")
        == rec
    )
    assert (
        registry.find_matching(project_id="proj_cfr", request_fingerprint=fp, status="ready")
        is None
    )
    assert registry.verify_stored_files(rec) is True

    # Render-readiness: staged record must be rejected by resolve_render_paths
    with pytest.raises(AppError) as staged_err:
        registry.resolve_render_paths(rec)
    assert staged_err.value.http_status == 500
    assert staged_err.value.detail.code == ErrorCode.STORAGE_ERROR
    assert staged_err.value.detail.details.get("reason") == "media_asset_not_ready"

    # Promote to ready
    ready = registry.promote_to_ready(rec.media_id)
    assert ready.status == "ready"
    assert (
        registry.find_matching(project_id="proj_cfr", request_fingerprint=fp, status="ready")
        == ready
    )

    # Now resolve_render_paths succeeds
    render_path, norm_sha = registry.resolve_render_paths(ready)
    assert render_path == orig_file.resolve()
    assert norm_sha is None

    # Tampered original fails verification and resolve_render_paths
    orig_file.write_bytes(b"corrupted-payload")
    assert registry.verify_stored_files(ready) is False
    with pytest.raises(AppError) as tampered_err:
        registry.resolve_render_paths(ready)
    assert tampered_err.value.http_status == 500
    assert tampered_err.value.detail.code == ErrorCode.STORAGE_ERROR
    assert tampered_err.value.detail.details.get("reason") == "media_sha256_mismatch"

    # Restore correct content for subsequent checks
    orig_file.write_bytes(orig_bytes)

    # VFR record resolves normalized path and verifies both files
    vfr_fp = hashlib.sha256(b"vfr-req").hexdigest()
    vfr_orig = b"vfr-orig"
    vfr_norm = b"vfr-norm"
    vfr_rec = _make_record(
        "proj_vfr",
        vfr_fp,
        hashlib.sha256(vfr_orig).hexdigest(),
        status="staged",
        was_vfr=True,
        normalized_sha256=hashlib.sha256(vfr_norm).hexdigest(),
    )
    (media_root / vfr_rec.original_relpath).parent.mkdir(parents=True, exist_ok=True)
    (media_root / vfr_rec.original_relpath).write_bytes(vfr_orig)
    assert vfr_rec.normalized_relpath is not None
    (media_root / vfr_rec.normalized_relpath).parent.mkdir(parents=True, exist_ok=True)
    (media_root / vfr_rec.normalized_relpath).write_bytes(vfr_norm)
    registry.save(vfr_rec)

    assert registry.verify_stored_files(vfr_rec) is True

    # Staged VFR record rejected by resolve_render_paths
    with pytest.raises(AppError) as vfr_staged_err:
        registry.resolve_render_paths(vfr_rec)
    assert vfr_staged_err.value.http_status == 500
    assert vfr_staged_err.value.detail.code == ErrorCode.STORAGE_ERROR

    vfr_ready = registry.promote_to_ready(vfr_rec.media_id)
    vfr_render_path, vfr_norm_sha = registry.resolve_render_paths(vfr_ready)
    assert vfr_render_path == (media_root / vfr_rec.normalized_relpath).resolve()
    assert vfr_norm_sha == vfr_rec.normalized_sha256


def test_registry_transitions_and_immutability(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)

    fp = hashlib.sha256(b"trans-fp").hexdigest()
    orig_bytes = b"trans-bytes"
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    rec = _make_record("proj_trans", fp, orig_sha, status="staged")

    # 1. staged -> ready: allowed
    registry.save(rec)
    ready = registry.promote_to_ready(rec.media_id)
    assert ready.status == "ready"

    # 2. ready -> ready: allowed idempotently
    ready_again = registry.promote_to_ready(rec.media_id)
    assert ready_again.status == "ready"

    # 3. ready -> staged: forbidden
    with pytest.raises(AppError) as err1:
        registry.save(rec)  # rec has status staged
    assert err1.value.http_status == 500
    assert err1.value.detail.code == ErrorCode.STORAGE_ERROR
    assert err1.value.detail.details.get("reason") == "invalid_media_status_transition"

    # 4. ready -> failed: forbidden
    with pytest.raises(AppError) as err2:
        registry.mark_failed(rec.media_id)
    assert err2.value.http_status == 500
    assert err2.value.detail.code == ErrorCode.STORAGE_ERROR

    # 5. failed record setup
    fp_fail = hashlib.sha256(b"fail-fp").hexdigest()
    rec_fail = _make_record("proj_trans", fp_fail, orig_sha, status="staged")
    registry.save(rec_fail)
    failed = registry.mark_failed(rec_fail.media_id)
    assert failed is not None
    assert failed.status == "failed"

    # 6. failed -> ready: forbidden
    with pytest.raises(AppError) as err3:
        registry.promote_to_ready(rec_fail.media_id)
    assert err3.value.http_status == 500
    assert err3.value.detail.code == ErrorCode.STORAGE_ERROR
    assert err3.value.detail.details.get("reason") == "invalid_media_status_transition"

    # 7. failed -> staged: forbidden
    with pytest.raises(AppError) as err_fail_staged:
        registry.save(rec_fail)  # status is staged
    assert err_fail_staged.value.http_status == 500
    assert err_fail_staged.value.detail.code == ErrorCode.STORAGE_ERROR
    assert err_fail_staged.value.detail.details.get("reason") == "invalid_media_status_transition"

    # 8. Conflicting record identity/provenance cannot overwrite existing record
    conflicting = rec.model_copy(
        update={"request_fingerprint": hashlib.sha256(b"other").hexdigest()}
    )
    with pytest.raises(AppError) as err4:
        registry.save(conflicting)
    assert err4.value.http_status == 500
    assert err4.value.detail.code == ErrorCode.STORAGE_ERROR
    assert err4.value.detail.details.get("reason") == "conflicting_media_record"


def test_registry_immutability_all_fields(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)

    fp = hashlib.sha256(b"immut-fp").hexdigest()
    orig_sha = hashlib.sha256(b"immut-orig").hexdigest()
    norm_sha = hashlib.sha256(b"immut-norm").hexdigest()
    rec = _make_record(
        "proj_immut", fp, orig_sha, status="staged", was_vfr=True, normalized_sha256=norm_sha
    )
    registry.save(rec)

    # Attempt mutations of each immutable field
    mutations = [
        {"project_id": "proj_other"},
        {"request_fingerprint": hashlib.sha256(b"new-fp").hexdigest()},
        {
            "original_sha256": hashlib.sha256(b"tamper").hexdigest(),
            "source_media": _make_source_media(
                rec.media_id, hashlib.sha256(b"tamper").hexdigest(), was_vfr=True
            ),
        },
        {"original_relpath": "originals/other.mp4"},
        {"normalized_sha256": hashlib.sha256(b"tamper-norm").hexdigest()},
        {"normalized_relpath": "normalized/other.mp4"},
    ]

    for patch_dict in mutations:
        modified = rec.model_copy(update=patch_dict)
        with pytest.raises(AppError) as exc_info:
            registry.save(modified)
        assert exc_info.value.http_status == 500
        assert exc_info.value.detail.details.get("reason") == "conflicting_media_record"


def test_symlink_path_guards_directory_and_registry(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)

    # 1. Symlinked registry JSON file pointing outside rejected on path resolution
    outside_file = tmp_path / "outside_record.json"
    outside_file.write_text('{"corrupt": true}', encoding="utf-8")
    symlink_rec = media_root / "registry" / "med_sym_rec.json"
    symlink_rec.symlink_to(outside_file)

    with pytest.raises(AppError) as exc_rec:
        registry.get("med_sym_rec")
    assert exc_rec.value.http_status == 500
    assert exc_rec.value.detail.code == ErrorCode.STORAGE_ERROR
    assert exc_rec.value.detail.details.get("reason") in (
        "path_traversal_blocked",
        "corrupt_media_registry_record",
    )

    # Symlinked registry JSON file pointing to sibling inside registry dir rejected by _load_strict
    sibling_file = media_root / "registry" / "med_sibling.json"
    sibling_file.write_text('{"valid": false}', encoding="utf-8")
    symlink_rec2 = media_root / "registry" / "med_sym_rec2.json"
    symlink_rec2.symlink_to(sibling_file)

    with pytest.raises(AppError) as exc_rec2:
        registry.get("med_sym_rec2")
    assert exc_rec2.value.http_status == 500
    assert exc_rec2.value.detail.code == ErrorCode.STORAGE_ERROR
    assert exc_rec2.value.detail.details.get("reason") == "corrupt_media_registry_record"

    # 2. Symlinked lock file rejected on intake_lock
    lock_target = tmp_path / "outside_lock.lock"
    lock_target.write_text("lock", encoding="utf-8")
    symlink_lock = media_root / "locks" / ".intake.proj_sym_lock.lock"
    symlink_lock.symlink_to(lock_target)

    with pytest.raises(AppError) as exc_lock, registry.intake_lock("proj_sym_lock"):
        pass
    assert exc_lock.value.http_status == 500
    assert exc_lock.value.detail.code == ErrorCode.STORAGE_ERROR
    assert exc_lock.value.detail.details.get("reason") == "symlink_blocked"


@pytest.mark.parametrize(
    "corrupt_payload",
    [
        "{not valid json",
        '{"media_id": "med_dup", "media_id": "med_dup"}',
        '{"unexpected": "schema"}',
    ],
)
def test_registry_fails_closed_on_corrupt_json_without_overwriting(
    tmp_path: Path, corrupt_payload: str
) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)
    bad_path = media_root / "registry" / "med_corrupt_1.json"
    bad_path.write_text(corrupt_payload, encoding="utf-8")

    with pytest.raises(AppError) as exc_info:
        registry.get("med_corrupt_1")
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.code == ErrorCode.STORAGE_ERROR
    assert bad_path.read_text(encoding="utf-8") == corrupt_payload


def test_registry_intake_lock_serializes_concurrent_threads(tmp_path: Path) -> None:
    registry = FileSystemMediaRegistry(tmp_path / "media")
    events: list[str] = []

    def _worker(tag: str) -> None:
        with registry.intake_lock("proj_lock"):
            events.append(f"enter-{tag}")
            time.sleep(0.05)
            events.append(f"exit-{tag}")

    t1 = threading.Thread(target=_worker, args=("1",))
    t2 = threading.Thread(target=_worker, args=("2",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert events in (
        ["enter-1", "exit-1", "enter-2", "exit-2"],
        ["enter-2", "exit-2", "enter-1", "exit-1"],
    )


# -------------------------------------------------------------------------
# Correction D — Multiprocess Concurrency Tests
# -------------------------------------------------------------------------
def _mp_lock_worker(
    media_root: Path, project_id: str, tag: str, queue: multiprocessing.Queue
) -> None:
    registry = FileSystemMediaRegistry(media_root)
    with registry.intake_lock(project_id):
        queue.put(f"enter-{tag}")
        time.sleep(0.1)
        queue.put(f"exit-{tag}")


def test_registry_intake_lock_multiprocessing(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    queue: multiprocessing.Queue = multiprocessing.Queue()

    p1 = multiprocessing.Process(
        target=_mp_lock_worker, args=(media_root, "proj_mp_lock", "p1", queue)
    )
    p2 = multiprocessing.Process(
        target=_mp_lock_worker, args=(media_root, "proj_mp_lock", "p2", queue)
    )

    try:
        p1.start()
        time.sleep(0.02)
        p2.start()

        # Deterministic bounded reads: exactly 4 events within timeout
        results = [queue.get(timeout=5.0) for _ in range(4)]

        p1.join(timeout=5.0)
        p2.join(timeout=5.0)

        assert not p1.is_alive()
        assert not p2.is_alive()
        assert p1.exitcode == 0
        assert p2.exitcode == 0

        # One process must completely enter and exit before the next process can enter
        assert results in (
            ["enter-p1", "exit-p1", "enter-p2", "exit-p2"],
            ["enter-p2", "exit-p2", "enter-p1", "exit-p1"],
        )
    finally:
        for p in (p1, p2):
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        queue.close()
        queue.join_thread()


def _mp_diff_proj_worker(
    media_root: Path, project_id: str, tag: str, queue: multiprocessing.Queue
) -> None:
    registry = FileSystemMediaRegistry(media_root)
    with registry.intake_lock(project_id):
        queue.put(f"enter-{tag}")
        time.sleep(0.15)
        queue.put(f"exit-{tag}")


def test_registry_intake_lock_different_projects_not_serialized(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    queue: multiprocessing.Queue = multiprocessing.Queue()

    p_a = multiprocessing.Process(
        target=_mp_diff_proj_worker, args=(media_root, "proj_alpha", "a", queue)
    )
    p_b = multiprocessing.Process(
        target=_mp_diff_proj_worker, args=(media_root, "proj_beta", "b", queue)
    )

    try:
        p_a.start()
        time.sleep(0.02)
        p_b.start()

        results = [queue.get(timeout=5.0) for _ in range(4)]

        p_a.join(timeout=5.0)
        p_b.join(timeout=5.0)
        assert not p_a.is_alive()
        assert not p_b.is_alive()
        assert p_a.exitcode == 0
        assert p_b.exitcode == 0

        # Both can enter concurrently: enter-b can happen before exit-a
        assert "enter-a" in results
        assert "enter-b" in results
        assert "exit-a" in results
        assert "exit-b" in results
        # Critical concurrency check: neither project blocked the other globally
        idx_enter_b = results.index("enter-b")
        idx_exit_a = results.index("exit-a")
        # Since p_b started almost immediately and slept for 0.15s, enter-b occurred before exit-a
        assert idx_enter_b < idx_exit_a
    finally:
        for p in (p_a, p_b):
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        queue.close()
        queue.join_thread()


def _mp_crash_worker(media_root: Path, project_id: str, ready_event: Any) -> None:
    registry = FileSystemMediaRegistry(media_root)
    with registry.intake_lock(project_id):
        ready_event.set()
        # Hold lock and abruptly terminate process
        time.sleep(0.05)
        os._exit(42)


def test_registry_intake_lock_process_crash_recovery(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    ready_event = multiprocessing.Event()

    p = multiprocessing.Process(
        target=_mp_crash_worker, args=(media_root, "proj_crash_test", ready_event)
    )
    try:
        p.start()
        assert ready_event.wait(timeout=5.0) is True
        p.join(timeout=5.0)
        assert not p.is_alive()
        assert p.exitcode == 42

        # After crash, the lock must be immediately acquirable by another process/thread
        registry = FileSystemMediaRegistry(media_root)
        acquired = False
        with registry.intake_lock("proj_crash_test"):
            acquired = True
        assert acquired is True
    finally:
        if p.is_alive():
            p.terminate()
            p.join(timeout=1.0)


def test_registry_intake_lock_descriptors_closed(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)
    lock_file = media_root / "locks" / ".intake.proj_fd_test.lock"

    # 1. Normal exit closes fd
    with registry.intake_lock("proj_fd_test"):
        assert lock_file.exists()

    # 2. Exception inside block closes fd
    with pytest.raises(RuntimeError), registry.intake_lock("proj_fd_test"):
        raise RuntimeError("Forced error inside lock")

    # Acquire again to prove lock was released and not orphaned
    acquired = False
    with registry.intake_lock("proj_fd_test"):
        acquired = True
    assert acquired is True


# -------------------------------------------------------------------------
# Correction E — Deterministic Retry & Crash Recovery Tests
# -------------------------------------------------------------------------
def test_deterministic_retry_lifecycle_matrix(tmp_path: Path) -> None:
    media_root = tmp_path / "media"
    registry = FileSystemMediaRegistry(media_root)

    proj_id = "proj_lifecycle"
    fp = hashlib.sha256(b"request-fingerprint").hexdigest()
    media_id = compute_deterministic_media_id(proj_id, fp)
    payload = b"video-frame-data"
    expected_sha = hashlib.sha256(payload).hexdigest()

    # Failure point 1: Before temporary file is complete
    # Incomplete upload cleaned up, no ready record
    with pytest.raises(AppError):
        asyncio.run(
            stream_upload_to_temp(
                _FakeUpload(payload * 10), media_root, max_upload_bytes=10
            )  # Exceeds limit
        )
    assert registry.get(media_id) is None

    # Failure point 2: After temporary file complete, before promotion
    staged = asyncio.run(
        stream_upload_to_temp(_FakeUpload(payload), media_root, max_upload_bytes=4096)
    )
    assert staged.temp_path.is_file()
    assert staged.sha256 == expected_sha
    assert registry.get(media_id) is None

    # Failure point 3: After promotion, before registry record is written
    p1 = promote_temp_media_file(
        staged.temp_path,
        media_root,
        subdir="originals",
        server_filename=f"{media_id}.mp4",
        expected_sha256=expected_sha,
    )
    assert p1.is_file()
    assert registry.get(media_id) is None

    # Interrupted retry calls promote_temp_media_file again: reuses existing destination
    staged_retry = asyncio.run(
        stream_upload_to_temp(_FakeUpload(payload), media_root, max_upload_bytes=4096)
    )
    p2 = promote_temp_media_file(
        staged_retry.temp_path,
        media_root,
        subdir="originals",
        server_filename=f"{media_id}.mp4",
        expected_sha256=expected_sha,
    )
    assert p2 == p1

    # Failure point 4: Staged registry record created
    rec = _make_record(proj_id, fp, expected_sha, status="staged")
    registry.save(rec)
    found_staged = registry.find_matching(project_id=proj_id, request_fingerprint=fp)
    assert found_staged is not None
    assert found_staged.status == "staged"
    assert found_staged.media_id == media_id

    # Failure point 5: Promote to ready
    ready = registry.promote_to_ready(media_id)
    assert ready.status == "ready"

    # Failure point 6: Idempotent ready completion on subsequent retry
    ready_retry = registry.promote_to_ready(media_id)
    assert ready_retry.status == "ready"
    assert ready_retry == ready

    # Failure point 7: Existing media ID with conflicting content rejected
    staged_conflict = asyncio.run(
        stream_upload_to_temp(_FakeUpload(b"conflicting"), media_root, max_upload_bytes=4096)
    )
    with pytest.raises(AppError) as exc_info:
        promote_temp_media_file(
            staged_conflict.temp_path,
            media_root,
            subdir="originals",
            server_filename=f"{media_id}.mp4",
            expected_sha256=staged_conflict.sha256,
        )
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.details.get("reason") == "conflicting_existing_media_content"


# -------------------------------------------------------------------------
# APISettings & Route-Specific _RequestSizeLimitMiddleware
# -------------------------------------------------------------------------
def test_api_settings_effective_media_root(tmp_path: Path) -> None:
    default_cfg = APISettings(environment="test", storage_dir=tmp_path / "store")
    assert default_cfg.effective_media_root == tmp_path / "store" / "media"

    explicit_cfg = APISettings(
        environment="test",
        storage_dir=tmp_path / "store",
        media_root=tmp_path / "custom_media",
    )
    assert explicit_cfg.effective_media_root == tmp_path / "custom_media"


def _run_asgi_request(
    middleware: _RequestSizeLimitMiddleware,
    *,
    method: str,
    path: str,
    chunks: list[bytes],
    content_length: str | None = None,
) -> tuple[int, dict[str, Any]]:
    headers: list[tuple[bytes, bytes]] = []
    if content_length is not None:
        headers.append((b"content-length", content_length.encode("ascii")))
    scope: dict[str, Any] = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": headers,
    }
    sent: list[dict[str, Any]] = []
    idx = 0

    async def _receive() -> dict[str, Any]:
        nonlocal idx
        if idx < len(chunks):
            body = chunks[idx]
            idx += 1
            return {"type": "http.request", "body": body, "more_body": idx < len(chunks)}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message: dict[str, Any]) -> None:
        sent.append(message)

    asyncio.run(middleware(scope, _receive, _send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body_bytes = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(body_bytes.decode("utf-8"))


def test_request_size_limit_middleware_route_specific_limits() -> None:
    async def _echo_app(scope: Any, receive: Any, send: Any) -> None:
        total = 0
        while True:
            msg = await receive()
            total += len(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        payload = json.dumps({"received_bytes": total}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    mw = _RequestSizeLimitMiddleware(
        _echo_app,
        max_request_bytes=1024,
        route_limits={("POST", "/api/v1/media/intake"): 8192},
    )

    # Ordinary route rejects > 1024 bytes (chunked without Content-Length)
    st1, body1 = _run_asgi_request(
        mw,
        method="POST",
        path="/api/v1/projects",
        chunks=[b"a" * 600, b"b" * 600],
    )
    assert st1 == 413
    assert body1["error"]["code"] == ErrorCode.FILE_TOO_LARGE.value

    # Media intake allows 4096 bytes (between 1024 and 8192)
    st2, body2 = _run_asgi_request(
        mw,
        method="POST",
        path="/api/v1/media/intake",
        chunks=[b"m" * 2048, b"n" * 2048],
    )
    assert st2 == 200
    assert body2["received_bytes"] == 4096

    # Media intake rejects > 8192 bytes (Content-Length upfront & chunked)
    st3, _ = _run_asgi_request(
        mw,
        method="POST",
        path="/api/v1/media/intake",
        chunks=[b"m" * 100],
        content_length="9000",
    )
    assert st3 == 413

    st4, _ = _run_asgi_request(
        mw,
        method="POST",
        path="/api/v1/media/intake",
        chunks=[b"m" * 5000, b"n" * 5000],
    )
    assert st4 == 413

    # Malformed Content-Length rejected with 400
    st5, body5 = _run_asgi_request(
        mw,
        method="POST",
        path="/api/v1/media/intake",
        chunks=[],
        content_length="-5",
    )
    assert st5 == 400
    assert body5["error"]["code"] == ErrorCode.INVALID_REQUEST.value
