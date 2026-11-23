"""Integration, crash-recovery, and concurrency tests for MediaIntakeService & route."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from api.media import (
    AudioStreamMetadata,
    BoundedSubprocessRunner,
    FileSystemMediaRegistry,
    MediaAssetRecord,
    MediaInspectionResult,
    NormalizationResult,
    VideoStreamMetadata,
    compute_deterministic_media_id,
    stream_upload_to_temp,
)
from api.schemas import CreateProjectRequest
from api.services.media_intake import (
    MediaIntakeService,
    compute_intake_request_fingerprint,
)
from api.services.projects import ProjectTimelineService
from api.storage import FileSystemProjectStore
from shared.contracts import AppError, ErrorCode, PositiveRational, SourceMedia


class _FakeUpload:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._off = 0

    async def read(self, size: int = -1) -> bytes:
        if self._off >= len(self._data):
            return b""
        if size < 0:
            chunk = self._data[self._off :]
            self._off = len(self._data)
            return chunk
        chunk = self._data[self._off : self._off + size]
        self._off += len(chunk)
        return chunk


def _make_inspection(
    *,
    is_vfr: bool,
    frame_count: int = 30,
    fps_num: int = 30,
    audio_samples: int = 48_000,
) -> MediaInspectionResult:
    return MediaInspectionResult(
        format_name="mov,mp4",
        container_duration_seconds=Fraction(1, 1),
        video=VideoStreamMetadata(
            stream_index=0,
            video_ordinal=0,
            codec_name="h264",
            width=128,
            height=64,
            r_frame_rate=Fraction(fps_num, 1),
            avg_frame_rate=Fraction(fps_num, 1),
            time_base=Fraction(1, 15360),
            duration_seconds=Fraction(1, 1),
            start_time_seconds=Fraction(0, 1),
            nb_frames_header=frame_count,
            pix_fmt="yuv420p",
            rotation_degrees=0,
        ),
        audio=AudioStreamMetadata(
            stream_index=1,
            codec_name="aac",
            sample_rate=48_000,
            channels=2,
            time_base=Fraction(1, 48_000),
            duration_seconds=Fraction(audio_samples, 48_000),
            duration_samples_metadata=audio_samples,
            start_time_seconds=Fraction(0, 1),
        ),
        frame_count=frame_count,
        first_frame_pts_seconds=Fraction(0, 1),
        is_vfr=is_vfr,
        nominal_fps=PositiveRational(num=fps_num, den=1),
        cfr_classification_reason="vfr_cadence_detected" if is_vfr else "verified_cfr_timestamps",
    )


class _StubInspector:
    def __init__(self, result: MediaInspectionResult) -> None:
        self._result = result
        self.calls = 0

    def inspect(self, _path: Path) -> MediaInspectionResult:
        self.calls += 1
        return self._result


class _StubNormalizer:
    def __init__(self, norm_bytes: bytes = b"normalized-cfr-bytes", frame_count: int = 30) -> None:
        self._norm_bytes = norm_bytes
        self._frame_count = frame_count
        self.calls = 0

    def normalize(
        self,
        _input_path: Path,
        _inspection: MediaInspectionResult,
        *,
        media_root: Path,
    ) -> NormalizationResult:
        self.calls += 1
        tmp_dir = media_root / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = tmp_dir / f".stub_norm_{self.calls}.mp4"
        temp_path.write_bytes(self._norm_bytes)
        norm_insp = _make_inspection(is_vfr=False, frame_count=self._frame_count)
        return NormalizationResult(
            temp_path=temp_path,
            normalized_sha256=hashlib.sha256(self._norm_bytes).hexdigest(),
            target_fps=PositiveRational(num=30, den=1),
            inspection=norm_insp,
            expected_audio_samples=self._frame_count * 1600,
        )


def _build_service(
    tmp_path: Path,
    *,
    is_vfr: bool = False,
    inspector: Any = None,
    normalizer: Any = None,
) -> tuple[MediaIntakeService, FileSystemMediaRegistry, FileSystemProjectStore, APISettings]:
    settings = APISettings(environment="test", storage_dir=tmp_path / "storage")
    registry = FileSystemMediaRegistry(settings.effective_media_root)
    p_store = FileSystemProjectStore(settings.storage_dir)
    p_svc = ProjectTimelineService(p_store)
    insp = inspector or _StubInspector(_make_inspection(is_vfr=is_vfr))
    norm = normalizer or _StubNormalizer()
    svc = MediaIntakeService(
        settings,
        registry=registry,
        inspector=insp,
        normalizer=norm,
        project_store=p_store,
        project_service=p_svc,
    )
    return svc, registry, p_store, settings


# -------------------------------------------------------------------------
# CFR & VFR Intake + SourceMedia Contract Preservation
# -------------------------------------------------------------------------
def test_cfr_intake_registers_without_reencode(tmp_path: Path) -> None:
    insp = _StubInspector(_make_inspection(is_vfr=False))
    norm = _StubNormalizer()
    svc, registry, p_store, settings = _build_service(tmp_path, inspector=insp, normalizer=norm)

    payload = b"cfr-original-bytes"
    staged = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(payload), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    res = svc.intake_staged_upload(project_id="proj_cfr_1", staged=staged)

    assert res.was_vfr is False
    assert res.normalized_source_sha256 is None
    assert res.status == "ready"
    assert res.recovered is False
    assert norm.calls == 0
    assert res.project.source.sha256 == hashlib.sha256(payload).hexdigest()
    assert res.project.source.was_vfr is False
    assert p_store.get("proj_cfr_1") is not None
    rec = registry.get(res.media_id)
    assert rec is not None and rec.status == "ready"


def test_vfr_intake_preserves_original_and_builds_normalized_grid(tmp_path: Path) -> None:
    insp = _StubInspector(_make_inspection(is_vfr=True, frame_count=24))
    norm = _StubNormalizer(norm_bytes=b"norm-cfr-payload", frame_count=30)
    svc, registry, _, settings = _build_service(tmp_path, inspector=insp, normalizer=norm)

    orig_bytes = b"vfr-original-payload"
    staged = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(orig_bytes), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    res = svc.intake_staged_upload(project_id="proj_vfr_1", staged=staged)

    assert res.was_vfr is True
    assert res.original_sha256 == hashlib.sha256(orig_bytes).hexdigest()
    assert res.normalized_source_sha256 == hashlib.sha256(b"norm-cfr-payload").hexdigest()
    assert res.project.source.sha256 == res.original_sha256
    assert res.project.source.was_vfr is True
    assert res.project.source.duration_frames == 30
    assert norm.calls == 1

    rec = registry.get(res.media_id)
    assert rec is not None and registry.verify_stored_files(rec) is True
    render_path, norm_sha = registry.resolve_render_paths(rec)
    assert render_path.read_bytes() == b"norm-cfr-payload"
    assert norm_sha == res.normalized_source_sha256


# -------------------------------------------------------------------------
# Crash Recovery, Deterministic Retry, No-Clobber & Concurrency
# -------------------------------------------------------------------------
def test_crash_after_staging_before_project_creation_recovers(tmp_path: Path) -> None:
    insp = _StubInspector(_make_inspection(is_vfr=False))
    norm = _StubNormalizer()
    svc, registry, p_store, settings = _build_service(tmp_path, inspector=insp, normalizer=norm)

    payload = b"staged-crash-bytes"
    orig_sha = hashlib.sha256(payload).hexdigest()
    fp = compute_intake_request_fingerprint(
        project_id="proj_rec_1", file_sha256=orig_sha, size_bytes=len(payload)
    )
    mid = compute_deterministic_media_id("proj_rec_1", fp)
    orig_path = settings.effective_media_root / "originals" / f"{mid}.mp4"
    orig_path.parent.mkdir(parents=True, exist_ok=True)
    orig_path.write_bytes(payload)

    source = SourceMedia(
        media_id=mid,
        sha256=orig_sha,
        width=128,
        height=64,
        fps=PositiveRational(num=30, den=1),
        duration_frames=30,
        sample_rate=48_000,
        duration_samples=48_000,
        has_audio=True,
        was_vfr=False,
    )
    registry.save(
        MediaAssetRecord(
            media_id=mid,
            project_id="proj_rec_1",
            request_fingerprint=fp,
            status="staged",
            original_relpath=f"originals/{mid}.mp4",
            original_sha256=orig_sha,
            normalized_relpath=None,
            normalized_sha256=None,
            was_vfr=False,
            source_media=source,
            created_at_utc="2026-01-01T00:00:00Z",
        )
    )

    # Retry with same payload recovers without re-inspecting or creating a new media_id
    staged = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(payload), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    res = svc.intake_staged_upload(project_id="proj_rec_1", staged=staged)
    assert res.media_id == mid
    assert res.status == "ready"
    assert res.recovered is True
    assert insp.calls == 0
    assert p_store.get("proj_rec_1") is not None


def test_crash_after_project_creation_and_ready_reuse(tmp_path: Path) -> None:
    svc, registry, p_store, settings = _build_service(tmp_path, is_vfr=False)
    payload = b"proj-created-crash"
    orig_sha = hashlib.sha256(payload).hexdigest()
    fp = compute_intake_request_fingerprint(
        project_id="proj_rec_2", file_sha256=orig_sha, size_bytes=len(payload)
    )
    mid = compute_deterministic_media_id("proj_rec_2", fp)

    # 1. Promote original file
    orig_path = settings.effective_media_root / "originals" / f"{mid}.mp4"
    orig_path.parent.mkdir(parents=True, exist_ok=True)
    orig_path.write_bytes(payload)

    # 2. Save staged record in registry
    source = SourceMedia(
        media_id=mid,
        sha256=orig_sha,
        width=128,
        height=64,
        fps=PositiveRational(num=30, den=1),
        duration_frames=30,
        sample_rate=48_000,
        duration_samples=48_000,
        has_audio=True,
        was_vfr=False,
    )
    registry.save(
        MediaAssetRecord(
            media_id=mid,
            project_id="proj_rec_2",
            request_fingerprint=fp,
            status="staged",
            original_relpath=f"originals/{mid}.mp4",
            original_sha256=orig_sha,
            normalized_relpath=None,
            normalized_sha256=None,
            was_vfr=False,
            source_media=source,
            created_at_utc="2026-01-01T00:00:00Z",
        )
    )

    # 3. Simulate crash after project creation but before ready promotion:
    p_svc = ProjectTimelineService(p_store)
    p_svc.create_project(
        CreateProjectRequest(
            project_id="proj_rec_2",
            source=source,
            time_policy="current",
        )
    )
    rec = registry.get(mid)
    assert rec is not None and rec.status == "staged"
    assert p_store.get("proj_rec_2") is not None

    staged2 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(payload), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    recovered = svc.intake_staged_upload(project_id="proj_rec_2", staged=staged2)
    assert recovered.media_id == mid
    assert recovered.status == "ready"
    assert recovered.recovered is True

    # Subsequent retry on ready record reuses existing ready artifact
    staged3 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(payload), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    reused = svc.intake_staged_upload(project_id="proj_rec_2", staged=staged3)
    assert reused.media_id == mid
    assert reused.recovered is True


def test_conflicting_identity_and_no_clobber_fail_closed(tmp_path: Path) -> None:
    svc, _registry, _, settings = _build_service(tmp_path, is_vfr=False)
    staged1 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(b"video-one"), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    first = svc.intake_staged_upload(project_id="proj_conf", staged=staged1)

    # Different media for same project_id -> 409 VERSION_CONFLICT
    staged2 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(b"video-two"), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    with pytest.raises(AppError) as exc_info:
        svc.intake_staged_upload(project_id="proj_conf", staged=staged2)
    assert exc_info.value.http_status == 409
    assert exc_info.value.detail.code == ErrorCode.VERSION_CONFLICT

    # Existing ready record hash tampered -> fails closed 500 STORAGE_ERROR
    orig_file = settings.effective_media_root / "originals" / f"{first.media_id}.mp4"
    orig_file.write_bytes(b"tampered")
    staged3 = asyncio.run(
        stream_upload_to_temp(
            _FakeUpload(b"video-one"), settings.effective_media_root, max_upload_bytes=4096
        )
    )
    with pytest.raises(AppError) as hash_exc:
        svc.intake_staged_upload(project_id="proj_conf", staged=staged3)
    assert hash_exc.value.http_status == 500
    assert hash_exc.value.detail.details["reason"] == "stored_media_hash_mismatch"


def test_concurrent_identical_uploads_converge_deterministically(tmp_path: Path) -> None:
    svc, _, _, settings = _build_service(tmp_path, is_vfr=False)
    payload = b"concurrent-video-bytes"
    barrier = threading.Barrier(2)
    results: list[Any] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            staged = asyncio.run(
                stream_upload_to_temp(
                    _FakeUpload(payload), settings.effective_media_root, max_upload_bytes=4096
                )
            )
            barrier.wait(timeout=5.0)
            results.append(svc.intake_staged_upload(project_id="proj_conc", staged=staged))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not errors
    assert len(results) == 2
    assert results[0].media_id == results[1].media_id
    assert sorted(r.recovered for r in results) == [False, True]


def test_api_media_intake_route_and_idempotency_replay(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    settings = APISettings(
        environment="test",
        storage_dir=tmp_path / "storage",
        require_idempotency_key=True,
    )
    app = create_app(
        settings,
        media_inspector=_StubInspector(_make_inspection(is_vfr=False)),
        media_normalizer=_StubNormalizer(),
    )
    client = TestClient(app)

    r1 = client.post(
        "/api/v1/media/intake",
        data={"project_id": "proj_http_1", "time_policy": "current"},
        files={"file": ("clip.mp4", b"http-cfr-bytes", "video/mp4")},
        headers={"Idempotency-Key": "idem-media-1"},
    )
    assert r1.status_code == 201
    body1 = r1.json()
    assert body1["was_vfr"] is False
    assert body1["status"] == "ready"
    assert "originals" not in str(body1)

    r2 = client.post(
        "/api/v1/media/intake",
        data={"project_id": "proj_http_1", "time_policy": "current"},
        files={"file": ("clip.mp4", b"http-cfr-bytes", "video/mp4")},
        headers={"Idempotency-Key": "idem-media-1"},
    )
    assert r2.status_code == 201
    assert r2.headers.get("Idempotency-Replayed") == "true"
    assert r2.json() == body1


def test_subprocess_parent_exited_child_alive_termination(tmp_path: Path) -> None:
    """Regression test: parent exits while child holds open pipes; runner must terminate child."""
    runner = BoundedSubprocessRunner()
    pid_file = tmp_path / "child_runner.pid"
    script = (
        "import os, time, sys\n"
        "pid = os.fork()\n"
        "if pid != 0:\n"
        f"    with open(r'{pid_file}', 'w') as f:\n"
        "        f.write(str(pid))\n"
        "    sys.exit(0)\n"
        "time.sleep(60)\n"
    )
    t0 = time.monotonic()
    with pytest.raises(AppError) as exc_info:
        runner.run(
            [sys.executable, "-c", script],
            timeout_seconds=0.5,
            max_stdout_bytes=4096,
            max_stderr_bytes=4096,
            tool_name="test_tool",
        )
    elapsed = time.monotonic() - t0
    assert exc_info.value.http_status == 408
    assert exc_info.value.detail.details.get("reason") == "test_tool_timeout"
    assert elapsed < 3.0

    assert pid_file.exists()
    child_pid = int(pid_file.read_text().strip())
    dead = False
    for _ in range(50):
        try:
            os.kill(child_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            dead = True
            break
    assert dead, f"Orphaned child process {child_pid} was not terminated by terminate_process_group"


def test_url_intake_scheme_validation(tmp_path: Path) -> None:
    from api.media.upload import validate_url_for_intake

    with pytest.raises(AppError) as exc1:
        validate_url_for_intake("ftp://example.com/video.mp4")
    assert exc1.value.http_status == 400
    assert exc1.value.detail.details["reason"] == "unsupported_url_scheme"

    with pytest.raises(AppError) as exc2:
        validate_url_for_intake("file:///etc/passwd")
    assert exc2.value.http_status == 400
    assert exc2.value.detail.details["reason"] == "unsupported_url_scheme"


def test_url_intake_ssrf_blocked(tmp_path: Path) -> None:
    from api.media.upload import validate_url_for_intake

    for bad_url in [
        "http://127.0.0.1/video.mp4",
        "http://localhost/video.mp4",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.1/video.mp4",
        "http://192.168.1.50/video.mp4",
        "http://172.16.0.1/video.mp4",
    ]:
        with pytest.raises(AppError) as exc:
            validate_url_for_intake(bad_url)
        assert exc.value.http_status == 400
        assert exc.value.detail.details["reason"] == "ssrf_protection_blocked"


def _build_http_client(tmp_path: Path) -> TestClient:
    settings = APISettings(
        environment="test",
        storage_dir=tmp_path / "storage",
        require_idempotency_key=False,
    )
    app = create_app(
        settings,
        media_inspector=_StubInspector(_make_inspection(is_vfr=False)),
        media_normalizer=_StubNormalizer(),
    )
    return TestClient(app)


def test_intake_media_input_validation(tmp_path: Path) -> None:
    client = _build_http_client(tmp_path)

    # 1. Neither file nor source_url
    r_empty = client.post(
        "/api/v1/media/intake",
        data={"project_id": "proj_none", "time_policy": "current"},
    )
    assert r_empty.status_code == 400
    assert r_empty.json()["error"]["code"] == ErrorCode.INVALID_REQUEST.value
    assert r_empty.json()["error"]["details"]["reason"] == "missing_media_input"

    # 2. Both file and source_url
    r_both = client.post(
        "/api/v1/media/intake",
        data={
            "project_id": "proj_both",
            "source_url": "http://example.com/vid.mp4",
            "time_policy": "current",
        },
        files={"file": ("clip.mp4", b"data", "video/mp4")},
    )
    assert r_both.status_code == 400
    assert r_both.json()["error"]["code"] == ErrorCode.INVALID_REQUEST.value
    assert r_both.json()["error"]["details"]["reason"] == "ambiguous_media_input"


def test_url_intake_successful_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _build_http_client(tmp_path)
    from api.media.upload import StagedUpload

    # Mock stage_url to return a valid staged CFR video payload
    async def _mock_stage_url(url: str) -> StagedUpload:
        m_tmp = container.settings.effective_media_root / "tmp"
        m_tmp.mkdir(parents=True, exist_ok=True)
        tpath = m_tmp / "staged_url_test.mp4"
        tpath.write_bytes(b"mocked-remote-cfr-bytes")
        return StagedUpload(
            temp_path=tpath,
            sha256=hashlib.sha256(b"mocked-remote-cfr-bytes").hexdigest(),
            size_bytes=len(b"mocked-remote-cfr-bytes"),
        )

    container = client.app.state.container
    monkeypatch.setattr(container.media_intake_service, "stage_url", _mock_stage_url)

    resp = client.post(
        "/api/v1/media/intake",
        data={
            "project_id": "proj_url_ok",
            "source_url": "https://example.com/videos/clip.mp4",
            "time_policy": "current",
        },
        headers={"Idempotency-Key": "idem-url-ok"},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["project"]["project_id"] == "proj_url_ok"
    assert body["original_sha256"] == hashlib.sha256(b"mocked-remote-cfr-bytes").hexdigest()
    assert body["was_vfr"] is False
