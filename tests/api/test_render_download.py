"""HTTP-level API tests for secure render output download workflow."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from shared.contracts import ErrorCode, ErrorDetail, JobResultLinks, JobStatusResponse

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _build_synthetic_cfr_mp4(dest: Path) -> Path:
    """Build a deterministic, valid 1-second CFR MP4 with audio using FFmpeg."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=128x64:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(dest),
        ],
        check=True,
    )
    return dest


def _setup_app(tmp_path: Path) -> TestClient:
    storage_dir = tmp_path / "storage"
    media_root = tmp_path / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    settings = APISettings(
        environment="test",
        storage_dir=storage_dir,
        media_root=media_root,
        allow_legacy_source_media_refs=False,
    )
    app = create_app(settings)
    return TestClient(app, raise_server_exceptions=False)


def _intake_media(
    client: TestClient,
    project_id: str,
    media_file: Path,
    *,
    idempotency_key: str = "key-intake-1",
) -> dict[str, Any]:
    with media_file.open("rb") as f:
        res = client.post(
            "/api/v1/media/intake",
            data={"project_id": project_id, "time_policy": "current"},
            files={"file": (media_file.name, f, "video/mp4")},
            headers={"Idempotency-Key": idempotency_key},
        )
    assert res.status_code == 201, res.text
    return res.json()


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg and FFprobe required for real render")
def test_complete_workflow_upload_prompt_render_download(tmp_path: Path) -> None:
    """End-to-end 6-stage workflow:

    1. Upload a video via media intake.
    2. Submit an editing instruction.
    3. Verify applied operation & mutated timeline.
    4. Request synchronous render.
    5. Check render status & video download URL.
    6. Download resulting MP4 through HTTP endpoint and verify integrity.
    """
    client = _setup_app(tmp_path)
    proj_id = "proj_workflow_01"
    raw_mp4 = _build_synthetic_cfr_mp4(tmp_path / "input.mp4")

    # Step 1: Upload a video via intake (auto-creates project)
    intake = _intake_media(client, proj_id, raw_mp4, idempotency_key="k-intake-wf")
    assert intake["project"]["project_id"] == proj_id
    assert intake["project"]["duration_frames"] == 30
    assert intake["status"] == "ready"

    # Step 2 & 3: Submit editing instruction and apply operation
    r_inst = client.post(
        f"/api/v1/projects/{proj_id}/instruction",
        json={"instruction_text": "cut first 0.5s"},
        headers={"Idempotency-Key": "k-inst-wf"},
    )
    assert r_inst.status_code == 200
    inst_data = r_inst.json()
    assert inst_data["status"] == "applied"
    assert inst_data["after_duration_frames"] == 15
    assert inst_data["timeline_hash"] is not None

    # Step 4: Request rendering
    job_id = "job_wf_render_1"
    render_payload = {
        "job_id": job_id,
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": intake["original_sha256"],
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "execution_mode": "sync",
        "render_config": {"video_preset": "ultrafast"},
    }
    r_ren = client.post(
        f"/api/v1/projects/{proj_id}/renders",
        json=render_payload,
        headers={"Idempotency-Key": "k-ren-wf"},
    )
    assert r_ren.status_code == 201
    ren_data = r_ren.json()
    assert ren_data["job"]["status"] == "succeeded"
    assert ren_data["output_sha256"] is not None

    # Step 5: Check render status & verify download link
    r_job = client.get(f"/api/v1/projects/{proj_id}/renders/{job_id}")
    assert r_job.status_code == 200
    job_info = r_job.json()
    assert job_info["status"] == "succeeded"
    assert job_info["progress"] == 100
    assert (
        job_info["result"]["video_url"] == f"/api/v1/projects/{proj_id}/renders/{job_id}/download"
    )

    # Step 6: Download the resulting MP4 through HTTP endpoint
    r_dl = client.get(f"/api/v1/projects/{proj_id}/renders/{job_id}/download")
    assert r_dl.status_code == 200
    assert r_dl.headers["content-type"] == "video/mp4"
    assert "attachment" in r_dl.headers["content-disposition"]
    assert f"{proj_id}_{job_id}.mp4" in r_dl.headers["content-disposition"]
    assert len(r_dl.content) > 0
    # MP4 magic header verification (ftyp)
    assert b"ftyp" in r_dl.content[:32]


def test_download_pending_render_returns_409(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)
    proj_id = "proj_pending"

    # Create dummy project
    r_create = client.post(
        "/api/v1/projects",
        json={
            "project_id": proj_id,
            "source": {
                "media_id": "m1",
                "sha256": "0" * 64,
                "width": 128,
                "height": 64,
                "fps": {"num": 30, "den": 1},
                "duration_frames": 30,
                "sample_rate": 48000,
                "duration_samples": 48000,
                "has_audio": True,
                "was_vfr": False,
            },
        },
        headers={"Idempotency-Key": "k-create-pending"},
    )
    assert r_create.status_code == 201

    # Save a running job into render store
    render_store = client.app.state.container.render_store
    running_job = JobStatusResponse(
        job_id="job_running_1",
        project_id=proj_id,
        job_type="render",
        status="running",
        progress=45,
        result=None,
        error=None,
    )
    render_store.save_job(running_job)

    # Attempt download while job is running / pending
    r_dl = client.get(f"/api/v1/projects/{proj_id}/renders/job_running_1/download")
    assert r_dl.status_code == 409
    err = r_dl.json()["error"]
    assert err["code"] in (ErrorCode.INVALID_REQUEST.value, ErrorCode.RENDER_FAILED.value)
    # Ensure no internal filesystem paths are leaked
    assert str(tmp_path) not in r_dl.text


def test_download_failed_render_returns_409(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)
    proj_id = "proj_failed"

    # Create dummy project
    r_create = client.post(
        "/api/v1/projects",
        json={
            "project_id": proj_id,
            "source": {
                "media_id": "m1",
                "sha256": "0" * 64,
                "width": 128,
                "height": 64,
                "fps": {"num": 30, "den": 1},
                "duration_frames": 30,
                "sample_rate": 48000,
                "duration_samples": 48000,
                "has_audio": True,
                "was_vfr": False,
            },
        },
        headers={"Idempotency-Key": "k-create-failed"},
    )
    assert r_create.status_code == 201

    # Save a failed job
    render_store = client.app.state.container.render_store
    failed_job = JobStatusResponse(
        job_id="job_failed_1",
        project_id=proj_id,
        job_type="render",
        status="failed",
        progress=0,
        result=None,
        error=ErrorDetail(
            code=ErrorCode.RENDER_FAILED,
            message="FFmpeg subprocess exited with error code 1",
            retryable=False,
            details={"exit_code": 1},
        ),
    )
    render_store.save_job(failed_job)

    # Attempt download on failed job
    r_dl = client.get(f"/api/v1/projects/{proj_id}/renders/job_failed_1/download")
    assert r_dl.status_code == 409
    err = r_dl.json()["error"]
    assert err["code"] == ErrorCode.RENDER_FAILED.value
    assert str(tmp_path) not in r_dl.text


def test_download_missing_render_job_returns_404(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)
    proj_id = "proj_miss_job"

    client.post(
        "/api/v1/projects",
        json={
            "project_id": proj_id,
            "source": {
                "media_id": "m1",
                "sha256": "0" * 64,
                "width": 128,
                "height": 64,
                "fps": {"num": 30, "den": 1},
                "duration_frames": 30,
                "sample_rate": 48000,
                "duration_samples": 48000,
                "has_audio": True,
                "was_vfr": False,
            },
        },
        headers={"Idempotency-Key": "k-create-miss"},
    )

    r_dl = client.get(f"/api/v1/projects/{proj_id}/renders/job_does_not_exist/download")
    assert r_dl.status_code == 404
    err = r_dl.json()["error"]
    assert err["code"] == ErrorCode.JOB_NOT_FOUND.value


def test_download_missing_project_returns_404(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)

    r_dl = client.get("/api/v1/projects/proj_nonexistent_xyz/renders/job_1/download")
    assert r_dl.status_code == 404
    err = r_dl.json()["error"]
    assert err["code"] == ErrorCode.PROJECT_NOT_FOUND.value


def test_download_invalid_project_association_returns_404(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)
    proj_a = "proj_assoc_a"
    proj_b = "proj_assoc_b"

    dummy_src = {
        "media_id": "m1",
        "sha256": "0" * 64,
        "width": 128,
        "height": 64,
        "fps": {"num": 30, "den": 1},
        "duration_frames": 30,
        "sample_rate": 48000,
        "duration_samples": 48000,
        "has_audio": True,
        "was_vfr": False,
    }

    client.post(
        "/api/v1/projects",
        json={"project_id": proj_a, "source": dummy_src},
        headers={"Idempotency-Key": "k-a"},
    )
    client.post(
        "/api/v1/projects",
        json={"project_id": proj_b, "source": dummy_src},
        headers={"Idempotency-Key": "k-b"},
    )

    render_store = client.app.state.container.render_store
    job_a = JobStatusResponse(
        job_id="job_a_only",
        project_id=proj_a,
        job_type="render",
        status="succeeded",
        progress=100,
        result=JobResultLinks(timeline_url=f"/api/v1/projects/{proj_a}/timeline"),
        error=None,
    )
    render_store.save_job(job_a)

    # Attempt to access job_a_only under project B
    r_dl = client.get(f"/api/v1/projects/{proj_b}/renders/job_a_only/download")
    assert r_dl.status_code == 404
    err = r_dl.json()["error"]
    assert err["code"] == ErrorCode.JOB_NOT_FOUND.value


def test_download_missing_artifact_on_disk_returns_404(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)
    proj_id = "proj_disk_miss"

    client.post(
        "/api/v1/projects",
        json={
            "project_id": proj_id,
            "source": {
                "media_id": "m1",
                "sha256": "0" * 64,
                "width": 128,
                "height": 64,
                "fps": {"num": 30, "den": 1},
                "duration_frames": 30,
                "sample_rate": 48000,
                "duration_samples": 48000,
                "has_audio": True,
                "was_vfr": False,
            },
        },
        headers={"Idempotency-Key": "k-disk-miss"},
    )

    render_store = client.app.state.container.render_store
    succeeded_job = JobStatusResponse(
        job_id="job_no_file",
        project_id=proj_id,
        job_type="render",
        status="succeeded",
        progress=100,
        result=JobResultLinks(timeline_url=f"/api/v1/projects/{proj_id}/timeline"),
        error=None,
    )
    render_store.save_job(succeeded_job)

    # Ensure output.mp4 does NOT exist
    out_file = render_store.render_output_path(proj_id, "job_no_file")
    if out_file.exists():
        out_file.unlink()

    r_dl = client.get(f"/api/v1/projects/{proj_id}/renders/job_no_file/download")
    assert r_dl.status_code == 404
    err = r_dl.json()["error"]
    assert err["code"] == ErrorCode.JOB_NOT_FOUND.value
    assert "not found on storage" in err["message"]
    assert str(tmp_path) not in r_dl.text


def test_download_path_traversal_blocked(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)

    # Path traversal in job_id
    r_bad_job = client.get("/api/v1/projects/proj_1/renders/..%2F..%2Fetc/download")
    assert r_bad_job.status_code in (400, 404)

    # Path traversal in project_id
    r_bad_proj = client.get("/api/v1/projects/..%2Fsecret/renders/job_1/download")
    assert r_bad_proj.status_code in (400, 404)


def test_top_level_jobs_route_alias(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)
    proj_id = "proj_jobs_alias"

    client.post(
        "/api/v1/projects",
        json={
            "project_id": proj_id,
            "source": {
                "media_id": "m1",
                "sha256": "0" * 64,
                "width": 128,
                "height": 64,
                "fps": {"num": 30, "den": 1},
                "duration_frames": 30,
                "sample_rate": 48000,
                "duration_samples": 48000,
                "has_audio": True,
                "was_vfr": False,
            },
        },
        headers={"Idempotency-Key": "k-jobs-alias"},
    )

    render_store = client.app.state.container.render_store
    job = JobStatusResponse(
        job_id="job_alias_123",
        project_id=proj_id,
        job_type="render",
        status="succeeded",
        progress=100,
        result=JobResultLinks(timeline_url=f"/api/v1/projects/{proj_id}/timeline"),
        error=None,
    )
    render_store.save_job(job)

    # 1. Query top-level /api/v1/jobs/{job_id}
    res = client.get("/api/v1/jobs/job_alias_123")
    assert res.status_code == 200
    data = res.json()
    assert data["job_id"] == "job_alias_123"
    assert data["project_id"] == proj_id
    assert data["status"] == "succeeded"
    assert data["progress"] == 100
    assert data["result"]["timeline_url"] == f"/api/v1/projects/{proj_id}/timeline"

    # 2. Non-existent job returns 404
    r_miss = client.get("/api/v1/jobs/job_nonexistent_999")
    assert r_miss.status_code == 404
    assert r_miss.json()["error"]["code"] == ErrorCode.JOB_NOT_FOUND.value

    # 3. Invalid job ID format returns 400
    r_inv = client.get("/api/v1/jobs/bad!job!id")
    assert r_inv.status_code == 400
    assert r_inv.json()["error"]["code"] == ErrorCode.INVALID_REQUEST.value


def test_correlation_id_middleware(tmp_path: Path) -> None:
    client = _setup_app(tmp_path)

    # 1. Generated if not supplied: response has both X-Correlation-Id and X-Request-ID
    r1 = client.get("/api/v1/health")
    assert r1.status_code == 200
    assert "X-Correlation-Id" in r1.headers
    assert "X-Request-ID" in r1.headers
    assert r1.headers["X-Correlation-Id"] == r1.headers["X-Request-ID"]

    # 2. Preserved if X-Correlation-Id header is supplied
    custom_cid = "corr-uuid-4444-5555"
    r2 = client.get("/api/v1/health", headers={"X-Correlation-Id": custom_cid})
    assert r2.status_code == 200
    assert r2.headers["X-Correlation-Id"] == custom_cid
    assert r2.headers["X-Request-ID"] == custom_cid

    # 3. Preserved if X-Request-ID header is supplied
    custom_req = "req-uuid-1111-2222"
    r3 = client.get("/api/v1/health", headers={"X-Request-ID": custom_req})
    assert r3.status_code == 200
    assert r3.headers["X-Correlation-Id"] == custom_req
    assert r3.headers["X-Request-ID"] == custom_req
