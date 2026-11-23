"""Focused integration tests for M8.0 -> M5/M6 registry-backed rendering."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings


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


def _build_synthetic_vfr_mp4(dest: Path) -> Path:
    """Build a deterministic, valid 1.37-second VFR MP4 with audio using FFmpeg."""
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
            "sine=frequency=440:sample_rate=48000:duration=1.37",
            "-vf",
            "setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
            "-fps_mode",
            "vfr",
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


def _setup_app(tmp_path: Path, *, allow_legacy: bool = False) -> tuple[TestClient, APISettings]:
    storage_dir = tmp_path / "storage"
    media_root = tmp_path / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    settings = APISettings(
        environment="test",
        storage_dir=storage_dir,
        media_root=media_root,
        allow_legacy_source_media_refs=allow_legacy,
    )
    app = create_app(settings)
    return TestClient(app, raise_server_exceptions=False), settings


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


def _base_render_payload(orig_sha256: str) -> dict[str, Any]:
    return {
        "job_id": "job_ren_1",
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": orig_sha256,
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "execution_mode": "sync",
        "render_config": {"video_preset": "ultrafast"},
    }


# =============================================================================
# 1. CFR Registry-Backed Rendering
# =============================================================================


def test_cfr_registry_backed_rendering_end_to_end(tmp_path: Path) -> None:
    client, _settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")

    intake = _intake_media(client, "proj_cfr_render", cfr_file)
    assert intake["was_vfr"] is False
    assert intake["status"] == "ready"
    assert intake["normalized_source_sha256"] is None

    # Submit render without source_media_ref and without normalized_source_sha256
    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_cfr_render/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-ren-cfr-1"},
    )
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["job"]["status"] == "succeeded"
    assert body["output_sha256"] is not None

    # Verify manifest provenance
    r_man = client.get("/api/v1/projects/proj_cfr_render/renders/job_ren_1/manifest")
    assert r_man.status_code == 200
    man = r_man.json()
    prov = man["source_provenance"]
    assert prov["media_id"] == intake["media_id"]
    assert prov["original_sha256"] == intake["original_sha256"]
    assert prov["was_vfr"] is False
    assert prov["normalized_sha256"] is None

    # Verify artifact metadata exposes no internal filesystem paths
    r_art = client.get("/api/v1/projects/proj_cfr_render/renders/job_ren_1/artifact")
    assert r_art.status_code == 200
    assert str(tmp_path) not in r_art.text


# =============================================================================
# 2. VFR Registry-Backed Rendering
# =============================================================================


def test_vfr_registry_backed_rendering_end_to_end(tmp_path: Path) -> None:
    client, _settings = _setup_app(tmp_path, allow_legacy=False)
    vfr_file = _build_synthetic_vfr_mp4(tmp_path / "input_vfr.mp4")

    intake = _intake_media(client, "proj_vfr_render", vfr_file)
    assert intake["was_vfr"] is True
    assert intake["status"] == "ready"
    assert intake["normalized_source_sha256"] is not None

    # Submit render without source_media_ref; renderer must use normalized derivative
    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_vfr_render/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-ren-vfr-1"},
    )
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["job"]["status"] == "succeeded"
    assert body["output_sha256"] is not None

    # Verify manifest provenance
    r_man = client.get("/api/v1/projects/proj_vfr_render/renders/job_ren_1/manifest")
    assert r_man.status_code == 200
    man = r_man.json()
    prov = man["source_provenance"]
    assert prov["media_id"] == intake["media_id"]
    # Original SHA-256 preserved in SourceMedia and provenance
    assert prov["original_sha256"] == intake["original_sha256"]
    assert prov["was_vfr"] is True
    # Normalized SHA-256 carried from registry
    assert prov["normalized_sha256"] == intake["normalized_source_sha256"]


# =============================================================================
# 3. Integrity and Access Control
# =============================================================================


def test_integrity_missing_registry_record_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_miss_reg", cfr_file)

    # Delete the record file from the registry
    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    assert reg_file.exists()
    reg_file.unlink()

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_miss_reg/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-miss-reg"},
    )
    assert res.status_code == 404
    assert res.json()["error"]["details"]["reason"] == "media_asset_not_found"


def test_integrity_project_id_mismatch_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_pid_mismatch", cfr_file)

    # Tamper with registry record to point to another project
    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    record_dict = json.loads(reg_file.read_text(encoding="utf-8"))
    record_dict["project_id"] = "different_project_id"
    reg_file.write_text(json.dumps(record_dict), encoding="utf-8")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_pid_mismatch/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-pid-mismatch"},
    )
    assert res.status_code == 403
    assert res.json()["error"]["details"]["reason"] == "project_id_mismatch"


def test_integrity_media_id_mismatch_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_mid_mismatch", cfr_file)

    # Tamper with project timeline state to refer to another media_id
    proj_file = settings.storage_dir / "projects" / "proj_mid_mismatch" / "timeline.json"
    proj_dict = json.loads(proj_file.read_text(encoding="utf-8"))
    orig_media_id = proj_dict["source"]["media_id"]
    proj_dict["source"]["media_id"] = "med_different_123"
    for clip in proj_dict.get("clips", []):
        if clip.get("source_media_id") == orig_media_id:
            clip["source_media_id"] = "med_different_123"
    proj_file.write_text(json.dumps(proj_dict), encoding="utf-8")

    # Put a registry record under med_different_123 with media_id="med_different_123" but project_id matching
    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    rec_dict = json.loads(reg_file.read_text(encoding="utf-8"))
    rec_dict["media_id"] = "med_tampered_id"
    rec_dict["source_media"]["media_id"] = "med_tampered_id"
    tampered_reg = settings.effective_media_root / "registry" / "med_different_123.json"
    tampered_reg.write_text(json.dumps(rec_dict), encoding="utf-8")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_mid_mismatch/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-mid-mismatch"},
    )
    assert res.status_code in {400, 422}
    reason = res.json()["error"]["details"].get("reason")
    assert reason in {"media_id_mismatch", "timeline_hash_mismatch"}


def test_integrity_source_media_metadata_mismatch_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_sm_mismatch", cfr_file)

    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    rec_dict = json.loads(reg_file.read_text(encoding="utf-8"))
    rec_dict["source_media"]["duration_frames"] = 99999
    reg_file.write_text(json.dumps(rec_dict), encoding="utf-8")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_sm_mismatch/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-sm-mismatch"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["details"]["reason"] == "source_media_mismatch"


def test_integrity_original_sha256_mismatch_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_sha_mismatch", cfr_file)

    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    rec_dict = json.loads(reg_file.read_text(encoding="utf-8"))
    rec_dict["original_sha256"] = "a" * 64
    rec_dict["source_media"]["sha256"] = "a" * 64
    reg_file.write_text(json.dumps(rec_dict), encoding="utf-8")

    render_req = _base_render_payload("a" * 64)
    res = client.post(
        "/api/v1/projects/proj_sha_mismatch/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-sha-mismatch"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["details"]["reason"] == "original_sha256_mismatch"


def test_integrity_was_vfr_mismatch_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_vfr_mismatch", cfr_file)

    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    rec_dict = json.loads(reg_file.read_text(encoding="utf-8"))
    rec_dict["was_vfr"] = True
    rec_dict["source_media"]["was_vfr"] = True
    rec_dict["normalized_relpath"] = "normalized/fake.mp4"
    rec_dict["normalized_sha256"] = "b" * 64
    reg_file.write_text(json.dumps(rec_dict), encoding="utf-8")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_vfr_mismatch/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-vfr-mismatch"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["details"]["reason"] == "was_vfr_mismatch"


def test_integrity_staged_record_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_staged", cfr_file)

    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    rec_dict = json.loads(reg_file.read_text(encoding="utf-8"))
    rec_dict["status"] = "staged"
    reg_file.write_text(json.dumps(rec_dict), encoding="utf-8")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_staged/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-staged-rej"},
    )
    assert res.status_code == 409
    assert res.json()["error"]["details"]["reason"] == "media_asset_staged"


def test_integrity_failed_record_rejected(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_failed_rec", cfr_file)

    reg_file = settings.effective_media_root / "registry" / f"{intake['media_id']}.json"
    rec_dict = json.loads(reg_file.read_text(encoding="utf-8"))
    rec_dict["status"] = "failed"
    reg_file.write_text(json.dumps(rec_dict), encoding="utf-8")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_failed_rec/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-failed-rej"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["details"]["reason"] == "media_asset_failed"


def test_integrity_original_file_hash_mismatch_on_disk(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_disk_mismatch", cfr_file)

    # Overwrite the original media file with corrupt bytes
    orig_file = settings.effective_media_root / "originals" / f"{intake['media_id']}.mp4"
    orig_file.write_bytes(b"corrupt-data-on-disk")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_disk_mismatch/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-disk-mismatch"},
    )
    assert res.status_code == 500
    assert res.json()["error"]["details"]["reason"] == "media_sha256_mismatch"


def test_integrity_missing_original_file_on_disk(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_disk_missing", cfr_file)

    orig_file = settings.effective_media_root / "originals" / f"{intake['media_id']}.mp4"
    orig_file.unlink()

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_disk_missing/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-disk-missing"},
    )
    assert res.status_code == 500
    assert res.json()["error"]["details"]["reason"] == "media_file_unreadable"


def test_integrity_normalized_file_hash_mismatch_on_disk(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    vfr_file = _build_synthetic_vfr_mp4(tmp_path / "input_vfr.mp4")
    intake = _intake_media(client, "proj_norm_mismatch", vfr_file)

    norm_file = settings.effective_media_root / "normalized" / f"{intake['media_id']}.mp4"
    norm_file.write_bytes(b"corrupt-norm-bytes")

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_norm_mismatch/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-norm-mismatch"},
    )
    assert res.status_code == 500
    assert res.json()["error"]["details"]["reason"] == "media_sha256_mismatch"


def test_integrity_missing_normalized_file_on_disk(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)
    vfr_file = _build_synthetic_vfr_mp4(tmp_path / "input_vfr.mp4")
    intake = _intake_media(client, "proj_norm_missing", vfr_file)

    norm_file = settings.effective_media_root / "normalized" / f"{intake['media_id']}.mp4"
    norm_file.unlink()

    render_req = _base_render_payload(intake["original_sha256"])
    res = client.post(
        "/api/v1/projects/proj_norm_missing/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-norm-missing"},
    )
    assert res.status_code == 500
    assert res.json()["error"]["details"]["reason"] == "media_file_unreadable"


def test_integrity_failure_does_not_fall_back_to_legacy_source_ref(tmp_path: Path) -> None:
    # Even when allow_legacy_source_media_refs=True, a registry-backed project with an error
    # must NEVER fall back to a client-supplied source_media_ref
    client, settings = _setup_app(tmp_path, allow_legacy=True)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_no_fallback", cfr_file)

    # Corrupt the registered original file
    orig_file = settings.effective_media_root / "originals" / f"{intake['media_id']}.mp4"
    orig_file.write_bytes(b"tampered")

    # Supply a valid alternate file as source_media_ref
    valid_alt = settings.effective_media_root / "valid_alternate.mp4"
    _build_synthetic_cfr_mp4(valid_alt)

    render_req = {
        **_base_render_payload(intake["original_sha256"]),
        "source_media_ref": "valid_alternate.mp4",
    }
    res = client.post(
        "/api/v1/projects/proj_no_fallback/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-no-fallback"},
    )
    # Must fail with registry error; must NOT fall back to valid_alternate.mp4
    assert res.status_code == 500
    assert res.json()["error"]["details"]["reason"] == "media_sha256_mismatch"


# =============================================================================
# 4. Legacy Compatibility
# =============================================================================


def test_legacy_compatibility_disabled_rejects_legacy_requests(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=False)

    # Create a project directly without media intake
    clip = settings.effective_media_root / "legacy_clip.mp4"
    _build_synthetic_cfr_mp4(clip)

    res_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_leg_dis",
            "source": {
                "media_id": "src_leg_1",
                "sha256": "c" * 64,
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
        headers={"Idempotency-Key": "key-proj-leg"},
    )
    assert res_proj.status_code == 201

    # Attempt to render using legacy source_media_ref when allow_legacy=False
    render_req = {
        **_base_render_payload("c" * 64),
        "source_media_ref": "legacy_clip.mp4",
    }
    res = client.post(
        "/api/v1/projects/proj_leg_dis/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-leg-dis"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["details"]["reason"] == "legacy_source_media_ref_disabled"


def test_legacy_compatibility_enabled_renders_legacy_requests(tmp_path: Path) -> None:
    client, settings = _setup_app(tmp_path, allow_legacy=True)

    clip = settings.effective_media_root / "legacy_clip_en.mp4"
    _build_synthetic_cfr_mp4(clip)

    # Compute actual sha256 of clip
    import hashlib

    clip_sha = hashlib.sha256(clip.read_bytes()).hexdigest()

    res_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_leg_en",
            "source": {
                "media_id": "src_leg_en",
                "sha256": clip_sha,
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
        headers={"Idempotency-Key": "key-proj-leg-en"},
    )
    assert res_proj.status_code == 201

    # Render with source_media_ref when allow_legacy=True succeeds
    render_req = {
        **_base_render_payload(clip_sha),
        "source_media_ref": "legacy_clip_en.mp4",
    }
    res = client.post(
        "/api/v1/projects/proj_leg_en/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-leg-en"},
    )
    assert res.status_code == 201, res.text
    assert res.json()["job"]["status"] == "succeeded"


def test_legacy_compatibility_enabled_missing_source_ref_rejected(tmp_path: Path) -> None:
    client, _settings = _setup_app(tmp_path, allow_legacy=True)

    res_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_leg_no_ref",
            "source": {
                "media_id": "src_leg_no_ref",
                "sha256": "d" * 64,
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
        headers={"Idempotency-Key": "key-proj-leg-noref"},
    )
    assert res_proj.status_code == 201

    # Unregistered project without source_media_ref must be rejected with 400
    render_req = _base_render_payload("d" * 64)
    res = client.post(
        "/api/v1/projects/proj_leg_no_ref/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-leg-noref"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["details"]["reason"] == "missing_source_media_ref"


def test_legacy_compatibility_path_traversal_rejected(tmp_path: Path) -> None:
    client, _settings = _setup_app(tmp_path, allow_legacy=True)

    res_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_leg_trav",
            "source": {
                "media_id": "src_leg_trav",
                "sha256": "e" * 64,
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
        headers={"Idempotency-Key": "key-proj-leg-trav"},
    )
    assert res_proj.status_code == 201

    render_req = {
        **_base_render_payload("e" * 64),
        "source_media_ref": "../../etc/passwd",
    }
    res = client.post(
        "/api/v1/projects/proj_leg_trav/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-leg-trav"},
    )
    assert res.status_code == 400
    assert res.json()["error"]["details"]["reason"] == "path_traversal_blocked"


# =============================================================================
# 5. Idempotency and Job Behavior
# =============================================================================


def test_idempotency_replay_and_job_conflict(tmp_path: Path) -> None:
    client, _settings = _setup_app(tmp_path, allow_legacy=False)
    cfr_file = _build_synthetic_cfr_mp4(tmp_path / "input_cfr.mp4")
    intake = _intake_media(client, "proj_idem_render", cfr_file)

    render_req = _base_render_payload(intake["original_sha256"])

    # 1. Initial render succeeds
    r1 = client.post(
        "/api/v1/projects/proj_idem_render/renders",
        json=render_req,
        headers={"Idempotency-Key": "idem-ren-key-1"},
    )
    assert r1.status_code == 201
    body1 = r1.json()

    # 2. Replay with identical key returns exact replayed response
    r2 = client.post(
        "/api/v1/projects/proj_idem_render/renders",
        json=render_req,
        headers={"Idempotency-Key": "idem-ren-key-1"},
    )
    assert r2.status_code == 201
    assert r2.headers.get("Idempotency-Replayed") == "true"
    assert r2.json() == body1

    # 3. New request with different key but existing job_id fails with 409
    r3 = client.post(
        "/api/v1/projects/proj_idem_render/renders",
        json=render_req,
        headers={"Idempotency-Key": "idem-ren-key-2"},
    )
    assert r3.status_code == 409
    assert r3.json()["error"]["details"]["reason"] == "job_already_exists"
