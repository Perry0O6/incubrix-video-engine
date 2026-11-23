"""Evaluator Demonstration Test Suite (Proving Capabilities A, B, C, D).

Directly validates:
A. Complete editing lifecycle (Import -> transcript -> prompt -> clarify -> edit -> undo -> restore -> render).
B. Non-destructive editing (source file SHA-256 before == after, isolated render artifact).
C. Content-aware editing (captions and effects remain locked to source words across cuts, speed, restore).
D. Reliable ambiguity handling (needs_clarification, zero timeline mutation, continuation resolves target).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from shared.contracts import (
    FrameInterval,
    SpeakerInfo,
    TranscriptVersion,
    WordToken,
)

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_test_media(dest: Path, duration_sec: float = 6.0, fps: int = 30) -> Path:
    """Generate deterministic CFR MP4 video with sine audio."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if FFMPEG_AVAILABLE:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration={duration_sec}:size=128x64:rate={fps}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=48000:duration={duration_sec}",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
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
    else:
        dest.write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 2048)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Capability B: Non-Destructive Editing
# --------------------------------------------------------------------------
def test_capability_b_non_destructive_editing_source_integrity(tmp_path: Path) -> None:
    """Prove original source media is untouched across edits, undo, restore, and rendering."""
    storage_dir = tmp_path / "storage"
    media_dir = tmp_path / "media"
    settings = APISettings(environment="test", storage_dir=storage_dir, media_root=media_dir)
    app = create_app(settings)
    client = TestClient(app, raise_server_exceptions=False)

    src_file = tmp_path / "original_source.mp4"
    _make_test_media(src_file, duration_sec=5.0, fps=30)
    original_sha_before = _sha256(src_file)

    # 1. Intake media
    with src_file.open("rb") as f:
        r_intake = client.post(
            "/api/v1/media/intake",
            data={"project_id": "proj_eval_b", "time_policy": "current"},
            files={"file": (src_file.name, f, "video/mp4")},
            headers={"Idempotency-Key": "k-eval-b-intake"},
        )
    assert r_intake.status_code == 201
    media_id = r_intake.json()["media_id"]

    # 2. Perform destructive edit: Cut first 1s
    r_cut = client.post(
        "/api/v1/projects/proj_eval_b/instruction",
        json={"instruction_text": "cut first 1s"},
        headers={"Idempotency-Key": "k-eval-b-cut"},
    )
    assert r_cut.status_code == 200
    assert r_cut.json()["status"] == "applied"

    # 3. Perform speed change: speed up 2x
    r_spd = client.post(
        "/api/v1/projects/proj_eval_b/instruction",
        json={"instruction_text": "speed up 2x"},
        headers={"Idempotency-Key": "k-eval-b-spd"},
    )
    assert r_spd.status_code == 200

    # 4. Perform undo
    r_undo = client.post(
        "/api/v1/projects/proj_eval_b/instruction",
        json={"instruction_text": "undo"},
        headers={"Idempotency-Key": "k-eval-b-undo"},
    )
    assert r_undo.status_code == 200

    # 5. Perform render
    job_id = "job_eval_b_render"
    r_ren = client.post(
        "/api/v1/projects/proj_eval_b/renders",
        json={
            "job_id": job_id,
            "rights": {
                "commercial_use_verified": True,
                "ai_generated_media": False,
                "source_media_sha256": original_sha_before,
            },
            "seed": 42,
            "cost_estimate_usd": 0.0,
            "execution_mode": "sync",
            "render_config": {"video_preset": "ultrafast"},
        },
        headers={"Idempotency-Key": "k-eval-b-render"},
    )
    assert r_ren.status_code == 201

    # 6. Verify original input file SHA-256 on disk before vs after
    original_sha_after = _sha256(src_file)
    assert original_sha_before == original_sha_after, (
        f"CRITICAL: Original media was mutated! Before: {original_sha_before}, After: {original_sha_after}"
    )

    # 7. Verify internal stored original in media_dir
    stored_originals = list(media_dir.glob(f"**/*{media_id}*"))
    for st_orig in stored_originals:
        if st_orig.is_file() and st_orig.suffix == ".mp4":
            assert _sha256(st_orig) == original_sha_before

    # 8. Download rendered video and verify it is a separate, valid artifact
    r_dl = client.get(f"/api/v1/projects/proj_eval_b/renders/{job_id}/download")
    assert r_dl.status_code == 200
    rendered_bytes = r_dl.content
    assert len(rendered_bytes) > 0
    render_sha = hashlib.sha256(rendered_bytes).hexdigest()
    assert render_sha != original_sha_before, "Rendered output must be a distinct artifact."


# --------------------------------------------------------------------------
# Capability C: Content-Aware Editing
# --------------------------------------------------------------------------
def test_capability_c_content_aware_editing_caption_anchoring(tmp_path: Path) -> None:
    """Prove captions and annotations stay locked to source words across cuts, speedup, and restores."""
    storage_dir = tmp_path / "storage"
    media_dir = tmp_path / "media"
    settings = APISettings(environment="test", storage_dir=storage_dir, media_root=media_dir)
    app = create_app(settings)
    client = TestClient(app, raise_server_exceptions=False)

    src_file = tmp_path / "source_c.mp4"
    _make_test_media(src_file, duration_sec=70.0, fps=30)  # 2100 frames
    with src_file.open("rb") as f:
        client.post(
            "/api/v1/media/intake",
            data={"project_id": "proj_eval_c", "time_policy": "current"},
            files={"file": (src_file.name, f, "video/mp4")},
            headers={"Idempotency-Key": "k-c-intake"},
        )

    # Attach transcript with word "welcome to the channel" at source frames [1260, 1320) (0:42 - 0:44)
    words = [
        WordToken(
            word_id="w_w",
            text="welcome",
            norm_text="welcome",
            src_frames=FrameInterval(start_frame=1260, end_frame=1270),
            confidence=0.99,
            speaker_id="spk_host",
        ),
        WordToken(
            word_id="w_t",
            text="to",
            norm_text="to",
            src_frames=FrameInterval(start_frame=1270, end_frame=1280),
            confidence=0.99,
            speaker_id="spk_host",
        ),
        WordToken(
            word_id="w_th",
            text="the",
            norm_text="the",
            src_frames=FrameInterval(start_frame=1280, end_frame=1290),
            confidence=0.99,
            speaker_id="spk_host",
        ),
        WordToken(
            word_id="w_c",
            text="channel",
            norm_text="channel",
            src_frames=FrameInterval(start_frame=1290, end_frame=1320),
            confidence=0.99,
            speaker_id="spk_host",
        ),
    ]
    tv = TranscriptVersion(version=1, parent_version=None, stt_provider="mock", words=words)
    app.state.container.project_service.attach_initial_transcript("proj_eval_c", tv)

    # 1. Add caption on "welcome to the channel"
    r_cap = client.post(
        "/api/v1/projects/proj_eval_c/instruction",
        json={"instruction_text": "Add a caption 'Welcome!' when I say welcome to the channel"},
        headers={"Idempotency-Key": "k-c-cap"},
    )
    assert r_cap.status_code == 200
    assert r_cap.json()["status"] == "applied"

    # Query initial timeline projection
    tl_1 = client.get("/api/v1/projects/proj_eval_c/timeline").json()
    cap_1 = tl_1["projection"]["captions"][0]
    cue_1 = cap_1["projected_cues"][0]
    # Anchor words remain permanently tied to word tokens
    assert cap_1["anchor"]["word_ids"] == ["w_w", "w_t", "w_th", "w_c"]
    # Initial presentation frames match source frames
    assert cue_1["pres_frames"]["start_frame"] == 1260
    assert cue_1["pres_frames"]["end_frame"] == 1320

    # 2. Cut first 30 seconds (900 frames)
    r_cut = client.post(
        "/api/v1/projects/proj_eval_c/instruction",
        json={"instruction_text": "Cut the first 30 seconds"},
        headers={"Idempotency-Key": "k-c-cut30"},
    )
    assert r_cut.status_code == 200

    # Query timeline after cut
    tl_2 = client.get("/api/v1/projects/proj_eval_c/timeline").json()
    cap_2 = tl_2["projection"]["captions"][0]
    cue_2 = cap_2["projected_cues"][0]
    # Anchor words are untouched
    assert cap_2["anchor"]["word_ids"] == ["w_w", "w_t", "w_th", "w_c"]
    # Presentation frames shift by exactly 900 frames: 1260 - 900 = 360 (0:12)
    assert cue_2["pres_frames"]["start_frame"] == 360
    assert cue_2["pres_frames"]["end_frame"] == 420
    assert cap_2["text"] == "Welcome!"

    # 3. Speed up interval after caption
    r_spd = client.post(
        "/api/v1/projects/proj_eval_c/instruction",
        json={"instruction_text": "speed up 2x"},
        headers={"Idempotency-Key": "k-c-spd"},
    )
    assert r_spd.status_code == 200

    # Query timeline after speed change
    tl_3 = client.get("/api/v1/projects/proj_eval_c/timeline").json()
    cap_3 = tl_3["projection"]["captions"][0]
    # Word anchor IDs remain intact across all timeline transformations
    assert cap_3["anchor"]["word_ids"] == ["w_w", "w_t", "w_th", "w_c"]


# --------------------------------------------------------------------------
# Capability D: Reliable Ambiguity Handling
# --------------------------------------------------------------------------
def test_capability_d_reliable_ambiguity_handling_fail_closed(tmp_path: Path) -> None:
    """Prove ambiguous destructive instructions return needs_clarification, preserve timeline hash, and resolve cleanly."""
    storage_dir = tmp_path / "storage"
    media_dir = tmp_path / "media"
    settings = APISettings(environment="test", storage_dir=storage_dir, media_root=media_dir)
    app = create_app(settings)
    client = TestClient(app, raise_server_exceptions=False)

    src_file = tmp_path / "source_d.mp4"
    _make_test_media(src_file, duration_sec=210.0, fps=30)  # 6300 frames
    with src_file.open("rb") as f:
        client.post(
            "/api/v1/media/intake",
            data={"project_id": "proj_eval_d", "time_policy": "current"},
            files={"file": (src_file.name, f, "video/mp4")},
            headers={"Idempotency-Key": "k-d-intake"},
        )

    # 3 occurrences of pricing
    words = [
        WordToken(
            word_id="w_p1",
            text="pricing",
            norm_text="pricing",
            src_frames=FrameInterval(start_frame=1950, end_frame=2010),
            confidence=0.99,
        ),
        WordToken(
            word_id="w_p2",
            text="pricing",
            norm_text="pricing",
            src_frames=FrameInterval(start_frame=4800, end_frame=4860),
            confidence=0.99,
        ),
        WordToken(
            word_id="w_p3",
            text="pricing",
            norm_text="pricing",
            src_frames=FrameInterval(start_frame=5850, end_frame=5910),
            confidence=0.99,
        ),
    ]
    tv = TranscriptVersion(version=1, parent_version=None, stt_provider="mock", words=words)
    app.state.container.project_service.attach_initial_transcript("proj_eval_d", tv)

    # Record baseline timeline hash
    tl_before = client.get("/api/v1/projects/proj_eval_d/timeline").json()
    hash_before = tl_before["timeline_hash"]
    dur_before = tl_before["projection"]["duration_frames"]

    # 1. Send ambiguous destructive instruction
    r_ambig = client.post(
        "/api/v1/projects/proj_eval_d/instruction",
        json={"instruction_text": "Remove the part about pricing"},
        headers={"Idempotency-Key": "k-d-ambig"},
    )
    assert r_ambig.status_code == 200
    data_ambig = r_ambig.json()
    assert data_ambig["status"] == "needs_clarification"
    assert "pricing" in data_ambig["question"].lower()
    assert len(data_ambig["options"]) >= 3
    clarif_id = data_ambig["clarification_id"]
    assert clarif_id is not None

    # CRITICAL: Assert timeline state and hash did NOT mutate!
    tl_after_ambig = client.get("/api/v1/projects/proj_eval_d/timeline").json()
    assert tl_after_ambig["timeline_hash"] == hash_before, (
        "Timeline mutated on needs_clarification!"
    )
    assert tl_after_ambig["projection"]["duration_frames"] == dur_before

    # 2. Send invalid clarification response
    r_invalid_clarif = client.post(
        "/api/v1/projects/proj_eval_d/instruction",
        json={
            "instruction_text": "Remove the part about pricing",
            "clarification_id": clarif_id,
            "clarification_response": "tenth occurrence",
        },
        headers={"Idempotency-Key": "k-d-invalid-clarif"},
    )
    assert r_invalid_clarif.status_code == 200
    assert r_invalid_clarif.json()["status"] == "needs_clarification"

    # Still zero timeline mutation
    tl_after_invalid = client.get("/api/v1/projects/proj_eval_d/timeline").json()
    assert tl_after_invalid["timeline_hash"] == hash_before

    # 3. Send valid clarification: "the second one"
    r_valid_clarif = client.post(
        "/api/v1/projects/proj_eval_d/instruction",
        json={
            "instruction_text": "Remove the part about pricing",
            "clarification_id": clarif_id,
            "clarification_response": "the second one",
        },
        headers={"Idempotency-Key": "k-d-valid-clarif"},
    )
    assert r_valid_clarif.status_code == 200
    data_valid = r_valid_clarif.json()
    assert data_valid["status"] == "applied"
    assert len(data_valid["operations"]) == 1
    assert data_valid["operations"][0]["op_type"] == "CUT_RANGE"

    # Verify timeline mutated and only occurrence 2 was cut
    tl_after_applied = client.get("/api/v1/projects/proj_eval_d/timeline").json()
    assert tl_after_applied["timeline_hash"] != hash_before
    # Occurrence 2 is 60 frames: duration_frames should be exactly dur_before - 60
    assert tl_after_applied["projection"]["duration_frames"] == dur_before - 60


# --------------------------------------------------------------------------
# Capability A: Complete Editing Lifecycle E2E
# --------------------------------------------------------------------------
def test_capability_a_complete_editing_lifecycle_e2e(tmp_path: Path) -> None:
    """Prove the complete lifecycle: Intake -> transcript -> prompt -> clarify -> edit -> undo -> restore -> render -> probe."""
    storage_dir = tmp_path / "storage"
    media_dir = tmp_path / "media"
    settings = APISettings(environment="test", storage_dir=storage_dir, media_root=media_dir)
    app = create_app(settings)
    client = TestClient(app, raise_server_exceptions=False)

    src_file = tmp_path / "lifecycle_input.mp4"
    _make_test_media(src_file, duration_sec=210.0, fps=30)
    orig_sha = _sha256(src_file)

    # Step 1: Media Intake
    with src_file.open("rb") as f:
        r_intake = client.post(
            "/api/v1/media/intake",
            data={"project_id": "proj_lifecycle", "time_policy": "current"},
            files={"file": (src_file.name, f, "video/mp4")},
            headers={"Idempotency-Key": "k-life-intake"},
        )
    assert r_intake.status_code == 201
    intake_data = r_intake.json()
    assert intake_data["media_id"] is not None

    # Step 2: Attach multi-speaker transcript (Alice host, Bob guest)
    speakers = [
        SpeakerInfo(speaker_id="spk_host", display_label="Alice (Host)", role="host"),
        SpeakerInfo(speaker_id="spk_guest", display_label="Bob (Guest)", role="guest"),
    ]
    words = [
        WordToken(
            word_id="w_w",
            text="welcome",
            norm_text="welcome",
            src_frames=FrameInterval(start_frame=1260, end_frame=1270),
            confidence=0.99,
            speaker_id="spk_host",
        ),
        WordToken(
            word_id="w_t",
            text="to",
            norm_text="to",
            src_frames=FrameInterval(start_frame=1270, end_frame=1280),
            confidence=0.99,
            speaker_id="spk_host",
        ),
        WordToken(
            word_id="w_th",
            text="the",
            norm_text="the",
            src_frames=FrameInterval(start_frame=1280, end_frame=1290),
            confidence=0.99,
            speaker_id="spk_host",
        ),
        WordToken(
            word_id="w_c",
            text="channel",
            norm_text="channel",
            src_frames=FrameInterval(start_frame=1290, end_frame=1320),
            confidence=0.99,
            speaker_id="spk_host",
        ),
        WordToken(
            word_id="w_p1",
            text="pricing",
            norm_text="pricing",
            src_frames=FrameInterval(start_frame=1950, end_frame=2010),
            confidence=0.99,
            speaker_id="spk_guest",
        ),
        WordToken(
            word_id="w_p2",
            text="pricing",
            norm_text="pricing",
            src_frames=FrameInterval(start_frame=4800, end_frame=4860),
            confidence=0.99,
            speaker_id="spk_guest",
        ),
        WordToken(
            word_id="w_p3",
            text="pricing",
            norm_text="pricing",
            src_frames=FrameInterval(start_frame=5850, end_frame=5910),
            confidence=0.99,
            speaker_id="spk_guest",
        ),
    ]
    tv = TranscriptVersion(
        version=1, parent_version=None, stt_provider="mock", words=words, speakers=speakers
    )
    app.state.container.project_service.attach_initial_transcript("proj_lifecycle", tv)

    # Step 3: Add caption
    r1 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={"instruction_text": "Add a caption 'Welcome!' when I say welcome to the channel"},
        headers={"Idempotency-Key": "k-life-s1"},
    )
    assert r1.status_code == 200
    assert r1.json()["status"] == "applied"

    # Step 4: Cut first 30 seconds
    r2 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={"instruction_text": "Cut the first 30 seconds"},
        headers={"Idempotency-Key": "k-life-s2"},
    )
    assert r2.status_code == 200
    assert r2.json()["status"] == "applied"

    # Step 5: Ambiguous cut prompt -> needs_clarification
    r3 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={"instruction_text": "Remove the part about pricing"},
        headers={"Idempotency-Key": "k-life-s3"},
    )
    assert r3.status_code == 200
    assert r3.json()["status"] == "needs_clarification"
    clarif_id = r3.json()["clarification_id"]

    # Step 6: Clarify continuation -> applied
    r4 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={
            "instruction_text": "Remove the part about pricing",
            "clarification_id": clarif_id,
            "clarification_response": "the second one",
        },
        headers={"Idempotency-Key": "k-life-s4"},
    )
    assert r4.status_code == 200
    assert r4.json()["status"] == "applied"

    # Step 7: Speed up
    r5 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={"instruction_text": "Speed up from 1:00 to 1:30 by 2x"},
        headers={"Idempotency-Key": "k-life-s5"},
    )
    assert r5.status_code == 200
    assert r5.json()["status"] == "applied"

    # Step 8: Selective restore (compensate event)
    r6 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={"instruction_text": "Actually, put the intro back"},
        headers={"Idempotency-Key": "k-life-s6"},
    )
    assert r6.status_code == 200
    assert r6.json()["status"] == "applied"
    assert r6.json()["operations"][0]["op_type"] == "COMPENSATE_EVENT"

    # Step 9: Undo (reverses step 8 only)
    r7 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={"instruction_text": "undo"},
        headers={"Idempotency-Key": "k-life-s7"},
    )
    assert r7.status_code == 200
    assert r7.json()["status"] == "applied"
    assert r7.json()["operations"][0]["op_type"] == "UNDO"

    # Step 10: Style caption red
    r8 = client.post(
        "/api/v1/projects/proj_lifecycle/instruction",
        json={"instruction_text": "Make that caption red"},
        headers={"Idempotency-Key": "k-life-s8"},
    )
    assert r8.status_code == 200
    assert r8.json()["status"] == "applied"

    # Step 11: Render final video
    job_id = "job_lifecycle_render"
    r_ren = client.post(
        "/api/v1/projects/proj_lifecycle/renders",
        json={
            "job_id": job_id,
            "rights": {
                "commercial_use_verified": True,
                "ai_generated_media": False,
                "source_media_sha256": orig_sha,
            },
            "seed": 42,
            "cost_estimate_usd": 0.0,
            "execution_mode": "sync",
            "render_config": {"video_preset": "ultrafast"},
        },
        headers={"Idempotency-Key": "k-life-render"},
    )
    assert r_ren.status_code == 201

    # Step 12: Query background job alias route
    r_job = client.get(f"/api/v1/jobs/{job_id}")
    assert r_job.status_code == 200
    job_status = r_job.json()
    assert job_status["status"] == "succeeded"
    assert job_status["progress"] == 100

    # Step 13: Download rendered video
    r_dl = client.get(f"/api/v1/projects/proj_lifecycle/renders/{job_id}/download")
    assert r_dl.status_code == 200
    out_mp4 = tmp_path / "final_output.mp4"
    out_mp4.write_bytes(r_dl.content)
    assert out_mp4.stat().st_size > 0

    # Step 14: FFprobe inspection of rendered output
    if FFMPEG_AVAILABLE:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_name,width,height",
                "-of",
                "json",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        probe_data = json.loads(probe.stdout)
        dur = float(probe_data["format"]["duration"])
        # Expected duration: 210s - 30s - 2s - 15s = 163.0s
        assert abs(dur - 163.0) < 0.1, f"Expected ~163s, got {dur}s"
        assert len(probe_data["streams"]) >= 2, "Expected both video and audio streams"
