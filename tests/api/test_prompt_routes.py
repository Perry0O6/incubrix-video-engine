"""HTTP-level API route tests for M8.2 prompt instruction endpoint."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from shared.contracts import ErrorCode, InstructionResponse


def _dummy_source(
    sha256: str | None = None,
    *,
    duration_frames: int = 60,
    has_audio: bool = False,
) -> dict[str, Any]:
    digest = sha256 or hashlib.sha256(b"dummy-media").hexdigest()
    return {
        "media_id": "med_prompt_api",
        "sha256": digest,
        "width": 128,
        "height": 64,
        "fps": {"num": 30, "den": 1},
        "duration_frames": duration_frames,
        "sample_rate": 48_000,
        "duration_samples": duration_frames * 1600 if has_audio else 0,
        "has_audio": has_audio,
        "was_vfr": False,
    }


def _make_app(tmp_path: Path, **overrides: Any) -> TestClient:
    storage_dir = tmp_path / "storage"
    media_root = tmp_path / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    overrides.setdefault("allow_legacy_source_media_refs", True)
    settings = APISettings(
        environment="test",
        storage_dir=storage_dir,
        media_root=media_root,
        **overrides,
    )
    return TestClient(create_app(settings), raise_server_exceptions=False)


def test_successful_instruction_execution(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    r_create = client.post(
        "/api/v1/projects",
        json={"project_id": "proj_inst_1", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-c-1"},
    )
    assert r_create.status_code == 201

    # Execute instruction: cut first 1s (30 frames)
    r_inst = client.post(
        "/api/v1/projects/proj_inst_1/instruction",
        json={"instruction_text": "cut first 1s"},
        headers={"Idempotency-Key": "k-i-1"},
    )
    assert r_inst.status_code == 200

    # Validate against strict InstructionResponse contract using JSON deserialization
    resp = InstructionResponse.model_validate_json(r_inst.text)
    assert resp.status == "applied"
    assert resp.before_duration_frames == 60
    assert resp.after_duration_frames == 30
    assert resp.duration_s == 1.0
    assert len(resp.operations) == 1
    assert resp.operations[0].op_type == "CUT_RANGE"
    assert resp.question is None
    assert resp.options == []
    assert resp.clarification_id is None
    assert resp.rejection_code is None
    assert resp.rejection_reason is None

    # Verify state was mutated on the timeline
    r_tl = client.get("/api/v1/projects/proj_inst_1/timeline")
    assert r_tl.status_code == 200
    tl = r_tl.json()
    assert tl["projection"]["duration_frames"] == 30
    assert tl["timeline_hash"] == resp.timeline_hash
    assert len(tl["history"]["audit_events"]) == 1

    # Verify backward compatible "instruction" field alias
    r_inst2 = client.post(
        "/api/v1/projects/proj_inst_1/instruction",
        json={"instruction": "cut last 0.5s"},
        headers={"Idempotency-Key": "k-i-2"},
    )
    assert r_inst2.status_code == 200
    resp2 = InstructionResponse.model_validate_json(r_inst2.text)
    assert resp2.status == "applied"
    assert resp2.after_duration_frames == 15


def test_clarification_response_and_continuation(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    tv = {
        "version": 1,
        "stt_provider": "mock",
        "words": [
            {
                "word_id": "w_001",
                "text": "hello",
                "norm_text": "hello",
                "src_frames": {"start_frame": 0, "end_frame": 15},
                "confidence": 0.95,
            },
            {
                "word_id": "w_002",
                "text": "world",
                "norm_text": "world",
                "src_frames": {"start_frame": 15, "end_frame": 30},
                "confidence": 0.95,
            },
            {
                "word_id": "w_003",
                "text": "hello",
                "norm_text": "hello",
                "src_frames": {"start_frame": 30, "end_frame": 45},
                "confidence": 0.95,
            },
        ],
    }
    r_create = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_clarif_1",
            "source": _dummy_source(duration_frames=60, has_audio=True),
            "transcript_version": tv,
        },
        headers={"Idempotency-Key": "k-c-clarif"},
    )
    assert r_create.status_code == 201

    r_tl_before = client.get("/api/v1/projects/proj_clarif_1/timeline").json()
    initial_hash = r_tl_before["timeline_hash"]

    # Step 1: ambiguous request triggers clarification
    r_clarif = client.post(
        "/api/v1/projects/proj_clarif_1/instruction",
        json={"instruction_text": "mute word hello"},
        headers={"Idempotency-Key": "k-i-clarif-1"},
    )
    assert r_clarif.status_code == 200
    c_resp = InstructionResponse.model_validate_json(r_clarif.text)
    assert c_resp.status == "needs_clarification"
    assert c_resp.question is not None and "hello" in c_resp.question
    assert len(c_resp.options) == 3  # All occurrences + Occurrence 1 + Occurrence 2
    assert c_resp.clarification_id is not None
    assert c_resp.operations == []
    assert c_resp.before_duration_frames == 60
    assert c_resp.after_duration_frames == 60
    assert c_resp.rejection_code is None
    assert c_resp.rejection_reason is None

    # Invariant: clarifications MUST NEVER mutate timeline state or history
    r_tl_after_clarif = client.get("/api/v1/projects/proj_clarif_1/timeline").json()
    assert r_tl_after_clarif["timeline_hash"] == initial_hash
    assert len(r_tl_after_clarif["history"]["audit_events"]) == 0

    # Step 2: send continuation resolving clarification
    chosen_option = c_resp.options[0]  # "All occurrences"
    r_resolved = client.post(
        "/api/v1/projects/proj_clarif_1/instruction",
        json={
            "instruction_text": "mute word hello",
            "clarification_id": c_resp.clarification_id,
            "clarification_response": chosen_option,
        },
        headers={"Idempotency-Key": "k-i-clarif-2"},
    )
    assert r_resolved.status_code == 200
    res_resp = InstructionResponse.model_validate_json(r_resolved.text)
    assert res_resp.status == "applied"
    assert len(res_resp.operations) == 1
    assert res_resp.operations[0].op_type == "MUTE_WORDS"
    assert res_resp.after_duration_frames == 60

    # Timeline mutated after resolution
    r_tl_final = client.get("/api/v1/projects/proj_clarif_1/timeline").json()
    assert len(r_tl_final["history"]["audit_events"]) == 1


def test_rejected_instruction(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_rej_1", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-c-rej"},
    )
    initial_hash = client.get("/api/v1/projects/proj_rej_1/timeline").json()["timeline_hash"]

    # 1. Unsupported instruction -> rejected with INVALID_REQUEST
    r_rej1 = client.post(
        "/api/v1/projects/proj_rej_1/instruction",
        json={"instruction_text": "fly to the moon"},
        headers={"Idempotency-Key": "k-i-rej-1"},
    )
    assert r_rej1.status_code == 200
    resp1 = InstructionResponse.model_validate_json(r_rej1.text)
    assert resp1.status == "rejected"
    assert resp1.rejection_code == ErrorCode.INVALID_REQUEST
    assert resp1.rejection_reason is not None
    assert resp1.operations == []
    assert resp1.before_duration_frames == 60
    assert resp1.after_duration_frames == 60

    # 2. Out-of-bounds cut range -> rejected with INVALID_TIME_RANGE
    r_rej2 = client.post(
        "/api/v1/projects/proj_rej_1/instruction",
        json={"instruction_text": "cut 10s to 12s"},
        headers={"Idempotency-Key": "k-i-rej-2"},
    )
    assert r_rej2.status_code == 200
    resp2 = InstructionResponse.model_validate_json(r_rej2.text)
    assert resp2.status == "rejected"
    assert resp2.rejection_code == ErrorCode.INVALID_TIME_RANGE

    # 3. Nonexistent transcript word -> rejected with IMPOSSIBLE_OPERATION
    r_rej3 = client.post(
        "/api/v1/projects/proj_rej_1/instruction",
        json={"instruction_text": "mute word nonexistent"},
        headers={"Idempotency-Key": "k-i-rej-3"},
    )
    assert r_rej3.status_code == 200
    resp3 = InstructionResponse.model_validate_json(r_rej3.text)
    assert resp3.status == "rejected"
    assert resp3.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    # Invariant: rejections MUST NEVER mutate timeline state or history
    tl_after = client.get("/api/v1/projects/proj_rej_1/timeline").json()
    assert tl_after["timeline_hash"] == initial_hash
    assert len(tl_after["history"]["audit_events"]) == 0


def test_snapshot_backed_instruction(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    tv = {
        "version": 1,
        "stt_provider": "mock",
        "words": [
            {
                "word_id": "w_001",
                "text": "hello",
                "norm_text": "hello",
                "src_frames": {"start_frame": 0, "end_frame": 20},
                "confidence": 0.95,
            },
            {
                "word_id": "w_002",
                "text": "um",
                "norm_text": "um",
                "src_frames": {"start_frame": 20, "end_frame": 40},
                "confidence": 0.95,
            },
            {
                "word_id": "w_003",
                "text": "world",
                "norm_text": "world",
                "src_frames": {"start_frame": 40, "end_frame": 60},
                "confidence": 0.95,
            },
        ],
    }
    client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_snap_1",
            "source": _dummy_source(duration_frames=60, has_audio=True),
            "transcript_version": tv,
        },
        headers={"Idempotency-Key": "k-c-snap"},
    )

    # Register snapshot with filler word
    r_snap = client.post(
        "/api/v1/projects/proj_snap_1/analysis",
        json={
            "snapshot_id": "snap_fil_01",
            "transcript_version": 1,
            "filler_word_ids": ["w_002"],
            "filler_word_ids_by_version": {"1": ["w_002"]},
        },
        headers={"Idempotency-Key": "k-s-snap"},
    )
    assert r_snap.status_code == 201

    # Execute REMOVE_FILLERS using snapshot
    r_inst = client.post(
        "/api/v1/projects/proj_snap_1/instruction",
        json={
            "instruction_text": "remove fillers",
            "analysis_snapshot_id": "snap_fil_01",
        },
        headers={"Idempotency-Key": "k-i-snap"},
    )
    assert r_inst.status_code == 200
    resp = InstructionResponse.model_validate_json(r_inst.text)
    assert resp.status == "applied"
    assert len(resp.operations) == 1
    assert resp.operations[0].op_type == "REMOVE_FILLERS"
    assert resp.after_duration_frames == 40


def test_invalid_snapshot_handling(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_bad_snap", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-c-badsnap"},
    )
    initial_hash = client.get("/api/v1/projects/proj_bad_snap/timeline").json()["timeline_hash"]

    # 1. Non-existent snapshot ID -> 404 with ErrorEnvelope
    r_inst_404 = client.post(
        "/api/v1/projects/proj_bad_snap/instruction",
        json={
            "instruction_text": "remove fillers",
            "analysis_snapshot_id": "snap_nonexistent_999",
        },
        headers={"Idempotency-Key": "k-i-badsnap-1"},
    )
    assert r_inst_404.status_code == 404
    err_404 = r_inst_404.json()["error"]
    assert err_404["code"] == ErrorCode.INVALID_REQUEST.value

    # 2. Evidence-required instruction without snapshot ID -> 200 with status="rejected"
    r_inst_rej = client.post(
        "/api/v1/projects/proj_bad_snap/instruction",
        json={"instruction_text": "remove fillers"},
        headers={"Idempotency-Key": "k-i-badsnap-2"},
    )
    assert r_inst_rej.status_code == 200
    resp_rej = InstructionResponse.model_validate_json(r_inst_rej.text)
    assert resp_rej.status == "rejected"
    assert resp_rej.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION
    assert "AnalysisSnapshot" in (resp_rej.rejection_reason or "")

    # Invariant: zero mutation in both cases
    tl = client.get("/api/v1/projects/proj_bad_snap/timeline").json()
    assert tl["timeline_hash"] == initial_hash
    assert len(tl["history"]["audit_events"]) == 0


def test_idempotent_replay_and_conflict(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_idem_1", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-c-idem"},
    )

    req_body = {"instruction_text": "cut first 1s"}

    # 1. First execution
    r1 = client.post(
        "/api/v1/projects/proj_idem_1/instruction",
        json=req_body,
        headers={"Idempotency-Key": "k-inst-idem-1"},
    )
    assert r1.status_code == 200
    assert "Idempotency-Replayed" not in r1.headers
    body1 = r1.json()
    assert body1["status"] == "applied"
    assert body1["after_duration_frames"] == 30

    # 2. Idempotent replay with identical key and payload
    r2 = client.post(
        "/api/v1/projects/proj_idem_1/instruction",
        json=req_body,
        headers={"Idempotency-Key": "k-inst-idem-1"},
    )
    assert r2.status_code == 200
    assert r2.headers.get("Idempotency-Replayed") == "true"
    assert r2.json() == body1

    # Verify cut was NOT applied a second time (duration remains 30, not 0)
    tl = client.get("/api/v1/projects/proj_idem_1/timeline").json()
    assert tl["projection"]["duration_frames"] == 30

    # 3. Conflict: same key with different request payload
    r3 = client.post(
        "/api/v1/projects/proj_idem_1/instruction",
        json={"instruction_text": "speed up 2x"},
        headers={"Idempotency-Key": "k-inst-idem-1"},
    )
    assert r3.status_code == 409
    err = r3.json()["error"]
    assert err["code"] == ErrorCode.IDEMPOTENCY_CONFLICT.value


def test_timeline_hash_conflict(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_hash_conf_1", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-c-hconf"},
    )
    initial_hash = client.get("/api/v1/projects/proj_hash_conf_1/timeline").json()["timeline_hash"]

    # Execute with invalid expected_timeline_hash
    stale_hash = "f" * 64
    r_conf = client.post(
        "/api/v1/projects/proj_hash_conf_1/instruction",
        json={
            "instruction_text": "cut first 1s",
            "expected_timeline_hash": stale_hash,
        },
        headers={"Idempotency-Key": "k-i-hconf"},
    )
    assert r_conf.status_code == 409
    err = r_conf.json()["error"]
    assert err["code"] == ErrorCode.VERSION_CONFLICT.value

    # Invariant: zero mutation
    tl = client.get("/api/v1/projects/proj_hash_conf_1/timeline").json()
    assert tl["timeline_hash"] == initial_hash
    assert len(tl["history"]["audit_events"]) == 0


def test_http_validation_and_errors(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_val_1", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-c-val"},
    )

    # 1. Missing instruction text -> 422
    r_empty = client.post(
        "/api/v1/projects/proj_val_1/instruction",
        json={},
        headers={"Idempotency-Key": "k-i-val-1"},
    )
    assert r_empty.status_code == 422
    assert r_empty.json()["error"]["code"] == ErrorCode.INVALID_REQUEST.value

    # 2. Nonexistent project -> 404
    r_not_found = client.post(
        "/api/v1/projects/proj_nonexistent_xyz/instruction",
        json={"instruction_text": "cut first 1s"},
        headers={"Idempotency-Key": "k-i-val-2"},
    )
    assert r_not_found.status_code == 404
    assert r_not_found.json()["error"]["code"] == ErrorCode.PROJECT_NOT_FOUND.value

    # 3. Instruction text too long (> 2000 chars) -> 422
    r_too_long = client.post(
        "/api/v1/projects/proj_val_1/instruction",
        json={"instruction_text": "a" * 2001},
        headers={"Idempotency-Key": "k-i-val-3"},
    )
    assert r_too_long.status_code == 422

    # 4. Malformed Idempotency-Key -> 400
    r_bad_key = client.post(
        "/api/v1/projects/proj_val_1/instruction",
        json={"instruction_text": "cut first 1s"},
        headers={"Idempotency-Key": "invalid key with spaces!@#"},
    )
    assert r_bad_key.status_code == 400
    assert r_bad_key.json()["error"]["code"] == ErrorCode.INVALID_REQUEST.value
