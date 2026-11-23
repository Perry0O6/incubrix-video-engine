"""Independent storage transaction, durability, and crash consistency tests for M7.1."""

from __future__ import annotations

import errno
import hashlib
import json
import multiprocessing
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from api import storage as storage_module
from api.app import create_app
from api.config import APISettings
from api.storage import FileSystemProjectStore
from shared.canonical import canonical_json_bytes


def _dummy_source(
    sha256: str | None = None,
    *,
    duration_frames: int = 120,
    has_audio: bool = True,
) -> dict[str, Any]:
    digest = sha256 or hashlib.sha256(b"dummy-storage-media").hexdigest()
    return {
        "media_id": "med_tx_1",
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


def _make_app(tmp_path: Path):
    from fastapi.testclient import TestClient

    settings = APISettings(
        environment="test",
        storage_dir=tmp_path / "storage",
        require_idempotency_key=True,
    )
    app = create_app(settings)
    return TestClient(app)


# -------------------------------------------------------------------------
# Test 1: Corrupt mapping preflight aborts without mutating state (C1)
# -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "corrupt_content",
    [
        "NOT_A_VALID_JSON",
        '["list", "not", "dict"]',
        '{"invalid id with spaces!": "snap_valid"}',
        '{"ev_valid": "invalid snapshot id with spaces!"}',
        '{"ev_valid": 12345}',
        '{"ev_valid": "snap_1", "ev_valid": "snap_2"}',
    ],
)
def test_corrupt_mapping_preflight_aborts_without_mutating_state(
    tmp_path: Path, corrupt_content: str
) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_preflight", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-pf-init"},
    )
    client.post(
        "/api/v1/projects/proj_preflight/analysis",
        json={
            "snapshot_id": "snap_valid",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-pf-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_preflight"
    initial_timeline = (pdir / "timeline.json").read_bytes()
    epath = pdir / "event_evidence.json"
    epath.write_text(corrupt_content, encoding="utf-8")

    r = client.post(
        "/api/v1/projects/proj_preflight/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_valid",
            "operations": [
                {
                    "op_id": "op_pf_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-pf-op"},
    )
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "STORAGE_ERROR"
    assert r.json()["error"]["details"]["reason"] == "corrupt_event_evidence_mapping"

    # Invariants: timeline unchanged, no journal, mapping unchanged, GET /timeline 200
    assert (pdir / "timeline.json").read_bytes() == initial_timeline
    assert not (pdir / ".journal.json").exists()
    assert epath.read_text(encoding="utf-8") == corrupt_content
    r_get = client.get("/api/v1/projects/proj_preflight/timeline")
    assert r_get.status_code == 200


# -------------------------------------------------------------------------
# Test 2: Real crash injection via child processes
# -------------------------------------------------------------------------
def _crash_child_worker(
    storage_dir: Path,
    project_id: str,
    crash_point: str,
    event_id: str,
    snapshot_id: str,
    target_hash: str,
    prev_hash: str,
    new_state_bytes: bytes,
) -> None:
    pdir = storage_dir / "projects" / project_id
    jpath = pdir / ".journal.json"
    journal_payload = canonical_json_bytes(
        {
            "version": 1,
            "project_id": project_id,
            "event_id": event_id,
            "snapshot_id": snapshot_id,
            "target_timeline_hash": target_hash,
            "prev_timeline_hash": prev_hash,
        }
    )
    # Stage journal
    storage_module._atomic_write_bytes(jpath, journal_payload)
    if crash_point == "before_state_write":
        os._exit(9)

    # Write timeline state
    storage_module._atomic_write_bytes(pdir / "timeline.json", new_state_bytes)
    if crash_point == "after_state_write":
        os._exit(9)

    # Write evidence mapping
    epath = pdir / "event_evidence.json"
    storage_module._atomic_write_bytes(
        epath, json.dumps({event_id: snapshot_id}, indent=2).encode("utf-8")
    )
    if crash_point == "after_mapping_write":
        os._exit(9)


def test_crash_injection_before_state_write(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_crash_a", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-ca-init"},
    )
    client.post(
        "/api/v1/projects/proj_crash_a/analysis",
        json={
            "snapshot_id": "snap_ca",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-ca-snap"},
    )
    storage_dir = tmp_path / "storage"
    pdir = storage_dir / "projects" / "proj_crash_a"
    initial_bytes = (pdir / "timeline.json").read_bytes()
    initial_hash = json.loads(initial_bytes.decode("utf-8"))["timeline_hash"]

    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_crash_child_worker,
        args=(
            storage_dir,
            "proj_crash_a",
            "before_state_write",
            "ev_c1",
            "snap_ca",
            "a" * 64,
            initial_hash,
            b"{}",
        ),
    )
    proc.start()
    proc.join(timeout=5)
    assert proc.exitcode == -9 or proc.exitcode == 9

    # Fresh store recovers
    store = FileSystemProjectStore(storage_dir)
    st = store.get("proj_crash_a")
    assert st is not None
    assert st.timeline_hash == initial_hash
    assert not (pdir / ".journal.json").exists()

    # Edit retry succeeds
    r_retry = client.post(
        "/api/v1/projects/proj_crash_a/timeline/operations",
        json={
            "instruction_text": "Cut silence retry",
            "analysis_snapshot_id": "snap_ca",
            "operations": [
                {
                    "op_id": "op_ca_retry",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-ca-retry"},
    )
    assert r_retry.status_code == 200


def test_crash_injection_after_state_write(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_crash_b", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-cb-init"},
    )
    client.post(
        "/api/v1/projects/proj_crash_b/analysis",
        json={
            "snapshot_id": "snap_cb",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-cb-snap"},
    )
    storage_dir = tmp_path / "storage"
    pdir = storage_dir / "projects" / "proj_crash_b"

    # Apply an edit normally first
    r_op = client.post(
        "/api/v1/projects/proj_crash_b/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_cb",
            "operations": [
                {
                    "op_id": "op_cb_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-cb-op1"},
    )
    assert r_op.status_code == 200
    committed_hash = r_op.json()["timeline_hash"]
    event_id = r_op.json()["event_id"]
    new_state_bytes = (pdir / "timeline.json").read_bytes()

    # Reset mapping to empty and crash after state write
    (pdir / "event_evidence.json").write_text("{}", encoding="utf-8")

    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_crash_child_worker,
        args=(
            storage_dir,
            "proj_crash_b",
            "after_state_write",
            event_id,
            "snap_cb",
            committed_hash,
            committed_hash,
            new_state_bytes,
        ),
    )
    proc.start()
    proc.join(timeout=5)

    # Fresh store recovers and rolls forward
    store = FileSystemProjectStore(storage_dir)
    st = store.get("proj_crash_b")
    assert st is not None
    assert st.timeline_hash == committed_hash
    assert not (pdir / ".journal.json").exists()
    assert store.get_event_evidence("proj_crash_b", event_id) == "snap_cb"

    # Undo and redo succeed
    r_undo = client.post(
        "/api/v1/projects/proj_crash_b/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-cb-undo"},
    )
    assert r_undo.status_code == 200
    r_redo = client.post(
        "/api/v1/projects/proj_crash_b/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-cb-redo"},
    )
    assert r_redo.status_code == 200


def test_crash_injection_after_mapping_write(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_crash_c", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-cc-init"},
    )
    client.post(
        "/api/v1/projects/proj_crash_c/analysis",
        json={
            "snapshot_id": "snap_cc",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-cc-snap"},
    )
    storage_dir = tmp_path / "storage"
    pdir = storage_dir / "projects" / "proj_crash_c"

    r_op = client.post(
        "/api/v1/projects/proj_crash_c/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_cc",
            "operations": [
                {
                    "op_id": "op_cc_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-cc-op1"},
    )
    assert r_op.status_code == 200
    committed_hash = r_op.json()["timeline_hash"]
    event_id = r_op.json()["event_id"]
    new_state_bytes = (pdir / "timeline.json").read_bytes()

    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=_crash_child_worker,
        args=(
            storage_dir,
            "proj_crash_c",
            "after_mapping_write",
            event_id,
            "snap_cc",
            committed_hash,
            committed_hash,
            new_state_bytes,
        ),
    )
    proc.start()
    proc.join(timeout=5)

    store = FileSystemProjectStore(storage_dir)
    st = store.get("proj_crash_c")
    assert st is not None
    assert not (pdir / ".journal.json").exists()
    assert store.get_event_evidence("proj_crash_c", event_id) == "snap_cc"


# -------------------------------------------------------------------------
# Test 3: Multi-process contention (6 processes x 3 evidence edits)
# -------------------------------------------------------------------------
def _mp_contention_worker(storage_dir: Path, proc_idx: int) -> None:
    from fastapi.testclient import TestClient

    settings = APISettings(
        environment="test",
        storage_dir=storage_dir,
        require_idempotency_key=True,
    )
    app = create_app(settings)
    client = TestClient(app)

    for edit_idx in range(3):
        snap_id = f"snap_p{proc_idx}_e{edit_idx}"
        sf = proc_idx * 15 + edit_idx * 4
        ef = sf + 2
        r_snap = client.post(
            "/api/v1/projects/proj_mp/analysis",
            json={
                "snapshot_id": snap_id,
                "silence_intervals": [{"start_frame": sf, "end_frame": ef}],
            },
            headers={"Idempotency-Key": f"k-mp-snap-{proc_idx}-{edit_idx}"},
        )
        assert r_snap.status_code == 201

        # Retry loop for Version Conflict (concurrency contention)
        applied = False
        for _ in range(200):
            cur_hash = client.get("/api/v1/projects/proj_mp/timeline").json()["timeline_hash"]
            r_op = client.post(
                "/api/v1/projects/proj_mp/timeline/operations",
                json={
                    "instruction_text": f"P{proc_idx} E{edit_idx}",
                    "expected_timeline_hash": cur_hash,
                    "analysis_snapshot_id": snap_id,
                    "operations": [
                        {
                            "op_id": f"op_p{proc_idx}_e{edit_idx}",
                            "op_type": "REMOVE_SILENCES",
                            "payload": {
                                "min_silence_frames": 1,
                                "keep_pad_frames": 0,
                            },
                        }
                    ],
                },
                headers={"Idempotency-Key": f"k-mp-op-{proc_idx}-{edit_idx}"},
            )
            if r_op.status_code == 200:
                applied = True
                break
            time.sleep(0.05)
        assert applied, f"Process {proc_idx} failed to apply edit {edit_idx}"


def test_multiprocess_contention(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_mp", "source": _dummy_source(duration_frames=300)},
        headers={"Idempotency-Key": "k-mp-init"},
    )
    storage_dir = tmp_path / "storage"

    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_mp_contention_worker, args=(storage_dir, i)) for i in range(6)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=40)
        assert p.exitcode == 0

    pdir = storage_dir / "projects" / "proj_mp"
    store = FileSystemProjectStore(storage_dir)
    mapping = store.get_all_event_evidence("proj_mp")

    # Invariants: 18 edits applied, 18 events, 18 mapping entries, no journal left
    hist = client.get("/api/v1/projects/proj_mp/timeline/history").json()
    audit_events = hist["audit_events"]
    assert len(audit_events) == 18
    assert len(mapping) == 18
    assert not (pdir / ".journal.json").exists()


# -------------------------------------------------------------------------
# Test 4: C3 Re-entrancy regression test (exact user specification)
# -------------------------------------------------------------------------
def test_reentrancy_lock_and_recovery(tmp_path: Path) -> None:
    """Acquire project_lock first. While holding it, create a valid pending journal

    representing a recoverable transaction. Then call store.get(project_id) from the same thread.
    Assert that it completes within three seconds, recovers the journal, and returns the correct state.
    This must test actual nested recovery, not a journal that was already recovered during initial lock acquisition.
    """
    storage_dir = tmp_path / "storage"
    store = FileSystemProjectStore(storage_dir)
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_reentrant", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-re-init"},
    )
    client.post(
        "/api/v1/projects/proj_reentrant/analysis",
        json={
            "snapshot_id": "snap_re",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-re-snap"},
    )
    pdir = storage_dir / "projects" / "proj_reentrant"

    result_container: dict[str, Any] = {}

    def reentrant_action():
        with store.project_lock("proj_reentrant"):
            # Inside project_lock, create a valid pending journal representing a recoverable transaction
            cur_state = store.get("proj_reentrant")
            assert cur_state is not None
            committed_hash = cur_state.timeline_hash

            jpath = pdir / ".journal.json"
            journal_payload = canonical_json_bytes(
                {
                    "version": 1,
                    "project_id": "proj_reentrant",
                    "event_id": "ev_reentrant_nested",
                    "snapshot_id": "snap_re",
                    "target_timeline_hash": committed_hash,
                    "prev_timeline_hash": committed_hash,
                }
            )
            storage_module._atomic_write_bytes(jpath, journal_payload)

            # Call store.get(project_id) from the same thread while holding the lock
            retrieved = store.get("proj_reentrant")
            result_container["retrieved"] = retrieved
            result_container["journal_exists"] = jpath.exists()
            result_container["evidence"] = store.get_event_evidence(
                "proj_reentrant", "ev_reentrant_nested"
            )

    t = threading.Thread(target=reentrant_action)
    t.start()
    t.join(timeout=3.0)
    assert not t.is_alive(), "Re-entrant store.get deadlocked and timed out!"

    assert result_container["retrieved"] is not None
    assert result_container["journal_exists"] is False
    assert result_container["evidence"] == "snap_re"


# -------------------------------------------------------------------------
# Test 5: Post-commit I/O failure recovery
# -------------------------------------------------------------------------
def test_post_commit_io_failure_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_postcommit_io", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-pc-init"},
    )
    client.post(
        "/api/v1/projects/proj_postcommit_io/analysis",
        json={
            "snapshot_id": "snap_pc",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-pc-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_postcommit_io"

    # Monkeypatch writing event_evidence.json to fail (simulating ENOSPC in step 3)
    orig_write = storage_module._atomic_write_bytes

    def mock_write(target: Path, payload: bytes) -> None:
        if target.name == "event_evidence.json":
            raise OSError("Simulated ENOSPC on event_evidence.json")
        orig_write(target, payload)

    monkeypatch.setattr(storage_module, "_atomic_write_bytes", mock_write)

    r_op = client.post(
        "/api/v1/projects/proj_postcommit_io/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_pc",
            "operations": [
                {
                    "op_id": "op_pc_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-pc-op"},
    )
    assert r_op.status_code == 500

    # Next access un-monkeypatched should roll forward
    monkeypatch.undo()
    r_get = client.get("/api/v1/projects/proj_postcommit_io/timeline")
    assert r_get.status_code == 200
    assert not (pdir / ".journal.json").exists()

    store = FileSystemProjectStore(tmp_path / "storage")
    mapping = store.get_all_event_evidence("proj_postcommit_io")
    assert len(mapping) == 1

    # Undo and redo succeed
    r_undo = client.post(
        "/api/v1/projects/proj_postcommit_io/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-pc-undo"},
    )
    assert r_undo.status_code == 200


# -------------------------------------------------------------------------
# Test 6: Journal corruption & mapping validation sanitization matrices
# -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "corrupt_journal",
    [
        "",
        "[]",
        "null",
        '{"missing_hash": true}',
        '{"target_timeline_hash": "not-a-sha"}',
        '{"target_timeline_hash": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "event_id": "ev_1"}',  # missing snapshot_id
        '{"target_timeline_hash": 12345}',
        '{"target_timeline_hash": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "target_timeline_hash": "duplicate"}',
    ],
)
def test_journal_corruption_matrix(tmp_path: Path, corrupt_journal: str) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_cj", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-cj-init"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_cj"
    jpath = pdir / ".journal.json"
    jpath.write_text(corrupt_journal, encoding="utf-8")

    r = client.get("/api/v1/projects/proj_cj/timeline")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "STORAGE_ERROR"
    assert r.json()["error"]["details"]["reason"] == "corrupt_journal_file"
    # Preserved byte-for-byte
    assert jpath.read_text(encoding="utf-8") == corrupt_journal


@pytest.mark.parametrize(
    "corrupt_map",
    [
        "null",
        "12345",
        '"a string not a dict"',
        '{"ev_1": "snap_1", "ev_1": "snap_duplicate"}',
        '{"ev_1": NaN}',
        '{"' + ("a" * 5000) + '": "snap_1"}',
        '{"ev_1\\u0000\\u001b[31m": "snap_1"}',
    ],
)
def test_mapping_validation_matrix_sanitization(tmp_path: Path, corrupt_map: str) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_san", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-san-init"},
    )
    # Add an edit so there is an event in history
    seg_id = client.get("/api/v1/projects/proj_san/timeline").json()["projection"]["segments"][0][
        "segment_instance_id"
    ]
    client.post(
        "/api/v1/projects/proj_san/timeline/operations",
        json={
            "instruction_text": "Cut frames",
            "operations": [
                {
                    "op_id": "op_san_cut",
                    "op_type": "CUT_RANGE",
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 1},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-san-cut"},
    )

    pdir = tmp_path / "storage" / "projects" / "proj_san"
    (pdir / "event_evidence.json").write_text(corrupt_map, encoding="utf-8")

    r = client.post(
        "/api/v1/projects/proj_san/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-san-undo"},
    )
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "corrupt_event_evidence_mapping"
    # Constant message, never echoing raw 5000-char content or escape codes
    assert "a" * 500 not in body["error"]["message"]
    assert "\x1b" not in body["error"]["message"]


# -------------------------------------------------------------------------
# Test 7: Undo / redo / restore leave evidence and journal untouched
# -------------------------------------------------------------------------
def test_undo_redo_restore_leave_evidence_and_journal_untouched(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_immut_ev", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-im-init"},
    )
    client.post(
        "/api/v1/projects/proj_immut_ev/analysis",
        json={
            "snapshot_id": "snap_im",
            "silence_intervals": [{"start_frame": 10, "end_frame": 20}],
        },
        headers={"Idempotency-Key": "k-im-snap"},
    )
    r_op = client.post(
        "/api/v1/projects/proj_immut_ev/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_im",
            "operations": [
                {
                    "op_id": "op_im_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-im-op"},
    )
    assert r_op.status_code == 200
    event_id = r_op.json()["event_id"]

    pdir = tmp_path / "storage" / "projects" / "proj_immut_ev"
    epath = pdir / "event_evidence.json"
    ev_sha_before = hashlib.sha256(epath.read_bytes()).hexdigest()

    # Undo
    client.post(
        "/api/v1/projects/proj_immut_ev/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-im-undo"},
    )
    assert not (pdir / ".journal.json").exists()
    assert hashlib.sha256(epath.read_bytes()).hexdigest() == ev_sha_before

    # Redo
    client.post(
        "/api/v1/projects/proj_immut_ev/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-im-redo"},
    )
    assert not (pdir / ".journal.json").exists()
    assert hashlib.sha256(epath.read_bytes()).hexdigest() == ev_sha_before

    # Restore
    client.post(
        "/api/v1/projects/proj_immut_ev/timeline/restore",
        json={"target_event_id": event_id},
        headers={"Idempotency-Key": "k-im-restore"},
    )
    assert not (pdir / ".journal.json").exists()
    assert hashlib.sha256(epath.read_bytes()).hexdigest() == ev_sha_before


# -------------------------------------------------------------------------
# Test 8: Directory fsync test
# -------------------------------------------------------------------------
def test_fsync_dir_called_on_replace_and_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced_paths: list[Path] = []
    orig_fsync_dir = storage_module._fsync_dir

    def spy_fsync_dir(path: Path) -> None:
        synced_paths.append(path)
        orig_fsync_dir(path)

    monkeypatch.setattr(storage_module, "_fsync_dir", spy_fsync_dir)

    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_fsync", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-fs-init"},
    )
    client.post(
        "/api/v1/projects/proj_fsync/analysis",
        json={
            "snapshot_id": "snap_fs",
            "silence_intervals": [{"start_frame": 10, "end_frame": 20}],
        },
        headers={"Idempotency-Key": "k-fs-snap"},
    )

    synced_paths.clear()
    r_op = client.post(
        "/api/v1/projects/proj_fsync/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_fs",
            "operations": [
                {
                    "op_id": "op_fs_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-fs-op"},
    )
    assert r_op.status_code == 200
    pdir = tmp_path / "storage" / "projects" / "proj_fsync"
    # Parent directory should have been synced multiple times (atomic replace and journal unlink)
    assert pdir in synced_paths
    assert len(synced_paths) >= 3


# -------------------------------------------------------------------------
# Test 9: Lock guard enforcement
# -------------------------------------------------------------------------
def test_lock_guard_enforcement(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_guard", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-guard-init"},
    )
    store = FileSystemProjectStore(tmp_path / "storage")
    valid_state = store.get("proj_guard")
    assert valid_state is not None

    with pytest.raises(RuntimeError) as exc_info:
        store.save_project_edit(valid_state, already_locked=True)
    assert "does not hold project_lock" in str(exc_info.value)

    with pytest.raises(RuntimeError) as exc_info2:
        store.save_event_evidence("proj_guard", "ev_1", "snap_1", already_locked=True)
    assert "does not hold project_lock" in str(exc_info2.value)


# -------------------------------------------------------------------------
# Test 10: C6 Journal state mismatch with prev_timeline_hash
# -------------------------------------------------------------------------
def test_journal_state_mismatch_prev_hash(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_mismatch", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-mm-init"},
    )
    storage_dir = tmp_path / "storage"
    pdir = storage_dir / "projects" / "proj_mismatch"
    jpath = pdir / ".journal.json"

    # Stage journal where neither target nor prev matches current timeline hash
    jpath.write_text(
        json.dumps(
            {
                "version": 1,
                "project_id": "proj_mismatch",
                "event_id": "ev_mm",
                "snapshot_id": "snap_mm",
                "prev_timeline_hash": "1" * 64,
                "target_timeline_hash": "2" * 64,
            }
        ),
        encoding="utf-8",
    )

    # Next access should fail closed with 500 STORAGE_ERROR journal_state_mismatch and keep journal
    r = client.get("/api/v1/projects/proj_mismatch/timeline")
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "journal_state_mismatch"
    assert jpath.exists()


# -------------------------------------------------------------------------
# Test 11: Failure before os.replace() preserves timeline and cleans journal
# -------------------------------------------------------------------------
def test_failure_before_replace_preserves_timeline_and_cleans_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_fail_pre_replace", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-fbr-init"},
    )
    client.post(
        "/api/v1/projects/proj_fail_pre_replace/analysis",
        json={
            "snapshot_id": "snap_fbr",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-fbr-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_fail_pre_replace"
    initial_timeline_bytes = (pdir / "timeline.json").read_bytes()
    initial_hash = json.loads(initial_timeline_bytes)["timeline_hash"]
    jpath = pdir / ".journal.json"
    epath = pdir / "event_evidence.json"

    # Monkeypatch os.open to fail when opening the temporary timeline state file (before replace)
    orig_open = os.open
    open_failed = False

    def failing_open(path: str | bytes | int, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal open_failed
        if isinstance(path, (str, bytes)) and ".timeline.json" in str(path):
            open_failed = True
            raise OSError(errno.ENOSPC, "Simulated disk full opening timeline.tmp")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", failing_open)

    r_op = client.post(
        "/api/v1/projects/proj_fail_pre_replace/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_fbr",
            "operations": [
                {
                    "op_id": "op_fbr_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-fbr-op"},
    )
    assert r_op.status_code == 500
    body = r_op.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "timeline_write_failed"

    # Assertions: replacement did not occur, timeline hash did not advance, journal was cleaned up
    assert open_failed is True
    assert (pdir / "timeline.json").read_bytes() == initial_timeline_bytes
    current_hash = json.loads((pdir / "timeline.json").read_bytes())["timeline_hash"]
    assert current_hash == initial_hash
    assert not jpath.exists()
    assert not epath.exists() or "op_fbr_1" not in epath.read_text(encoding="utf-8")

    # Clean GET confirms timeline remains at initial_hash
    monkeypatch.undo()
    r_get = client.get("/api/v1/projects/proj_fail_pre_replace/timeline")
    assert r_get.status_code == 200
    assert r_get.json()["timeline_hash"] == initial_hash


# -------------------------------------------------------------------------
# Test 12: Directory-fsync failure after timeline replacement preserves journal
# -------------------------------------------------------------------------
def test_directory_fsync_failure_after_replace_preserves_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_post_replace_fail", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-prf-init"},
    )
    client.post(
        "/api/v1/projects/proj_post_replace_fail/analysis",
        json={
            "snapshot_id": "snap_prf",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-prf-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_post_replace_fail"
    initial_hash = json.loads((pdir / "timeline.json").read_bytes())["timeline_hash"]
    jpath = pdir / ".journal.json"

    orig_fsync_dir = storage_module._fsync_dir
    fsync_failed = False

    def failing_fsync_dir(path: Path) -> None:
        nonlocal fsync_failed
        if path == pdir and jpath.exists() and not fsync_failed:
            curr_data = json.loads((pdir / "timeline.json").read_bytes())
            if curr_data["timeline_hash"] != initial_hash:
                fsync_failed = True
                raise OSError(errno.EIO, "Simulated directory fsync failure after replacement")
        orig_fsync_dir(path)

    monkeypatch.setattr(storage_module, "_fsync_dir", failing_fsync_dir)

    r_op = client.post(
        "/api/v1/projects/proj_post_replace_fail/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_prf",
            "operations": [
                {
                    "op_id": "op_prf_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-prf-op"},
    )
    assert r_op.status_code == 500
    body = r_op.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "post_replacement_durability_failure"
    assert fsync_failed is True

    # Assertions:
    # 1. Timeline state was replaced (hash advanced)
    curr_timeline = json.loads((pdir / "timeline.json").read_bytes())
    target_hash = curr_timeline["timeline_hash"]
    assert target_hash != initial_hash

    # 2. Journal was NOT deleted and matches target hash
    assert jpath.exists()
    journal_data = json.loads(jpath.read_bytes())
    assert journal_data["target_timeline_hash"] == target_hash
    assert journal_data["prev_timeline_hash"] == initial_hash
    assert journal_data["snapshot_id"] == "snap_prf"

    # 3. Evidence mapping was not yet written for this event
    assert not (pdir / "event_evidence.json").exists() or journal_data["event_id"] not in (
        pdir / "event_evidence.json"
    ).read_text(encoding="utf-8")


# -------------------------------------------------------------------------
# Test 13: Recovery with target timeline hash completes mapping and removes journal
# -------------------------------------------------------------------------
def test_recovery_with_target_hash_completes_mapping_and_removes_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test_directory_fsync_failure_after_replace_preserves_journal(tmp_path, monkeypatch)
    pdir = tmp_path / "storage" / "projects" / "proj_post_replace_fail"
    jpath = pdir / ".journal.json"
    epath = pdir / "event_evidence.json"
    assert jpath.exists()

    journal_data = json.loads(jpath.read_bytes())
    event_id = journal_data["event_id"]
    snapshot_id = journal_data["snapshot_id"]
    target_hash = journal_data["target_timeline_hash"]

    # Undo monkeypatch so normal storage operations proceed
    monkeypatch.undo()

    # Trigger recovery via GET /timeline
    client = _make_app(tmp_path)
    r_get = client.get("/api/v1/projects/proj_post_replace_fail/timeline")
    assert r_get.status_code == 200
    assert r_get.json()["timeline_hash"] == target_hash

    # Assertions:
    # 1. Journal has been safely removed
    assert not jpath.exists()

    # 2. Evidence mapping has been completed and persisted
    assert epath.is_file()
    store = FileSystemProjectStore(tmp_path / "storage")
    assert store.get_event_evidence("proj_post_replace_fail", event_id) == snapshot_id

    # 3. Timeline operations (undo/redo) succeed because evidence is intact
    r_undo = client.post(
        "/api/v1/projects/proj_post_replace_fail/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-prf-undo"},
    )
    assert r_undo.status_code == 200
    assert not jpath.exists()


# -------------------------------------------------------------------------
# Test 14: Failure during journal cleanup does not silently report success
# -------------------------------------------------------------------------
def test_journal_cleanup_failure_does_not_silently_report_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_cleanup_fail", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-cf-init"},
    )
    client.post(
        "/api/v1/projects/proj_cleanup_fail/analysis",
        json={
            "snapshot_id": "snap_cf",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-cf-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_cleanup_fail"
    jpath = pdir / ".journal.json"

    # Part A: Normal Step 4 journal cleanup failure
    orig_unlink = Path.unlink

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == ".journal.json":
            raise OSError(errno.EACCES, "Simulated EACCES unlinking journal")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    r_op = client.post(
        "/api/v1/projects/proj_cleanup_fail/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_cf",
            "operations": [
                {
                    "op_id": "op_cf_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-cf-op"},
    )
    assert r_op.status_code == 500
    body = r_op.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "journal_cleanup_failed"
    assert jpath.exists()

    # Part B: Abort-time journal cleanup failure
    monkeypatch.undo()
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_abort_cf", "source": _dummy_source()},
        headers={"Idempotency-Key": "k-acf-init"},
    )
    client.post(
        "/api/v1/projects/proj_abort_cf/analysis",
        json={
            "snapshot_id": "snap_acf",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-acf-snap"},
    )
    pdir_abort = tmp_path / "storage" / "projects" / "proj_abort_cf"
    jpath_abort = pdir_abort / ".journal.json"

    orig_atomic_write = storage_module._atomic_write_bytes

    def fail_write_and_unlink(target: Path, payload: bytes) -> None:
        if target.name == "timeline.json":
            raise OSError(errno.EIO, "Write failed before replace")
        orig_atomic_write(target, payload)

    def failing_unlink_abort(self: Path, missing_ok: bool = False) -> None:
        if self.name == ".journal.json":
            raise OSError(errno.EPERM, "Simulated EPERM unlinking journal during abort")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(storage_module, "_atomic_write_bytes", fail_write_and_unlink)
    monkeypatch.setattr(Path, "unlink", failing_unlink_abort)

    r_abort = client.post(
        "/api/v1/projects/proj_abort_cf/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_acf",
            "operations": [
                {
                    "op_id": "op_acf_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-acf-op"},
    )
    assert r_abort.status_code == 500
    body_abort = r_abort.json()
    assert body_abort["error"]["code"] == "STORAGE_ERROR"
    assert body_abort["error"]["details"]["reason"] == "journal_cleanup_failed"
    assert jpath_abort.exists()


# -------------------------------------------------------------------------
# Test 15: Permission errors and EBADF are propagated by _fsync_dir()
# -------------------------------------------------------------------------
def test_fsync_dir_propagates_permission_errors_and_ebadf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. EACCES on os.open
    def mock_open_eacces(*args: Any, **kwargs: Any) -> int:
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "open", mock_open_eacces)
    with pytest.raises(OSError) as exc_info:
        storage_module._fsync_dir(tmp_path)
    assert exc_info.value.errno == errno.EACCES

    # 2. EPERM on os.open
    def mock_open_eperm(*args: Any, **kwargs: Any) -> int:
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "open", mock_open_eperm)
    with pytest.raises(OSError) as exc_info:
        storage_module._fsync_dir(tmp_path)
    assert exc_info.value.errno == errno.EPERM

    # 3. EBADF on os.fsync
    monkeypatch.undo()
    closed_fds: list[int] = []
    orig_close = os.close

    def spy_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    def mock_fsync_ebadf(fd: int) -> None:
        raise OSError(errno.EBADF, "Bad file descriptor")

    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(os, "fsync", mock_fsync_ebadf)

    with pytest.raises(OSError) as exc_info:
        storage_module._fsync_dir(tmp_path)
    assert exc_info.value.errno == errno.EBADF
    # Verify descriptor cleanup in finally block
    assert len(closed_fds) == 1


# -------------------------------------------------------------------------
# Test 16: Unsupported directory-fsync errors remain tolerated
# -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "err",
    sorted({errno.EINVAL, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)}),
)
def test_fsync_dir_tolerates_unsupported_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: int
) -> None:
    def mock_open(*args: Any, **kwargs: Any) -> int:
        raise OSError(err, f"Not supported error {err}")

    monkeypatch.setattr(os, "open", mock_open)
    assert storage_module._fsync_dir(tmp_path) is None


@pytest.mark.parametrize(
    "err",
    sorted({errno.EINVAL, errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP)}),
)
def test_fsync_dir_tolerates_unsupported_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: int
) -> None:
    closed_fds: list[int] = []
    orig_close = os.close

    def spy_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    def mock_fsync(fd: int) -> None:
        raise OSError(err, f"Fsync not supported error {err}")

    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(os, "fsync", mock_fsync)

    assert storage_module._fsync_dir(tmp_path) is None
    assert len(closed_fds) == 1
