"""Comprehensive M7 API test suite covering all 18 required scenarios."""

from __future__ import annotations

import asyncio
import copy
import fcntl
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from api import storage as storage_module
from api.app import _RequestSizeLimitMiddleware, create_app
from api.config import APISettings
from api.errors import http_status_for_error_code
from api.idempotency import FileBackedIdempotencyStore, execute_idempotent
from api.schemas import SubmitOperationsRequest
from api.storage import FileSystemProjectStore, validate_event_evidence_mapping
from renderer.probe import compute_file_sha256
from shared.contracts import AppError, ErrorCode, ErrorEnvelope, OpType

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _dummy_source(
    sha256: str | None = None,
    *,
    duration_frames: int = 60,
    has_audio: bool = False,
) -> dict[str, Any]:
    digest = sha256 or hashlib.sha256(b"dummy-media").hexdigest()
    return {
        "media_id": "med_api_1",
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


def _parse_envelope(payload: Any) -> ErrorEnvelope:
    if isinstance(payload, (str, bytes)):
        return ErrorEnvelope.model_validate_json(payload)
    return ErrorEnvelope.model_validate(payload, strict=False)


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


# ---------------------------------------------------------------------------
# 1–3. App Factory, Health, Readiness & Configuration Validation
# ---------------------------------------------------------------------------
def test_app_factory_health_and_readiness(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert "X-Request-ID" in r_health.headers

    # Readiness with missing ffmpeg binary MUST report 503 not_ready
    bad_client = _make_app(tmp_path / "bad", ffmpeg_bin="nonexistent_ffmpeg_xyz")
    r_not_ready = bad_client.get("/api/v1/ready")
    assert r_not_ready.status_code == 503
    body = r_not_ready.json()
    assert body["status"] == "not_ready"
    ffmpeg_check = next(c for c in body["checks"] if c["name"] == "ffmpeg")
    assert ffmpeg_check["ok"] is False

    if FFMPEG_AVAILABLE:
        r_ready = client.get("/api/v1/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["status"] == "ready"


def test_invalid_configuration_rejected(tmp_path: Path) -> None:
    # Wildcard CORS forbidden in production
    with pytest.raises(ValueError, match="production"):
        APISettings(environment="production", cors_origins=["*"])

    # Invalid port rejected
    with pytest.raises(ValueError):
        APISettings(port=70000)

    # storage_dir pointing to a regular file rejected
    regular_file = tmp_path / "not_a_dir"
    regular_file.write_bytes(b"x")
    with pytest.raises(ValueError, match="directory"):
        APISettings(storage_dir=regular_file)


# ---------------------------------------------------------------------------
# 4–9. Projects, Timeline, Operations, History, Error Mapping & Envelopes
# ---------------------------------------------------------------------------
def test_project_timeline_operations_history_and_errors(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    create_body = {"project_id": "proj_1", "source": _dummy_source()}

    r_create = client.post(
        "/api/v1/projects", json=create_body, headers={"Idempotency-Key": "k-create-1"}
    )
    assert r_create.status_code == 201
    summary = r_create.json()
    assert summary["project_id"] == "proj_1"
    assert summary["duration_frames"] == 60

    # Retrieve project & full timeline
    assert client.get("/api/v1/projects/proj_1").status_code == 200
    r_tl = client.get("/api/v1/projects/proj_1/timeline")
    assert r_tl.status_code == 200
    initial_hash = r_tl.json()["timeline_hash"]

    # Missing project -> 404 PROJECT_NOT_FOUND with valid ErrorEnvelope
    r_404 = client.get("/api/v1/projects/proj_missing")
    assert r_404.status_code == 404
    env_404 = _parse_envelope(r_404.json())
    assert env_404.error.code == ErrorCode.PROJECT_NOT_FOUND

    # Valid edit operation (CUT_RANGE [10, 20))
    seg_id = r_tl.json()["projection"]["segments"][0]["segment_instance_id"]
    op_payload = {
        "instruction_text": "Cut frames 10 to 20",
        "expected_timeline_hash": initial_hash,
        "operations": [
            {
                "op_id": "op_cut_1",
                "op_type": "CUT_RANGE",
                "payload": {
                    "target_slices": [
                        {
                            "segment_instance_id": seg_id,
                            "src_frames": {"start_frame": 10, "end_frame": 20},
                        }
                    ],
                    "snap_to_silence": False,
                },
            }
        ],
    }
    r_op = client.post(
        "/api/v1/projects/proj_1/timeline/operations",
        json=op_payload,
        headers={"Idempotency-Key": "k-op-1"},
    )
    assert r_op.status_code == 200, r_op.text
    op_resp = r_op.json()
    assert op_resp["before_duration_frames"] == 60
    assert op_resp["after_duration_frames"] == 50
    assert op_resp["event_id"] is not None

    # History endpoint reflects recorded event
    r_hist = client.get("/api/v1/projects/proj_1/timeline/history")
    assert r_hist.status_code == 200
    assert op_resp["event_id"] in r_hist.json()["audit_events"]

    # Undo -> restores 60 frames; Redo -> back to 50 frames
    r_undo = client.post(
        "/api/v1/projects/proj_1/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-undo-1"},
    )
    assert r_undo.status_code == 200
    assert r_undo.json()["after_duration_frames"] == 60

    r_redo = client.post(
        "/api/v1/projects/proj_1/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-redo-1"},
    )
    assert r_redo.status_code == 200
    assert r_redo.json()["after_duration_frames"] == 50

    # Invalid operation (out-of-range cut -> 400 INVALID_TIME_RANGE)
    curr_seg_id = client.get("/api/v1/projects/proj_1/timeline").json()["projection"]["segments"][
        0
    ]["segment_instance_id"]
    bad_op = {
        "instruction_text": "Invalid cut",
        "operations": [
            {
                "op_id": "op_bad_1",
                "op_type": "CUT_RANGE",
                "payload": {
                    "target_slices": [
                        {
                            "segment_instance_id": curr_seg_id,
                            "src_frames": {"start_frame": 500, "end_frame": 600},
                        }
                    ],
                    "snap_to_silence": False,
                },
            }
        ],
    }
    r_bad = client.post(
        "/api/v1/projects/proj_1/timeline/operations",
        json=bad_op,
        headers={"Idempotency-Key": "k-op-bad"},
    )
    assert r_bad.status_code == 400, r_bad.text
    env_bad = _parse_envelope(r_bad.json())
    assert env_bad.error.code == ErrorCode.INVALID_TIME_RANGE

    # Stale expected_timeline_hash -> 409 VERSION_CONFLICT
    r_ver = client.post(
        "/api/v1/projects/proj_1/timeline/operations",
        json={**op_payload, "operations": [{**op_payload["operations"][0], "op_id": "op_cut_2"}]},
        headers={"Idempotency-Key": "k-op-stale"},
    )
    assert r_ver.status_code == 409
    assert _parse_envelope(r_ver.json()).error.code == ErrorCode.VERSION_CONFLICT

    # Domain error-to-HTTP mapping spot checks
    assert http_status_for_error_code(ErrorCode.PROJECT_NOT_FOUND) == 404
    assert http_status_for_error_code(ErrorCode.IDEMPOTENCY_CONFLICT) == 409
    assert http_status_for_error_code(ErrorCode.FILE_TOO_LARGE) == 413
    assert http_status_for_error_code(ErrorCode.INTERNAL_ERROR) == 500


# ---------------------------------------------------------------------------
# 10–14. Idempotency Replay, Conflict, Concurrency, Bad Headers & Size Limit
# ---------------------------------------------------------------------------
def test_idempotency_replay_conflict_headers_and_oversized_request(tmp_path: Path) -> None:
    client = _make_app(tmp_path, max_request_bytes=4096)
    body = {"project_id": "proj_idem", "source": _dummy_source()}

    # Missing header -> 400
    r_miss = client.post("/api/v1/projects", json=body)
    assert r_miss.status_code == 400
    assert _parse_envelope(r_miss.json()).error.code == ErrorCode.INVALID_REQUEST

    # Malformed header (whitespace/illegal chars) -> 400
    r_bad_hdr = client.post(
        "/api/v1/projects", json=body, headers={"Idempotency-Key": "bad key with spaces!"}
    )
    assert r_bad_hdr.status_code == 400

    # First creation -> 201; identical replay -> 201 + Idempotency-Replayed: true
    r1 = client.post("/api/v1/projects", json=body, headers={"Idempotency-Key": "idem-1"})
    assert r1.status_code == 201
    assert r1.headers.get("Idempotency-Replayed") is None

    r2 = client.post("/api/v1/projects", json=body, headers={"Idempotency-Key": "idem-1"})
    assert r2.status_code == 201
    assert r2.headers.get("Idempotency-Replayed") == "true"
    assert r2.json() == r1.json()

    # Same key with different payload -> 409 IDEMPOTENCY_CONFLICT
    diff_body = {"project_id": "proj_idem", "source": _dummy_source(duration_frames=90)}
    r_conflict = client.post(
        "/api/v1/projects", json=diff_body, headers={"Idempotency-Key": "idem-1"}
    )
    assert r_conflict.status_code == 409
    assert _parse_envelope(r_conflict.json()).error.code == (ErrorCode.IDEMPOTENCY_CONFLICT)

    # Oversized request body -> 413 FILE_TOO_LARGE
    huge_payload = {"instruction_text": "x" * 5000, "operations": []}
    r_big = client.post(
        "/api/v1/projects/proj_idem/timeline/operations",
        json=huge_payload,
        headers={"Idempotency-Key": "idem-big"},
    )
    assert r_big.status_code == 413
    assert _parse_envelope(r_big.json()).error.code == ErrorCode.FILE_TOO_LARGE


def test_concurrent_duplicate_idempotent_requests(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    settings = APISettings(environment="test", storage_dir=storage_dir)
    app = create_app(settings)

    # Inject a brief delay into create_project to deterministically overlap two concurrent calls
    orig_create = app.state.container.project_service.create_project
    started = threading.Event()

    def _slow_create(req: Any) -> Any:
        started.set()
        time.sleep(0.15)
        return orig_create(req)

    app.state.container.project_service.create_project = _slow_create  # type: ignore[method-assign]
    client = TestClient(app, raise_server_exceptions=False)
    body = {"project_id": "proj_race", "source": _dummy_source()}

    def _call() -> int:
        return client.post(
            "/api/v1/projects", json=body, headers={"Idempotency-Key": "race-key-1"}
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_call)
        started.wait(timeout=2.0)
        f2 = pool.submit(_call)
        statuses = sorted([f1.result(), f2.result()])

    assert statuses == [201, 409]


# ---------------------------------------------------------------------------
# 16–18. Render Endpoints, Manifest/Artifact Retrieval & OpenAPI 3.1 Consistency
# ---------------------------------------------------------------------------
def test_render_async_deferred_path_traversal_and_sync_e2e(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    media_root = tmp_path / "media"
    src_mp4 = media_root / "clip.mp4"

    if FFMPEG_AVAILABLE:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=128x64:r=30/1:d=0.4",
                "-frames:v",
                "12",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(src_mp4),
            ],
            check=True,
        )
        src_sha = compute_file_sha256(src_mp4)
    else:
        src_mp4.write_bytes(b"placeholder")
        src_sha = compute_file_sha256(src_mp4)

    r_proj = client.post(
        "/api/v1/projects",
        json={"project_id": "proj_ren", "source": _dummy_source(src_sha, duration_frames=12)},
        headers={"Idempotency-Key": "k-ren-proj"},
    )
    assert r_proj.status_code == 201

    base_render_req = {
        "job_id": "job_m7_1",
        "source_media_ref": "clip.mp4",
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": src_sha,
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "render_config": {"video_preset": "ultrafast"},
    }

    # Async mode -> 501 explicitly deferred to M9
    r_async = client.post(
        "/api/v1/projects/proj_ren/renders",
        json={**base_render_req, "execution_mode": "async"},
        headers={"Idempotency-Key": "k-ren-async"},
    )
    assert r_async.status_code == 501
    assert _parse_envelope(r_async.json()).error.details["reason"] == (
        "async_execution_deferred_to_m9"
    )

    # Path traversal blocked -> 400
    r_trav = client.post(
        "/api/v1/projects/proj_ren/renders",
        json={**base_render_req, "source_media_ref": "../../etc/passwd"},
        headers={"Idempotency-Key": "k-ren-trav"},
    )
    assert r_trav.status_code == 400
    assert _parse_envelope(r_trav.json()).error.details["reason"] == ("path_traversal_blocked")

    if FFMPEG_AVAILABLE:
        r_sync = client.post(
            "/api/v1/projects/proj_ren/renders",
            json={**base_render_req, "execution_mode": "sync"},
            headers={"Idempotency-Key": "k-ren-sync"},
        )
        assert r_sync.status_code == 201, r_sync.text
        sync_body = r_sync.json()
        assert sync_body["job"]["status"] == "succeeded"
        assert sync_body["output_sha256"] is not None

        # Job status, manifest, and sanitized artifact metadata (no local paths!)
        assert client.get("/api/v1/projects/proj_ren/renders/job_m7_1").status_code == 200
        r_man = client.get("/api/v1/projects/proj_ren/renders/job_m7_1/manifest")
        assert r_man.status_code == 200
        assert r_man.json()["verification"]["verified"] is True

        r_art = client.get("/api/v1/projects/proj_ren/renders/job_m7_1/artifact")
        assert r_art.status_code == 200
        assert str(tmp_path) not in r_art.text


def _resolve_param(param: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    if "$ref" in param:
        ref_name = param["$ref"].split("/")[-1]
        return dict(root["components"]["parameters"][ref_name])
    return param


def _extract_schema_name(content: dict[str, Any] | None) -> str | None:
    if not content:
        return None
    schema = content.get("application/json", {}).get("schema", {})
    ref = schema.get("$ref")
    if isinstance(ref, str):
        return ref.split("/")[-1]
    return None


def _find_all_refs(data: Any, path: str = "") -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            if k == "$ref" and isinstance(v, str):
                refs.append((path, v))
            else:
                refs.extend(_find_all_refs(v, f"{path}.{k}" if path else k))
    elif isinstance(data, list):
        for i, item in enumerate(data):
            refs.extend(_find_all_refs(item, f"{path}[{i}]"))
    return refs


def _resolve_schema(schema: Any, root: dict[str, Any], seen: set[str] | None = None) -> Any:
    if seen is None:
        seen = set()
    if isinstance(schema, dict):
        if "$ref" in schema and isinstance(schema["$ref"], str) and schema["$ref"].startswith("#/"):
            ref = schema["$ref"]
            if ref in seen:
                return {"$ref": ref}
            parts = ref[2:].split("/")
            curr: Any = root
            for part in parts:
                curr = curr[part]
            return _resolve_schema(curr, root, seen | {ref})
        return {k: _resolve_schema(v, root, seen) for k, v in schema.items()}
    elif isinstance(schema, list):
        return [_resolve_schema(x, root, seen) for x in schema]
    return schema


def _assert_schema_structures_match(
    schema_name: str, committed_root: dict[str, Any], generated_root: dict[str, Any]
) -> None:
    c_schema = committed_root["components"]["schemas"].get(schema_name)
    g_schema = generated_root["components"]["schemas"].get(schema_name)
    assert c_schema is not None, f"Schema '{schema_name}' missing from committed components.schemas"
    assert g_schema is not None, f"Schema '{schema_name}' missing from generated components.schemas"
    c_resolved = _resolve_schema(c_schema, committed_root)
    g_resolved = _resolve_schema(g_schema, generated_root)
    assert c_resolved == g_resolved, (
        f"Schema structure mismatch on component schema '{schema_name}':\n"
        f"committed: {c_resolved}\n"
        f"generated: {g_resolved}"
    )


def test_openapi_3_1_contract_consistency(tmp_path: Path) -> None:
    app = create_app(APISettings(environment="test", storage_dir=tmp_path / "storage"))
    generated = app.openapi()
    assert generated["openapi"].startswith("3.1.")

    spec_path = Path(__file__).resolve().parents[2] / "openapi.yaml"
    committed = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert committed["openapi"] == "3.1.0"

    gen_ops = {
        (path, method.lower())
        for path, methods in generated["paths"].items()
        for method in methods
        if method.lower() in {"get", "post", "put", "patch", "delete"}
    }
    com_ops = {
        (path, method.lower())
        for path, methods in committed["paths"].items()
        for method in methods
        if method.lower() in {"get", "post", "put", "patch", "delete"}
    }
    assert com_ops == gen_ops, (
        f"Operations mismatch: committed={sorted(com_ops - gen_ops)}, generated={sorted(gen_ops - com_ops)}"
    )

    for path, method in sorted(gen_ops):
        g_op = generated["paths"][path][method]
        c_op = committed["paths"][path][method]

        # 1. Compare operation IDs
        assert c_op.get("operationId") == g_op.get("operationId"), (
            f"operationId mismatch on {method.upper()} {path}: "
            f"committed={c_op.get('operationId')}, generated={g_op.get('operationId')}"
        )

        # 2. Verify parameter names and locations (path, header, query)
        g_params = {
            (p["name"], p["in"])
            for p in (_resolve_param(x, generated) for x in g_op.get("parameters", []))
        }
        c_params = {
            (p["name"], p["in"])
            for p in (_resolve_param(x, committed) for x in c_op.get("parameters", []))
        }
        assert c_params == g_params, (
            f"Parameter mismatch on {method.upper()} {path}: "
            f"committed={c_params}, generated={g_params}"
        )

        # 3. Verify requestBody presence and application/json schema references
        assert ("requestBody" in c_op) == ("requestBody" in g_op), (
            f"requestBody presence mismatch on {method.upper()} {path}: "
            f"committed={'requestBody' in c_op}, generated={'requestBody' in g_op}"
        )
        if "requestBody" in g_op:
            g_req_ref = _extract_schema_name(g_op["requestBody"].get("content"))
            c_req_ref = _extract_schema_name(c_op["requestBody"].get("content"))
            assert (c_req_ref is not None) == (g_req_ref is not None), (
                f"requestBody schema $ref presence mismatch on {method.upper()} {path}: "
                f"committed={c_req_ref}, generated={g_req_ref}"
            )
            assert c_req_ref == g_req_ref, (
                f"Request schema mismatch on {method.upper()} {path}: "
                f"committed={c_req_ref}, generated={g_req_ref}"
            )

        # 4. Verify exact equality of response status codes and typed response schema $ref names (including 422)
        g_codes = set(g_op.get("responses", {}).keys())
        c_codes = set(c_op.get("responses", {}).keys())
        assert c_codes == g_codes, (
            f"Response status codes mismatch on {method.upper()} {path}: "
            f"committed={c_codes}, generated={g_codes}"
        )
        for code in g_codes:
            c_ref = _extract_schema_name(c_op["responses"][code].get("content"))
            g_ref = _extract_schema_name(g_op["responses"][code].get("content"))
            assert (c_ref is not None) == (g_ref is not None), (
                f"Response {code} schema $ref presence mismatch on {method.upper()} {path}: "
                f"committed={c_ref}, generated={g_ref}"
            )
            if c_ref is not None and g_ref is not None:
                assert c_ref == g_ref, (
                    f"Response {code} schema mismatch on {method.upper()} {path}: "
                    f"committed={c_ref}, generated={g_ref}"
                )

    # 5. Ensure every local $ref in openapi.yaml resolves
    all_refs = _find_all_refs(committed)
    for path_expr, ref in all_refs:
        if ref.startswith("#/"):
            parts = ref[2:].split("/")
            curr = committed
            for part in parts:
                assert isinstance(curr, dict) and part in curr, (
                    f"Unresolved local $ref '{ref}' at '{path_expr}': missing '{part}' in committed openapi.yaml"
                )
                curr = curr[part]

    # 6. Compare committed component schema definitions against FastAPI generated schemas
    com_schemas = set(committed.get("components", {}).get("schemas", {}).keys())
    gen_schemas = set(generated.get("components", {}).get("schemas", {}).keys())
    assert com_schemas == gen_schemas, (
        f"Component schemas set mismatch:\n"
        f"committed - generated = {com_schemas - gen_schemas}\n"
        f"generated - committed = {gen_schemas - com_schemas}"
    )
    for schema_name in sorted(gen_schemas):
        _assert_schema_structures_match(schema_name, committed, generated)


def test_openapi_schema_drift_detection(tmp_path: Path) -> None:
    """Regression test proving schema drift is caught when a component schema definition is altered."""
    app = create_app(APISettings(environment="test", storage_dir=tmp_path / "storage"))
    generated = app.openapi()
    spec_path = Path(__file__).resolve().parents[2] / "openapi.yaml"
    committed = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    # Deliberately mutate a schema in a deep copy
    tampered = copy.deepcopy(committed)
    tampered["components"]["schemas"]["HealthResponse"]["properties"]["status"]["const"] = (
        "altered_status"
    )

    with pytest.raises(AssertionError, match="Schema structure mismatch"):
        _assert_schema_structures_match("HealthResponse", tampered, generated)


# ---------------------------------------------------------------------------
# 19. Correction 1 — Bounded Pure-ASGI Request Size Limit (Zero Unbounded Buffering)
# ---------------------------------------------------------------------------
def test_bounded_asgi_request_size_limit_streaming_and_edge_cases() -> None:
    async def _echo_app(scope: Any, receive: Any, send: Any) -> None:
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            if msg["type"] == "http.request":
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
        total = sum(len(c) for c in chunks)
        body = json.dumps({"received_bytes": total}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    mw = _RequestSizeLimitMiddleware(_echo_app, max_request_bytes=100)

    def _run_asgi(
        chunks: list[bytes], headers: list[tuple[bytes, bytes]] | None = None
    ) -> tuple[int, dict[str, Any], int]:
        consumed = 0
        sent: list[dict[str, Any]] = []

        async def _receive() -> dict[str, Any]:
            nonlocal consumed
            if consumed < len(chunks):
                chunk = chunks[consumed]
                consumed += 1
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": consumed < len(chunks),
                }
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg: dict[str, Any]) -> None:
            sent.append(msg)

        scope = {"type": "http", "method": "POST", "path": "/test", "headers": headers or []}
        asyncio.run(mw(scope, _receive, _send))
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        raw_body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return status, json.loads(raw_body.decode("utf-8")), consumed

    # 1. Empty body -> 200
    st_empty, body_empty, _ = _run_asgi([b""])
    assert st_empty == 200 and body_empty["received_bytes"] == 0

    # 2. Normal request below limit -> 200
    st_ok, body_ok, _ = _run_asgi([b"a" * 50], [(b"content-length", b"50")])
    assert st_ok == 200 and body_ok["received_bytes"] == 50

    # 3. Request exactly at limit -> 200
    st_eq, body_eq, _ = _run_asgi([b"b" * 100], [(b"content-length", b"100")])
    assert st_eq == 200 and body_eq["received_bytes"] == 100

    # 4. Request above limit WITH Content-Length -> 413 immediately (0 chunks consumed!)
    st_cl, body_cl, cons_cl = _run_asgi([b"c" * 200], [(b"content-length", b"200")])
    assert st_cl == 413 and cons_cl == 0
    assert _parse_envelope(body_cl).error.code == ErrorCode.FILE_TOO_LARGE

    # 5. Request above limit WITHOUT Content-Length (single chunk) -> 413
    st_nocl, body_nocl, cons_nocl = _run_asgi([b"d" * 101])
    assert st_nocl == 413 and cons_nocl == 1
    assert _parse_envelope(body_nocl).error.code == ErrorCode.FILE_TOO_LARGE

    # 6. Streamed/chunked 10-chunk body (60 bytes each = 600 bytes) -> stops on chunk 2!
    st_stream, body_stream, cons_stream = _run_asgi([b"e" * 60 for _ in range(10)])
    assert st_stream == 413
    assert cons_stream == 2, f"Expected stop on chunk 2, but consumed {cons_stream} chunks"
    assert _parse_envelope(body_stream).error.code == ErrorCode.FILE_TOO_LARGE

    # 7. Malformed Content-Length -> 400 INVALID_REQUEST
    st_badcl, body_badcl, cons_badcl = _run_asgi([b"x"], [(b"content-length", b"not-a-number")])
    assert st_badcl == 400 and cons_badcl == 0
    assert _parse_envelope(body_badcl).error.code == ErrorCode.INVALID_REQUEST


# ---------------------------------------------------------------------------
# 20. Correction 2 — Cross-Process Multiprocessing Idempotency & Crash Recovery
# ---------------------------------------------------------------------------
def _mp_worker_execute(
    storage_dir_str: str,
    counter_path_str: str,
    scope: str,
    key: str,
    payload: dict[str, Any],
    sleep_sec: float,
    result_queue: Any,
) -> None:
    store = FileBackedIdempotencyStore(Path(storage_dir_str))
    counter_path = Path(counter_path_str)

    def _op() -> tuple[int, dict[str, Any]]:
        with counter_path.open("a", encoding="utf-8") as fh:
            fh.write("1\n")
            fh.flush()
        time.sleep(sleep_sec)
        return 201, {"created": True, "payload": payload}

    try:
        outcome = execute_idempotent(
            store,
            scope=scope,
            raw_key=key,
            required=True,
            request_payload=payload,
            operation=_op,
        )
        result_queue.put(("ok", outcome.status_code, outcome.replayed))
    except AppError as exc:
        result_queue.put(("err", exc.http_status, exc.detail.code.value, exc.detail.retryable))


def _mp_worker_crash_while_holding_lock(
    storage_dir_str: str, scope: str, key: str, fp: str
) -> None:
    store = FileBackedIdempotencyStore(Path(storage_dir_str))
    store.begin(scope, key, fp)
    os._exit(1)  # Simulate abrupt SIGKILL / process crash while holding flock


def _mp_render_crash_worker(storage_dir_str: str, project_id: str, job_id: str) -> None:
    from api.storage import FileSystemRenderStore
    from shared.contracts import JobStatusResponse

    store = FileSystemRenderStore(Path(storage_dir_str))
    with store.job_reservation(project_id, job_id):
        running_job = JobStatusResponse(
            job_id=job_id,
            project_id=project_id,
            job_type="render",
            status="running",
            progress=0,
            result=None,
            error=None,
        )
        store.save_job(running_job)
        os._exit(1)


def _mp_render_hold_worker(
    storage_dir_str: str,
    project_id: str,
    job_id: str,
    ready_event: Any,
    release_event: Any,
    error_queue: Any,
) -> None:
    from api.storage import FileSystemRenderStore

    try:
        store = FileSystemRenderStore(Path(storage_dir_str))
        with store.job_reservation(project_id, job_id):
            ready_event.set()
            if not release_event.wait(timeout=15):
                raise TimeoutError("Worker timed out waiting for release signal.")
    except Exception as exc:  # noqa: BLE001
        error_queue.put((type(exc).__name__, str(exc)))
        ready_event.set()


def _mp_render_attempt_worker(
    storage_dir_str: str,
    project_id: str,
    job_id: str,
    result_queue: Any,
) -> None:
    from api.storage import FileSystemRenderStore
    from shared.contracts import AppError

    try:
        store = FileSystemRenderStore(Path(storage_dir_str))
        with store.job_reservation(project_id, job_id):
            result_queue.put(("ok", None))
    except AppError as exc:
        result_queue.put(
            (
                "app_err",
                exc.http_status,
                exc.detail.code.value,
                exc.detail.retryable,
                exc.detail.details.get("reason"),
                exc.detail.details.get("job_id"),
            )
        )
    except Exception as exc:  # noqa: BLE001
        result_queue.put(("exc", type(exc).__name__, str(exc)))


def test_cross_process_idempotency_concurrency_mismatch_and_crash_recovery(
    tmp_path: Path,
) -> None:
    ctx = multiprocessing.get_context("spawn")
    storage_dir = tmp_path / "mp_store"
    counter_file = tmp_path / "exec_count.log"
    q: Any = ctx.Queue()
    payload = {"project_id": "proj_mp_1"}

    # 1. Two independent processes submitting identical (scope, key, payload) concurrently
    p1 = ctx.Process(
        target=_mp_worker_execute,
        args=(str(storage_dir), str(counter_file), "create:p1", "mp-key-1", payload, 0.25, q),
    )
    p2 = ctx.Process(
        target=_mp_worker_execute,
        args=(str(storage_dir), str(counter_file), "create:p1", "mp-key-1", payload, 0.25, q),
    )
    p1.start()
    time.sleep(0.05)
    p2.start()
    p1.join(timeout=10.0)
    p2.join(timeout=10.0)
    assert p1.exitcode == 0 and p2.exitcode == 0

    results = [q.get(timeout=2.0), q.get(timeout=2.0)]
    exec_lines = counter_file.read_text(encoding="utf-8").splitlines()
    assert len(exec_lines) == 1, f"Protected op must execute at most once, ran {len(exec_lines)}x"
    # One succeeds (201, replayed=False); other gets retryable 409 in-progress OR 201 replay
    assert ("ok", 201, False) in results
    other = next(r for r in results if r != ("ok", 201, False))
    assert other in {("err", 409, "IDEMPOTENCY_CONFLICT", True), ("ok", 201, True)}

    # 2. Cross-process reuse of same key with a DIFFERENT payload -> non-retryable 409 conflict
    q_diff: Any = ctx.Queue()
    p3 = ctx.Process(
        target=_mp_worker_execute,
        args=(
            str(storage_dir),
            str(counter_file),
            "create:p1",
            "mp-key-1",
            {"project_id": "proj_mp_DIFFERENT"},
            0.0,
            q_diff,
        ),
    )
    p3.start()
    p3.join(timeout=10.0)
    assert p3.exitcode == 0
    assert q_diff.get(timeout=2.0) == ("err", 409, "IDEMPOTENCY_CONFLICT", False)
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 1

    # 3. Crash recovery: worker exits abruptly holding flock -> kernel releases lock cleanly
    fp = hashlib.sha256(b"crash-test").hexdigest()
    p_crash = ctx.Process(
        target=_mp_worker_crash_while_holding_lock,
        args=(str(storage_dir), "create:crash", "crash-key-1", fp),
    )
    p_crash.start()
    p_crash.join(timeout=10.0)
    assert p_crash.exitcode == 1

    store_after = FileBackedIdempotencyStore(storage_dir)
    out = execute_idempotent(
        store_after,
        scope="create:crash",
        raw_key="crash-key-1",
        required=True,
        request_payload={"recovered": True},
        operation=lambda: (201, {"recovered": True}),
    )
    assert out.status_code == 201 and out.replayed is False


# ---------------------------------------------------------------------------
# 21. Correction 3 — Fail Closed on Corrupt Idempotency Records
# ---------------------------------------------------------------------------
CORRUPT_RECORD_CASES: list[tuple[str, str]] = [
    ("invalid_json", "{not valid json"),
    (
        "missing_fingerprint",
        json.dumps({"status_code": 201, "body": {}, "expires_at": time.time() + 60}),
    ),
    (
        "missing_body",
        json.dumps({"fingerprint": "a" * 64, "status_code": 201, "expires_at": time.time() + 60}),
    ),
    (
        "missing_status_code",
        json.dumps({"fingerprint": "a" * 64, "body": {}, "expires_at": time.time() + 60}),
    ),
    (
        "invalid_expires_at_string",
        json.dumps(
            {"fingerprint": "a" * 64, "status_code": 201, "body": {}, "expires_at": "invalid"}
        ),
    ),
    (
        "negative_expires_at",
        json.dumps({"fingerprint": "a" * 64, "status_code": 201, "body": {}, "expires_at": -5.0}),
    ),
    (
        "boolean_expires_at",
        json.dumps({"fingerprint": "a" * 64, "status_code": 201, "body": {}, "expires_at": True}),
    ),
]


@pytest.mark.parametrize("case_name,corrupt_content", CORRUPT_RECORD_CASES)
def test_corrupt_idempotency_record_fails_closed_without_executing_or_overwriting(
    case_name: str,
    corrupt_content: str,
    tmp_path: Path,
) -> None:
    store = FileBackedIdempotencyStore(tmp_path / "corrupt_store")
    slot = store._slot_id("create:p1", f"corrupt-key-{case_name}")
    rec_path = store._record_path(slot)
    rec_path.write_text(corrupt_content, encoding="utf-8")

    executed = False

    def _must_not_run() -> tuple[int, dict[str, Any]]:
        nonlocal executed
        executed = True
        return 201, {"should": "never run"}

    with pytest.raises(AppError) as exc_info:
        execute_idempotent(
            store,
            scope="create:p1",
            raw_key=f"corrupt-key-{case_name}",
            required=True,
            request_payload={"x": 1},
            operation=_must_not_run,
        )

    assert executed is False
    assert exc_info.value.http_status == 500
    assert exc_info.value.detail.code == ErrorCode.STORAGE_ERROR
    assert exc_info.value.detail.details.get("reason") == "corrupt_idempotency_record"
    # Ensure no path or raw content leak in message or details
    assert str(rec_path) not in exc_info.value.detail.message
    assert str(tmp_path) not in exc_info.value.detail.message
    assert corrupt_content not in exc_info.value.detail.message
    assert str(rec_path) not in str(exc_info.value.detail.details)
    assert str(tmp_path) not in str(exc_info.value.detail.details)
    assert corrupt_content not in str(exc_info.value.detail.details)
    assert rec_path.read_text(encoding="utf-8") == corrupt_content


@pytest.mark.parametrize("case_name,corrupt_content", CORRUPT_RECORD_CASES)
def test_corrupt_idempotency_record_fails_closed_via_api(
    case_name: str,
    corrupt_content: str,
    tmp_path: Path,
) -> None:
    client = _make_app(tmp_path)
    idem_dir = tmp_path / "storage" / "idempotency"
    idem_dir.mkdir(parents=True, exist_ok=True)

    project_id = f"proj_corrupt_{case_name}"
    idem_key = f"key-corrupt-{case_name}"
    # Project route computes scope as f"create_project:{project_id}"
    slot_id = hashlib.sha256(f"create_project:{project_id}\x00{idem_key}".encode()).hexdigest()
    rec_path = idem_dir / f"{slot_id}.json"
    rec_path.write_text(corrupt_content, encoding="utf-8")

    body = {"project_id": project_id, "source": _dummy_source()}
    r = client.post("/api/v1/projects", json=body, headers={"Idempotency-Key": idem_key})

    assert r.status_code == 500
    env = _parse_envelope(r.json())
    assert env.error.code == ErrorCode.STORAGE_ERROR
    assert env.error.details.get("reason") == "corrupt_idempotency_record"
    assert str(rec_path) not in r.text
    assert str(tmp_path) not in r.text
    assert corrupt_content not in r.text
    assert rec_path.read_text(encoding="utf-8") == corrupt_content

    # Verify project was never created
    assert not (tmp_path / "storage" / "projects" / project_id).exists()


# ---------------------------------------------------------------------------
# 22. Correction 4 — Non-Mutating Operation-Type Normalization Tests
# ---------------------------------------------------------------------------
def test_submit_operations_request_normalization_accepts_valid_string_op_type() -> None:
    payload = {
        "instruction_text": "Valid cut",
        "operations": [
            {
                "op_id": "op_cut_valid_1",
                "op_type": "CUT_RANGE",
                "payload": {
                    "target_slices": [
                        {
                            "segment_instance_id": "seg_0001",
                            "src_frames": {"start_frame": 10, "end_frame": 20},
                        }
                    ],
                    "snap_to_silence": False,
                },
            }
        ],
    }
    req = SubmitOperationsRequest.model_validate(payload)
    assert req.operations[0].op_type == OpType.CUT_RANGE
    assert req.operations[0].op_id == "op_cut_valid_1"


def test_submit_operations_request_normalization_rejects_unknown_op_type() -> None:
    payload = {
        "instruction_text": "Invalid op",
        "operations": [
            {
                "op_id": "op_bad_unknown_1",
                "op_type": "COMPLETELY_UNKNOWN_OP_TYPE",
                "payload": {},
            }
        ],
    }
    with pytest.raises(ValueError):
        SubmitOperationsRequest.model_validate(payload)


def test_submit_operations_request_normalization_does_not_mutate_caller_input() -> None:
    inner_op = {
        "op_id": "op_cut_nomut_1",
        "op_type": "CUT_RANGE",
        "payload": {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 10, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    }
    outer_payload = {
        "instruction_text": "Non-mutating test",
        "operations": [inner_op],
    }

    orig_inner = copy.deepcopy(inner_op)
    orig_outer = copy.deepcopy(outer_payload)

    req = SubmitOperationsRequest.model_validate(outer_payload)
    assert req.operations[0].op_type == OpType.CUT_RANGE

    # Caller dictionaries must remain identical in content and types
    assert outer_payload == orig_outer
    assert inner_op == orig_inner
    assert isinstance(inner_op["op_type"], str)
    assert inner_op["op_type"] == "CUT_RANGE"
    assert outer_payload["operations"][0]["op_type"] == "CUT_RANGE"


# ---------------------------------------------------------------------------
# 23. Correction 5 — Wheel Packaging Includes Full API Package
# ---------------------------------------------------------------------------
def test_wheel_build_includes_api_package(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dist_dir = tmp_path / "dist"
    cmd = [
        sys.executable,
        "-m",
        "build",
        "--wheel",
        "--no-isolation",
        "--outdir",
        str(dist_dir),
    ]
    subprocess.run(cmd, cwd=repo_root, check=True, capture_output=True)

    wheels = list(dist_dir.glob("*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {dist_dir}, found {wheels}"
    whl_path = wheels[0]
    with zipfile.ZipFile(whl_path) as zf:
        names = set(zf.namelist())

    expected_api_files = {
        "api/__init__.py",
        "api/app.py",
        "api/config.py",
        "api/dependencies.py",
        "api/errors.py",
        "api/idempotency.py",
        "api/logging.py",
        "api/schemas.py",
        "api/storage.py",
        "api/routes/__init__.py",
        "api/routes/health.py",
        "api/routes/projects.py",
        "api/routes/renders.py",
        "api/routes/timeline.py",
        "api/services/__init__.py",
        "api/services/projects.py",
        "api/services/renders.py",
    }
    missing = expected_api_files - names
    assert not missing, f"Built wheel {whl_path.name} is missing expected API files: {missing}"


# ---------------------------------------------------------------------------
# 24. Correction 6 — Render Job Concurrency, Reservation & Crash Recovery
# ---------------------------------------------------------------------------
def test_concurrent_render_job_reservation_rejects_second_request(tmp_path: Path) -> None:
    if not FFMPEG_AVAILABLE:
        pytest.skip("FFmpeg required for concurrent render reservation test")

    client = _make_app(tmp_path)
    media_root = tmp_path / "media"
    src_mp4 = media_root / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=128x64:r=30/1:d=0.4",
            "-frames:v",
            "12",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(src_mp4),
        ],
        check=True,
    )
    src_sha = compute_file_sha256(src_mp4)

    r_proj = client.post(
        "/api/v1/projects",
        json={"project_id": "proj_ren_conc", "source": _dummy_source(src_sha, duration_frames=12)},
        headers={"Idempotency-Key": "k-proj-conc"},
    )
    assert r_proj.status_code == 201

    render_req = {
        "job_id": "job_conc_1",
        "source_media_ref": "clip.mp4",
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": src_sha,
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "execution_mode": "sync",
        "render_config": {"video_preset": "ultrafast"},
    }

    results: list[tuple[int, dict[str, Any]]] = []
    barrier = threading.Barrier(2)

    def _submit(key: str) -> None:
        barrier.wait()
        res = client.post(
            "/api/v1/projects/proj_ren_conc/renders",
            json=render_req,
            headers={"Idempotency-Key": key},
        )
        results.append((res.status_code, res.json()))

    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(_submit, "key-render-1")
        f2 = executor.submit(_submit, "key-render-2")
        f1.result()
        f2.result()

    statuses = [st for st, _ in results]
    assert 201 in statuses, f"Expected one 201 response, got: {statuses}"
    assert 409 in statuses, f"Expected one 409 conflict, got: {statuses}"

    conflict_body = next(body for st, body in results if st == 409)
    envelope = _parse_envelope(conflict_body)
    assert envelope.error.code == ErrorCode.VERSION_CONFLICT
    assert envelope.error.details.get("reason") in {"job_in_progress", "job_already_exists"}

    success_body = next(body for st, body in results if st == 201)
    orig_output_sha256 = success_body["output_sha256"]
    assert orig_output_sha256 is not None

    # Subsequent request with a new idempotency key must be rejected with 409 (job_already_exists)
    r_third = client.post(
        "/api/v1/projects/proj_ren_conc/renders",
        json=render_req,
        headers={"Idempotency-Key": "key-render-3"},
    )
    assert r_third.status_code == 409
    envelope3 = _parse_envelope(r_third.json())
    assert envelope3.error.code == ErrorCode.VERSION_CONFLICT
    assert envelope3.error.details.get("reason") == "job_already_exists"

    # Verify output and manifest were not overwritten
    r_manifest = client.get("/api/v1/projects/proj_ren_conc/renders/job_conc_1/manifest")
    assert r_manifest.status_code == 200
    assert r_manifest.json()["digests"]["output_sha256"] == orig_output_sha256


def test_render_failure_persists_failed_state_and_releases_reservation(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    media_root = tmp_path / "media"
    corrupt_mp4 = media_root / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not-a-valid-mp4-stream")
    corrupt_sha = compute_file_sha256(corrupt_mp4)

    r_proj = client.post(
        "/api/v1/projects",
        json={"project_id": "proj_fail", "source": _dummy_source(corrupt_sha, duration_frames=12)},
        headers={"Idempotency-Key": "k-proj-fail"},
    )
    assert r_proj.status_code == 201

    render_req = {
        "job_id": "job_fail_1",
        "source_media_ref": "corrupt.mp4",
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": corrupt_sha,
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "execution_mode": "sync",
        "render_config": {"video_preset": "ultrafast"},
    }

    r_render = client.post(
        "/api/v1/projects/proj_fail/renders",
        json=render_req,
        headers={"Idempotency-Key": "k-ren-fail-1"},
    )
    assert r_render.status_code in {400, 500}

    r_job = client.get("/api/v1/projects/proj_fail/renders/job_fail_1")
    assert r_job.status_code == 200
    job_body = r_job.json()
    assert job_body["status"] == "failed"
    assert job_body["error"] is not None
    assert job_body["result"] is None

    from api.storage import FileSystemRenderStore

    store = FileSystemRenderStore(tmp_path / "storage")
    assert store.is_job_active("proj_fail", "job_fail_1") is False

    r_retry = client.post(
        "/api/v1/projects/proj_fail/renders",
        json=render_req,
        headers={"Idempotency-Key": "k-ren-fail-2"},
    )
    assert r_retry.status_code == 409
    envelope = _parse_envelope(r_retry.json())
    assert envelope.error.code == ErrorCode.VERSION_CONFLICT
    assert envelope.error.details.get("reason") == "job_already_exists"


def test_render_process_crash_releases_os_lock_and_marks_stale_job_failed(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    storage_dir = tmp_path / "storage"
    media_root = tmp_path / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    dummy_mp4 = media_root / "dummy.mp4"
    dummy_mp4.write_bytes(b"dummy")
    dummy_sha = compute_file_sha256(dummy_mp4)

    client = _make_app(tmp_path)
    r_proj = client.post(
        "/api/v1/projects",
        json={"project_id": "proj_crash", "source": _dummy_source(dummy_sha, duration_frames=12)},
        headers={"Idempotency-Key": "k-proj-crash"},
    )
    assert r_proj.status_code == 201

    proc = ctx.Process(
        target=_mp_render_crash_worker,
        args=(str(storage_dir), "proj_crash", "job_crash_1"),
    )
    proc.start()
    proc.join(timeout=10)
    assert proc.exitcode != 0

    from api.storage import FileSystemRenderStore

    store = FileSystemRenderStore(storage_dir)
    assert store.is_job_active("proj_crash", "job_crash_1") is False

    r_job = client.get("/api/v1/projects/proj_crash/renders/job_crash_1")
    assert r_job.status_code == 200
    body = r_job.json()
    assert body["status"] == "failed"
    assert body["error"]["details"]["reason"] == "process_crashed"

    r_manifest = client.get("/api/v1/projects/proj_crash/renders/job_crash_1/manifest")
    assert r_manifest.status_code == 404

    render_req = {
        "job_id": "job_crash_1",
        "source_media_ref": "dummy.mp4",
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": dummy_sha,
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "execution_mode": "sync",
        "render_config": {"video_preset": "ultrafast"},
    }
    r_submit = client.post(
        "/api/v1/projects/proj_crash/renders",
        json=render_req,
        headers={"Idempotency-Key": "k-ren-crash-retry"},
    )
    assert r_submit.status_code == 409
    envelope = _parse_envelope(r_submit.json())
    assert envelope.error.code == ErrorCode.VERSION_CONFLICT
    assert envelope.error.details.get("reason") == "job_already_exists"


def test_stale_running_job_cannot_be_mistaken_or_overwritten(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    storage_dir = tmp_path / "storage"
    media_root = tmp_path / "media"
    dummy_mp4 = media_root / "dummy.mp4"
    dummy_mp4.write_bytes(b"dummy")
    dummy_sha = compute_file_sha256(dummy_mp4)

    r_proj = client.post(
        "/api/v1/projects",
        json={"project_id": "proj_stale", "source": _dummy_source(dummy_sha, duration_frames=12)},
        headers={"Idempotency-Key": "k-proj-stale"},
    )
    assert r_proj.status_code == 201

    job_dir = storage_dir / "renders" / "proj_stale" / "job_stale_1"
    job_dir.mkdir(parents=True, exist_ok=True)
    from shared.canonical import canonical_json_bytes
    from shared.contracts import JobStatusResponse

    stale_job = JobStatusResponse(
        job_id="job_stale_1",
        project_id="proj_stale",
        job_type="render",
        status="running",
        progress=0,
        result=None,
        error=None,
    )
    (job_dir / "job.json").write_bytes(canonical_json_bytes(stale_job))
    dummy_artifact = b"original-unmodified-output-bytes"
    (job_dir / "output.mp4").write_bytes(dummy_artifact)

    r_job = client.get("/api/v1/projects/proj_stale/renders/job_stale_1")
    assert r_job.status_code == 200
    assert r_job.json()["status"] == "failed"
    assert r_job.json()["error"]["details"]["reason"] == "process_crashed"

    r_manifest = client.get("/api/v1/projects/proj_stale/renders/job_stale_1/manifest")
    assert r_manifest.status_code == 404

    render_req = {
        "job_id": "job_stale_1",
        "source_media_ref": "dummy.mp4",
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": dummy_sha,
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "execution_mode": "sync",
        "render_config": {"video_preset": "ultrafast"},
    }
    r_submit = client.post(
        "/api/v1/projects/proj_stale/renders",
        json=render_req,
        headers={"Idempotency-Key": "k-ren-stale"},
    )
    assert r_submit.status_code == 409
    envelope = _parse_envelope(r_submit.json())
    assert envelope.error.code == ErrorCode.VERSION_CONFLICT
    assert envelope.error.details.get("reason") == "job_already_exists"

    assert (job_dir / "output.mp4").read_bytes() == dummy_artifact


# ---------------------------------------------------------------------------
# 25. Correction 7 — Self-Lock Detection & Reservation Exception Safety
# ---------------------------------------------------------------------------
def test_stale_running_job_direct_submit_reconciles_and_rejects(tmp_path: Path) -> None:
    """Defect 1: direct submission without prior get_job must reconcile stale running job to failed."""
    from shared.canonical import canonical_json_bytes
    from shared.contracts import JobStatusResponse

    client = _make_app(tmp_path)
    storage_dir = tmp_path / "storage"
    media_root = tmp_path / "media"
    dummy_mp4 = media_root / "dummy.mp4"
    dummy_mp4.write_bytes(b"dummy")
    dummy_sha = compute_file_sha256(dummy_mp4)

    r_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_direct_stale",
            "source": _dummy_source(dummy_sha, duration_frames=12),
        },
        headers={"Idempotency-Key": "k-proj-direct-stale"},
    )
    assert r_proj.status_code == 201

    job_dir = storage_dir / "renders" / "proj_direct_stale" / "job_direct_1"
    job_dir.mkdir(parents=True, exist_ok=True)
    stale_job = JobStatusResponse(
        job_id="job_direct_1",
        project_id="proj_direct_stale",
        job_type="render",
        status="running",
        progress=0,
        result=None,
        error=None,
    )
    (job_dir / "job.json").write_bytes(canonical_json_bytes(stale_job))

    # Directly submit render WITHOUT calling get_job beforehand
    render_req = {
        "job_id": "job_direct_1",
        "source_media_ref": "dummy.mp4",
        "rights": {
            "commercial_use_verified": True,
            "ai_generated_media": False,
            "source_media_sha256": dummy_sha,
        },
        "seed": 42,
        "cost_estimate_usd": 0.0,
        "execution_mode": "sync",
        "render_config": {"video_preset": "ultrafast"},
    }
    r_submit = client.post(
        "/api/v1/projects/proj_direct_stale/renders",
        json=render_req,
        headers={"Idempotency-Key": "k-ren-direct-stale"},
    )
    assert r_submit.status_code == 409
    envelope = _parse_envelope(r_submit.json())
    assert envelope.error.code == ErrorCode.VERSION_CONFLICT
    assert envelope.error.details.get("reason") == "job_already_exists"

    # Confirm stale job was reconciled to 'failed' with 'process_crashed'
    r_job = client.get("/api/v1/projects/proj_direct_stale/renders/job_direct_1")
    assert r_job.status_code == 200
    assert r_job.json()["status"] == "failed"
    assert r_job.json()["error"]["details"]["reason"] == "process_crashed"


def test_active_reservation_detected_and_concurrent_submission_receives_409(
    tmp_path: Path,
) -> None:
    """Verify genuinely active reservation is detected from external perspective and returns 409."""
    from api.storage import FileSystemRenderStore, ReservationState

    client = _make_app(tmp_path)
    storage_dir = tmp_path / "storage"
    media_root = tmp_path / "media"
    dummy_mp4 = media_root / "dummy.mp4"
    dummy_mp4.write_bytes(b"dummy")
    dummy_sha = compute_file_sha256(dummy_mp4)

    r_proj = client.post(
        "/api/v1/projects",
        json={"project_id": "proj_act_res", "source": _dummy_source(dummy_sha, duration_frames=12)},
        headers={"Idempotency-Key": "k-proj-act-res"},
    )
    assert r_proj.status_code == 201

    store = FileSystemRenderStore(storage_dir)
    res_ready = threading.Event()
    release_res = threading.Event()
    worker_results: dict[str, Any] = {}

    def _holder_thread() -> None:
        try:
            with store.job_reservation("proj_act_res", "job_act_1") as res:
                worker_results["res"] = res
                res_ready.set()
                release_res.wait(timeout=10)
        except Exception as exc:  # noqa: BLE001
            worker_results["error"] = exc
            res_ready.set()

    t = threading.Thread(target=_holder_thread)
    t.start()
    assert res_ready.wait(timeout=5)
    assert "error" not in worker_results

    try:
        # From outside the holder thread, reservation is recognized as active on another thread
        assert store.is_job_active("proj_act_res", "job_act_1") is True
        assert store.reservation_state("proj_act_res", "job_act_1") == ReservationState.OTHER_THREAD

        # Direct submission from test thread must receive 409 job_in_progress
        render_req = {
            "job_id": "job_act_1",
            "source_media_ref": "dummy.mp4",
            "rights": {
                "commercial_use_verified": True,
                "ai_generated_media": False,
                "source_media_sha256": dummy_sha,
            },
            "seed": 42,
            "cost_estimate_usd": 0.0,
            "execution_mode": "sync",
            "render_config": {"video_preset": "ultrafast"},
        }
        r_sub = client.post(
            "/api/v1/projects/proj_act_res/renders",
            json=render_req,
            headers={"Idempotency-Key": "k-ren-act-contention"},
        )
        assert r_sub.status_code == 409
        envelope = _parse_envelope(r_sub.json())
        assert envelope.error.code == ErrorCode.VERSION_CONFLICT
        assert envelope.error.details.get("reason") == "job_in_progress"
    finally:
        release_res.set()
        t.join(timeout=5)

    assert store.is_job_active("proj_act_res", "job_act_1") is False


def test_reservation_setup_failure_does_not_leak_thread_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defect 2: setup exceptions during _lock_path() or os.open() must not leak thread lock."""
    from api.storage import FileSystemRenderStore, ReservationState

    store = FileSystemRenderStore(tmp_path / "storage")

    # 1. Force _lock_path to raise
    def _failing_lock_path(p: str, j: str) -> Path:
        raise RuntimeError("simulated _lock_path setup failure")

    monkeypatch.setattr(store, "_lock_path", _failing_lock_path)
    with (
        pytest.raises(RuntimeError, match="simulated _lock_path setup failure"),
        store.job_reservation("proj_leak", "job_leak_1"),
    ):
        pass

    assert store.is_job_active("proj_leak", "job_leak_1") is False
    assert store.reservation_state("proj_leak", "job_leak_1") == ReservationState.INACTIVE

    monkeypatch.undo()

    # Subsequent reservation must succeed immediately
    with store.job_reservation("proj_leak", "job_leak_1") as res:
        assert res.job_id == "job_leak_1"

    # 2. Force os.open to raise
    orig_open = os.open

    def _failing_open(path: Any, flags: Any, *args: Any, **kwargs: Any) -> int:
        if ".job.lock" in str(path) and (flags & os.O_CREAT):
            raise OSError("simulated os.open setup failure")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _failing_open)
    with (
        pytest.raises(OSError, match="simulated os.open setup failure"),
        store.job_reservation("proj_leak", "job_leak_2"),
    ):
        pass

    assert store.is_job_active("proj_leak", "job_leak_2") is False
    assert store.reservation_state("proj_leak", "job_leak_2") == ReservationState.INACTIVE

    monkeypatch.undo()

    # Subsequent reservation must succeed immediately
    with store.job_reservation("proj_leak", "job_leak_2") as res:
        assert res.job_id == "job_leak_2"


def test_reservation_resources_released_on_normal_and_exception(tmp_path: Path) -> None:
    """Verify file descriptors and locks are properly released on normal exit and exceptions."""
    from api.storage import FileSystemRenderStore, ReservationState

    store = FileSystemRenderStore(tmp_path / "storage")

    # A. Normal completion
    with store.job_reservation("proj_res", "job_norm") as res:
        assert (
            store.reservation_state("proj_res", "job_norm", current_reservation=res)
            == ReservationState.CURRENT_RESERVATION
        )
        assert store.is_job_active("proj_res", "job_norm", current_reservation=res) is False

    assert store.is_job_active("proj_res", "job_norm") is False
    assert store.reservation_state("proj_res", "job_norm") == ReservationState.INACTIVE

    # Prove flock was released: direct non-blocking flock must succeed
    lpath = store._job_dir("proj_res", "job_norm") / ".job.lock"
    fd = os.open(str(lpath), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

    # B. Exception inside reservation block
    with (
        pytest.raises(ValueError, match="user_block_error"),
        store.job_reservation("proj_res", "job_exc"),
    ):
        raise ValueError("user_block_error")

    assert store.is_job_active("proj_res", "job_exc") is False
    assert store.reservation_state("proj_res", "job_exc") == ReservationState.INACTIVE

    # Subsequent reservation succeeds
    with store.job_reservation("proj_res", "job_exc") as res2:
        assert res2.job_id == "job_exc"


# ---------------------------------------------------------------------------
# 26. Correction 8 — Fail-Closed Lock Inspection & Simultaneous MP Contention
# ---------------------------------------------------------------------------
def test_missing_lock_file_returns_inactive(tmp_path: Path) -> None:
    """Missing lock file must return INACTIVE and is_job_active() False."""
    from api.storage import FileSystemRenderStore, ReservationState

    store = FileSystemRenderStore(tmp_path / "storage")
    assert store.reservation_state("proj_missing", "job_missing") == ReservationState.INACTIVE
    assert store.is_job_active("proj_missing", "job_missing") is False


def test_lock_inspection_failure_fails_closed_and_raises_sanitized_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inspection failures must fail closed with sanitized 500 AppError."""
    from api.storage import FileSystemRenderStore
    from shared.contracts import AppError, ErrorCode

    store = FileSystemRenderStore(tmp_path / "storage")
    lpath = store._job_dir("proj_inspect", "job_inspect") / ".job.lock"
    lpath.parent.mkdir(parents=True, exist_ok=True)
    lpath.touch()

    orig_open = os.open

    def _failing_inspect_open(path: Any, flags: Any, *args: Any, **kwargs: Any) -> int:
        if ".job.lock" in str(path) and not (flags & os.O_CREAT):
            raise PermissionError("Simulated permission denied on inspection")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _failing_inspect_open)

    # 1. reservation_state must NOT return INACTIVE; it must raise sanitized AppError
    with pytest.raises(AppError) as exc_info:
        store.reservation_state("proj_inspect", "job_inspect")

    err = exc_info.value
    assert err.http_status == 500
    assert err.detail.code == ErrorCode.STORAGE_ERROR
    assert err.detail.details.get("reason") == "lock_inspection_failed"
    assert str(tmp_path) not in err.detail.message
    assert "Simulated permission" not in err.detail.message

    # 2. is_job_active must fail closed (propagate AppError, never return False)
    with pytest.raises(AppError) as exc_info2:
        store.is_job_active("proj_inspect", "job_inspect")
    assert exc_info2.value.http_status == 500
    assert exc_info2.value.detail.code == ErrorCode.STORAGE_ERROR


def test_simultaneous_cross_process_render_reservation_rejection(tmp_path: Path) -> None:
    """Multiprocessing test proving simultaneous live process reservation contention."""
    from api.storage import FileSystemRenderStore, ReservationState
    from shared.contracts import AppError, ErrorCode

    ctx = multiprocessing.get_context("spawn")
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    ready_event = ctx.Event()
    release_event = ctx.Event()
    error_queue = ctx.Queue()
    worker_b_queue = ctx.Queue()

    p_a = ctx.Process(
        target=_mp_render_hold_worker,
        args=(
            str(storage_dir),
            "proj_sim",
            "job_sim_1",
            ready_event,
            release_event,
            error_queue,
        ),
    )
    p_b = ctx.Process(
        target=_mp_render_attempt_worker,
        args=(
            str(storage_dir),
            "proj_sim",
            "job_sim_1",
            worker_b_queue,
        ),
    )

    p_a.start()
    try:
        assert ready_event.wait(timeout=10), "Worker A timed out acquiring reservation"
        if not error_queue.empty():
            err_type, err_msg = error_queue.get_nowait()
            pytest.fail(f"Worker A failed to acquire reservation: {err_type}: {err_msg}")

        # 1. Inspect from parent process
        store_parent = FileSystemRenderStore(storage_dir)
        assert store_parent.is_job_active("proj_sim", "job_sim_1") is True
        assert (
            store_parent.reservation_state("proj_sim", "job_sim_1")
            == ReservationState.OTHER_PROCESS
        )

        # 2. Worker B in separate process attempts to acquire same reservation concurrently
        p_b.start()
        p_b.join(timeout=10)
        assert p_b.exitcode == 0
        assert not worker_b_queue.empty(), "Worker B produced no result"
        outcome = worker_b_queue.get_nowait()
        assert outcome[0] == "app_err", f"Expected AppError, got: {outcome}"
        _, status_code, err_code, retryable, reason, job_id = outcome
        assert status_code == 409
        assert err_code == "VERSION_CONFLICT"
        assert retryable is True
        assert reason == "job_in_progress"
        assert job_id == "job_sim_1"

        # 3. Parent also attempts and receives 409
        with (
            pytest.raises(AppError) as exc_info,
            store_parent.job_reservation("proj_sim", "job_sim_1"),
        ):
            pass
        assert exc_info.value.http_status == 409
        assert exc_info.value.detail.code == ErrorCode.VERSION_CONFLICT
        assert exc_info.value.detail.retryable is True
        assert exc_info.value.detail.details.get("reason") == "job_in_progress"

    finally:
        release_event.set()
        p_a.join(timeout=10)
        if p_a.is_alive():
            p_a.terminate()
            p_a.join(timeout=5)
        if p_b.is_alive():
            p_b.terminate()
            p_b.join(timeout=5)

    assert p_a.exitcode == 0, f"Worker A exited with non-zero code {p_a.exitcode}"

    # 4. Subsequent process can acquire reservation cleanly
    store_c = FileSystemRenderStore(storage_dir)
    assert store_c.is_job_active("proj_sim", "job_sim_1") is False
    assert store_c.reservation_state("proj_sim", "job_sim_1") == ReservationState.INACTIVE
    with store_c.job_reservation("proj_sim", "job_sim_1") as res:
        assert res.job_id == "job_sim_1"


def test_filesystem_inspection_failure_not_converted_to_inactive_by_existence_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proves reservation_state() does not call Path.exists() and fails closed on open failures."""
    import errno

    from api.storage import FileSystemRenderStore
    from shared.contracts import AppError, ErrorCode

    store = FileSystemRenderStore(tmp_path / "storage")
    jdir = store._job_dir("proj_nofailopen", "job_nofailopen")
    jdir.mkdir(parents=True, exist_ok=True)
    lpath = jdir / ".job.lock"
    lpath.touch()

    # 1. Ensure Path.exists is never called during reservation inspection
    def _forbidden_exists(self: Path) -> bool:
        raise AssertionError(
            "Path.exists() must not be called during reservation_state inspection!"
        )

    monkeypatch.setattr(Path, "exists", _forbidden_exists)

    # 2. Simulate filesystem / permission error on open
    orig_open = os.open

    def _eacces_open(path: Any, flags: Any, *args: Any, **kwargs: Any) -> int:
        if ".job.lock" in str(path) and not (flags & os.O_CREAT):
            raise OSError(errno.EACCES, "Permission denied")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _eacces_open)

    # reservation_state must NOT return INACTIVE and must raise sanitized 500 AppError
    with pytest.raises(AppError) as exc_info:
        store.reservation_state("proj_nofailopen", "job_nofailopen")

    err = exc_info.value
    assert err.http_status == 500
    assert err.detail.code == ErrorCode.STORAGE_ERROR
    assert err.detail.details.get("reason") == "lock_inspection_failed"
    assert str(tmp_path) not in err.detail.message


def test_symlink_lock_file_rejected_by_o_nofollow(tmp_path: Path) -> None:
    """Proves O_NOFOLLOW prevents symlinks from silently redirecting lock inspection."""
    from api.storage import FileSystemRenderStore
    from shared.contracts import AppError, ErrorCode

    store = FileSystemRenderStore(tmp_path / "storage")
    jdir = store._job_dir("proj_symlink", "job_symlink")
    jdir.mkdir(parents=True, exist_ok=True)
    lpath = jdir / ".job.lock"

    target = tmp_path / "decoy_target.lock"
    target.touch()
    try:
        os.symlink(str(target), str(lpath))
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not supported in this environment")

    # reservation_state on a symlink lock file must fail closed with sanitized 500 STORAGE_ERROR
    with pytest.raises(AppError) as exc_info:
        store.reservation_state("proj_symlink", "job_symlink")

    err = exc_info.value
    assert err.http_status == 500
    assert err.detail.code == ErrorCode.STORAGE_ERROR
    assert err.detail.details.get("reason") == "lock_inspection_failed"
    assert str(tmp_path) not in err.detail.message

    # is_job_active must also fail closed
    with pytest.raises(AppError) as exc_info2:
        store.is_job_active("proj_symlink", "job_symlink")
    assert exc_info2.value.http_status == 500


# ---------------------------------------------------------------------------
# 28. M7.1 — Immutable Analysis Evidence and History Replay
# ---------------------------------------------------------------------------
def test_remove_silences_with_analysis_snapshot(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    # Create project with 120 frames and audio
    r_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_sil_1",
            "source": _dummy_source(duration_frames=120, has_audio=True),
        },
        headers={"Idempotency-Key": "k-proj-sil-1"},
    )
    assert r_proj.status_code == 201

    # Register analysis snapshot with silence interval [30, 60]
    r_snap = client.post(
        "/api/v1/projects/proj_sil_1/analysis",
        json={
            "snapshot_id": "snap_sil_1",
            "silence_intervals": [{"start_frame": 30, "end_frame": 60}],
        },
        headers={"Idempotency-Key": "k-snap-sil-1"},
    )
    assert r_snap.status_code == 201
    snap_data = r_snap.json()
    assert snap_data["snapshot_id"] == "snap_sil_1"
    assert snap_data["evidence_hash"] is not None

    # Retrieve snapshot by ID
    r_get = client.get("/api/v1/projects/proj_sil_1/analysis/snap_sil_1")
    assert r_get.status_code == 200
    assert r_get.json()["evidence_hash"] == snap_data["evidence_hash"]

    # List snapshots
    r_list = client.get("/api/v1/projects/proj_sil_1/analysis")
    assert r_list.status_code == 200
    assert len(r_list.json()["snapshots"]) == 1

    # Execute REMOVE_SILENCES with snapshot
    r_op = client.post(
        "/api/v1/projects/proj_sil_1/timeline/operations",
        json={
            "instruction_text": "Remove silences",
            "analysis_snapshot_id": "snap_sil_1",
            "operations": [
                {
                    "op_id": "op_sil_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-op-sil-1"},
    )
    assert r_op.status_code == 200, r_op.text
    body = r_op.json()
    assert body["before_duration_frames"] == 120
    assert body["after_duration_frames"] == 90
    assert body["analysis_snapshot_id"] == "snap_sil_1"


def test_remove_fillers_with_analysis_snapshot(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    tv = {
        "version": 1,
        "parent_version": None,
        "stt_provider": "whisper",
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
    r_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_fil_1",
            "source": _dummy_source(duration_frames=60, has_audio=True),
            "transcript_version": tv,
        },
        headers={"Idempotency-Key": "k-proj-fil-1"},
    )
    assert r_proj.status_code == 201

    # Register snapshot with filler word
    r_snap = client.post(
        "/api/v1/projects/proj_fil_1/analysis",
        json={
            "snapshot_id": "snap_fil_1",
            "transcript_version": 1,
            "filler_word_ids": ["w_002"],
            "filler_word_ids_by_version": {"1": ["w_002"]},
        },
        headers={"Idempotency-Key": "k-snap-fil-1"},
    )
    assert r_snap.status_code == 201, r_snap.text

    # Execute REMOVE_FILLERS
    r_op = client.post(
        "/api/v1/projects/proj_fil_1/timeline/operations",
        json={
            "instruction_text": "Remove filler word um",
            "analysis_snapshot_id": "snap_fil_1",
            "operations": [
                {
                    "op_id": "op_fil_1",
                    "op_type": "REMOVE_FILLERS",
                    "payload": {
                        "word_ids": ["w_002"],
                        "transcript_version": 1,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-op-fil-1"},
    )
    assert r_op.status_code == 200, r_op.text
    body = r_op.json()
    assert body["before_duration_frames"] == 60
    assert body["after_duration_frames"] == 40
    assert body["analysis_snapshot_id"] == "snap_fil_1"


def test_add_bgm_ducking_with_analysis_snapshot(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    r_proj = client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_bgm_1",
            "source": _dummy_source(duration_frames=120, has_audio=True),
        },
        headers={"Idempotency-Key": "k-proj-bgm-1"},
    )
    assert r_proj.status_code == 201

    r_snap = client.post(
        "/api/v1/projects/proj_bgm_1/analysis",
        json={
            "snapshot_id": "snap_bgm_1",
            "available_bgm_asset_ids": ["asset_track_1"],
        },
        headers={"Idempotency-Key": "k-snap-bgm-1"},
    )
    assert r_snap.status_code == 201

    r_op = client.post(
        "/api/v1/projects/proj_bgm_1/timeline/operations",
        json={
            "instruction_text": "Add BGM ducking",
            "analysis_snapshot_id": "snap_bgm_1",
            "operations": [
                {
                    "op_id": "op_bgm_1",
                    "op_type": "ADD_BGM_DUCKING",
                    "payload": {
                        "track_id": "bgm_trk_1",
                        "bgm_asset_id": "asset_track_1",
                        "duck_db": -12.0,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-op-bgm-1"},
    )
    assert r_op.status_code == 200, r_op.text
    body = r_op.json()
    assert body["analysis_snapshot_id"] == "snap_bgm_1"


def test_evidence_dependent_operations_fail_without_evidence(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    tv = {
        "version": 1,
        "parent_version": None,
        "stt_provider": "whisper",
        "words": [
            {
                "word_id": "w_001",
                "text": "um",
                "norm_text": "um",
                "src_frames": {"start_frame": 0, "end_frame": 20},
                "confidence": 0.95,
            }
        ],
    }
    client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_fail_1",
            "source": _dummy_source(duration_frames=120, has_audio=True),
            "transcript_version": tv,
        },
        headers={"Idempotency-Key": "k-proj-fail-1"},
    )

    # 1. REMOVE_SILENCES without snapshot fails closed
    r_sil = client.post(
        "/api/v1/projects/proj_fail_1/timeline/operations",
        json={
            "instruction_text": "Remove silences without evidence",
            "operations": [
                {
                    "op_id": "op_sil_fail",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10},
                }
            ],
        },
        headers={"Idempotency-Key": "k-fail-sil"},
    )
    assert r_sil.status_code == 400
    assert r_sil.json()["error"]["code"] == "IMPOSSIBLE_OPERATION"

    # 2. REMOVE_FILLERS without snapshot fails closed
    r_fil = client.post(
        "/api/v1/projects/proj_fail_1/timeline/operations",
        json={
            "instruction_text": "Remove fillers without evidence",
            "operations": [
                {
                    "op_id": "op_fil_fail",
                    "op_type": "REMOVE_FILLERS",
                    "payload": {"word_ids": ["w_001"], "transcript_version": 1},
                }
            ],
        },
        headers={"Idempotency-Key": "k-fail-fil"},
    )
    assert r_fil.status_code == 400
    assert r_fil.json()["error"]["code"] == "IMPOSSIBLE_OPERATION"

    # 3. ADD_BGM_DUCKING without snapshot fails closed
    r_bgm = client.post(
        "/api/v1/projects/proj_fail_1/timeline/operations",
        json={
            "instruction_text": "Add BGM without evidence",
            "operations": [
                {
                    "op_id": "op_bgm_fail",
                    "op_type": "ADD_BGM_DUCKING",
                    "payload": {"track_id": "trk_1", "bgm_asset_id": "asset_1"},
                }
            ],
        },
        headers={"Idempotency-Key": "k-fail-bgm"},
    )
    assert r_bgm.status_code == 400
    assert r_bgm.json()["error"]["code"] == "IMPOSSIBLE_OPERATION"

    # 4. Supplying a non-existent snapshot ID returns 404
    r_missing_snap = client.post(
        "/api/v1/projects/proj_fail_1/timeline/operations",
        json={
            "instruction_text": "Remove silences with missing snapshot",
            "analysis_snapshot_id": "nonexistent_snap",
            "operations": [
                {
                    "op_id": "op_sil_missing",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10},
                }
            ],
        },
        headers={"Idempotency-Key": "k-fail-miss"},
    )
    assert r_missing_snap.status_code == 404


def test_undo_and_redo_replay_with_original_evidence(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_undoredo_1",
            "source": _dummy_source(duration_frames=120, has_audio=True),
        },
        headers={"Idempotency-Key": "k-p-ur"},
    )
    client.post(
        "/api/v1/projects/proj_undoredo_1/analysis",
        json={
            "snapshot_id": "snap_ur_1",
            "silence_intervals": [{"start_frame": 30, "end_frame": 60}],
        },
        headers={"Idempotency-Key": "k-s-ur"},
    )
    r_edit = client.post(
        "/api/v1/projects/proj_undoredo_1/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_ur_1",
            "operations": [
                {
                    "op_id": "op_ur_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-e-ur"},
    )
    assert r_edit.status_code == 200
    assert r_edit.json()["after_duration_frames"] == 90
    ev1_hash = r_edit.json()["timeline_hash"]

    # Undo restores 120 frames
    r_undo = client.post(
        "/api/v1/projects/proj_undoredo_1/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-u-ur"},
    )
    assert r_undo.status_code == 200
    assert r_undo.json()["after_duration_frames"] == 120

    # Redo re-applies using original evidence snapshot, recovering 90 frames and exact timeline hash
    r_redo = client.post(
        "/api/v1/projects/proj_undoredo_1/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-r-ur"},
    )
    assert r_redo.status_code == 200
    assert r_redo.json()["after_duration_frames"] == 90
    assert r_redo.json()["timeline_hash"] == ev1_hash


def test_restore_timeline_with_original_evidence(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_res_1",
            "source": _dummy_source(duration_frames=120, has_audio=True),
        },
        headers={"Idempotency-Key": "k-res-p"},
    )
    client.post(
        "/api/v1/projects/proj_res_1/analysis",
        json={
            "snapshot_id": "snap_res_1",
            "silence_intervals": [{"start_frame": 30, "end_frame": 60}],
        },
        headers={"Idempotency-Key": "k-res-s"},
    )
    # Event 1: REMOVE_SILENCES
    r1 = client.post(
        "/api/v1/projects/proj_res_1/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_res_1",
            "operations": [
                {
                    "op_id": "op_res_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-res-op1"},
    )
    assert r1.status_code == 200
    ev1_id = r1.json()["event_id"]

    # Event 2: CUT_RANGE
    curr_seg_id = r1.json()["timeline"]["projection"]["segments"][0]["segment_instance_id"]
    r2 = client.post(
        "/api/v1/projects/proj_res_1/timeline/operations",
        json={
            "instruction_text": "Non-evidence cut",
            "operations": [
                {
                    "op_id": "op_res_2",
                    "op_type": "CUT_RANGE",
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": curr_seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 10},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-res-op2"},
    )
    assert r2.status_code == 200
    assert r2.json()["after_duration_frames"] == 80

    # Restore to Event 1
    r_rest = client.post(
        "/api/v1/projects/proj_res_1/timeline/restore",
        json={"target_event_id": ev1_id},
        headers={"Idempotency-Key": "k-res-restore"},
    )
    assert r_rest.status_code == 200
    assert r_rest.json()["after_duration_frames"] == 90
    assert r_rest.json()["timeline"]["projection"]["duration_frames"] == 90
    assert r_rest.json()["timeline"]["history"]["branches"]["br_main"]["cursor"] == 0

    # Redo recovers event 2
    r_redo = client.post(
        "/api/v1/projects/proj_res_1/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-res-redo"},
    )
    assert r_redo.status_code == 200
    assert r_redo.json()["after_duration_frames"] == 80


def test_changing_latest_snapshot_does_not_alter_historical_replay(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_iso_1",
            "source": _dummy_source(duration_frames=120, has_audio=True),
        },
        headers={"Idempotency-Key": "k-iso-p"},
    )
    client.post(
        "/api/v1/projects/proj_iso_1/analysis",
        json={
            "snapshot_id": "snap_v1",
            "silence_intervals": [{"start_frame": 30, "end_frame": 60}],
        },
        headers={"Idempotency-Key": "k-iso-s1"},
    )
    # Event 1 uses snap_v1 (30 frames cut)
    r1 = client.post(
        "/api/v1/projects/proj_iso_1/timeline/operations",
        json={
            "instruction_text": "Cut silence v1",
            "analysis_snapshot_id": "snap_v1",
            "operations": [
                {
                    "op_id": "op_iso_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-iso-op1"},
    )
    assert r1.status_code == 200
    assert r1.json()["after_duration_frames"] == 90
    orig_hash = r1.json()["timeline_hash"]

    # Register a new latest snapshot with totally different silence intervals
    client.post(
        "/api/v1/projects/proj_iso_1/analysis",
        json={
            "snapshot_id": "snap_v2",
            "silence_intervals": [{"start_frame": 10, "end_frame": 20}],
        },
        headers={"Idempotency-Key": "k-iso-s2"},
    )

    # Undo Event 1
    client.post(
        "/api/v1/projects/proj_iso_1/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-iso-undo"},
    )

    # Redo Event 1: must replay using snap_v1, NOT the newly added snap_v2
    r_redo = client.post(
        "/api/v1/projects/proj_iso_1/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-iso-redo"},
    )
    assert r_redo.status_code == 200
    assert r_redo.json()["after_duration_frames"] == 90
    assert r_redo.json()["timeline_hash"] == orig_hash


def test_reusing_snapshot_identity_with_different_content_rejected(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_immut_1", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-immut-p"},
    )
    # First registration
    r1 = client.post(
        "/api/v1/projects/proj_immut_1/analysis",
        json={
            "snapshot_id": "snap_fixed",
            "silence_intervals": [{"start_frame": 10, "end_frame": 20}],
        },
        headers={"Idempotency-Key": "k-immut-s1"},
    )
    assert r1.status_code == 201

    # Idempotent re-submission with identical content succeeds
    r_dup = client.post(
        "/api/v1/projects/proj_immut_1/analysis",
        json={
            "snapshot_id": "snap_fixed",
            "silence_intervals": [{"start_frame": 10, "end_frame": 20}],
        },
        headers={"Idempotency-Key": "k-immut-s2"},
    )
    assert r_dup.status_code == 201

    # Reusing same identity with different content rejected with 409 VERSION_CONFLICT
    r_conflict = client.post(
        "/api/v1/projects/proj_immut_1/analysis",
        json={
            "snapshot_id": "snap_fixed",
            "silence_intervals": [{"start_frame": 20, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-immut-s3"},
    )
    assert r_conflict.status_code == 409
    body = r_conflict.json()
    assert body["error"]["code"] == "VERSION_CONFLICT"
    assert body["error"]["details"]["reason"] == "analysis_snapshot_conflict"


def test_corrupt_or_missing_evidence_fails_safely(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_corrupt_1",
            "source": _dummy_source(duration_frames=120, has_audio=True),
        },
        headers={"Idempotency-Key": "k-corr-p"},
    )
    client.post(
        "/api/v1/projects/proj_corrupt_1/analysis",
        json={
            "snapshot_id": "snap_c1",
            "silence_intervals": [{"start_frame": 30, "end_frame": 60}],
        },
        headers={"Idempotency-Key": "k-corr-s1"},
    )
    r_edit = client.post(
        "/api/v1/projects/proj_corrupt_1/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_c1",
            "operations": [
                {
                    "op_id": "op_c1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-corr-e1"},
    )
    assert r_edit.status_code == 200

    # Undo to position cursor before event
    client.post(
        "/api/v1/projects/proj_corrupt_1/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-corr-undo"},
    )

    # Tamper with snapshot file to simulate corrupt hash
    snap_path = tmp_path / "storage" / "projects" / "proj_corrupt_1" / "analysis" / "snap_c1.json"
    data = json.loads(snap_path.read_text(encoding="utf-8"))
    data["silence_intervals"] = [
        {"start_frame": 0, "end_frame": 10}
    ]  # altered content without updating hash
    snap_path.write_text(json.dumps(data), encoding="utf-8")

    # Replay on redo must fail closed with 500 STORAGE_ERROR
    r_corrupt = client.post(
        "/api/v1/projects/proj_corrupt_1/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-corr-redo1"},
    )
    assert r_corrupt.status_code == 500
    assert r_corrupt.json()["error"]["code"] == "STORAGE_ERROR"

    # Now simulate deleted snapshot file
    snap_path.unlink()
    r_missing = client.post(
        "/api/v1/projects/proj_corrupt_1/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-corr-redo2"},
    )
    assert r_missing.status_code == 409
    assert r_missing.json()["error"]["code"] == "IMPOSSIBLE_OPERATION"
    assert r_missing.json()["error"]["details"]["reason"] == "missing_historical_evidence"


def test_existing_non_evidence_operations_work_without_snapshot(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_nonev_1", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-nonev-p"},
    )
    seg_id = client.get("/api/v1/projects/proj_nonev_1/timeline").json()["projection"]["segments"][
        0
    ]["segment_instance_id"]

    # CUT_RANGE with snap_to_silence=False does not require evidence snapshot
    r_cut = client.post(
        "/api/v1/projects/proj_nonev_1/timeline/operations",
        json={
            "instruction_text": "Cut 10 frames without silence snap",
            "operations": [
                {
                    "op_id": "op_cut_noev",
                    "op_type": "CUT_RANGE",
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 10},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-nonev-cut"},
    )
    assert r_cut.status_code == 200
    assert r_cut.json()["after_duration_frames"] == 50

    # Undo and redo work seamlessly without any snapshot
    r_undo = client.post(
        "/api/v1/projects/proj_nonev_1/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-nonev-undo"},
    )
    assert r_undo.status_code == 200
    assert r_undo.json()["after_duration_frames"] == 60

    r_redo = client.post(
        "/api/v1/projects/proj_nonev_1/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-nonev-redo"},
    )
    assert r_redo.status_code == 200
    assert r_redo.json()["after_duration_frames"] == 50


def test_crash_consistency_before_timeline_write(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_crash_1", "source": _dummy_source(duration_frames=120)},
        headers={"Idempotency-Key": "k-crash1-init"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_crash_1"
    timeline_bytes_before = (pdir / "timeline.json").read_bytes()
    initial_hash = json.loads(timeline_bytes_before.decode("utf-8"))["timeline_hash"]

    # Stage a pending journal representing an in-flight operation that crashed before timeline.json was committed
    journal_path = pdir / ".journal.json"
    journal_path.write_text(
        json.dumps(
            {
                "version": 1,
                "project_id": "proj_crash_1",
                "event_id": "ev_uncommitted",
                "snapshot_id": "snap_uncommitted",
                "target_timeline_hash": "a" * 64,  # doesn't match initial_hash
            }
        ),
        encoding="utf-8",
    )

    # Next access should trigger recovery and rollback
    r_get = client.get("/api/v1/projects/proj_crash_1/timeline")
    assert r_get.status_code == 200
    assert r_get.json()["timeline_hash"] == initial_hash
    # Journal must have been cleaned up
    assert not journal_path.exists()
    # No evidence mapping should have been recorded
    epath = pdir / "event_evidence.json"
    if epath.exists():
        assert "ev_uncommitted" not in json.loads(epath.read_text(encoding="utf-8"))


def test_crash_consistency_after_timeline_write(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={
            "project_id": "proj_crash_2",
            "source": _dummy_source(duration_frames=120, has_audio=True),
        },
        headers={"Idempotency-Key": "k-crash2-init"},
    )
    client.post(
        "/api/v1/projects/proj_crash_2/analysis",
        json={
            "snapshot_id": "snap_crash2",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-crash2-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_crash_2"
    r_op = client.post(
        "/api/v1/projects/proj_crash_2/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_crash2",
            "operations": [
                {
                    "op_id": "op_c2",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-crash2-op"},
    )
    assert r_op.status_code == 200
    committed_hash = r_op.json()["timeline_hash"]
    event_id = r_op.json()["event_id"]

    # Now remove the event from event_evidence.json and place a journal with the committed hash
    # (simulating a crash right after timeline.json write, before event_evidence.json write)
    epath = pdir / "event_evidence.json"
    epath.write_text("{}", encoding="utf-8")
    journal_path = pdir / ".journal.json"
    journal_path.write_text(
        json.dumps(
            {
                "version": 1,
                "project_id": "proj_crash_2",
                "event_id": event_id,
                "snapshot_id": "snap_crash2",
                "target_timeline_hash": committed_hash,
            }
        ),
        encoding="utf-8",
    )

    # Next access should trigger recovery and roll forward
    r_history = client.get("/api/v1/projects/proj_crash_2/timeline/history")
    assert r_history.status_code == 200
    assert not journal_path.exists()

    # Verify event_evidence.json now contains the event_id -> snapshot_id mapping
    evidence_mapping = json.loads(epath.read_text(encoding="utf-8"))
    assert evidence_mapping[event_id] == "snap_crash2"

    # Verify history replay works seamlessly with the recovered evidence
    r_undo = client.post(
        "/api/v1/projects/proj_crash_2/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-crash2-undo"},
    )
    assert r_undo.status_code == 200
    r_redo = client.post(
        "/api/v1/projects/proj_crash_2/timeline/redo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-crash2-redo"},
    )
    assert r_redo.status_code == 200


def test_failed_persistence_does_not_expose_partial_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_fail_persist", "source": _dummy_source(duration_frames=120)},
        headers={"Idempotency-Key": "k-fail-init"},
    )
    client.post(
        "/api/v1/projects/proj_fail_persist/analysis",
        json={
            "snapshot_id": "snap_fail",
            "silence_intervals": [{"start_frame": 10, "end_frame": 30}],
        },
        headers={"Idempotency-Key": "k-fail-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_fail_persist"
    initial_timeline = (pdir / "timeline.json").read_bytes()

    # Simulate I/O failure when writing timeline.json
    orig_write = storage_module._atomic_write_bytes

    def mock_write(target: Path, payload: bytes) -> None:
        if target.name == "timeline.json":
            raise OSError("Simulated disk error during timeline write")
        orig_write(target, payload)

    monkeypatch.setattr(storage_module, "_atomic_write_bytes", mock_write)

    r_op = client.post(
        "/api/v1/projects/proj_fail_persist/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_fail",
            "operations": [
                {
                    "op_id": "op_fail_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-fail-op"},
    )
    assert r_op.status_code == 500

    # Ensure staged journal was removed and timeline state untouched
    assert not (pdir / ".journal.json").exists()
    assert (pdir / "timeline.json").read_bytes() == initial_timeline


def test_event_evidence_malformed_json(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_malformed_ev", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-mal-init"},
    )
    seg_id = client.get("/api/v1/projects/proj_malformed_ev/timeline").json()["projection"][
        "segments"
    ][0]["segment_instance_id"]
    client.post(
        "/api/v1/projects/proj_malformed_ev/timeline/operations",
        json={
            "instruction_text": "Cut frames",
            "operations": [
                {
                    "op_id": "op_cut_mal",
                    "op_type": "CUT_RANGE",
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 10},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-mal-cut"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_malformed_ev"
    (pdir / "event_evidence.json").write_text("{ corrupt json data ::::", encoding="utf-8")

    r = client.post(
        "/api/v1/projects/proj_malformed_ev/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-mal-undo"},
    )
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "corrupt_event_evidence_mapping"
    assert "proj_malformed_ev" in str(body)
    assert str(tmp_path) not in str(body)


def test_event_evidence_list_instead_of_object(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_list_ev", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-list-init"},
    )
    seg_id = client.get("/api/v1/projects/proj_list_ev/timeline").json()["projection"]["segments"][
        0
    ]["segment_instance_id"]
    client.post(
        "/api/v1/projects/proj_list_ev/timeline/operations",
        json={
            "instruction_text": "Cut frames",
            "operations": [
                {
                    "op_id": "op_cut_list",
                    "op_type": "CUT_RANGE",
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 10},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-list-cut"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_list_ev"
    (pdir / "event_evidence.json").write_text('["ev_1", "snap_1"]', encoding="utf-8")

    r = client.post(
        "/api/v1/projects/proj_list_ev/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-list-undo"},
    )
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "corrupt_event_evidence_mapping"


def test_event_evidence_invalid_event_ids(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_inval_eid", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-inval-eid-init"},
    )
    seg_id = client.get("/api/v1/projects/proj_inval_eid/timeline").json()["projection"][
        "segments"
    ][0]["segment_instance_id"]
    client.post(
        "/api/v1/projects/proj_inval_eid/timeline/operations",
        json={
            "instruction_text": "Cut frames",
            "operations": [
                {
                    "op_id": "op_cut_inveid",
                    "op_type": "CUT_RANGE",
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 10},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-inveid-cut"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_inval_eid"
    (pdir / "event_evidence.json").write_text(
        '{"bad event id with spaces": "snap_1"}', encoding="utf-8"
    )

    r = client.post(
        "/api/v1/projects/proj_inval_eid/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-inval-eid-undo"},
    )
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "corrupt_event_evidence_mapping"


def test_event_evidence_invalid_snapshot_ids(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_inval_sid", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-inval-sid-init"},
    )
    seg_id = client.get("/api/v1/projects/proj_inval_sid/timeline").json()["projection"][
        "segments"
    ][0]["segment_instance_id"]
    client.post(
        "/api/v1/projects/proj_inval_sid/timeline/operations",
        json={
            "instruction_text": "Cut frames",
            "operations": [
                {
                    "op_id": "op_cut_invsid",
                    "op_type": "CUT_RANGE",
                    "payload": {
                        "target_slices": [
                            {
                                "segment_instance_id": seg_id,
                                "src_frames": {"start_frame": 0, "end_frame": 10},
                            }
                        ],
                        "snap_to_silence": False,
                    },
                }
            ],
        },
        headers={"Idempotency-Key": "k-invsid-cut"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_inval_sid"
    (pdir / "event_evidence.json").write_text(
        '{"ev_1": "bad snapshot with spaces"}', encoding="utf-8"
    )

    r = client.post(
        "/api/v1/projects/proj_inval_sid/timeline/undo",
        json={"steps": 1},
        headers={"Idempotency-Key": "k-inval-sid-undo"},
    )
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "corrupt_event_evidence_mapping"


def test_event_evidence_corrupt_file_is_never_silently_replaced(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_no_overwrite", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-noow-init"},
    )
    client.post(
        "/api/v1/projects/proj_no_overwrite/analysis",
        json={
            "snapshot_id": "snap_valid",
            "silence_intervals": [{"start_frame": 10, "end_frame": 20}],
        },
        headers={"Idempotency-Key": "k-noow-snap"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_no_overwrite"
    initial_timeline = (pdir / "timeline.json").read_bytes()
    corrupt_content = "NOT_A_VALID_JSON"
    (pdir / "event_evidence.json").write_text(corrupt_content, encoding="utf-8")

    r = client.post(
        "/api/v1/projects/proj_no_overwrite/timeline/operations",
        json={
            "instruction_text": "Cut silence",
            "analysis_snapshot_id": "snap_valid",
            "operations": [
                {
                    "op_id": "op_noow_1",
                    "op_type": "REMOVE_SILENCES",
                    "payload": {"min_silence_frames": 10, "keep_pad_frames": 0},
                }
            ],
        },
        headers={"Idempotency-Key": "k-noow-op"},
    )
    assert r.status_code == 500
    assert (pdir / "event_evidence.json").read_text(encoding="utf-8") == corrupt_content
    assert (pdir / "timeline.json").read_bytes() == initial_timeline
    assert not (pdir / ".journal.json").exists()
    assert client.get("/api/v1/projects/proj_no_overwrite/timeline").status_code == 200


def test_corrupt_journal_fails_closed(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_bad_journal", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-badj-init"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_bad_journal"
    bad_journal_content = "{ broken journal json ::: "
    (pdir / ".journal.json").write_text(bad_journal_content, encoding="utf-8")

    r = client.get("/api/v1/projects/proj_bad_journal/timeline")
    assert r.status_code == 500
    body = r.json()
    assert body["error"]["code"] == "STORAGE_ERROR"
    assert body["error"]["details"]["reason"] == "corrupt_journal_file"
    assert (pdir / ".journal.json").read_text(encoding="utf-8") == bad_journal_content


def test_cross_process_locking_preservation(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    store = FileSystemProjectStore(storage_dir)
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_flock_test", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-flock-init"},
    )
    lock_file = storage_dir / "projects" / "proj_flock_test" / ".project.lock"
    assert lock_file.exists()

    # Lock acquisition works via store
    with store.project_lock("proj_flock_test"):
        pass

    # Emulate an external process acquiring the POSIX flock
    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd2 = os.open(str(lock_file), os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd2)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def test_validate_event_evidence_mapping_unit() -> None:
    assert validate_event_evidence_mapping({}, project_id="proj_val_1") == {}

    valid_map = {"ev_123456789012": "snap_123456789012"}
    assert validate_event_evidence_mapping(valid_map, project_id="proj_val_1") == valid_map

    with pytest.raises(AppError) as exc_info:
        validate_event_evidence_mapping(["not", "a", "dict"], project_id="proj_val_1")
    assert exc_info.value.detail.code == ErrorCode.STORAGE_ERROR
    assert exc_info.value.detail.details["reason"] == "corrupt_event_evidence_mapping"

    with pytest.raises(AppError) as exc_info:
        validate_event_evidence_mapping({"ev_123456789012": 123}, project_id="proj_val_1")
    assert exc_info.value.detail.code == ErrorCode.STORAGE_ERROR

    with pytest.raises(AppError) as exc_info:
        validate_event_evidence_mapping(
            {"invalid id!": "snap_123456789012"}, project_id="proj_val_1"
        )
    assert exc_info.value.detail.code == ErrorCode.STORAGE_ERROR

    with pytest.raises(AppError) as exc_info:
        validate_event_evidence_mapping({"ev_123456789012": "invalid id!"}, project_id="proj_val_1")
    assert exc_info.value.detail.code == ErrorCode.STORAGE_ERROR


def test_existing_valid_project_data_remains_readable(tmp_path: Path) -> None:
    client = _make_app(tmp_path)
    client.post(
        "/api/v1/projects",
        json={"project_id": "proj_legacy_valid", "source": _dummy_source(duration_frames=60)},
        headers={"Idempotency-Key": "k-leg-init"},
    )
    pdir = tmp_path / "storage" / "projects" / "proj_legacy_valid"

    # Pre-populate event_evidence.json manually with valid entries as an existing legacy project would have
    epath = pdir / "event_evidence.json"
    epath.write_text(
        json.dumps({"ev_leg1": "snap_leg1", "ev_leg2": "snap_leg2"}, indent=2),
        encoding="utf-8",
    )

    store = FileSystemProjectStore(tmp_path / "storage")
    mapping = store.get_all_event_evidence("proj_legacy_valid")
    assert mapping == {"ev_leg1": "snap_leg1", "ev_leg2": "snap_leg2"}
    assert store.get_event_evidence("proj_legacy_valid", "ev_leg1") == "snap_leg1"
    assert store.get_event_evidence("proj_legacy_valid", "ev_leg2") == "snap_leg2"
    assert store.get_event_evidence("proj_legacy_valid", "ev_nonexistent") is None

    # Verify project get and timeline get work seamlessly
    r = client.get("/api/v1/projects/proj_legacy_valid")
    assert r.status_code == 200
    assert r.json()["project_id"] == "proj_legacy_valid"
