"""Tests for M10 Docker deployment endpoints, health/readiness probes, and entrypoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from api.main import app as main_app


def test_main_app_instance() -> None:
    """Verify api.main exports a valid FastAPI application instance."""
    assert main_app is not None
    assert main_app.title == "IncuBrix Video Engine API"


def test_health_liveness_endpoints(tmp_path: Path) -> None:
    """Verify both /health and /api/v1/health report 200 process liveness."""
    settings = APISettings(
        environment="production",
        storage_dir=tmp_path / "storage",
        require_idempotency_key=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Root /health
        r_root = client.get("/health")
        assert r_root.status_code == 200
        assert r_root.json()["status"] == "ok"
        assert r_root.json()["environment"] == "production"

        # 2. Versioned /api/v1/health
        r_v1 = client.get("/api/v1/health")
        assert r_v1.status_code == 200
        assert r_v1.json()["status"] == "ok"
        assert r_v1.json()["environment"] == "production"


def test_readiness_endpoints(tmp_path: Path) -> None:
    """Verify both /ready and /api/v1/ready execute dependency checks."""
    settings = APISettings(
        environment="test",
        storage_dir=tmp_path / "storage",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Root /ready
        r_root = client.get("/ready")
        assert r_root.status_code == 200
        data_root = r_root.json()
        assert data_root["status"] == "ready"
        assert any(c["name"] == "storage" and c["ok"] for c in data_root["checks"])
        assert any(c["name"] == "ffmpeg" and c["ok"] for c in data_root["checks"])

        # 2. Versioned /api/v1/ready
        r_v1 = client.get("/api/v1/ready")
        assert r_v1.status_code == 200
        data_v1 = r_v1.json()
        assert data_v1["status"] == "ready"


def test_openapi_endpoints_availability(tmp_path: Path) -> None:
    """Verify OpenAPI 3.1 specification is served at /api/v1/openapi.json and /openapi.json."""
    settings = APISettings(
        environment="test",
        storage_dir=tmp_path / "storage",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        # 1. Versioned /api/v1/openapi.json
        r_v1 = client.get("/api/v1/openapi.json")
        assert r_v1.status_code == 200
        spec_v1 = r_v1.json()
        assert spec_v1["openapi"].startswith("3.1.")
        assert "/api/v1/projects" in spec_v1["paths"]

        # 2. Default /openapi.json
        r_def = client.get("/openapi.json")
        assert r_def.status_code == 200
        spec_def = r_def.json()
        assert spec_def["openapi"] == spec_v1["openapi"]

def test_root_discovery_endpoint(tmp_path: Path) -> None:
    """Verify root / returns HTTP 200 with service discovery metadata reflecting configured environment."""
    for env in ("production", "development", "test"):
        settings = APISettings(
            environment=env,  # type: ignore[arg-type]
            storage_dir=tmp_path / f"storage_{env}",
        )
        app = create_app(settings)
        with TestClient(app) as client:
            resp = client.get("/")
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("application/json")
            data = resp.json()
            assert data["service"] == "incubrix-video-engine"
            assert data["status"] == "ok"
            assert data["environment"] == env
            assert data["documentation"] == "/docs"
            assert data["openapi"] == "/openapi.json"
            assert data["health"] == "/api/v1/health"
            assert data["readiness"] == "/api/v1/ready"

    # Also verify default entrypoint application instance
    with TestClient(main_app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        data = resp.json()
        assert data["service"] == "incubrix-video-engine"
        assert data["status"] == "ok"
        assert data["environment"] == main_app.state.container.settings.environment
        assert data["documentation"] == "/docs"
        assert data["openapi"] == "/openapi.json"
        assert data["health"] == "/api/v1/health"
        assert data["readiness"] == "/api/v1/ready"
