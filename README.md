# IncuBrix Prompt-Based Video Editing Engine

A deterministic, content-anchored prompt-based video editing engine that transforms natural-language editing instructions into verified timeline operations, generates frame-accurate video renders with FFmpeg, and provides full undo/redo history branching and audit journals.

---

## 1. Architecture & Overview

The engine is built on a layered, contract-first architecture:

- **Core Timeline & Reducer (M1–M4):** Frame-accurate presentation-to-source coordinate mapping, rational timebases, immutable audit events, compensations, and timeline state hashing.
- **Rendering & Manifest (M5–M6):** FFmpeg-backed frame-accurate rendering, multi-track audio mixing with speech-aware music ducking, and cryptographic output manifests.
- **API & Storage Layer (M7–M7.1):** High-performance FastAPI service with file-backed append-only journals, streaming chunked media intake, atomic reservations, and strict idempotency.
- **Prompt-to-Operation Engine (M8.0–M8.2):** Deterministic mock provider and structured instruction parser converting natural-language prompts (`CUT_RANGE`, `KEEP_ONLY_RANGE`, `SET_SPEED`, `MUTE_WORDS`, `BLEEP_WORDS`, `REMOVE_FILLERS`, `REMOVE_SILENCES`, `ADD_CAPTION`, `UPDATE_CAPTION`, `ADD_BGM_DUCKING`, `UNDO`, `REDO`) into validated operations.
- **Render Download Workflow (M8.2):** Secure HTTP artifact download endpoint serving completed MP4 videos with path traversal protection and streaming validation.
- **Assessment Test Pack & Runner (M9):** Deterministic YAML session runner executing 20 end-to-end evaluation sessions, preserving timeline snapshots and output MP4 artifacts.
- **Containerization & Deployment (M10):** Minimal viable Dockerfile, Docker Compose configuration, non-root execution, health/readiness probes, and `.env.example`.

---

## 2. Canonical Error Codes

Every error returned by the service uses `{"error": {"code": "<CODE>", "message": "...", "retryable": bool, "details": {}}}` with one of the following 33 canonical codes from `shared.contracts.errors.ErrorCode`:

- `INVALID_REQUEST`
- `INVALID_TIME_RANGE`
- `INVALID_MEDIA_FORMAT`
- `FILE_TOO_LARGE`
- `UNSAFE_URL_BLOCKED`
- `MEDIA_DOWNLOAD_FAILED`
- `EMPTY_TIMELINE_REJECTED`
- `SPEED_OUT_OF_RANGE`
- `NO_CAPTION_EXISTS`
- `CAPTION_NOT_FOUND`
- `SEGMENT_INSTANCE_NOT_FOUND`
- `EVENT_NOT_FOUND`
- `COMPENSATION_NOT_FOUND`
- `NOTHING_TO_UNDO`
- `NOTHING_TO_REDO`
- `DEPENDENCY_CONFLICT`
- `OVERLAPPING_REORDER_TARGET`
- `NO_TRANSCRIPT_AVAILABLE`
- `NO_AUDIO_STREAM`
- `INVALID_TRANSCRIPT_CORRECTION`
- `IMPOSSIBLE_OPERATION`
- `PROJECT_NOT_FOUND`
- `JOB_NOT_FOUND`
- `IDEMPOTENCY_CONFLICT`
- `VERSION_CONFLICT`
- `UNAUTHORIZED`
- `RATE_LIMITED`
- `WORKER_INTERRUPTED`
- `RENDER_SYNC_FAILED`
- `RENDER_FAILED`
- `TRANSCRIPTION_FAILED`
- `STORAGE_ERROR`
- `INTERNAL_ERROR`

---

## 3. Configuration (`.env.example`)

Runtime configuration is powered by Pydantic Settings (`APISettings` in `src/api/config.py`). All variables are prefixed with `INCUBRIX_` and have safe local defaults requiring **no secrets or external API keys**:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `INCUBRIX_ENVIRONMENT` | `production` | Environment mode (`development`, `test`, `staging`, `production`) |
| `INCUBRIX_HOST` | `0.0.0.0` | Bind host address |
| `INCUBRIX_PORT` | `8000` | Bind port number |
| `INCUBRIX_STORAGE_DIR` | `/data/incubrix` | File-backed storage directory (journals, renders, state) |
| `INCUBRIX_LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `INCUBRIX_REQUIRE_IDEMPOTENCY_KEY` | `true` | Enforce `Idempotency-Key` on mutating endpoints |
| `INCUBRIX_STT_PROVIDER` | `faster_whisper` (code) / `mock` (.env) | STT provider (`mock` for offline determinism; `faster_whisper` for ML) |
| `INCUBRIX_MAX_UPLOAD_BYTES` | `52428800` | 50 MB maximum media upload size |
| `INCUBRIX_S3_ENABLED` | `false` | Enable S3/MinIO artifact upload (`true` / `false`) |
| `INCUBRIX_S3_ENDPOINT_URL` | `None` | S3 / MinIO endpoint URL (e.g. `http://localhost:9000`) |
| `INCUBRIX_S3_BUCKET_NAME` | `incubrix-renders` | Target S3 bucket for completed render artifacts |

> **STT Provider Configuration Note:** In Python `APISettings`, `stt_provider` defaults to `"faster_whisper"`. However, `.env.example` and `docker-compose.yml` explicitly configure `INCUBRIX_STT_PROVIDER=mock` so the service runs in self-contained, offline mode without attempting to download Hugging Face model weights. To run real Faster Whisper transcription, set `INCUBRIX_STT_PROVIDER=faster_whisper` (requires internet access on first run to download model weights, or pre-cached weights in `INCUBRIX_STT_DOWNLOAD_ROOT`).

Copy `.env.example` to `.env` to customize local settings:
```bash
cp .env.example .env
```

---

## 4. Quick Start & Execution

### 4.1. Local One-Command Startup (Python 3.11+)

Ensure `ffmpeg` and `ffprobe` are installed on your system.

```bash
# 1. Setup virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install package and dependencies
pip install --upgrade pip
pip install -e ".[service,dev]"

# 3. Start the API server
python -m api.main
# Or run with Uvicorn directly:
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 4.2. Docker One-Command Startup

Start the complete application with Docker Compose:

```bash
docker compose up -d
```

Check service status and health:
```bash
docker compose ps
docker compose logs -f
```

Stop the service:
```bash
docker compose down
```

---

## 5. Testing & Verification

### 5.1. Run the M9 Assessment Session Pack (One-Command)

Execute all 20 end-to-end evaluation sessions covering every operation family, clarification, rejection, history undo/redo, and rendered MP4 download:

```bash
python scripts/run_assessment_sessions.py
```

Results are recorded to `.incubrix_data/assessment_results/results.json`, and all per-step timeline snapshots and MP4 artifacts are saved to `.incubrix_data/assessment_results/artifacts/`. See [`test_packs/README.md`](test_packs/README.md) for full session specifications.

### 5.2. Run the Full Test Suite (One-Command)

```bash
pytest
```

### 5.3. Code Quality & Format Checks

```bash
ruff check .
ruff format --check .
```

---

## 6. HTTP API & OpenAPI Specification

The API conforms to the OpenAPI 3.1 contract. The specification is available at runtime:
- **Interactive OpenAPI JSON:** `GET http://localhost:8000/api/v1/openapi.json`
- **Standard OpenAPI JSON:** `GET http://localhost:8000/openapi.json`
- **Interactive Swagger UI:** `GET http://localhost:8000/docs`

### Key Endpoints:

| Method | Path | Summary |
| :--- | :--- | :--- |
| `GET` | `/health` / `/api/v1/health` | Process liveness probe |
| `GET` | `/ready` / `/api/v1/ready` | Dependency readiness probe (storage writability, FFmpeg availability) |
| `POST` | `/api/v1/media/intake` | Multipart media upload & inspection |
| `POST` | `/api/v1/projects` | Initialize video project with source media |
| `GET` | `/api/v1/projects/{project_id}/timeline` | Retrieve current timeline state and canonical hash |
| `POST` | `/api/v1/projects/{project_id}/instruction` | Submit natural-language editing instruction |
| `POST` | `/api/v1/projects/{project_id}/renders` | Submit timeline render job |
| `GET` | `/api/v1/projects/{project_id}/renders/{job_id}` | Poll render job status |
| `GET` | `/api/v1/projects/{project_id}/renders/{job_id}/download` | Download rendered MP4 output file |

---

## 7. Health & Readiness Monitoring

The service includes probes suitable for container orchestrators and Docker healthchecks:

- **Liveness (`GET /api/v1/health`):** Returns HTTP 200 `{"status": "ok", "environment": "production"}` indicating the process is active.
- **Readiness (`GET /api/v1/ready`):** Returns HTTP 200 when storage is writable and FFmpeg/FFprobe binaries are verified. If storage is full or FFmpeg is missing, returns HTTP 503 with structured check failures.
