# IncuBrix Prompt-Based Video Editing Engine — Step 0 Shared Contracts

This repository contains the Step 0 shared contract layer (`src/shared/contracts`) and Draft 2020-12 JSON Schema (`schemas/timeline.schema.json`, schema version `1.1.0`) for the IncuBrix Engineering Assessment 2 Prompt-Based Video Editing Engine.

## Scope (Step 0)

- Deeply immutable Pydantic v2 contract models (`immutability.py`, `models.py`).
- 17 canonical typed operations (`operations.py`) enforced on both direct operation models and persisted `OperationRecord` audit entries.
- Three-Way API, async Job, and Output Manifest response contracts (`responses.py`).
- Standardized `UPPER_SNAKE_CASE` error codes and envelopes (`errors.py`).
- Draft 2020-12 timeline JSON Schema (`schemas/timeline.schema.json`).
- No media processing, FastAPI endpoints, or LLM orchestration logic is implemented in Step 0.

## Canonical Error Codes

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

## Local Setup & Validation (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
ruff format --check .
python -m pip check
python -m build
```
