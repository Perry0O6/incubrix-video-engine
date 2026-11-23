# INCUBRIX VIDEO ENGINE — REVISED GAP CLOSURE PLAN

This document re-evaluates and re-ranks all identified gaps against the authoritative assessment requirements from the IncuBrix Assessment Brief (PDF) and Submission Form (Excel).

---

## 1. Revised Priority Overview

- **P0 — Submission Blockers (Direct Must-Have Violations):** 2 gaps.
  - Multi-caption clarification continuation loop (`MH-03`).
  - Safe natural-language selective restoration (`MH-06` / Worked Example Step 5).
- **P1 — Core & Mandatory Integration Gaps:** 5 gaps.
  - S3-compatible storage / MinIO integration (`INT-07`).
  - URL-based media intake endpoint (`INT-07`).
  - Background jobs top-level route alias `GET /api/v1/jobs/{job_id}` (`INT-03`).
  - Correlation ID header compatibility `X-Correlation-Id` (`INT-08`).
  - Mandatory submission documentation (`REPORT.md`, `SOURCES.md`, `AI_USE.md`, Submission Workbook).
- **P2 — Advanced Scoring Gaps:** 2 gaps.
  - Docker container startup verification (`INT-01`).
  - Semantic query handling and fail-closed disambiguation (`ADV-02`).
- **P3 — Outstanding Scoring Gaps:** 2 gaps.
  - OpenTimelineIO (`.otio`) export (`OUT-03`).
  - Assessment scenario expansion to 40 sessions with CI execution (`OUT-04`).
- **P4 — External Action Deliverables:** 2 items.
  - Live demo deployment URL (`MH-08`).
  - Demo screen recording video ($\le 8	ext{ min}$).

---

## 2. Detailed Gap Specifications

---

### [GAP-P0-01] Multi-Caption Clarification Continuation in Prompt Provider
- **Priority:** **P0 (Must-Have MH-03 Blocker)**
- **Why It Matters:**
  - `MH-03` requires: *"Three-way answers. Every instruction returns Applied, Needs clarification or Rejected ... Never guess on anything destructive."*
  - The assessment workbook verifies: *"Every step of every session."*
  - In `src/api/prompts/mock.py:1054-1095`, `_handle_update_caption` detects ambiguity when multiple captions exist and correctly returns `needs_clarification`.
  - **Defect:** `_handle_update_caption` does not accept `clarification_id` or `clarification_response`. When the client submits the follow-up request with their choice, the method ignores the clarification payload and returns `needs_clarification` again in an infinite loop.
- **Exact Requirement:** PDF Page 2 table, Excel sheet `2_Must_haves` row 7.
- **Existing Implementation to Reuse:**
  - `src/api/prompts/mock.py:858-887` (word occurrence clarification resolution pattern).
- **Smallest Safe Fix:**
  - Update `_handle_update_caption` signature to accept `clarification_id: str | None = None, clarification_response: str | None = None`.
  - In `_handle_update_caption`, if clarification parameters are present and match `clarification_id`, parse the user's choice (e.g. index `1`, `2` or caption ID `cap_...`), resolve `target_cap`, and proceed to apply the update.
- **Files Likely to Change:**
  - `src/api/prompts/mock.py`
- **Tests Needed:**
  - Add test `test_update_caption_multi_caption_clarification_continuation` in `tests/api/test_prompt_integration.py`.
- **Expected Regression Risk:** Low. Isolated to prompt provider clarification resolution.
- **Estimated Execution Time:** 20 minutes.

---

### [GAP-P0-02] Safe Natural-Language Selective Restoration
- **Priority:** **P0 (Must-Have MH-06 & Core Worked Example Blocker)**
- **Why It Matters:**
  - `MH-06` mandates: *"All operations above work, including ... restoring one specific earlier edit."*
  - Core Worked Example Step 5 requires: *"User: Actually, put the intro back. Correct behaviour: Applied. The first 30 s return; caption back at 0:42; the pricing cut and speed change stay."*
  - Step 6 requires: *"User: Undo. Correct behaviour: Reverses step 5 only. The intro is cut again."*
  - Currently, `mock.py` returns `UNSUPPORTED_PROMPT` for restoration prompts.
- **Exact Requirement:** PDF Page 3 table & Excel sheet `3_Levels`.
- **Safety Architecture Requirements:**
  - **Do NOT blindly compensate the latest cut event.**
  - Identify the intended prior cut event by matching requested time/content range (e.g. intro $ightarrow$ source frame 0 to 900 / time 0s to 30s).
  - If multiple candidate cut events intersect the range, return `needs_clarification` with specific candidate events.
  - If no candidate event exists, return `rejected` (`ErrorCode.IMPOSSIBLE_OPERATION`).
  - When resolved, invoke `compensate_event(state, target_event_id, mode="SUPPRESS", cascade_policy="WARN_AND_SKIP_DEPENDENTS")`.
  - Ensure subsequent `undo` decrements history cursor, cleanly reversing the compensation event.
- **Existing Implementation to Reuse:**
  - `src/timeline/history.py:265-350` (`compensate_event`, `restore_to_event`).
  - `src/api/services/projects.py` (`restore_timeline`).
- **Files Likely to Change:**
  - `src/api/prompts/mock.py`
- **Tests Needed:**
  - Add test in `tests/api/test_prompt_integration.py` reproducing the exact 8-step worked example sequence and asserting timeline state and caption positions after Step 5 and Step 6.
- **Expected Regression Risk:** Moderate. Must strictly follow history invariants without altering `history.py` core logic.
- **Estimated Execution Time:** 35 minutes.

---

### [GAP-P1-01] S3-Compatible Storage / MinIO Integration
- **Priority:** **P1 (Integration Standard Point 7)**
- **Why It Matters:**
  - Integration Standard Point 7 mandates: *"Outputs saved to S3-compatible storage (MinIO in the compose file is fine) and returned as download links."*
  - The service currently only writes to the local filesystem.
- **Exact Requirement:** PDF Page 4 table & Excel sheet `4_Integration`.
- **Existing Implementation to Reuse:**
  - `src/api/storage.py` (`RenderStore`) and `src/api/routes/renders.py`.
- **Smallest Safe Fix:**
  - Add MinIO service to `docker-compose.yml` (using lightweight official `minio/minio` image with local volume).
  - Add optional S3 client wrapper in `src/api/storage.py` (or storage adapter) that uploads rendered MP4s and manifests to MinIO bucket when configured via environment variables (`S3_ENDPOINT_URL`, `S3_BUCKET_NAME`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`), falling back to local file storage when unconfigured.
- **Files Likely to Change:**
  - `docker-compose.yml`
  - `.env.example`
  - `src/api/config.py`
  - `src/api/storage.py`
- **Tests Needed:**
  - Integration test verifying render output upload to S3/MinIO when S3 settings are enabled.
- **Expected Regression Risk:** Moderate. Must not break existing local file storage fallback or download tests. Requires architectural approval before modifying `src/api/storage.py`.
- **Estimated Execution Time:** 45 minutes.

---

### [GAP-P1-02] URL-Based Media Intake Endpoint
- **Priority:** **P1 (Integration Standard Point 7)**
- **Why It Matters:**
  - Integration Standard Point 7 mandates: *"Inputs accepted as an upload or a URL."*
  - Currently `POST /api/v1/media/intake` only accepts local file paths or chunked uploads.
- **Exact Requirement:** PDF Page 4 table & Excel sheet `4_Integration`.
- **Existing Implementation to Reuse:**
  - `src/api/services/media_intake.py` and `src/api/media/upload.py`.
- **Smallest Safe Fix:**
  - Add optional field `source_url: HttpUrl | None = None` to `MediaIntakeRequest`.
  - In `MediaIntakeService`, if `source_url` is provided, stream the remote file using `httpx` with bounded size enforcement (`max_upload_bytes`), compute SHA-256 on the fly, save to intake directory, and invoke normalizer.
- **Files Likely to Change:**
  - `src/shared/contracts/requests.py`
  - `src/api/routes/media.py`
  - `src/api/services/media_intake.py`
- **Tests Needed:**
  - Test in `tests/api/test_media_intake_integration.py` downloading from a mocked HTTP URL.
- **Expected Regression Risk:** Low. Additive request parameter.
- **Estimated Execution Time:** 30 minutes.

---

### [GAP-P1-03] Background Jobs Top-Level Route Alias: `GET /api/v1/jobs/{job_id}`
- **Priority:** **P1 (Integration Standard Point 3)**
- **Why It Matters:**
  - Integration Standard Point 3 requires: *"GET /api/v1/jobs/{job_id} returns status (queued, running, succeeded, failed), progress 0-100 and result links."*
  - Currently only `GET /api/v1/projects/{project_id}/renders/{job_id}` exists.
- **Exact Requirement:** PDF Page 4 table & Excel sheet `4_Integration`.
- **Existing Implementation to Reuse:**
  - `RenderStore.get(job_id)` in `src/api/storage.py`.
- **Smallest Safe Fix:**
  - Add route `@router.get("/api/v1/jobs/{job_id}", response_model=RenderJobResponse)` delegating directly to `RenderStore.get(job_id)`.
  - Update `openapi.yaml`.
- **Files Likely to Change:**
  - `src/api/routes/renders.py`
  - `openapi.yaml`
- **Tests Needed:**
  - Test querying `GET /api/v1/jobs/{job_id}` in `tests/api/test_render_download.py`.
- **Expected Regression Risk:** Very Low. Read-only alias route.
- **Estimated Execution Time:** 15 minutes.

---

### [GAP-P1-04] Correlation ID Header Compatibility: `X-Correlation-Id`
- **Priority:** **P1 (Integration Standard Point 8)**
- **Why It Matters:**
  - Integration Standard Point 8 specifies: *"Structured JSON logs with timestamp, level, job_id and the X-Correlation-Id from the request."*
- **Exact Requirement:** PDF Page 4 table & Excel sheet `4_Integration`.
- **Existing Implementation to Reuse:**
  - `_RequestLoggingMiddleware` in `src/api/app.py` and `request_id_ctx` in `src/api/logging.py`.
- **Smallest Safe Fix:**
  - In `src/api/app.py`, update request ID resolution:
    `req_id = request.headers.get("X-Correlation-Id") or request.headers.get("X-Request-ID") or uuid.uuid4().hex`
  - Echo both `X-Correlation-Id` and `X-Request-ID` in response headers.
- **Files Likely to Change:**
  - `src/api/app.py`
  - `src/api/logging.py`
- **Tests Needed:**
  - Test verifying `X-Correlation-Id` header propagation in `tests/api/test_api_layer.py`.
- **Expected Regression Risk:** Zero. Non-breaking header fallback.
- **Estimated Execution Time:** 10 minutes.

---

### [GAP-P1-05] Mandatory Submission Documentation
- **Priority:** **P1 (Mandatory Submission Deliverables)**
- **Why It Matters:**
  - The assessment brief and workbook require:
    - `REPORT.md` (2–4 pages on architecture, tradeoffs, metrics, what worked, what failed).
    - `SOURCES.md` (all libraries, APIs, models, datasets, commercial licenses).
    - `AI_USE.md` (detailed disclosure of AI coding tools, prompts, verification).
    - Submission Workbook (`Assessment2_<Name>.xlsx`).
- **Exact Requirement:** PDF Page 5, Page 7 & Excel sheet `1_Your_Details`.
- **Action Plan:**
  - Author `REPORT.md` using measured metrics and architectural analyses.
  - Author `SOURCES.md` using the 54-package license audit data.
  - Author `AI_USE.md` documenting agent workflows and prompts.
  - Generate `COMPLIANCE/submission_workbook_mapping.md` with verified values for every workbook cell.
- **Estimated Execution Time:** 45 minutes.

---

### [GAP-P2-01] Docker Container Startup Verification
- **Priority:** **P2 (Integration Standard Point 1)**
- **Why It Matters:**
  - Integration Standard Point 1 requires `docker compose up` to start service and all dependencies.
  - Docker daemon is unavailable in this environment.
- **Action Plan:** Document verified commands and prerequisites in `README.md`; run syntax and static Dockerfile linting; verify when Docker access is provided.
- **Estimated Execution Time:** 15 minutes.

---

### [GAP-P3-01] OpenTimelineIO (`.otio`) Export
- **Priority:** **P3 (Outstanding Level Export)**
- **Why It Matters:**
  - Outstanding level requires: *"the timeline exports to OpenTimelineIO so other editors can open it."*
- **Action Plan:** Implement `src/api/export/otio.py` serializer conforming to OTIO schema version 1, and add `GET /api/v1/projects/{project_id}/timeline/export/otio`.
- **Estimated Execution Time:** 45 minutes.

---

### [GAP-P3-02] Assessment Pack Expansion (40 Scenarios) & CI Workflow
- **Priority:** **P3 (Outstanding Level Proof)**
- **Why It Matters:**
  - Outstanding level requires: *"an automated suite of at least 40 scripted scenarios with expected results runs in CI."*
- **Action Plan:**
  - Create sessions `21_*.yaml` through `40_*.yaml` in `test_packs/assessment/` covering all 7 Hard Cases.
  - Create `.github/workflows/ci.yml` running pytest and session runner.
- **Estimated Execution Time:** 45 minutes.

---

### [GAP-P4-01 & P4-02] Live Demo Deployment and Screencast Video
- **Priority:** **P4 (External Action Deliverables)**
- **Why It Matters:**
  - Requires public cloud deployment and screen recording ($\le 8	ext{ min}$).
- **Action Plan:** Provide deployment script/instructions for Render/Fly.io/GCP and a structured demo video script.
