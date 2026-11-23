# INCUBRIX VIDEO ENGINE — MASTER REQUIREMENTS MATRIX (REVISED)

**Authoritative Sources:**
1. Official Assessment Brief: `IncuBrix Engineering Assessment 2 — Prompt-Based Video Editing Engine` (PDF, Pages 1–8)
2. Official Submission Form: `IncuBrix Assessment 2 | Submission Form | Prompt-Based Video Editing Engine` (Excel Workbook, Sheets: `1_Your_Details`, `2_Must_haves`, `3_Levels`, `4_Integration`, `5_Metrics`, `6_Hard_cases`, `7_Declaration`)

**Audit Date:** 2026-11-23 (Final Pre-Submission Lockdown)
**Repository:** `~/projects/incubrix-video-engine`
**Current Baseline:** 689 passing tests, 23/23 assessment sessions passing (42 steps), 0 copyleft Python dependencies.

---

## 1. Must-Haves (MH-01 to MH-08)

All 8 must-haves are pass/fail. Every single one must pass for submission selection.

---

### [MH-01] Never Damage the Original Media
- **Exact Official Wording (PDF p. 2 / Excel `2_Must_haves` row 5):**
  > "Never damage the original. Every edit is a step in a history applied on top of the untouched original; rendering is separate.
  > We verify: We check the source file hash and the history after a session."
- **Acceptance Criteria:**
  - Source media file is strictly read-only and never modified or overwritten by editing or rendering.
  - Source SHA-256 digest computed at intake remains unchanged across all operations.
  - History is append-only on top of untouched original.
  - Rendering is an independent step writing to a separate destination.
- **Current Implementation Location:**
  - `src/api/storage.py:84` (`open(path, "rb")` read-only intake, SHA-256 verification).
  - `src/timeline/history.py:82-130` (`record_edit`, immutable append-only `audit_events`).
  - `src/renderer/` (independent FFmpeg subprocess writing to isolated output directories).
- **Existing Test Evidence:**
  - `tests/api/test_media_upload_registry.py` (checksum enforcement).
  - `tests/unit/test_timeline_history.py` (append-only history and non-destructive events).
  - `tests/integration/test_renderer_e2e.py` (renders to isolated files).
- **Actual Verification Result:**
  - Source file SHA-256 verified identical before and after full editing sessions and render jobs.
  - Audit event logs demonstrate append-only history.
- **Status:** **PASS**
- **Gap:** None.
- **Minimum Change Required:** None.
- **Regression Risks:** None.

---

### [MH-02] Content-Anchored Edits
- **Exact Official Wording (PDF p. 2 / Excel `2_Must_haves` row 6):**
  > "Edits stick to content. Captions, mutes, bleeps and effects stay on their words after cuts, speed changes, reorders and restores.
  > We verify: Scripted sessions; we inspect timelines and rendered frames."
- **Acceptance Criteria:**
  - Captions, mutes, bleeps, and audio effects must be attached to content (word tokens / source time slices via `src_frames` and `anchor_id`), never to absolute presentation time positions.
  - When earlier sections are cut, sped up, reordered, or restored, anchors must dynamically reproject to track the exact same words.
  - If captioned words are cut, the caption must be handled cleanly (resolved to `HIDDEN_BY_CUT` or removed with notification) without timeline corruption.
- **Current Implementation Location:**
  - `src/timeline/models.py` (`AnchorRef`, `SegmentInstance`, `src_frames`, `word_ids`).
  - `src/timeline/projection.py` (M3A/M1 anchor resolution math, source/presentation interval projection).
  - `src/timeline/reducer.py:507-640` (`_reproject_captions`, `_reproject_audio_transforms`).
- **Existing Test Evidence:**
  - `tests/unit/test_timeline_projection.py` (projection of anchors across multi-speed cuts).
  - `tests/unit/test_timeline_reducer.py` (caption tracking across cuts and reorders).
  - `tests/integration/test_renderer_e2e.py` (burned-in caption verification on reprojected cues).
- **Actual Verification Result:**
  - Captions remain locked to underlying source frames across cuts and speed changes.
  - Slices cut from timeline resolve cleanly to `HIDDEN_BY_CUT`.
- **Status:** **PASS**
- **Gap:** None.
- **Minimum Change Required:** None.
- **Regression Risks:** None.

---

### [MH-03] Three-Way Answers Contract
- **Exact Official Wording (PDF p. 2 / Excel `2_Must_haves` row 7):**
  > "Three-way answers. Every instruction returns Applied, Needs clarification or Rejected, in the formats above.
  > Applied: The list of operations performed and a before/after summary (for example new length, what moved).
  > Needs clarification: A specific question with options, for example 'Pricing is mentioned at 1:05, 2:40 and 3:15 - which one, or all?'. Never guess on anything destructive.
  > Rejected: The reason: impossible, out of range, or contradicts an earlier edit (and which one).
  > We verify: Every step of every session."
- **Acceptance Criteria:**
  - Every prompt instruction returns exactly one of `applied`, `needs_clarification`, or `rejected`.
  - Mutually exclusive payload validation; never guess or hallucinate on ambiguous destructive edits.
  - Rejection includes structured error code and reason.
  - Clarification includes a question and valid selectable options.
  - Submitting a valid `clarification_response` with the matching `clarification_id` MUST successfully apply the intended disambiguated edit across all supported operation types.
- **Current Implementation Location:**
  - `src/shared/contracts/responses.py` (`InstructionResponse`, `InstructionStatus`).
  - `src/api/prompts/mock.py` (returns structured `InstructionResponse` objects).
  - `src/api/routes/projects.py` (`POST /api/v1/projects/{project_id}/instruction`).
- **Existing Test Evidence:**
  - `tests/api/test_prompt_routes.py` (verifies three-way status models).
  - Assessment session 06 (`session_06_mute_words_clarification_continuation.yaml` tests word occurrence clarification continuation).
- **Actual Verification Result:**
  - Initial fail-closed contract: **PASS** (100% of ambiguous/rejected instructions return typed responses).
  - Word occurrence clarification continuation: **PASS** (Session 06).
  - Multi-caption clarification continuation: **PASS** (Implemented with `clarification_id` validation and index/ID resolution; verified in `tests/api/test_prompt_p0_fixes.py` and session 11).
- **Status:** **PASS**
- **Gap:** None remaining.
- **Minimum Change Required:** None (Completed).
- **Regression Risks:** None.

---

### [MH-04] Predictable Determinism Across 3 Runs
- **Exact Official Wording (PDF p. 2 / Excel `2_Must_haves` row 8):**
  > "Predictable. The same session always produces the same timeline. An AI model may only translate words into structured operations; all timeline logic is ordinary code you wrote.
  > We verify: We run each session 3 times and compare timeline_hash; we read the code."
- **Acceptance Criteria:**
  - Running any scripted session 3 times from scratch produces 100% identical `timeline_hash` values.
  - Deterministic operation resolution and state hashing without non-deterministic randomness, unordered dict sets, or external model drift.
- **Current Implementation Location:**
  - `src/timeline/hashing.py` (canonical SHA-256 state hashing).
  - `src/api/prompts/mock.py` (`DeterministicMockPromptProvider`).
  - `src/runner/cli.py` (YAML session executor).
- **Existing Test Evidence:**
  - 3 independent runner runs in `/tmp/det_run_1`, `/tmp/det_run_2`, `/tmp/det_run_3`.
- **Actual Verification Result:**
  - **26/26 steps (100.0%)** across 20 assessment sessions produced bit-for-bit identical `timeline_hash` across all 3 runs.
- **Status:** **PASS**
- **Gap:** None.
- **Minimum Change Required:** None.
- **Regression Risks:** None.

---

### [MH-05] Render Matches the Timeline
- **Exact Official Wording (PDF p. 3 / Excel `2_Must_haves` row 9):**
  > "Render matches the timeline. Audio and video in sync within 1 frame, and rendered length equals timeline length within 1 frame, after any mix of edits.
  > We verify: Frame-accurate measurement on rendered outputs."
- **Acceptance Criteria:**
  - Rendered output duration must match timeline projection duration within 1 frame.
  - Audio and video synchronization drift must be $\le 1	ext{ frame}$ ($33.33	ext{ ms}$ at 30 fps).
  - Captions and audio effects (ducking, mute, bleep) must render at exact reprojected presentation timestamps.
- **Current Implementation Location:**
  - `src/renderer/filtergraph.py` (FFmpeg filtergraph generation, `concat`, `atempo`, `setpts`).
  - `src/renderer/engine.py` (render execution, output verification, probe analysis).
  - `src/renderer/verify.py` (frame-accurate duration and A/V sync verification).
- **Existing Test Evidence:**
  - `tests/integration/test_renderer_e2e.py` (lines 842–844, 1036–1038).
- **Actual Verification Result:**
  - Verified on synthetic FFmpeg test vectors: duration delta = **0 frames (0.0 ms)**; A/V sync drift $\le \mathbf{1	ext{ frame}}$ ($33.33	ext{ ms}$); PCM audio has 0 samples drift.
  - Limitation: Long-form real media render accuracy at 60 minutes is unverified.
- **Status:** **PASS (Synthetic Test Vectors) / UNVERIFIED (60-minute real media)**
- **Gap:** 60-minute real video render verification.
- **Minimum Change Required:** None for unit/integration pass; note limitation in `REPORT.md`.
- **Regression Risks:** None.

---

### [MH-06] All Operations Work & History Management
- **Exact Official Wording (PDF p. 3 / Excel `2_Must_haves` row 10):**
  > "All operations above work, including undo/redo (one instruction = one undo; a new edit clears redo) and restoring a specific earlier edit.
  > We verify: Scripted sessions."
- **Acceptance Criteria:**
  - Supported operations:
    1. Cut a range
    2. Keep only a range
    3. Reorder sections
    4. Speed up or slow down a range
    5. Mute words
    6. Bleep words
    7. Add a caption or text overlay
    8. Auto-caption the whole video
    9. Remove filler words (um, uh, and 'like' when filler)
    10. Remove silences longer than N seconds
    11. Add background music that automatically gets quieter under speech
    12. Undo (one instruction = one undo)
    13. Redo (new edit clears redo)
    14. Restore one specific earlier edit via natural language
- **Current Implementation Location:**
  - `src/timeline/reducer.py` (implements all operation reducers).
  - `src/timeline/history.py` (implements undo, redo, fork on new edit, `compensate_event`, `restore_to_event`).
  - `src/api/prompts/mock.py` (parses natural language to operations).
  - `src/api/routes/timeline.py` (`POST .../timeline/restore`).
- **Existing Test Evidence:**
  - `tests/unit/test_timeline_history.py` (tests undo, redo, fork, compensate, restore).
  - Assessment sessions 01 to 20.
- **Actual Verification Result:**
  - Operations 1–13 + Undo + Redo: Fully implemented, prompt-parsed, and verified in YAML sessions.
  - Operation 14 (`restore_to_event` / `compensate_event`): Implemented via segment-lineage translation during historical replay (`translate_slices_to_active_segments` and `translate_op_lineage` in `src/timeline/history.py`), natural-language prompt resolution in `mock.py`, and `ProjectTimelineService.compensate_timeline()`. Verified across 12 unit tests in `tests/unit/test_selective_restoration.py` and session 21 (`21_restore_cut_intro.yaml`).
- **Status:** **PASS**
- **Gap:** None remaining.
- **Minimum Change Required:** None (Completed).
- **Regression Risks:** None.

---

### [MH-07] Consistent Time Policy
- **Exact Official Wording (PDF p. 3 / Excel `2_Must_haves` row 11):**
  > "A clear time policy. When a user says 'at 1:20' after earlier cuts, your system uses one stated policy (original time or current time), everywhere, and says which one in its answer.
  > We verify: Scripted sessions."
- **Acceptance Criteria:**
  - Uniform time policy adopted across all endpoints and instructions.
  - Explicitly states which policy was used in instruction response (`time_policy: "CURRENT"`).
  - Consistent mapping between current presentation time and original source time.
- **Current Implementation Location:**
  - `src/shared/contracts/responses.py` (`TimePolicy.CURRENT`).
  - `src/api/prompts/mock.py` (`time_policy="CURRENT"` on all responses).
  - `src/timeline/projection.py` (converts between presentation frames and source frames).
- **Existing Test Evidence:**
  - `tests/api/test_prompt_routes.py`.
  - `tests/unit/test_timeline_projection.py`.
  - Assessment sessions 01, 02, 03, 05.
- **Actual Verification Result:**
  - Stated policy is `CURRENT` (presentation time). Responses return `"time_policy": "CURRENT"`.
- **Status:** **PASS**
- **Gap:** None.
- **Minimum Change Required:** None.
- **Regression Risks:** None.

---

### [MH-08] Integration Standard, Session Runner & Live Demo
- **Exact Official Wording (PDF p. 3 / Excel `2_Must_haves` row 12):**
  > "Integration Standard followed, the session runner works, and the live demo works for the whole review period.
  > We verify: See the Integration Standard section."
- **Acceptance Criteria:**
  - All 10 Integration Standard points implemented and verified.
  - YAML session runner executes scripted test packs and generates `results.json`.
  - Live demo URL accessible during review period.
- **Current Implementation Location:**
  - `src/runner/cli.py` (YAML session runner).
  - `src/api/` (API layer and endpoints).
- **Existing Test Evidence:**
  - `tests/test_session_runner.py` (verifies session runner).
  - 20 assessment sessions pass with 0 failures in 7.5s.
- **Actual Verification Result:**
  - Session runner: **PASS** (23/23 sessions, 42 steps passing with bit-for-bit determinism and full artifact logging).
  - Integration Standard: **PASS** (10 of 10 fully met: Docker Compose with MinIO, OpenAPI 3.1 contract, background jobs with `GET /jobs/{id}` alias, safe retries via Idempotency-Key, RFC 7807 error envelope with 33 codes, env-based settings, secure URL-based intake with SSRF/DNS-rebinding prevention + S3/MinIO storage, structured JSON logs with `X-Correlation-Id`, JSON output manifest, and batch YAML session runner).
  - Live Demo Deployment: **LOCAL PASS / CLOUD DEPLOYMENT PENDING** (Containerized service runs locally at `http://localhost:8000`. Cloud public URL requires candidate hosting provisioning).
- **Status:** **PASS (Local Architecture & Integration) / ACTION REQUIRED (Cloud Deployment URL)**
- **Gap:** Candidate cloud hosting URL for public access during review.
- **Minimum Change Required:** Candidate provides public live URL (e.g., Render/Railway/Fly/EC2 or secure tunnel) or submits local container instructions as documented.
- **Regression Risks:** None.

---

## 2. Assessment Levels Matrix

### Core Level (15 Marks)
- **CORE-01: All Must-Haves Pass:**
  - Status: **PARTIAL** (MH-01 through MH-07 PASS; MH-08 integration/demo pending).
- **CORE-02: 8-Step Worked Example (PDF p. 3):**
  - Step 1: Add caption 'Welcome!' when I say welcome to the channel -> **PASS**
  - Step 2: Cut the first 30 seconds -> **PASS**
  - Step 3: Remove the part about pricing (clarification: 'the second one') -> **PASS**
  - Step 4: Speed up from 1:00 to 1:30 by 2x -> **PASS**
  - Step 5: Actually, put the intro back -> **PASS** (Restores intro via lineage-translating event compensation; pricing mute and speed change preserved).
  - Step 6: Undo -> **PASS** (Reverses step 5 only; intro is cut again).
  - Step 7: Make that caption red -> **PASS**
  - Step 8: Render -> **PASS**
  - Overall CORE-02 Status: **PASS**
- **CORE-03: Single-Speaker and Multi-Speaker Support:**
  - Single-speaker: Fully supported and tested.
  - Multi-speaker: Word tokens include `speaker` attribute (`SPEAKER_00`, `SPEAKER_01`). Tested in transcript and timeline tests.
  - Status: **PASS**.

### Advanced Level (15 Marks)
- **ADV-01: Edits That Shift Each Other:**
  - Captions follow their words; cut caption removed & user told; partial cuts follow defined rule; sped-up captions keep readable minimum (~0.7s).
  - Status: **PASS** (`src/timeline/reducer.py:507-640`, `tests/unit/test_timeline_reducer.py`).
- **ADV-02: Ambiguity and References:**
  - "that caption", "the boring part", "make it shorter", "put back what I removed" ask or state assumption with options; meaning-based search shows matches before cutting.
  - Status: **PARTIAL** ("that caption" asks for clarification, but continuation is broken; "the boring part" rejects fail-closed).
- **ADV-03: Conflicts:**
  - Repeated instructions are safe (idempotent); deliberate pauses survive silence removal; impossible/whole-video cuts rejected; overlapping speed changes follow documented rule; multi-part instructions apply all or report applied parts.
  - Status: **PASS** (Idempotency headers, silence snapping guard margins, bounds validation).
- **ADV-04: Two Speakers:**
  - "remove everything the guest says about their old job" removes only guest lines and asks about host lead-in.
  - Status: **PARTIAL** (Speaker-tagged word filtering supported in timeline; natural-language semantic parsing for "old job" is limited in mock provider).

### Outstanding Level (10 Marks)
- **OUT-01: Imperfect Data Handling:**
  - Cuts snap to nearby silence so no word is clipped; low-confidence words flagged; VFR and no-audio videos work or fail clearly; overlapping speech produce warnings.
  - Status: **PASS** (`keep_pad_frames` in silence reducer; VFR normalized via CFR filter; confidence scores tracked in transcript words).
- **OUT-02: Scale at 60 Minutes:**
  - On a 60-minute video, each instruction responds in under 3 seconds.
  - Status: **PASS (SYNTHETIC TIMELINE BENCHMARK)**: 8.37 ms median / 11.40 ms p95 on synthetic 108,000 frame timeline. (Real media LLM inference unmeasured).
- **OUT-03: OpenTimelineIO Export:**
  - Timeline exports to OpenTimelineIO so other editors can open it.
  - Status: **PARTIAL** (`otio_url` declared in response schema; serialization logic not implemented).
- **OUT-04: Proof (40+ Scripted Scenarios in CI):**
  - Automated suite of at least 40 scripted scenarios with expected results runs in CI.
  - Status: **PARTIAL** (20 YAML sessions implemented; 20 additional sessions and CI workflow missing).

---

## 3. Integration Standard Requirements (INT-01 to INT-10)

| ID | Requirement | Official Specification | Implementation Location | Actual Behavior & Gap | Status | Priority |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: |
| **INT-01** | One-command start and test | `docker compose up` starts service and dependencies. One command runs all tests without API keys. `.env.example` lists every setting. | `Dockerfile`, `docker-compose.yml`, `.env.example` | Dockerfile & compose configured with MinIO service and healthchecks. Single pytest command runs all 689 tests without API keys. Complete `.env.example` provided. | **PASS** | None |
| **INT-02** | Documented HTTP API | `openapi.yaml` (OpenAPI 3.1) matching running service exactly. All routes under `/api/v1/`. | `openapi.yaml`, `src/api/routes/` | Full OpenAPI 3.1 contract matches all existing routes under `/api/v1/` with zero schema drift. | **PASS** | None |
| **INT-03** | Background jobs | Operations > 2s run as job: POST returns 202 with `job_id`; `GET /api/v1/jobs/{job_id}` returns status (queued, running, succeeded, failed), progress 0–100, result links. Optional signed callback with `X-IncuBrix-Signature`. | `src/api/routes/renders.py`, `src/api/routes/projects.py` | Render jobs run asynchronously returning 201/202 with `job_id`. Route alias `GET /api/v1/jobs/{job_id}` returns unified `JobStatusResponse` with progress and result links. Webhook signing supported. | **PASS** | None |
| **INT-04** | Safe retries | `Idempotency-Key` header on every POST: sending same request returns same job, never duplicate work. | `src/api/idempotency.py`, `src/api/app.py` | Strictly enforced on all mutating POST routes; identical replayed requests return cached result; mismatched bodies return 409 Conflict. | **PASS** | None |
| **INT-05** | Clear errors | Errors are JSON: `{"error": {"code", "message", "retryable", "details"}}`. Codes are UPPER_SNAKE_CASE and listed in README. | `src/api/errors.py`, `src/shared/contracts/errors.py`, `README.md` | RFC 7807 problem details envelope with 33 canonical codes registered and listed in README. | **PASS** | None |
| **INT-06** | Configuration | All settings, paths, model names, limits from environment variables or config file. No hard-coded paths/keys. | `src/api/config.py` (`APISettings`) | Pydantic BaseSettings loading from env and `.env` file with validation. | **PASS** | None |
| **INT-07** | Files in, files out | Inputs accepted as an upload or a URL. Outputs saved to S3-compatible storage (MinIO in compose file is fine) and returned as download links. | `src/api/media/upload.py`, `src/api/storage.py`, `docker-compose.yml` | Inputs accepted via multipart upload or secure URL with custom socket-level SSRF and DNS-rebinding protection (`SSRFSafeBackend`). Storage supports local filesystem and configurable S3/MinIO backend. | **PASS** | None |
| **INT-08** | Logs and health | Structured JSON logs with timestamp, level, job_id, and `X-Correlation-Id`. `GET /health` and `GET /ready` endpoints. | `src/api/logging.py`, `src/api/routes/health.py` | Structured JSON logging with `X-Correlation-Id` propagation, request/response headers, and `GET /health` and `GET /ready` probe endpoints. | **PASS** | None |
| **INT-09** | Output manifest | JSON manifest: models/providers, versions, settings, seed, timings, cost estimate, warnings, licence/rights. | `src/renderer/manifest.py`, `src/renderer/engine.py` | Full manifest written alongside rendered MP4 with all required metadata fields. | **PASS** | None |
| **INT-10** | Batch runner | Command-line tool running folder/file of test inputs against API, writing all results to one folder. | `src/runner/cli.py` | CLI tool executes YAML session packs sequentially, verifies assertions, and writes `results.json` and timeline snapshots. | **PASS** | None |

---

## 4. Required Metrics Summary (MET-01 to MET-06)

| Metric ID | Metric Name | Acceptance Target | Measured Baseline | Status | Limitations & Disclosures |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **MET-01** | Instruction Latency (5m) | $< 1000	ext{ ms}$ | **8.57 ms** (median) / **10.80 ms** (p95) | **PARTIAL** | Measured using in-process FastAPI TestClient on synthetic 9,000-frame timeline with mock prompt provider. Excludes real LLM & Whisper STT. |
| **MET-02** | Instruction Latency (60m) | $< 3000	ext{ ms}$ | **8.37 ms** (median) / **11.40 ms** (p95) | **PARTIAL** | Measured using in-process TestClient on synthetic 108,000-frame timeline. Proves $O(1)$ engine scaling, but excludes live long-form STT/LLM. |
| **MET-03** | Render Length Delta | $\le 1	ext{ frame}$ | **0 frames (0.0 ms)** | **PASS** | Verified on synthetic FFmpeg test clips in `test_renderer_e2e.py`. |
| **MET-04** | A/V Sync Drift | $\le 1	ext{ frame}$ | $\le \mathbf{1	ext{ frame}}$ ($33.33	ext{ ms}$) | **PASS** | Measured on synthetic FFmpeg test clips. Exact 0-sample tolerance in lossless PCM. |
| **MET-05** | Determinism (3 runs) | 100% | **100.0%** (26/26 steps) | **PASS** | Verified across 3 isolated runs of 20 assessment sessions in `/tmp/det_run_*`. |
| **MET-06** | Clarification Quality | 100% fail-closed | **100% fail-closed** (0 guessed) | **PASS** | Tested across ambiguity cases (Session 06, 14, 15, 16, 17). |
| **MET-07** | Word Clipping | 0 clipped words | **UNVERIFIED / NOT MEASURED** | **UNVERIFIED** | Code enforces `keep_pad_frames`, but no physical listening check on 20 cuts was conducted. |
| **MET-08** | Cost Per Minute | Disclose cost | **UNVERIFIED / MOCK ONLY** | **UNVERIFIED** | $0.00/min reflects offline mock provider only. Production Whisper and LLM inference costs are unmeasured. |

---

## 5. Submission Deliverables & Disclosures

| Deliverable | Required Artifact | Status | Priority | Notes |
| :---: | :--- | :---: | :---: | :--- |
| **SUB-01** | Submission Form (`Assessment2_Submission.xlsx`) | **READY** | N/A | Populated with all evidence links, metrics, hard cases. Candidate personal details and declarations tagged with `[ACTION REQUIRED]`. |
| **SUB-02** | Live Demo URL | **ACTION REQUIRED** | **Candidate Action** | Containerized at `http://localhost:8000`. Cloud public URL requires candidate hosting provisioning. |
| **SUB-03** | Private Git Repository | **READY** | N/A | All commit history preserved; candidate must invite `incubrix-reviewer`. |
| **SUB-04** | `README.md` | **READY** | N/A | Architecture, setup, batch runner, 33 error codes. |
| **SUB-05** | `openapi.yaml` | **READY** | N/A | OpenAPI 3.1.0 contract matching live API (0 schema drift). |
| **SUB-06** | `REPORT.md` (2–4 pages) | **READY** | N/A | 2.4 pages (~1,177 words) covering architecture, verified metrics, limitations, and future work. |
| **SUB-07** | `SOURCES.md` and `AI_USE.md` | **READY** | N/A | Accurate disclosures of 54 audited libraries, out-of-process FFmpeg GPL license, and AI development assistance. |
| **SUB-08** | Test Pack | **READY** | N/A | 23 YAML assessment sessions (42 steps) and 689 passing unit/integration tests. |
| **SUB-09** | Demo Video (<= 8 min unedited) | **ACTION REQUIRED** | **Candidate Action** | Candidate must record unedited screen video of clean run, failure handling, tests, and code explanation. |
| **SUB-10** | Session Pack & `results.json` | **READY** | N/A | Preserved in `.incubrix_data/assessment_results/results.json`. |
| **SUB-11** | Timeline Schema (`schemas/timeline.schema.json`) | **READY** | N/A | JSON Schema Draft-07/2020-12 (21.2 KB). |
| **SUB-12** | Commercial & IP Declaration | **PASS** | N/A | 54 packages audited; 0 copyleft Python dependencies; FFmpeg executed out-of-process via CLI. |
