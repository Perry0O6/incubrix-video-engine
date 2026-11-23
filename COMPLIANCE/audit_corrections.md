# INCUBRIX VIDEO ENGINE — COMPLIANCE AUDIT CORRECTIONS & GAP REVALIDATION

**Audit Revision Date:** 2026-11-23
**Status:** READ-ONLY Verification & Classification Correction

This document details every correction made to the initial compliance audit following strict re-examination against the authoritative Assessment PDF and Submission Excel Workbook.

---

## 1. Summary of Status & Priority Corrections

| Requirement / Item | Initial Audit Status | Corrected Status | Initial Priority | Corrected Priority | Reason for Correction |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MH-03: Three-Way Answers** | PASS | **PARTIAL** | N/A | **P1** | Initial audit tested only first-turn fail-closed behavior on ambiguity. Multi-caption clarification continuation is defective in `src/api/prompts/mock.py` (`_handle_update_caption` ignores continuation choices and loops). |
| **MH-06: Operations & History** | PARTIAL | **PARTIAL** | P1 | **P1** | Re-confirmed PARTIAL. Natural-language selective restoration is not parsed in `mock.py`. Safe event targeting, ambiguity handling, compensation, and undo/redo must be fully validated. |
| **MH-08: Integration & Live Demo** | PARTIAL | **PARTIAL** | N/A | **P1** | Initial audit evaluated MH-08 mostly on session runner. Must be evaluated against all 10 Integration Standards (where MinIO, URL intake, and `/jobs/{id}` alias are incomplete) plus missing Live Demo URL. |
| **INT-01: One-command start/test** | PASS | **PARTIAL** | N/A | **P2** | Static Dockerfile/compose exist, but Docker daemon is unavailable in this environment, making live Docker container startup unverified. |
| **INT-03: Background Jobs** | PARTIAL | **PARTIAL** | P1 | **P1** | Missing top-level `GET /api/v1/jobs/{job_id}` route alias (currently under `.../renders/{job_id}`). Webhook callback signing with `X-IncuBrix-Signature` is also unverified. |
| **INT-07: Files in, Files out** | PARTIAL | **PARTIAL** | P2 | **P1** | **Re-ranked from P2 to P1.** The brief explicitly mandates: *"Inputs accepted as an upload or a URL. Outputs saved to S3-compatible storage (MinIO in the compose file is fine) and returned as download links."* URL intake and S3/MinIO output storage are missing. |
| **INT-08: Logs and Health** | PARTIAL | **PARTIAL** | P1 | **P1** | Middleware checks `X-Request-ID` rather than the required `X-Correlation-Id`. |
| **OUT-04: Proof (40 Scenarios)** | PARTIAL | **PARTIAL** | P3 | **P3** | Adding 20 YAMLs to reach 40 is insufficient unless scenarios actually execute in CI. A CI configuration (`.github/workflows/ci.yml`) is also required. |
| **MET-01: Instruction Latency** | PASS | **PARTIAL (SYNTHETIC)** | N/A | **P4** | 8.57 ms and 8.37 ms benchmarks measure in-process FastAPI TestClient on synthetic timeline state with mock prompt parsing. Does not measure real LLM inference or live Whisper transcription. |
| **MET-05: Word Clipping** | PASS | **NOT MEASURED / UNVERIFIED** | N/A | **P4** | Initial audit inferred zero clipping from `keep_pad_frames` in reducer code. The brief requires: *"Number of cuts that clip part of a word, from a listening check of 20 cuts."* No physical audio listening test was conducted. |
| **MET-06: Cost Per Minute** | PASS ($0.00) | **UNVERIFIED / MOCK ONLY** | N/A | **P4** | $0.00 represents local mock prompt provider cost only. Production STT and LLM costs are not $0.00 and remain unmeasured. |
| **Mandatory Deliverables** | N/A | **MISSING** | P4 | **P1 (Submission Requirement)** | `REPORT.md`, `SOURCES.md`, `AI_USE.md`, and the Excel submission form are mandatory deliverables, not cosmetic. |

---

## 2. Detailed Technical Revalidations

### 2.1 Multi-Caption Clarification Flaw in MH-03
- **Inspection Finding:** In `src/api/prompts/mock.py:596-608`, `update_cap_match` dispatches to `_handle_update_caption(target_caption_id=..., patch_str=..., state=...)`.
- **Defect:** `_handle_update_caption` does not accept `clarification_id` or `clarification_response`. When multiple captions exist and no explicit caption ID is provided in the instruction, it correctly returns `needs_clarification`. However, when the client submits the follow-up request with `clarification_id` and choice (e.g. `"1"` or `"cap_001"`), the method ignores the clarification parameters and returns `needs_clarification` again, creating an infinite loop.
- **Classification:** `PARTIAL`. (Initial fail-closed: PASS; Clarification continuation: FAIL).

### 2.2 Natural-Language Restoration Safety Architecture in MH-06
- **Safety Rule:** Restoration cannot be solved by a broad regex blindly targeting the latest cut event.
- **Required Architecture:**
  1. Parse instruction for intent to restore a specific content interval (e.g. "put back the intro" -> range 0:00 to 0:30).
  2. Inspect the active branch history for `CUT_RANGE` events.
  3. Match target cut events against the requested range.
  4. If multiple cut events intersect the range, return `needs_clarification` with specific candidate events.
  5. If exactly one event matches, invoke `history.compensate_event(state, target_event_id, mode="SUPPRESS", cascade_policy="WARN_AND_SKIP_DEPENDENTS")`.
  6. Ensure subsequent `undo` reverses the compensation event.
- **Classification:** `PARTIAL` until full safety semantics and end-to-end test are verified.

### 2.3 S3-Compatible Storage and URL Media Intake in INT-07
- **Inspection Finding:** The assessment brief explicitly states in Integration Standard Point 7:
  > *"Inputs accepted as an upload or a URL. Outputs saved to S3-compatible storage (MinIO in the compose file is fine) and returned as download links."*
- **Defect:** The current API accepts only file uploads / local paths, and outputs are saved to the local filesystem only. No MinIO service exists in `docker-compose.yml`, and no S3 client exists in `src/api/storage.py`.
- **Classification:** Re-classified as **P1 Core Integration Gap**.

### 2.4 Metric Claims Revalidation
- **Instruction Latency:** Must be clearly labeled as `SYNTHETIC BENCHMARK` (measuring FastAPI + Pydantic + timeline reducer, excluding external LLM / STT).
- **Word Clipping:** Marked `NOT MEASURED / UNVERIFIED` until a listening check on 20 rendered cut boundaries is performed or simulated with boundary analysis.
- **Cost:** Marked `UNVERIFIED / MOCK ONLY` ($0.00 for mock provider; cloud/live model costs must be estimated or marked not measured).
- **A/V Sync and Duration:** Measured on synthetic test vectors (`test_renderer_e2e.py`); marked `PASS (synthetic vectors) / UNVERIFIED (60-minute full render)`.
