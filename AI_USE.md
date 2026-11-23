# IncuBrix Assessment 2 — Declaration of AI Assistance (AI_USE.md)

This document provides complete, transparent disclosure of the AI tools, methodologies, prompting strategies, and human verification gates utilized during the development and hardening of the IncuBrix Prompt-Based Video Editing Engine.

---

## 1. AI Tooling Employed

- **Primary Assistant:** Antigravity AI Agent (Google DeepMind).
- **Core Models:** Gemini 2.5 Pro / Thinking Model.
- **Environment:** Visual Studio Code with Antigravity integration on WSL2 Ubuntu.

---

## 2. Scope of AI Assistance

AI assistance was applied iteratively under strict human architectural oversight across the following areas:

1. **Architecture & Contract Verification:**
   - Auditing codebase compliance against the authoritative IncuBrix Assessment Brief (PDF) and Submission Workbook (Excel).
   - Formulating formal invariant specifications for timeline state hashing, segment lineage, and fail-closed error handling.
2. **Selective Restoration Engineering (Phase 1B):**
   - Investigating the dependency breakdown caused by upstream cut suppression.
   - Designing and implementing Option A (segment-lineage translation during historical replay in `src/timeline/history.py`), preserving source intervals $[S, E)$ across split segments.
3. **P1 Integration Gap Closure:**
   - Generating dual correlation ID middleware (`X-Correlation-Id` / `X-Request-ID`).
   - Implementing secure SSRF-protected URL media intake with IP range inspection.
   - Building optional S3/MinIO upload integration.
   - Adding top-level alias route `GET /api/v1/jobs/{job_id}`.
4. **Test Suite Expansion & YAML Assessment Sessions:**
   - Authoring `tests/unit/test_selective_restoration.py` covering 12 rigorous boundary conditions.
   - Creating deterministic YAML assessment sessions (`18_reorder_segments.yaml`, `19_duplicate_segment.yaml`, `20_auto_caption.yaml`, `21_restore_cut_intro.yaml`).
   - Adding unit tests for S3 storage and SSRF URL intake.

---

## 3. Human Oversight & Verification Protocol

To ensure no unverified code or hallucinated claims entered the repository, every AI suggestion was subjected to strict verification gates:

1. **Protected File Invariant:**
   - 27 out of 28 core engine architecture files (`src/shared/contracts/`, `src/timeline/reducer.py`, `src/timeline/validation.py`, `src/renderer/`, `src/api/storage.py`) were kept strictly monitored against recorded SHA-256 baseline hashes.
   - Only `src/timeline/history.py` was modified, under explicit prior architectural authorization.
2. **Automated Test Validation:**
   - No code change was accepted without passing all 689 unit and integration tests and all 21 YAML assessment sessions.
   - Code style was validated using `ruff check` and `ruff format --check`.
3. **No Synthetic Pass Claims:**
   - Verification evidence documents exact command outputs, host specifications, and test execution times.
   - Docker daemon execution and live public deployment URLs are transparently disclosed as local/unperformed rather than falsely marked as PASS.

---

## 4. Prompts & Interaction Summary

Key prompting workflows included:
- *"Perform a read-only compliance audit against every requirement in IncuBrix Assessment 2."*
- *"Design the smallest safe architecture change supporting selective restoration of an earlier cut while preserving downstream edits."*
- *"Implement segment-lineage translation using ProjectedSegment.lineage_root_id and exact half-open source intervals."*
- *"Add SSRF protection validating URL schemes, redirects, and resolved IP addresses against private networks."*
- *"Generate comprehensive test cases asserting bit-for-bit timeline hash determinism and no duplicate source content."*
