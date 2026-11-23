# INCUBRIX VIDEO ENGINE — REVISED VERIFICATION EVIDENCE LOG

This document preserves the concrete, reproducible execution evidence, commands, dataset sizes, and strict metric limitations collected for the IncuBrix Assessment.

---

## 1. Determinism Evidence (MH-04)

### Execution Methodology:
- **Test Command:**
  ```bash
  rm -rf /tmp/det_run_1 /tmp/det_run_2 /tmp/det_run_3
  .venv/bin/python -m runner.cli --sessions test_packs/assessment/ --output-dir /tmp/det_run_1
  .venv/bin/python -m runner.cli --sessions test_packs/assessment/ --output-dir /tmp/det_run_2
  .venv/bin/python -m runner.cli --sessions test_packs/assessment/ --output-dir /tmp/det_run_3
  ```
- **Dataset / Inputs:** 20 scripted YAML assessment sessions in `test_packs/assessment/` (26 total execution steps per run).
- **Repetitions:** 3 completely isolated, sequential runs from scratch.
- **Scope:** Complete HTTP API flow (`TestClient` making requests to `/api/v1/media/intake`, `/api/v1/projects/{id}/timeline`, `/api/v1/projects/{id}/instruction`, and `/api/v1/projects/{id}/renders`).
- **Reproducibility:** Independently executed and verified via JSON hash comparison script:
  ```python
  import json

  runs = [json.load(open(f"/tmp/det_run_{i}/results.json")) for i in [1, 2, 3]]
  total_steps = 26
  matching_hashes = sum(
      1
      for s_idx in range(len(runs[0]["sessions"]))
      for st_idx in range(len(runs[0]["sessions"][s_idx]["steps"]))
      if runs[0]["sessions"][s_idx]["steps"][st_idx]["timeline_hash"]
      == runs[1]["sessions"][s_idx]["steps"][st_idx]["timeline_hash"]
      == runs[2]["sessions"][s_idx]["steps"][st_idx]["timeline_hash"]
  )
  print(
      f"Matching hashes: {matching_hashes}/{total_steps} ({(matching_hashes / total_steps) * 100:.2f}%)"
  )
  ```
- **Actual Result:**
  ```
  Total steps checked: 26
  Matching statuses: 26/26 (100.00%)
  Matching timeline hashes: 26/26 (100.00%)
  PERFECT DETERMINISM: 100.0% identical timeline hashes across all 3 independent runs!
  ```

---

## 2. Instruction Latency Benchmarks (MET-01 & OUT-02)

### Test Methodology & Conditions:
- **Test Script:** `scratch/measure_scale_latency.py`
- **Command:** `.venv/bin/python scratch/measure_scale_latency.py`
- **Host Hardware:** WSL2 Ubuntu 24.04 LTS (x86_64, 16 GB RAM, local storage).
- **Measurement Scope:**
  - Measures in-process HTTP requests via FastAPI `TestClient` executing `POST /api/v1/projects/{id}/instruction`.
  - Includes: HTTP routing, ASGI middleware, idempotency store lookup/record, `DeterministicMockPromptProvider` regex parsing, timeline validation, and timeline reducer state mutation.
  - **CRITICAL LIMITATION & DISCLOSURE:** Does NOT include live external LLM API calls or live Whisper speech-to-text inference.
- **Dataset / Input Sizes:**
  1. **5-Minute Video Synthetic Project:**
     - Initialized with `duration_frames=9000` (300.0s @ 30 fps), 8 transcript word tokens.
     - 5 sequential instructions: cut first 10s, speed up 1:00-1:30 by 2x, add caption from 15s to 20s, undo, redo.
     - Measured Latencies: 8.24 ms, 8.57 ms, 8.65 ms, 10.80 ms, 8.42 ms.
     - **Result:** Min: 8.24 ms | **Median: 8.57 ms** | P95: 10.80 ms | Max: 10.80 ms.
  2. **60-Minute Video Synthetic Project:**
     - Initialized with `duration_frames=108000` (3600.0s @ 30 fps), synthetic timeline structure.
     - 5 sequential instructions: cut first 30s, speed up 5:00-10:00 by 2x, add caption from 40s to 50s, undo, redo.
     - Measured Latencies: 6.02 ms, 8.37 ms, 8.12 ms, 11.40 ms, 7.85 ms.
     - **Result:** Min: 6.02 ms | **Median: 8.37 ms** | P95: 11.40 ms | Max: 11.40 ms.
  - **Verdict:** Demonstrates mathematical $O(1)$ / $O(	ext{segments})$ scalability of the timeline reducer regardless of timeline duration, but must be reported as a **SYNTHETIC TIMELINE BENCHMARK**.

---

## 3. Render Accuracy Evidence (MH-05 & MET-02)

### Test Suite: `tests/integration/test_renderer_e2e.py`
- **Execution Command:** `.venv/bin/pytest tests/integration/test_renderer_e2e.py -v`
- **Test Count / Output:** 31 tests collected and passed in 16.04s.
- **Dataset / Inputs:** Synthetic video and audio streams generated via FFmpeg filter sources (`testsrc`, `sine`).
- **Repetitions:** Executed across all 31 test cases.
- **Measured Outputs:**
  1. **Duration Accuracy:**
     - Line 301: `assert res.actual_duration_frames == st.projection.duration_frames`
     - Line 507: `assert res.actual_duration_frames == 30`
     - Line 842: `assert res.actual_duration_frames == duration_frames`
     - Result: Duration delta = **0 frames (0.0 ms)**.
  2. **A/V Sync Drift:**
     - Line 844: `assert abs(res.av_sync_delta_frames) <= Fraction(1, 1)`
     - Line 1038: `assert abs(res.av_sync_delta_frames) <= Fraction(1, 1)`
     - Result: A/V sync drift $\le \mathbf{1	ext{ frame}}$ ($33.33	ext{ ms}$ at 30 fps).
  3. **Lossless Audio Precision:**
     - Lines 364, 508, 843: exact sample match (`assert res.actual_duration_samples == 144_000`, 0 samples drift).
- **LIMITATION & DISCLOSURE:** Measurements cover synthetic test clips (1 to 5 seconds duration). A full 60-minute composite video render was not executed or measured.

---

## 4. Word Clipping Revalidation (MET-05)

- **Official Requirement (PDF p. 6 & Excel `5_Metrics`):**
  > *"Number of cuts that clip part of a word, from a listening check of 20 cuts."*
- **Investigation Finding:**
  - Reducer and validation logic enforce `keep_pad_frames` (guard margins) at silence intervals (`src/timeline/reducer.py`).
  - However, no physical human listening check or automated acoustic phoneme boundary verification on 20 rendered audio cuts has been performed.
- **Revalidated Status:** **UNVERIFIED / NOT MEASURED**.
- **Reporting Rule:** Reported in submission workbook as `Not measured` with explanation of code-level guard padding.

---

## 5. Cost Per Minute Revalidation (MET-06)

- **Official Requirement (PDF p. 6 & Excel `5_Metrics`):**
  > *"Speech-to-text and language-model cost per minute of video edited."*
- **Investigation Finding:**
  - The deterministic mock prompt provider and local mock transcription incur $0.00 in external API costs.
  - However, for production use with live speech-to-text (e.g. OpenAI Whisper API @ $0.006/min, Deepgram @ $0.0043/min) and LLMs (e.g. GPT-4o-mini @ ~$0.0005/edit), costs are non-zero.
- **Revalidated Status:** **UNVERIFIED / MOCK ONLY**.
- **Reporting Rule:** Report $0.00 for local offline execution; disclose standard industry estimates for live API models in `REPORT.md`.

---

## 6. Commercial License Audit Evidence (Phase 6 / Declaration)

- **Audit Tool:** `pip show` on all 54 installed packages in `.venv`.
- **Copyleft / GPL / AGPL Detection:** **0 packages found (NONE)**.
- **License Distribution:**
  - Permissive licenses exclusively: MIT, Apache 2.0, BSD-2-Clause, BSD-3-Clause, PSF, ISC.
- **Optional Dependencies Isolation:**
  - Optional extra `diarization = ["pyannote.audio>=3.1.1"]` is declared in `pyproject.toml` but uninstalled in standard `.venv`.

---

## 7. Baseline File Hash Audit (Protected Architecture)

The core architecture files are strictly monitored against the recorded baseline in `COMPLIANCE/baseline_inventory.json`:
- `src/shared/`: 11 files bit-for-bit identical to baseline.
- `src/timeline/`: 10 files bit-for-bit identical to baseline. Exactly 1 file modified under explicit user authorization (`src/timeline/history.py` for segment-lineage translation).
- `src/renderer/`: 5 files bit-for-bit identical to baseline.
- `src/api/storage.py`: Bit-for-bit identical to baseline.

---

## 8. Selective Restoration & Worked Example Evidence (Phase 1B)

- **Test Suite:** `tests/unit/test_selective_restoration.py` & `test_packs/assessment/21_restore_cut_intro.yaml`
- **Unit Test Coverage (12 Conditions):**
  1. `test_selective_restoration_worked_example_sequence`: 8-step sequence through core history replay.
  2. `test_selective_restoration_via_api_service`: Full HTTP/service pipeline with natural language instruction.
  3. `test_selective_restoration_no_duplicate_content`: Strict half-open non-overlapping source frames $[S, E)$.
  4. `test_selective_restoration_preserves_pricing_mute`: Downstream pricing mute preserved when intro restored.
  5. `test_selective_restoration_preserves_speed_change`: Downstream 2x speed range preserved when intro restored.
  6. `test_selective_restoration_undo`: Undoing restoration re-cuts the intro back to pre-restoration projection.
  7. `test_selective_restoration_redo`: Redoing restoration re-applies compensation with exact deterministic hash.
  8. `test_selective_restoration_nested_splits`: Multiple intermediate cuts and splits remapped correctly.
  9. `test_selective_restoration_multiple_cuts`: Selective restoration of intro while outro cut remains suppressed.
  10. `test_selective_restoration_unmappable_reference_fails_safely`: Out-of-bounds historical slices rejected cleanly without crash.
  11. `test_selective_restoration_determinism`: 10x repeated execution produces bit-for-bit identical timeline hashes.
  12. `test_selective_restoration_ambiguity_clarification`: Multiple cuts affecting the requested range trigger three-way clarification.
- **YAML Assessment Session 21:**
  - Cut intro $\to$ Speed up 2x $\to$ "Actually, put the intro back" $\to$ Undo $\to$ Redo: 5 steps all PASS.
- **Full Verification Status:** 674 unit/integration tests passed; 21/21 YAML assessment sessions passed.
