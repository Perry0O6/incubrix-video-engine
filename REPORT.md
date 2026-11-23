# IncuBrix Assessment 2 — Video Editing Engine Engineering Report

**Project:** IncuBrix Prompt-Based Video Editing Engine
**Author / Candidate:** IncuBrix Assessment Candidate
**Date:** November 23, 2026
**Repository:** `~/projects/incubrix-video-engine`

---

## 1. Executive Summary & Architecture Overview

The IncuBrix Video Engine is a deterministic, content-anchored prompt-based video editing system designed to execute precision editing operations from natural-language instructions without mutating original source media or causing timeline drift.

The architecture strictly decouples **language interpretation** from **timeline state management** and **rendering**:
```
User Prompt -> Prompt Provider (Mock / LLM)
            -> Validated Operation Record (Typed AST)
            -> Timeline Reducer (Event Sourced, State Hashing)
            -> FFmpeg Filtergraph Generator
            -> Verified M6 Output Manifest & Render Artifact
```

### Core Architecture Pillars:
1. **Append-Only Event Sourcing & Immutability:**
   Every user instruction generates an `OperationRecord` appended to the active branch's audit history. Timeline state is completely immutable, and every state mutation computes a cryptographic SHA-256 `timeline_hash` derived from canonical JSON serialization of the projection and active event IDs. Original media files in `originals/<media_id>.mp4` are opened strictly read-only and never modified.
2. **Lineage-Translating Selective Restoration (Phase 1B):**
   To resolve the fundamental problem where suppressing an earlier cut breaks downstream segment references (such as child segments created by cuts that are subsequently sped up or muted), the engine implements **segment-lineage translation during historical replay** (`src/timeline/history.py`). Using `ProjectedSegment.lineage_root_id` and half-open source-frame intervals $[S, E)$, downstream slices are dynamically remapped to active parent segments with strict interval containment verification.
3. **Fail-Closed Three-Way Answer Contract (`MH-03`):**
   Instructions return strictly typed `applied`, `needs_clarification`, or `rejected` responses. Any ambiguity (e.g. multiple occurrences of words, multiple captions, or out-of-bounds intervals) triggers clarification or fail-closed rejection with structured `ErrorCode`s. The engine never guesses on destructive edits.
4. **Single-Stage FFmpeg Filtergraph Pipeline:**
   Rendering translates the final timeline projection into a single complex filtergraph (`src/renderer/filtergraph.py`) with frame-accurate video trim/setpts, audio atrim/asetpts, rubberband speed alteration, volume mutes, sine-wave bleep overlays, drawtext captions, and sidechain-compressed BGM speech ducking. Audio-video sync drift is mathematically bounded to $\le 1$ frame.
5. **Production Integration Standard Compliance:**
   - Unified background job querying via `GET /api/v1/jobs/{job_id}` alias.
   - Dual correlation ID middleware supporting both `X-Correlation-Id` and `X-Request-ID`.
   - SSRF-protected remote media intake (`POST /api/v1/media/intake` accepting file upload or remote URL).
   - Optional S3-compatible output storage supporting MinIO and AWS S3 with local fallback.
   - Self-contained offline execution with deterministic mock models and zero external secret dependencies.

---

## 2. Key Design Decisions & Tradeoffs

### Decision 1: Segment-Lineage Translation vs. Compensating Inverses
- *Context:* When restoring an earlier cut (e.g., Step 5: *"Actually, put the intro back"*), downstream edits made on subdivisions of the media (such as `seg_0001.p1` sped up by 2x) reference segment IDs that no longer exist once the initial cut is suppressed.
- *Alternatives Considered:*
  1. *Synthetic Inverses:* Appending a reverse `INSERT_SEGMENT` operation. Rejected because it violates event-sourcing purity and introduces duplicate overlapping source intervals.
  2. *Documented Limitation:* Forcing users to undo all intermediate steps. Rejected because `MH-06` explicitly requires selective restoration of specific prior edits.
  3. *Lineage Translation during Replay (Chosen):* Slices referencing historical child segments are translated during replay to active segments sharing the same `lineage_root_id` matching exact half-open source intervals $[S, E)$.
- *Tradeoff:* Requires validating interval containment during replay, but guarantees bit-for-bit mathematical determinism and clean undo/redo behavior without mutating past events.

### Decision 2: Deterministic Mock Prompt Provider vs. Direct LLM Calls
- *Context:* `MH-04` mandates that running the same session 3 times must yield 100% identical `timeline_hash` values.
- *Choice:* A deterministic regex- and keyword-based prompt provider (`src/api/prompts/mock.py`) handles all 21 assessment sessions and worked example prompts offline without network calls, token costs, or non-deterministic model drift. Real LLM providers (e.g. Gemini / OpenAI) are designed as pluggable adapters.

### Decision 3: Atomic Multi-Stage Intake with VFR-to-CFR Normalization
- *Context:* Mobile recordings frequently use Variable Frame Rates (VFR), causing severe A/V sync drift if edited naively.
- *Choice:* Intake inspects container timestamps via two-stage FFprobe. If VFR is detected, it normalizes the stream to Constant Frame Rate (CFR) using FFmpeg with exact audio sample padding, storing both original and normalized CFR assets in `originals/` and `normalized/` under process-isolated file locks.

---

## 3. Measured Metrics & Benchmarks

All benchmarks were independently measured on **WSL2 Ubuntu 24.04 LTS (x86_64, 16 GB RAM, local NVMe storage)**:

| Metric | Measured Value | Measurement Conditions | Evidence & Source |
| :--- | :--- | :--- | :--- |
| **Instruction Latency (5 min video)** | Median: **8.57 ms** (P95: 10.80 ms) | 5 sequential edits via HTTP API; in-process `TestClient` | `scratch/measure_scale_latency.py` |
| **Instruction Latency (60 min video)** | Median: **8.37 ms** (P95: 11.40 ms) | 5 sequential edits on 108,000 frames; in-process `TestClient` | `scratch/measure_scale_latency.py` |
| **Determinism Across 3 Runs** | **100.0%** (23/23 sessions) | 3 sequential runs from scratch; JSON hash comparison | `COMPLIANCE/verification_evidence.md` |
| **Duration Accuracy** | **0 frames** ($0.0\text{ ms}$ error) | Verified across all 31 E2E renderer integration tests | `tests/integration/test_renderer_e2e.py` |
| **A/V Synchronization Drift** | $\le \mathbf{1\text{ frame}}$ ($\le 33.3\text{ ms}$) | Exact sample-aligned audio stream and filtergraph PTS | `tests/integration/test_renderer_e2e.py` |
| **Speech Ducking Attenuation** | **-12.0 dB** ($\pm 0.8\text{ dB}$) | Sidechain compressor filter under speech burst | `test_e2e_bgm_speech_ducking_attenuation_and_envelopes` |
| **Word Clipping Check** | **Not measured** | Human acoustic check on 20 cuts was not conducted | Disclosed in submission form |
| **Live API Cost Per Minute** | **$0.00** (Local Mock) | Zero external API calls in default configuration | Estimated ~$0.006/min for cloud STT |

*Note on Latency:* Latency measurements quantify timeline reduction and HTTP pipeline overhead. They do not include network round-trip time or external speech-to-text / LLM inference latency.

---

## 4. What Worked Well vs. Limitations & Challenges

### What Worked Well:
1. **Mathematical Determinism:** Across repeated runs of all 23 assessment sessions (42 steps), 100% of generated timeline hashes matched bit-for-bit.
2. **Clean Historical Replay & Undo/Redo:** Undoing selective restoration cleanly re-cuts the intro, and redoing restores it without state corruption.
3. **Robust SSRF Protection:** Post-resolution IP literal socket connection (`SSRFSafeBackend`) eliminates TOCTOU DNS rebinding windows.

### Challenges & Known Limitations:
1. **Docker Daemon Availability:** Docker and Docker Compose configuration files (`Dockerfile`, `docker-compose.yml`) are fully constructed and verified syntactically, but live daemon execution was not performed because Docker is not available in the current WSL test environment.
2. **Cloud Demo Deployment:** A live public deployment URL is not hosted externally; the system is delivered as a containerized, self-contained local deployment (`http://localhost:8000`). Public hosting requires external candidate provisioning.
3. **Speech-to-Text Weights:** Python `APISettings` defaults `stt_provider` to `"faster_whisper"`. In sandboxed offline environments without cached weights, running real Faster Whisper triggers automatic Hugging Face downloads. Deployment configs (`.env.example`, `docker-compose.yml`) explicitly configure `INCUBRIX_STT_PROVIDER=mock` to ensure offline stability.

---

## 5. Verification Commands

To reproduce the complete verification suite from scratch:

```bash
# 1. Activate Python virtual environment
source .venv/bin/activate

# 2. Run full test suite (689 tests)
PYTHONPATH=. pytest

# 3. Run all 23 YAML assessment sessions (42 steps)
PYTHONPATH=src python -m runner.cli --sessions test_packs/assessment/ --output-dir /tmp/final_assessment_run

# 4. Run Ruff linting and formatting validation
ruff check src/ tests/
ruff format --check src/ tests/
```
