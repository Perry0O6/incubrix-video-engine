# INCUBRIX VIDEO ENGINE — EVALUATOR DEMONSTRATION SCRIPT

**Format:** Unedited Continuous Screen Recording with Audio Voiceover
**Target Duration:** Maximum 8 minutes (7:45 target)
**Speaker:** Candidate / System Architect
**Repository:** `~/projects/incubrix-video-engine`
**Automated Demo Command:** `PYTHONPATH=src .venv/bin/python scripts/run_evaluator_demonstration.py`

---

## Recording Setup & Visual Layout Checklist

Before recording starts, have two terminal panes / windows ready:
1. **Left Terminal Window:**
   - Active directory: `~/projects/incubrix-video-engine`
   - Virtual environment activated: `source .venv/bin/activate`
   - Command ready to execute: `python scripts/run_evaluator_demonstration.py`
2. **Right Window (Split Pane / IDE):**
   - File 1: [`src/timeline/history.py`](file:///home/parithosh/projects/incubrix-video-engine/src/timeline/history.py) (line ~300, `_translate_slices_to_active_segments`)
   - File 2: [`src/timeline/reducer.py`](file:///home/parithosh/projects/incubrix-video-engine/src/timeline/reducer.py) (line ~510, `_reproject_captions`)
   - File 3: [`COMPLIANCE/evaluator_evidence/evaluator_manifest.json`](file:///home/parithosh/projects/incubrix-video-engine/COMPLIANCE/evaluator_evidence/evaluator_manifest.json)

---

## Detailed Minute-by-Minute Script

```
Timeline Overview:
[0:00 - 0:45] Intro & Engine Architecture
[0:45 - 2:45] Capability A: Complete Editing Lifecycle E2E
[2:45 - 3:45] Capability B: Non-Destructive Integrity Proof (SHA-256)
[3:45 - 4:45] Capability C: Content-Aware Anchoring (Dynamic Reprojection)
[4:45 - 5:45] Capability D: Reliable Ambiguity Handling (Fail-Closed)
[5:45 - 6:45] Code Walkthrough: Lineage Translation & Immutable Reducer
[6:45 - 7:30] Full Automated Test & Session Runner Execution
[7:30 - 7:45] Conclusion & Submission Status
```

---

### [0:00 - 0:45] SECTION 1: Introduction & Architecture Overview

**Visual:** Terminal showing clean repository status (`git status --short`).

**Voiceover:**
> "Hello. Today I am demonstrating the IncuBrix Video Engine, an API-first, prompt-based non-destructive video editing system designed to meet the rigorous specifications of IncuBrix Engineering Assessment 2.
>
> The engine is built on three core architectural principles:
> 1. Absolute non-destructive source immutability,
> 2. Content-aware anchors where edits bind to transcript word tokens rather than fixed time offsets, and
> 3. A fail-closed, three-way response contract: every natural-language prompt returns either `applied`, `needs_clarification`, or `rejected`.
>
> In this 8-minute demonstration, I will prove all four highest-value engineering capabilities: the complete editing lifecycle, non-destructive source integrity, content-aware caption anchoring, and reliable ambiguity handling."

---

### [0:45 - 2:45] SECTION 2: Capability A — Complete Editing Lifecycle E2E

**Visual:** Run the demonstration command in the left terminal:
```bash
python scripts/run_evaluator_demonstration.py
```
Focus attention on the **Capability A** execution block.

**Voiceover:**
> "Let's begin with Capability A: the full editing lifecycle from media intake to final rendering and verification.
>
> 1. **Step 1 (Media Intake):** We upload a 210-second raw interview MP4 via `POST /api/v1/media/intake`. The engine computes its SHA-256 digest and registers it in storage without altering a single byte.
> 2. **Step 2 (Transcription):** We attach a multi-speaker transcript featuring Alice as host and Bob as guest, with timestamped word tokens and multiple pricing occurrences.
> 3. **Step 3 (Add Caption):** We issue: *'Add a caption "Welcome!" when I say welcome to the channel'*. The engine resolves the phrase in the transcript and anchors the caption directly to those word tokens.
> 4. **Step 4 (Cut Intro):** We instruct: *'Cut the first 30 seconds'*. The timeline cuts 900 frames from the presentation.
> 5. **Step 5 & 6 (Ambiguity & Clarification):** We prompt: *'Remove the part about pricing'*. Because pricing appears multiple times, the engine refuses to guess, returns `needs_clarification` with 4 options, and preserves the timeline hash. We clarify *'the second one'*, cutting only the second occurrence.
> 6. **Step 7 (Speedup):** We prompt: *'Speed up from 1:00 to 1:30 by 2x'*.
> 7. **Step 8 (Selective Restoration):** We ask: *'Actually, put the intro back'*. This exercises our Phase 1B segment-lineage translation algorithm: it restores the 30-second intro while seamlessly preserving the downstream pricing cut and 2x speedup.
> 8. **Step 9 & 10 (Undo & Styling):** We call *'undo'* to cleanly reverse the restoration, then style the caption red.
> 9. **Step 11 to 14 (Render & FFprobe):** We submit a render job. The job completes synchronously with status `succeeded` (100%), verified via both `GET /api/v1/jobs/{job_id}` and project download routes. FFprobe verifies the rendered output: exactly 163.00 seconds—precisely 210 seconds minus 30 seconds minus 2 seconds minus 15 seconds."

---

### [2:45 - 3:45] SECTION 3: Capability B — Non-Destructive Source Integrity Proof

**Visual:** Switch to IDE / Terminal displaying [`COMPLIANCE/evaluator_evidence/sha256_integrity_proof.json`](file:///home/parithosh/projects/incubrix-video-engine/COMPLIANCE/evaluator_evidence/sha256_integrity_proof.json).

**Voiceover:**
> "Now let's examine Capability B: Must-Have MH-01, non-destructive editing.
>
> In `sha256_integrity_proof.json`, we inspect the cryptographic proof.
> Before any editing operations took place, the original input media file on disk had SHA-256:
> `311feaa487d2cc2b2273dda35228a644543e772fd7e4a57fb80caeb4610e9d59`.
>
> After a full editing session involving cuts, speed changes, undo, and an active FFmpeg rendering pipeline, we recomputed the file's SHA-256 on disk.
> It matches byte-for-byte: `sha256_match: true`.
>
> Furthermore, the rendered output video has a distinct SHA-256 hash and is written to an isolated render artifacts directory. At no point in the lifecycle is the original source media opened for writing."

---

### [3:45 - 4:45] SECTION 4: Capability C — Content-Aware Editing & Dynamic Reprojection

**Visual:** Display [`COMPLIANCE/evaluator_evidence/capability_c_caption_anchoring.json`](file:///home/parithosh/projects/incubrix-video-engine/COMPLIANCE/evaluator_evidence/capability_c_caption_anchoring.json).

**Voiceover:**
> "Capability C addresses Must-Have MH-02: edits must stick to content.
>
> Notice what happens to our caption 'Welcome!':
> - It is bound to transcript words `['w_w', 'w_t', 'w_th', 'w_c']`, corresponding to source frames [1260, 1320) (42 to 44 seconds into the original video).
> - Initially, the presentation cue is also at [1260, 1320).
> - When we cut the first 30 seconds—which is 900 frames—the caption's underlying source frames remain strictly untouched at [1260, 1320), while its presentation frames dynamically reproject to [360, 420) (12 seconds into the edited video).
> - Even when subsequent speedup operations occur, the anchor word IDs remain permanently locked to those word tokens. The caption stays with the speaker's voice regardless of timeline mutations."

---

### [4:45 - 5:45] SECTION 5: Capability D — Reliable Ambiguity Handling (Fail-Closed)

**Visual:** Display [`COMPLIANCE/evaluator_evidence/capability_d_ambiguity_trace.json`](file:///home/parithosh/projects/incubrix-video-engine/COMPLIANCE/evaluator_evidence/capability_d_ambiguity_trace.json).

**Voiceover:**
> "Capability D proves Must-Have MH-03: the three-way answers contract and fail-closed safety.
>
> When the user prompts: *'Remove the part about pricing'*, pricing appears at 1:05, 2:40, and 3:15.
> The engine refuses to guess on a destructive operation.
>
> Crucially, look at the timeline hash:
> - Before the prompt: `ecd96a40f02eb4bda5d03a6eb9734aaad87ecef128da195ecf9d3fbc0aad8f8c`.
> - After receiving the ambiguous prompt: exactly the same hash. Zero mutation.
> - When given an invalid clarification response like *'tenth occurrence'*, the engine rejects it and the timeline hash remains 100% identical.
> - Only when a valid continuation response *'the second one'* is received does the engine apply `CUT_RANGE` strictly to occurrence 2, reducing timeline duration by exactly 60 frames and updating the timeline hash."

---

### [5:45 - 6:45] SECTION 6: Code Walkthrough — Lineage Translation & Reducer Safety

**Visual:** Open IDE to `src/timeline/history.py` (around line 310) and `src/timeline/reducer.py` (around line 520).

**Voiceover:**
> "Let's look at the underlying implementation.
>
> In `src/timeline/history.py`, during a selective restoration—for example, putting back the intro after subsequent edits—earlier cuts cannot simply be suppressed naively because downstream edits reference child segment IDs created by that cut.
>
> Here in `_translate_slices_to_active_segments()`, we use `ProjectedSegment.lineage_root_id` to trace source-frame intervals through the ancestor tree. If a historical operation referenced a segment that no longer exists in that exact form, the engine translates the exact source interval into the currently active segment instances.
>
> And in `src/timeline/reducer.py`, every operation is evaluated against strict Pydantic immutability. If an operation fails validation, the reducer aborts cleanly without writing partial state, satisfying M7.1 journaled atomicity."

---

### [6:45 - 7:30] SECTION 7: Test Suite & Assessment Session Verification

**Visual:** Terminal running both test commands:
```bash
# 1. Dedicated evaluator test suite
pytest tests/api/test_evaluator_demonstration.py -v

# 2. Assessment session runner
python -m runner.cli --sessions test_packs/assessment/
```

**Voiceover:**
> "To verify that these capabilities are backed by automated tests, here is our dedicated test suite in `tests/api/test_evaluator_demonstration.py`:
> All 4 capability tests pass cleanly.
>
> Next, we run the assessment session runner across all 23 official assessment YAML sessions:
> All 23 sessions pass with 42 total steps passing, 0 failures, and 0 errors.
> Across the entire engine, 693 automated tests pass with 0 warnings or errors."

---

### [7:30 - 7:45] SECTION 8: Conclusion & Deployment Notes

**Visual:** Return to terminal showing `evaluator_manifest.json` and `Assessment2_Submission.xlsx`.

**Voiceover:**
> "In summary:
> - All 4 highest-value capabilities are fully verified with physical evidence preserved in `COMPLIANCE/evaluator_evidence/`.
> - Deterministic mock transcription was used during automated test runs for speed and repeatability, with Faster Whisper available as a production backend.
> - In our submission workbook, Must-Haves MH-01 through MH-07 are fully passing locally. MH-08 is clearly marked as requiring candidate cloud deployment action before external evaluation.
>
> Thank you for reviewing the IncuBrix Video Engine."

---
*End of Video Script (7:45 Total Elapsed Time)*
