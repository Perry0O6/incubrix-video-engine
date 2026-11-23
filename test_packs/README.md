# IncuBrix Video Engine — M9 Assessment Test Pack

The Assessment Test Pack provides deterministic, reproducible end-to-end evaluation of natural-language video editing instructions, timeline transformations, history branching, and rendered MP4 artifact downloads without requiring external API keys.

---

## 1. Quick Start (One-Command Execution)

Run the full assessment session suite with the launcher script:

```bash
python scripts/run_assessment_sessions.py
```

Or invoke the CLI module directly:

```bash
python -m runner.cli --sessions test_packs/assessment/ --output-dir .incubrix_data/assessment_results/
```

Or execute via pytest:

```bash
pytest tests/test_session_runner.py -v
```

---

## 2. Test Pack Structure

- **`test_packs/assessment/`**: Contains 20 YAML-defined session specifications covering all operation families:
  1. `01_cut_range_first_seconds.yaml`: Cut range at start + synchronous MP4 render & download.
  2. `02_cut_range_last_seconds.yaml`: Cut range at end of presentation timeline.
  3. `03_cut_range_middle_interval.yaml`: Cut middle interval across presentation frames.
  4. `04_keep_only_range.yaml`: Isolate presentation interval, trimming prefix and suffix.
  5. `05_set_speed_multiplier.yaml`: Speed up video (2x) + render & download output.
  6. `06_mute_words_clarification_continuation.yaml`: Ambiguous word occurrences trigger `needs_clarification`, resolved in step 2.
  7. `07_bleep_words.yaml`: Replace audio interval of targeted transcript word with 1000 Hz tone.
  8. `08_remove_fillers_with_snapshot.yaml`: Delete filler words anchored to a verified analysis snapshot.
  9. `09_remove_silences_with_snapshot.yaml`: Delete pause/silence intervals with snap-to-silence interval bounds.
  10. `10_add_caption.yaml`: Insert text caption with explicit start/end timing.
  11. `11_update_caption.yaml`: Modify existing caption text on active history branch.
  12. `12_add_bgm_ducking.yaml`: Attach background music track with automatic voice ducking.
  13. `13_multi_turn_history_undo_redo.yaml`: Multi-turn editing sequence (cut -> speed -> undo -> redo).
  14. `14_rejected_unsupported_prompt.yaml`: Unparseable instruction rejected safely without state mutation.
  15. `15_rejected_invalid_time_range.yaml`: Out-of-bounds cut interval rejected (`INVALID_TIME_RANGE`).
  16. `16_rejected_missing_snapshot.yaml`: Evidence-requiring edit without snapshot rejected (`IMPOSSIBLE_OPERATION`).
  17. `17_conflict_stale_timeline_hash.yaml`: Mismatched `expected_timeline_hash` returns HTTP 409 conflict.
  18. `18_reorder_segments.yaml`: Split timeline and reorder segment 2 before segment 1 (`REORDER_SEGMENTS`).
  19. `19_duplicate_segment.yaml`: Duplicate first segment to double timeline length (`DUPLICATE_SEGMENT`).
  20. `20_auto_caption.yaml`: Automatically generate caption blocks from transcript words (`AUTO_CAPTION`).

---

## 3. Results & Artifacts Layout

When executed, the runner outputs all results and artifacts to the configured output directory (default: `.incubrix_data/assessment_results/`):

```
.incubrix_data/assessment_results/
├── results.json                      # Complete execution records matching Requirement 5
└── artifacts/
    ├── session_01_cut_range_first_seconds/
    │   ├── initial_timeline.json      # Untouched genesis timeline state
    │   ├── step_0_request.json        # Input instruction payload
    │   ├── step_0_response.json       # InstructionResponse contract
    │   ├── step_0_timeline.json       # Post-edit timeline state
    │   └── step_0_output.mp4          # Rendered MP4 video artifact
    └── ...
```

### `results.json` Record Schema:
Each step records:
- `session_id`: Unique session identifier
- `input_instruction`: Natural language prompt
- `expected_status`: Expected response status (`applied`, `needs_clarification`, `rejected`, `409`)
- `actual_status`: Actual response status
- `operations_applied`: List of applied `OpType` identifiers
- `timeline_hash`: Post-step canonical SHA-256 state hash
- `duration`: Post-step timeline duration in seconds
- `render_result`: Render details (job ID, status, output SHA-256, video download URL, byte count)
- `pass`: Boolean pass/fail indicator
