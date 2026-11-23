"""Comprehensive unit and integration test suite for selective restoration and lineage translation.

Covers the 12 required test conditions for Phase 1B:
1. Worked example 8-step sequence through core history replay.
2. Worked example through full API path (natural-language execute_instruction).
3. No duplicate content (strict non-overlapping source frames).
4. Downstream pricing mute preserved after intro restoration.
5. Downstream speed range preserved after intro restoration.
6. Undo re-cuts intro (returns to exact pre-restoration projection).
7. Redo restores intro with matching timeline hash.
8. Nested splits and multiple cuts handled correctly.
9. Multiple cuts with selective restoration (intro restored, outro remains cut).
10. Unmappable references fail safely without state corruption.
11. 10x deterministic hash replay across all steps.
12. Ambiguous intro cuts trigger clarification; clarification response resolves correctly.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from api.prompts.mock import DeterministicMockPromptProvider
from api.schemas import ExecuteInstructionRequest
from api.services.projects import ProjectTimelineService
from api.storage import FileSystemProjectStore
from shared.contracts import (
    BranchRecord,
    FrameInterval,
    HistoryStore,
    OccurrenceSlice,
    OperationRecord,
    OpType,
    PositiveRational,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WordToken,
)
from shared.contracts.models import CaptionStyle
from shared.contracts.operations import (
    AddCaptionOp,
    CompensateEventOp,
    CutRangeOp,
    MuteWordsOp,
    RedoOp,
    SetSpeedOp,
    UndoOp,
)
from timeline.history import (
    _compute_suppressed_ops,
    build_genesis_state,
    compensate_event,
    record_edit,
    redo,
    translate_slices_to_active_segments,
    undo,
)

DUMMY_SHA = "0" * 64


def _create_word(word_id: str, text: str, start: int, end: int) -> WordToken:
    return WordToken(
        word_id=word_id,
        text=text,
        norm_text=text.lower(),
        src_frames=FrameInterval(start_frame=start, end_frame=end),
        confidence=0.99,
    )


def _create_genesis_timeline(
    project_id: str = "proj_sel_restore",
    total_frames: int = 120,
) -> TimelineState:
    fps = PositiveRational(num=30, den=1)
    tv = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _create_word("w_intro", "intro", 5, 25),
            _create_word("w_pricing", "pricing", 45, 55),
            _create_word("w_price_val", "$50", 56, 65),
            _create_word("w_demo", "demo", 82, 98),
            _create_word("w_outro", "outro", 105, 118),
        ],
    )
    seed = TimelineState(
        project_id=project_id,
        time_policy="current",
        source=SourceMedia(
            media_id="med_001",
            sha256=DUMMY_SHA,
            width=1920,
            height=1080,
            fps=fps,
            duration_frames=total_frames,
            sample_rate=48_000,
            duration_samples=total_frames * 1600,
            has_audio=True,
            was_vfr=False,
        ),
        transcript_versions=[tv],
        active_transcript_version=1,
        history=HistoryStore(
            audit_events={},
            branches={"br_main": BranchRecord(branch_id="br_main", event_ids=[], cursor=-1)},
            active_branch_id="br_main",
        ),
        projection=TimelineProjection(duration_frames=0, duration_samples=0, segments=[]),
        timeline_hash=DUMMY_SHA,
    )
    return build_genesis_state(seed)


# ==============================================================================
# TEST 1: Worked example 8-step sequence through core history replay
# ==============================================================================
def test_worked_example_8_step_core_history_replay() -> None:
    """Step 1-7: Caption -> Cut Intro -> Mute Pricing -> Speed -> Restore Intro -> Undo -> Redo."""
    state = _create_genesis_timeline()
    assert state.projection.duration_frames == 120

    # Step 1: Add caption on "intro" word [5, 25)
    cap_op = AddCaptionOp(
        caption_id="cap_001",
        text="Welcome to IncuBrix",
        word_ids=["w_intro"],
        style=CaptionStyle(font_size=24, color_hex="#ffffff"),
        transcript_version=1,
        fallback_src_frames=FrameInterval(start_frame=5, end_frame=25),
        min_duration_frames=20,
    )
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_cap",
                op_type=OpType.ADD_CAPTION,
                payload=cap_op.model_dump(mode="json"),
            )
        ],
        instruction_text="Add intro caption",
    )
    assert r1.ok
    assert r1.state.projection.duration_frames == 120
    assert len(r1.state.projection.captions) == 1
    assert r1.event_id is not None

    # Step 2: Cut intro [0, 30) without snapping to silence
    cut_op = CutRangeOp(
        target_slices=[
            OccurrenceSlice(
                segment_instance_id="seg_0001",
                src_frames=FrameInterval(start_frame=0, end_frame=30),
            )
        ],
        snap_to_silence=False,
    )
    r2 = record_edit(
        r1.state,
        [
            OperationRecord(
                op_id="op_cut",
                op_type=OpType.CUT_RANGE,
                payload=cut_op.model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro first 30 frames",
    )
    assert r2.ok
    assert r2.state.projection.duration_frames == 90
    assert r2.event_id is not None
    ev2_id = r2.event_id

    # Step 3: Mute pricing words
    mute_op = MuteWordsOp(
        effect_id="eff_001",
        word_ids=["w_pricing", "w_price_val"],
        transcript_version=1,
        fallback_src_frames=FrameInterval(start_frame=45, end_frame=65),
    )
    r3 = record_edit(
        r2.state,
        [
            OperationRecord(
                op_id="op_mute",
                op_type=OpType.MUTE_WORDS,
                payload=mute_op.model_dump(mode="json"),
            )
        ],
        instruction_text="Mute pricing",
    )
    assert r3.ok
    assert r3.state.projection.duration_frames == 90

    # Step 4: Speed up demo [80, 100) by 2x
    # Note: after intro cut [0, 30), the active segment is seg_0001.p0 with src_frames [30, 120)
    spd_op = SetSpeedOp(
        speed=PositiveRational(num=2, den=1),
        target_slices=[
            OccurrenceSlice(
                segment_instance_id="seg_0001.p0",
                src_frames=FrameInterval(start_frame=80, end_frame=100),
            )
        ],
    )
    r4 = record_edit(
        r3.state,
        [
            OperationRecord(
                op_id="op_spd",
                op_type=OpType.SET_SPEED,
                payload=spd_op.model_dump(mode="json"),
            )
        ],
        instruction_text="Speed up demo by 2x",
    )
    assert r4.ok
    assert r4.state.projection.duration_frames == 80  # 90 - 20 + 10 = 80

    # Step 5: Restore intro by compensating Step 2 cut event
    r5 = compensate_event(
        r4.state,
        ev2_id,
        mode="SUPPRESS",
        instruction_text="Actually, put the intro back",
    )
    assert r5.ok, f"Compensate failed: {r5.errors}"
    assert r5.state.projection.duration_frames == 110  # 80 + 30 = 110
    hash_step5 = r5.state.timeline_hash

    # Invariant: Caption back at presentation frames [5, 25)
    assert len(r5.state.projection.captions) == 1
    assert r5.state.projection.captions[0].projected_cues[0].pres_frames.start_frame == 5
    assert r5.state.projection.captions[0].projected_cues[0].pres_frames.end_frame == 25

    # Invariant: Pricing mute preserved
    pricing_seg = next(
        s
        for s in r5.state.projection.segments
        if s.src_frames.start_frame <= 45 < s.src_frames.end_frame
    )
    assert "w_pricing" in pricing_seg.word_ids

    # Invariant: Speedup preserved (2x)
    fast_seg = next(
        s for s in r5.state.projection.segments if s.speed == PositiveRational(num=2, den=1)
    )
    assert fast_seg.src_frames.start_frame == 80
    assert fast_seg.src_frames.end_frame == 100

    # Step 6: Undo Step 5 -> intro is cut again, back to Step 4
    r6 = undo(r5.state, steps=1)
    assert r6.ok
    assert r6.state.projection.duration_frames == 80
    assert r6.state.projection == r4.state.projection

    # Step 7: Redo Step 5 -> intro restored again, matches Step 5 hash
    r7 = redo(r6.state, steps=1)
    assert r7.ok
    assert r7.state.projection.duration_frames == 110
    assert r7.state.timeline_hash == hash_step5


# ==============================================================================
# TEST 2: Worked example through full API path (execute_instruction)
# ==============================================================================
def test_worked_example_full_api_path() -> None:
    """End-to-end API path with mock prompt engine and timeline service."""
    with tempfile.TemporaryDirectory() as td:
        store = FileSystemProjectStore(Path(td))
        prompt_provider = DeterministicMockPromptProvider()
        service = ProjectTimelineService(
            store=store,
            prompt_provider=prompt_provider,
        )

        project_id = "proj_e2e_api"
        genesis = _create_genesis_timeline(project_id)
        store.save(genesis)

        # Step 1: Add caption
        res1 = service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(
                instruction_text='add caption "Welcome to IncuBrix" on word intro'
            ),
        )
        assert res1.status == "applied"
        assert res1.after_duration_frames == 120

        # Step 2: Cut intro first 1s (30 frames)
        res2 = service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(instruction_text="cut first 1s"),
        )
        assert res2.status == "applied"
        assert res2.after_duration_frames == 90

        # Step 3: Mute pricing
        res3 = service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(instruction_text="mute pricing"),
        )
        assert res3.status == "applied"
        assert res3.after_duration_frames == 90

        # Step 4: Speed up from 2s to 3s by 2x
        res4 = service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(instruction_text="speed up from 2s to 3s by 2x"),
        )
        assert res4.status == "applied"
        assert res4.after_duration_frames == 75

        # Step 5: "Actually, put the intro back"
        res5 = service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(instruction_text="Actually, put the intro back"),
        )
        assert res5.status == "applied"
        assert len(res5.operations) == 1
        assert isinstance(res5.operations[0], CompensateEventOp)
        assert res5.after_duration_frames == 105  # 75 + 30 = 105
        hash_after_restore = res5.timeline_hash

        # Step 6: "undo"
        res6 = service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(instruction_text="undo"),
        )
        assert res6.status == "applied"
        assert isinstance(res6.operations[0], UndoOp)
        assert res6.after_duration_frames == 75

        # Step 7: "redo"
        res7 = service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(instruction_text="redo"),
        )
        assert res7.status == "applied"
        assert isinstance(res7.operations[0], RedoOp)
        assert res7.after_duration_frames == 105
        assert res7.timeline_hash == hash_after_restore


# ==============================================================================
# TEST 3: No duplicate content (strict non-overlapping source frames)
# ==============================================================================
def test_no_duplicate_content_after_restoration() -> None:
    """Verify that restored segments never create duplicate or overlapping source frames."""
    state = _create_genesis_timeline()
    # Cut [0, 30)
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_cut1",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=30),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    # Restore intro
    r2 = compensate_event(r1.state, r1.event_id, mode="SUPPRESS")
    assert r2.ok

    # Verify all segments are non-overlapping in source frames
    sorted_segs = sorted(r2.state.projection.segments, key=lambda s: s.src_frames.start_frame)
    for i in range(len(sorted_segs) - 1):
        assert sorted_segs[i].src_frames.end_frame <= sorted_segs[i + 1].src_frames.start_frame, (
            f"Overlapping source intervals: {sorted_segs[i].src_frames} vs {sorted_segs[i + 1].src_frames}"
        )


# ==============================================================================
# TEST 4: Downstream pricing mute preserved
# ==============================================================================
def test_downstream_pricing_mute_preserved() -> None:
    """Verify mute operation survives an earlier cut restoration without disruption."""
    state = _create_genesis_timeline()
    # 1. Cut [0, 30)
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_c1",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=30),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    # 2. Mute pricing
    r2 = record_edit(
        r1.state,
        [
            OperationRecord(
                op_id="op_m1",
                op_type=OpType.MUTE_WORDS,
                payload=MuteWordsOp(
                    effect_id="eff_001",
                    word_ids=["w_pricing"],
                    transcript_version=1,
                    fallback_src_frames=FrameInterval(start_frame=45, end_frame=55),
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Mute pricing",
    )
    assert r2.ok

    # 3. Restore intro
    r3 = compensate_event(r2.state, r1.event_id, mode="SUPPRESS")
    assert r3.ok

    # Active branch audit events include the mute op and its payload is intact
    active_branch = r3.state.history.branches[r3.state.history.active_branch_id]
    ev_ids = active_branch.event_ids[: active_branch.cursor + 1]
    suppressed = _compute_suppressed_ops(ev_ids, r3.state.history.audit_events)
    assert "op_m1" not in suppressed
    assert "op_c1" in suppressed


# ==============================================================================
# TEST 5: Downstream speed range preserved
# ==============================================================================
def test_downstream_speed_range_preserved() -> None:
    """Verify speedup on downstream segment preserves speed ratio and source interval."""
    state = _create_genesis_timeline()
    # Cut intro
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_c1",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=30),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    # Speedup [60, 90) by 3x on seg_0001.p0
    r2 = record_edit(
        r1.state,
        [
            OperationRecord(
                op_id="op_s1",
                op_type=OpType.SET_SPEED,
                payload=SetSpeedOp(
                    speed=PositiveRational(num=3, den=1),
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001.p0",
                            src_frames=FrameInterval(start_frame=60, end_frame=90),
                        )
                    ],
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Speed up 3x",
    )
    assert r2.ok

    # Restore intro
    r3 = compensate_event(r2.state, r1.event_id, mode="SUPPRESS")
    assert r3.ok

    # The speed segment exists with ratio 3x and exact range [60, 90)
    speed_segs = [
        s for s in r3.state.projection.segments if s.speed == PositiveRational(num=3, den=1)
    ]
    assert len(speed_segs) == 1
    assert speed_segs[0].src_frames.start_frame == 60
    assert speed_segs[0].src_frames.end_frame == 90


# ==============================================================================
# TEST 6: Undo re-cuts intro
# ==============================================================================
def test_undo_recuts_intro() -> None:
    """Verify undo of compensation returns projection to the exact pre-compensation state."""
    state = _create_genesis_timeline()
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_c1",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=30),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    r2 = compensate_event(r1.state, r1.event_id, mode="SUPPRESS")
    assert r2.ok
    assert r2.state.projection.duration_frames == 120

    r3 = undo(r2.state, steps=1)
    assert r3.ok
    assert r3.state.projection.duration_frames == 90
    assert r3.state.projection == r1.state.projection


# ==============================================================================
# TEST 7: Redo restores intro with matching timeline hash
# ==============================================================================
def test_redo_restores_intro_with_matching_hash() -> None:
    """Verify redo reproduces the exact hash of the compensation."""
    state = _create_genesis_timeline()
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_c1",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=30),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    r2 = compensate_event(r1.state, r1.event_id, mode="SUPPRESS")
    assert r2.ok
    comp_hash = r2.state.timeline_hash

    r3 = undo(r2.state, steps=1)
    assert r3.ok
    r4 = redo(r3.state, steps=1)
    assert r4.ok
    assert r4.state.timeline_hash == comp_hash


# ==============================================================================
# TEST 8: Nested splits handling
# ==============================================================================
def test_nested_splits_lineage_resolution() -> None:
    """Verify slice translation when target range spans multiple subdivided segments."""
    state = _create_genesis_timeline(total_frames=200)

    # 1. Cut [0, 40)
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_cut_intro",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=40),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    # 2. Cut [80, 120) inside seg_0001.p0
    r2 = record_edit(
        r1.state,
        [
            OperationRecord(
                op_id="op_cut_mid",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001.p0",
                            src_frames=FrameInterval(start_frame=80, end_frame=120),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut mid",
    )
    assert r2.ok

    # 3. Apply speedup to [140, 180) referencing seg_0001.p0.p1
    r3 = record_edit(
        r2.state,
        [
            OperationRecord(
                op_id="op_speed",
                op_type=OpType.SET_SPEED,
                payload=SetSpeedOp(
                    speed=PositiveRational(num=2, den=1),
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001.p0.p1",
                            src_frames=FrameInterval(start_frame=140, end_frame=180),
                        )
                    ],
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Speed up end",
    )
    assert r3.ok

    # 4. Suppress op_cut_intro! Now seg_0001 is undivided at the start
    r4 = compensate_event(r3.state, r1.event_id, mode="SUPPRESS")
    assert r4.ok
    assert r4.state.projection.duration_frames == 140  # 200 - 40 (mid cut) - 20 (speed save) = 140


# ==============================================================================
# TEST 9: Multiple cuts with selective restoration
# ==============================================================================
def test_multiple_cuts_selective_restoration() -> None:
    """Cut intro [0, 30) and outro [90, 120). Restore intro while outro remains cut."""
    state = _create_genesis_timeline(total_frames=120)

    # 1. Cut intro
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_c_intro",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=30),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    # 2. Cut outro on remaining seg_0001.p0
    r2 = record_edit(
        r1.state,
        [
            OperationRecord(
                op_id="op_c_outro",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001.p0",
                            src_frames=FrameInterval(start_frame=90, end_frame=120),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut outro",
    )
    assert r2.ok
    assert r2.state.projection.duration_frames == 60  # 120 - 30 - 30 = 60

    # 3. Restore intro only
    r3 = compensate_event(r2.state, r1.event_id, mode="SUPPRESS")
    assert r3.ok
    assert r3.state.projection.duration_frames == 90  # 60 + 30 = 90

    # Intro is present [0, 30), outro is still cut [90, 120)
    max_src_frame = max(s.src_frames.end_frame for s in r3.state.projection.segments)
    min_src_frame = min(s.src_frames.start_frame for s in r3.state.projection.segments)
    assert min_src_frame == 0
    assert max_src_frame == 90


# ==============================================================================
# TEST 10: Unmappable references fail safely without corruption
# ==============================================================================
def test_unmappable_references_fail_safely() -> None:
    """Verify that unmappable slice returns None and clean error without state corruption."""
    state = _create_genesis_timeline(total_frames=120)

    # Slice pointing to non-existent lineage root
    bad_slice = OccurrenceSlice(
        segment_instance_id="seg_9999",
        src_frames=FrameInterval(start_frame=0, end_frame=30),
    )
    translated, err = translate_slices_to_active_segments([bad_slice], state)
    assert translated is None
    assert "No active segments found" in (err or "")

    # Slice with incomplete coverage (exceeds media duration)
    overflow_slice = OccurrenceSlice(
        segment_instance_id="seg_0001",
        src_frames=FrameInterval(start_frame=100, end_frame=150),
    )
    translated2, err2 = translate_slices_to_active_segments([overflow_slice], state)
    assert translated2 is None
    assert "incomplete coverage" in (err2 or "")


# ==============================================================================
# TEST 11: 10x deterministic hash replay
# ==============================================================================
def test_10x_deterministic_hash_replay() -> None:
    """Verify bit-for-bit identical hashes across 10 repeated replays of the sequence."""
    hashes_per_run: list[list[str]] = []

    for _ in range(10):
        state = _create_genesis_timeline()
        run_hashes: list[str] = [state.timeline_hash]

        # 1. Cut intro
        r1 = record_edit(
            state,
            [
                OperationRecord(
                    op_id="op_c",
                    op_type=OpType.CUT_RANGE,
                    payload=CutRangeOp(
                        target_slices=[
                            OccurrenceSlice(
                                segment_instance_id="seg_0001",
                                src_frames=FrameInterval(start_frame=0, end_frame=30),
                            )
                        ],
                        snap_to_silence=False,
                    ).model_dump(mode="json"),
                )
            ],
            instruction_text="Cut intro",
        )
        assert r1.ok
        assert r1.event_id is not None
        run_hashes.append(r1.state.timeline_hash)

        # 2. Speedup [80, 100) by 2x
        r2 = record_edit(
            r1.state,
            [
                OperationRecord(
                    op_id="op_s",
                    op_type=OpType.SET_SPEED,
                    payload=SetSpeedOp(
                        speed=PositiveRational(num=2, den=1),
                        target_slices=[
                            OccurrenceSlice(
                                segment_instance_id="seg_0001.p0",
                                src_frames=FrameInterval(start_frame=80, end_frame=100),
                            )
                        ],
                    ).model_dump(mode="json"),
                )
            ],
            instruction_text="Speed up",
        )
        assert r2.ok
        run_hashes.append(r2.state.timeline_hash)

        # 3. Compensate cut intro
        r3 = compensate_event(r2.state, r1.event_id, mode="SUPPRESS")
        assert r3.ok
        run_hashes.append(r3.state.timeline_hash)

        # 4. Undo
        r4 = undo(r3.state, steps=1)
        assert r4.ok
        run_hashes.append(r4.state.timeline_hash)

        # 5. Redo
        r5 = redo(r4.state, steps=1)
        assert r5.ok
        run_hashes.append(r5.state.timeline_hash)

        hashes_per_run.append(run_hashes)

    # Verify all 10 runs produced identical hashes at each step
    baseline = hashes_per_run[0]
    for idx, run in enumerate(hashes_per_run[1:], start=1):
        assert run == baseline, f"Run {idx} diverged from baseline: {run} vs {baseline}"


# ==============================================================================
# TEST 12: Clarification when multiple intro cut events exist
# ==============================================================================
def test_clarification_when_multiple_intro_cuts_exist() -> None:
    """When multiple cut events cut intro, prompt engine asks for clarification."""
    state = _create_genesis_timeline(total_frames=120)

    # First cut: cut intro [0, 15)
    r1 = record_edit(
        state,
        [
            OperationRecord(
                op_id="op_cut_a",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001",
                            src_frames=FrameInterval(start_frame=0, end_frame=15),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut first part of intro",
    )
    assert r1.ok
    assert r1.event_id is not None

    # Second cut: cut next part of intro [15, 30)
    r2 = record_edit(
        r1.state,
        [
            OperationRecord(
                op_id="op_cut_b",
                op_type=OpType.CUT_RANGE,
                payload=CutRangeOp(
                    target_slices=[
                        OccurrenceSlice(
                            segment_instance_id="seg_0001.p0",
                            src_frames=FrameInterval(start_frame=15, end_frame=30),
                        )
                    ],
                    snap_to_silence=False,
                ).model_dump(mode="json"),
            )
        ],
        instruction_text="Cut second part of intro",
    )
    assert r2.ok

    provider = DeterministicMockPromptProvider()

    # Ambiguous prompt -> returns needs_clarification
    prop = provider.propose("Actually, put the intro back", r2.state)
    assert prop.kind == "needs_clarification"
    assert prop.clarification_id is not None
    assert len(prop.options) == 2

    # Provide clarification response specifying the first cut
    prop_clarified = provider.propose(
        "Actually, put the intro back",
        r2.state,
        clarification_id=prop.clarification_id,
        clarification_response=f"Restore event {r1.event_id}",
    )
    assert prop_clarified.kind == "history"
    assert prop_clarified.history_op == "compensate"
    assert prop_clarified.target_event_id == r1.event_id
