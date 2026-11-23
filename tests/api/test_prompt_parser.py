"""Comprehensive unit tests for M8.2 natural language prompt parsing and proposal generation."""

from __future__ import annotations

from fractions import Fraction

import pytest

from api.prompts.base import PromptProvider
from api.prompts.mock import DeterministicMockPromptProvider
from api.schemas import AnalysisSnapshotResponse, compute_evidence_hash
from shared.canonical import compute_timeline_hash
from shared.contracts import (
    AuditEvent,
    BranchRecord,
    ErrorCode,
    FrameInterval,
    HistoryStore,
    OperationRecord,
    OpType,
    PositiveRational,
    ProjectedSegment,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WordToken,
)
from shared.contracts.models import CaptionItem
from shared.contracts.operations import (
    AddBgmDuckingOp,
    AddCaptionOp,
    AutoCaptionOp,
    BleepWordsOp,
    CutRangeOp,
    DuplicateSegmentOp,
    KeepOnlyRangeOp,
    MuteWordsOp,
    RemoveFillersOp,
    RemoveSilencesOp,
    ReorderSegmentsOp,
    SetSpeedOp,
    UpdateCaptionOp,
)
from timeline.reducer import apply_operation


@pytest.fixture
def base_timeline_state() -> TimelineState:
    """Construct a clean, valid 10-second TimelineState with 2 segments and transcript."""
    source = SourceMedia(
        media_id="med_test_01",
        sha256="a" * 64,
        width=1920,
        height=1080,
        fps=PositiveRational(num=30, den=1),
        duration_frames=300,
        sample_rate=48000,
        duration_samples=480000,
        has_audio=True,
        was_vfr=False,
    )

    words = [
        WordToken(
            word_id="w_hello",
            text="Hello",
            norm_text="hello",
            src_frames=FrameInterval(start_frame=10, end_frame=25),
            confidence=0.99,
        ),
        WordToken(
            word_id="w_world_1",
            text="world",
            norm_text="world",
            src_frames=FrameInterval(start_frame=30, end_frame=50),
            confidence=0.98,
        ),
        WordToken(
            word_id="w_um",
            text="um",
            norm_text="um",
            src_frames=FrameInterval(start_frame=60, end_frame=70),
            confidence=0.95,
            is_filler_candidate=True,
        ),
        WordToken(
            word_id="w_great",
            text="great",
            norm_text="great",
            src_frames=FrameInterval(start_frame=80, end_frame=95),
            confidence=0.99,
        ),
        WordToken(
            word_id="w_world_2",
            text="world",
            norm_text="world",
            src_frames=FrameInterval(start_frame=120, end_frame=140),
            confidence=0.97,
        ),
        WordToken(
            word_id="w_damn",
            text="damn",
            norm_text="damn",
            src_frames=FrameInterval(start_frame=160, end_frame=180),
            confidence=0.99,
        ),
    ]

    transcript = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="whisper-base",
        words=words,
    )

    seg_1 = ProjectedSegment(
        segment_instance_id="seg_01",
        lineage_root_id="seg_01",
        src_frames=FrameInterval(start_frame=0, end_frame=150),
        pres_frames=FrameInterval(start_frame=0, end_frame=150),
        output_frames=150,
        speed=PositiveRational(num=1, den=1),
    )
    seg_2 = ProjectedSegment(
        segment_instance_id="seg_02",
        lineage_root_id="seg_02",
        src_frames=FrameInterval(start_frame=150, end_frame=300),
        pres_frames=FrameInterval(start_frame=150, end_frame=300),
        output_frames=150,
        speed=PositiveRational(num=1, den=1),
    )

    # Initial caption
    caption_op = AddCaptionOp(
        caption_id="cap_existing_01",
        text="Welcome to Video",
        word_ids=[],
        transcript_version=1,
        occurrence_scope="ALL_OCCURRENCES",
        target_segment_instance_id=None,
        fallback_src_frames=FrameInterval(start_frame=0, end_frame=60),
        min_duration_frames=60,
    )
    initial_op_record = OperationRecord(
        op_id="op_init_cap_01",
        op_type=OpType.ADD_CAPTION,
        depends_on_op_ids=[],
        payload=caption_op.model_dump(mode="json"),
    )
    initial_event = AuditEvent(
        event_id="ev_genesis_edit",
        parent_event_id=None,
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Initial caption",
        operations=[initial_op_record],
    )

    cap_item = CaptionItem(
        caption_id="cap_existing_01",
        text="Welcome to Video",
        anchor={
            "anchor_id": "anc_existing_01",
            "transcript_version": 1,
            "word_ids": [],
            "fallback_src_frames": {"start_frame": 0, "end_frame": 60},
            "status": "BOUND",
        },
        min_duration_frames=60,
    )

    projection = TimelineProjection(
        duration_frames=300,
        duration_samples=480000,
        segments=[seg_1, seg_2],
        captions=[cap_item],
    )

    state = TimelineState(
        schema_version="1.1.0",
        project_id="proj_prompt_test",
        time_policy="current",
        source=source,
        transcript_versions=[transcript],
        active_transcript_version=1,
        history=HistoryStore(
            audit_events={"ev_genesis_edit": initial_event},
            branches={
                "br_main": BranchRecord(
                    branch_id="br_main", event_ids=["ev_genesis_edit"], cursor=0
                )
            },
            active_branch_id="br_main",
        ),
        projection=projection,
        timeline_hash="b" * 64,
    )
    return state.model_copy(update={"timeline_hash": compute_timeline_hash(state)})


@pytest.fixture
def valid_snapshot() -> AnalysisSnapshotResponse:
    """Construct a valid AnalysisSnapshotResponse with computed evidence hash."""
    silences = [FrameInterval(start_frame=50, end_frame=60)]
    fillers = {"1": ["w_um"]}
    bgm = ["bgm_track_energetic", "bgm_track_calm"]
    ev_hash = compute_evidence_hash(
        silence_intervals=silences,
        filler_word_ids_by_version=fillers,
        available_bgm_asset_ids=bgm,
    )
    return AnalysisSnapshotResponse(
        snapshot_id="snap_test_01",
        project_id="proj_prompt_test",
        transcript_version=1,
        silence_intervals=silences,
        filler_word_ids=["w_um"],
        filler_word_ids_by_version=fillers,
        available_bgm_asset_ids=bgm,
        evidence_hash=ev_hash,
    )


class TestPromptProviderBasics:
    """Verify provider protocol conformance and contract invariants."""

    def test_provider_conforms_to_protocol(self) -> None:
        provider = DeterministicMockPromptProvider()
        assert isinstance(provider, PromptProvider)

    def test_empty_instruction_rejected(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("   ", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.INVALID_REQUEST
        assert not res.operations

    def test_determinism_across_calls(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        prompt = "cut first 2s"
        res1 = provider.propose(prompt, base_timeline_state, analysis_snapshot=valid_snapshot)
        res2 = provider.propose(prompt, base_timeline_state, analysis_snapshot=valid_snapshot)
        assert res1 == res2
        assert res1.operations[0].op_id == res2.operations[0].op_id

    def test_state_immutability(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        initial_hash = base_timeline_state.timeline_hash
        _ = provider.propose("cut first 2s", base_timeline_state)
        assert base_timeline_state.timeline_hash == initial_hash


class TestHistoryParsing:
    """Verify undo and redo history instruction parsing."""

    def test_undo_default_steps(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("undo", base_timeline_state)
        assert res.kind == "history"
        assert res.history_op == "undo"
        assert res.history_steps == 1

    def test_undo_explicit_steps(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("undo last edit 3 steps", base_timeline_state)
        assert res.kind == "history"
        assert res.history_op == "undo"
        assert res.history_steps == 3

    def test_redo_default(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("redo", base_timeline_state)
        assert res.kind == "history"
        assert res.history_op == "redo"
        assert res.history_steps == 1


class TestAmbiguityAndClarification:
    """Verify under-specified prompts safely trigger needs_clarification."""

    def test_vague_cut_requires_clarification(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("cut the video", base_timeline_state)
        assert res.kind == "needs_clarification"
        assert res.question is not None
        assert len(res.options) >= 2
        assert res.clarification_id is not None
        assert not res.operations

    def test_vague_delete_requires_clarification(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("delete something", base_timeline_state)
        assert res.kind == "needs_clarification"
        assert len(res.options) >= 2

    def test_vague_speed_requires_clarification(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("change speed", base_timeline_state)
        assert res.kind == "needs_clarification"
        assert len(res.options) >= 2


class TestCutAndKeepRange:
    """Verify CUT_RANGE and KEEP_ONLY_RANGE operations and segment intersection."""

    def test_cut_first_seconds(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("cut first 2s", base_timeline_state)
        assert res.kind == "operations"
        assert len(res.operations) == 1
        op = res.canonical_operations[0]
        assert isinstance(op, CutRangeOp)
        assert len(op.target_slices) == 1
        assert op.target_slices[0].segment_instance_id == "seg_01"
        assert op.target_slices[0].src_frames.start_frame == 0
        assert op.target_slices[0].src_frames.end_frame == 60
        assert not op.snap_to_silence

    def test_cut_spanning_multiple_segments(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("cut frames 100 to 200", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, CutRangeOp)
        assert len(op.target_slices) == 2
        assert op.target_slices[0].segment_instance_id == "seg_01"
        assert op.target_slices[0].src_frames.start_frame == 100
        assert op.target_slices[0].src_frames.end_frame == 150
        assert op.target_slices[1].segment_instance_id == "seg_02"
        assert op.target_slices[1].src_frames.start_frame == 150
        assert op.target_slices[1].src_frames.end_frame == 200

    def test_cut_snap_to_silence_without_snapshot_rejected(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("cut first 2s snap to silence", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    def test_cut_snap_to_silence_with_snapshot_accepted(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "cut first 2s snap to silence",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
            analysis_snapshot_id=valid_snapshot.snapshot_id,
        )
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, CutRangeOp)
        assert op.snap_to_silence is True

    def test_keep_only_range(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("keep only first 3s", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, KeepOnlyRangeOp)
        assert op.target_slices[0].src_frames.end_frame == 90

    def test_cut_range_with_2x_speed_segment_accepted_by_reducer(
        self, base_timeline_state: TimelineState
    ) -> None:
        seg_2x = ProjectedSegment(
            segment_instance_id="seg_fast",
            lineage_root_id="seg_fast",
            src_frames=FrameInterval(start_frame=0, end_frame=150),
            pres_frames=FrameInterval(start_frame=0, end_frame=75),
            output_frames=75,
            speed=PositiveRational(num=2, den=1),
        )
        state_2x = base_timeline_state.model_copy(
            update={
                "projection": base_timeline_state.projection.model_copy(
                    update={
                        "segments": [seg_2x],
                        "duration_frames": 75,
                        "duration_samples": 120000,
                    }
                )
            }
        )
        provider = DeterministicMockPromptProvider()
        # Cut presentation frames [10, 40)
        res = provider.propose("cut frames 10 to 40", state_2x)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, CutRangeOp)
        assert len(op.target_slices) == 1
        # Pres [10, 40) at 2x -> offset 10*2=20, offset 40*2=80 -> src [20, 80)
        assert op.target_slices[0].src_frames.start_frame == 20
        assert op.target_slices[0].src_frames.end_frame == 80
        # Verify accepted by existing reducer
        red_res = apply_operation(res.operations[0], state_2x)
        assert red_res.ok is True

    def test_cut_range_with_half_speed_segment_accepted_by_reducer(
        self, base_timeline_state: TimelineState
    ) -> None:
        seg_slow = ProjectedSegment(
            segment_instance_id="seg_slow",
            lineage_root_id="seg_slow",
            src_frames=FrameInterval(start_frame=0, end_frame=50),
            pres_frames=FrameInterval(start_frame=0, end_frame=100),
            output_frames=100,
            speed=PositiveRational(num=1, den=2),
        )
        state_slow = base_timeline_state.model_copy(
            update={
                "projection": base_timeline_state.projection.model_copy(
                    update={
                        "segments": [seg_slow],
                        "duration_frames": 100,
                        "duration_samples": 160000,
                    }
                )
            }
        )
        provider = DeterministicMockPromptProvider()
        # Cut presentation frames [20, 60)
        res = provider.propose("cut frames 20 to 60", state_slow)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, CutRangeOp)
        assert len(op.target_slices) == 1
        # Pres [20, 60) at 0.5x -> offset 20*0.5=10, 60*0.5=30 -> src [10, 30)
        assert op.target_slices[0].src_frames.start_frame == 10
        assert op.target_slices[0].src_frames.end_frame == 30
        red_res = apply_operation(res.operations[0], state_slow)
        assert red_res.ok is True

    def test_cut_range_spanning_different_speeds_accepted_by_reducer(
        self, base_timeline_state: TimelineState
    ) -> None:
        seg_1 = ProjectedSegment(
            segment_instance_id="seg_fast",
            lineage_root_id="seg_fast",
            src_frames=FrameInterval(start_frame=0, end_frame=100),
            pres_frames=FrameInterval(start_frame=0, end_frame=50),
            output_frames=50,
            speed=PositiveRational(num=2, den=1),
        )
        seg_2 = ProjectedSegment(
            segment_instance_id="seg_slow",
            lineage_root_id="seg_slow",
            src_frames=FrameInterval(start_frame=100, end_frame=150),
            pres_frames=FrameInterval(start_frame=50, end_frame=150),
            output_frames=100,
            speed=PositiveRational(num=1, den=2),
        )
        state_multi = base_timeline_state.model_copy(
            update={
                "projection": base_timeline_state.projection.model_copy(
                    update={
                        "segments": [seg_1, seg_2],
                        "duration_frames": 150,
                        "duration_samples": 240000,
                    }
                )
            }
        )
        provider = DeterministicMockPromptProvider()
        # Cut spans across both: presentation frames [25, 75)
        res = provider.propose("cut frames 25 to 75", state_multi)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, CutRangeOp)
        assert len(op.target_slices) == 2
        # seg_1 at 2x: pres [25, 50) -> rel [25, 50)*2 = src [50, 100)
        assert op.target_slices[0].segment_instance_id == "seg_fast"
        assert op.target_slices[0].src_frames.start_frame == 50
        assert op.target_slices[0].src_frames.end_frame == 100
        # seg_2 at 0.5x: pres [50, 75) -> rel [0, 25)*0.5 = round_half_up(12.5)=13 -> src [100, 113)
        assert op.target_slices[1].segment_instance_id == "seg_slow"
        assert op.target_slices[1].src_frames.start_frame == 100
        assert op.target_slices[1].src_frames.end_frame == 113
        # Verify accepted by existing reducer
        red_res = apply_operation(res.operations[0], state_multi)
        assert red_res.ok is True

    def test_cut_range_boundary_cases_accepted_by_reducer(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        # Exact single-frame cut at timeline start [0, 1)
        res1 = provider.propose("cut frames 0 to 1", base_timeline_state)
        assert res1.kind == "operations"
        red1 = apply_operation(res1.operations[0], base_timeline_state)
        assert red1.ok is True

        # Exact full segment cut [0, 150)
        res2 = provider.propose("cut frames 0 to 150", base_timeline_state)
        assert res2.kind == "operations"
        red2 = apply_operation(res2.operations[0], base_timeline_state)
        assert red2.ok is True


class TestSpeedAdjustment:
    """Verify SET_SPEED parsing, rational bounds, and segment targeting."""

    def test_set_speed_valid(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("set speed to 2x", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, SetSpeedOp)
        assert op.speed.as_fraction() == Fraction(2, 1)
        assert len(op.target_slices) == 2

    def test_set_speed_fractional(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("slow down to 0.5x on segment 1", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, SetSpeedOp)
        assert op.speed.as_fraction() == Fraction(1, 2)
        assert len(op.target_slices) == 1
        assert op.target_slices[0].segment_instance_id == "seg_01"

    def test_set_speed_too_fast_rejected(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("speed up by 5x", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.INVALID_REQUEST
        assert "outside" in (res.rejection_reason or "").lower()

    def test_set_speed_too_slow_rejected(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("slow down to 0.1x", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.INVALID_REQUEST


class TestSegmentReorderingAndDuplication:
    """Verify REORDER_SEGMENTS and DUPLICATE_SEGMENT."""

    def test_reorder_segments_valid(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("move segment 2 before segment 1", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, ReorderSegmentsOp)
        assert op.move_slices[0].segment_instance_id == "seg_02"
        assert op.insert_before_instance_id == "seg_01"

    def test_reorder_segments_out_of_bounds(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("move segment 9 before segment 1", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.SEGMENT_INSTANCE_NOT_FOUND

    def test_duplicate_segment(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("duplicate segment 1", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, DuplicateSegmentOp)
        assert op.source_slices[0].segment_instance_id == "seg_01"


class TestWordAudioEffects:
    """Verify MUTE_WORDS and BLEEP_WORDS with ambiguity handling."""

    def test_mute_single_occurrence_word(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("mute word 'hello'", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, MuteWordsOp)
        assert op.word_ids == ["w_hello"]
        assert op.occurrence_scope == "ALL_OCCURRENCES"

    def test_mute_repeated_word_triggers_clarification(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("mute word 'world'", base_timeline_state)
        assert res.kind == "needs_clarification"
        assert "2 times" in (res.question or "")
        assert len(res.options) >= 3  # All + 2 individual occurrences
        assert "All occurrences" in res.options

    def test_mute_repeated_word_clarification_resolution_all(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "mute word 'world'",
            base_timeline_state,
            clarification_id="clarify_test",
            clarification_response="All occurrences",
        )
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, MuteWordsOp)
        assert sorted(op.word_ids) == ["w_world_1", "w_world_2"]
        assert op.occurrence_scope == "ALL_OCCURRENCES"

    def test_mute_repeated_word_clarification_resolution_specific(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "mute word 'world'",
            base_timeline_state,
            clarification_id="clarify_test",
            clarification_response="Occurrence 2",
        )
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, MuteWordsOp)
        assert op.word_ids == ["w_world_2"]
        assert op.occurrence_scope == "SPECIFIC_INSTANCE"
        assert op.target_segment_instance_id == "seg_01"

    def test_word_not_found_rejected(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("mute word 'spaceship'", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    def test_bleep_words_with_frequency(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("bleep word 'damn' at 800 hz", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, BleepWordsOp)
        assert op.word_ids == ["w_damn"]
        assert op.freq_hz == 800

    def test_bleep_frequency_out_of_range_rejected(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("bleep word 'damn' at 5000 hz", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.INVALID_REQUEST


class TestCaptions:
    """Verify ADD_CAPTION, UPDATE_CAPTION, and AUTO_CAPTION."""

    def test_add_caption_explicit_time_range(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("add caption 'Intro' from 1s to 3s", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, AddCaptionOp)
        assert op.text == "Intro"
        assert op.fallback_src_frames.start_frame == 30
        assert op.fallback_src_frames.end_frame == 90

    def test_add_caption_on_word_anchor(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("add caption 'Greeting' on word 'hello'", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, AddCaptionOp)
        assert op.word_ids == ["w_hello"]
        assert op.fallback_src_frames.start_frame == 10

    def test_add_caption_no_timing_fails_closed_into_clarification(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("add caption 'No Timing Here'", base_timeline_state)
        assert res.kind == "needs_clarification"
        assert res.question is not None
        assert "Entire video" in res.options

    def test_add_caption_clarification_resolution(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "add caption 'Title'",
            base_timeline_state,
            clarification_id="clarify_cap_test",
            clarification_response="Entire video",
        )
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, AddCaptionOp)
        assert op.fallback_src_frames.start_frame == 0
        assert op.fallback_src_frames.end_frame == base_timeline_state.projection.duration_frames

    def test_update_caption(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("update caption: font size 32 color #ff0000", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, UpdateCaptionOp)
        assert op.caption_id == "cap_existing_01"
        assert op.font_size == 32
        assert op.color_hex == "#ff0000"
        assert "op_init_cap_01" in op.depends_on_op_ids

    def test_update_caption_without_existing_captions_rejected(
        self, base_timeline_state: TimelineState
    ) -> None:
        state_no_captions = base_timeline_state.model_copy(
            update={
                "projection": base_timeline_state.projection.model_copy(update={"captions": []})
            }
        )
        provider = DeterministicMockPromptProvider()
        res = provider.propose("update caption: font size 32", state_no_captions)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    def test_update_caption_on_inactive_branch_fails_closed(
        self, base_timeline_state: TimelineState
    ) -> None:
        # Create event on a separate branch 'br_feature'
        cap_feature_op = AddCaptionOp(
            caption_id="cap_feature_01",
            text="Feature Branch Caption",
            word_ids=[],
            transcript_version=1,
            occurrence_scope="ALL_OCCURRENCES",
            target_segment_instance_id=None,
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=30),
            min_duration_frames=30,
        )
        feat_op_record = OperationRecord(
            op_id="op_feat_cap_01",
            op_type=OpType.ADD_CAPTION,
            depends_on_op_ids=[],
            payload=cap_feature_op.model_dump(mode="json"),
        )
        feat_event = AuditEvent(
            event_id="ev_feature_edit",
            parent_event_id=None,
            branch_id="br_feature",
            event_kind="EDIT",
            instruction_text="Add feature caption",
            operations=[feat_op_record],
        )

        cap_feat_item = CaptionItem(
            caption_id="cap_feature_01",
            text="Feature Branch Caption",
            anchor={
                "anchor_id": "anc_feat_01",
                "transcript_version": 1,
                "word_ids": [],
                "fallback_src_frames": {"start_frame": 0, "end_frame": 30},
                "status": "BOUND",
            },
            min_duration_frames=30,
        )

        # Multi-branch history DAG where active branch is 'br_main'
        branches = {
            "br_main": BranchRecord(branch_id="br_main", event_ids=["ev_genesis_edit"], cursor=0),
            "br_feature": BranchRecord(
                branch_id="br_feature", event_ids=["ev_feature_edit"], cursor=0
            ),
        }
        audit_events = {
            "ev_genesis_edit": base_timeline_state.history.audit_events["ev_genesis_edit"],
            "ev_feature_edit": feat_event,
        }
        state_multi_branch = base_timeline_state.model_copy(
            update={
                "history": HistoryStore(
                    audit_events=audit_events,
                    branches=branches,
                    active_branch_id="br_main",
                ),
                "projection": base_timeline_state.projection.model_copy(
                    update={"captions": [cap_feat_item]}
                ),
            }
        )

        provider = DeterministicMockPromptProvider()
        res = provider.propose("update caption 'cap_feature_01': font size 28", state_multi_branch)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION
        assert "active branch" in (res.rejection_reason or "").lower()

    def test_auto_caption(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("auto caption", base_timeline_state)
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, AutoCaptionOp)
        assert op.transcript_version == 1

    def test_auto_caption_untranscribed_rejected(self, base_timeline_state: TimelineState) -> None:
        untranscribed_tv = TranscriptVersion(version=1, stt_provider="untranscribed", words=[])
        state = base_timeline_state.model_copy(update={"transcript_versions": [untranscribed_tv]})
        provider = DeterministicMockPromptProvider()
        res = provider.propose("auto caption", state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.NO_TRANSCRIPT_AVAILABLE


class TestAnalysisEvidenceOperations:
    """Verify REMOVE_FILLERS, REMOVE_SILENCES, and ADD_BGM_DUCKING with snapshot verification."""

    def test_remove_fillers_without_snapshot_rejected(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("remove fillers", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    def test_remove_fillers_with_valid_snapshot(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "remove fillers",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
            analysis_snapshot_id=valid_snapshot.snapshot_id,
        )
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, RemoveFillersOp)
        assert op.word_ids == ["w_um"]

    def test_remove_silences_without_snapshot_rejected(
        self, base_timeline_state: TimelineState
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("remove silences", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    def test_remove_silences_with_snapshot(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "remove silences longer than 0.5s",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
            analysis_snapshot_id=valid_snapshot.snapshot_id,
        )
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, RemoveSilencesOp)
        assert op.min_silence_frames == 15

    def test_add_bgm_without_snapshot_rejected(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose("add bgm bgm_track_energetic", base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    def test_add_bgm_unspecified_asset_triggers_clarification(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "add bgm",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
        )
        assert res.kind == "needs_clarification"
        assert "bgm_track_energetic" in res.options

    def test_add_bgm_specified_asset_valid(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "add bgm bgm_track_energetic",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
            analysis_snapshot_id=valid_snapshot.snapshot_id,
        )
        assert res.kind == "operations"
        op = res.canonical_operations[0]
        assert isinstance(op, AddBgmDuckingOp)
        assert op.bgm_asset_id == "bgm_track_energetic"
        assert op.track_id == "trk_bgm_track_energetic"

    def test_add_bgm_unknown_asset_rejected(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "add bgm non_existent_bgm",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
        )
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION

    def test_corrupt_snapshot_integrity_fails_closed(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        corrupt_snap = valid_snapshot.model_copy(update={"evidence_hash": "f" * 64})
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "remove fillers",
            base_timeline_state,
            analysis_snapshot=corrupt_snap,
        )
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.STORAGE_ERROR

    def test_snapshot_id_consistency_matching(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "remove fillers",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
            analysis_snapshot_id=valid_snapshot.snapshot_id,
        )
        assert res.kind == "operations"
        assert res.analysis_snapshot_id == valid_snapshot.snapshot_id

    def test_snapshot_id_consistency_mismatch_rejected(
        self, base_timeline_state: TimelineState, valid_snapshot: AnalysisSnapshotResponse
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(
            "remove fillers",
            base_timeline_state,
            analysis_snapshot=valid_snapshot,
            analysis_snapshot_id="snap_mismatch_999",
        )
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.INVALID_REQUEST
        assert "does not match" in (res.rejection_reason or "").lower()

    def test_snapshot_id_optional_absent(self, base_timeline_state: TimelineState) -> None:
        provider = DeterministicMockPromptProvider()
        # Normal cut requires no snapshot
        res = provider.propose("cut first 2s", base_timeline_state)
        assert res.kind == "operations"
        assert res.analysis_snapshot_id is None


class TestUnsupportedInstructions:
    """Verify unsupported capability instructions safely reject fail-closed."""

    @pytest.mark.parametrize(
        "instruction",
        [
            "convert video to 3D",
            "make video a cartoon",
            "enhance resolution to 4K",
            "translate audio into Spanish",
            "apply green screen effect",
        ],
    )
    def test_unsupported_instructions_rejected(
        self, base_timeline_state: TimelineState, instruction: str
    ) -> None:
        provider = DeterministicMockPromptProvider()
        res = provider.propose(instruction, base_timeline_state)
        assert res.kind == "rejection"
        assert res.rejection_code == ErrorCode.INVALID_REQUEST
        assert "unsupported" in (res.rejection_reason or "").lower()
