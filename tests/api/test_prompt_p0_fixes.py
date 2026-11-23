"""Focused regression tests for P0 prompt provider fixes (multi-caption clarification & speed ranges)."""

from __future__ import annotations

import pytest

from api.prompts.mock import DeterministicMockPromptProvider
from shared.canonical import compute_timeline_hash
from shared.contracts import (
    ErrorCode,
    FrameInterval,
    OperationRecord,
    OpType,
    PositiveRational,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WordToken,
)
from shared.contracts.models import (
    AuditEvent,
    BranchRecord,
    CaptionItem,
    CaptionStyle,
    ContentAnchor,
    HistoryStore,
    ProjectedCaptionCue,
    ProjectedSegment,
)
from shared.contracts.operations import AddCaptionOp, SetSpeedOp, UpdateCaptionOp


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
        anchor=ContentAnchor(
            anchor_id="anc_existing_01",
            transcript_version=1,
            word_ids=[],
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=60),
            status="BOUND",
        ),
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


def _make_two_caption_state(base: TimelineState) -> TimelineState:
    """Extend base_timeline_state with a second caption and matching history event."""
    cap2 = CaptionItem(
        caption_id="cap_existing_02",
        text="Second Title",
        anchor=ContentAnchor(
            anchor_id="anc_existing_02",
            transcript_version=1,
            word_ids=[],
            original_word_outcomes={},
            original_word_lineage={},
            occurrence_scope="ALL_OCCURRENCES",
            target_segment_instance_id=None,
            fallback_src_frames=FrameInterval(start_frame=60, end_frame=120),
            status="BOUND",
        ),
        style=CaptionStyle(),
        min_duration_frames=30,
        projected_cues=[
            ProjectedCaptionCue(
                segment_instance_id="seg_01",
                pres_frames=FrameInterval(start_frame=60, end_frame=120),
                word_ids=[],
            )
        ],
    )
    add_cap_op = AddCaptionOp(
        caption_id="cap_existing_02",
        text="Second Title",
        word_ids=[],
        transcript_version=1,
        occurrence_scope="ALL_OCCURRENCES",
        target_segment_instance_id=None,
        fallback_src_frames=FrameInterval(start_frame=60, end_frame=120),
        min_duration_frames=30,
    )
    op_record = OperationRecord(
        op_id="op_init_cap_02",
        op_type=OpType.ADD_CAPTION,
        depends_on_op_ids=[],
        payload=add_cap_op.model_dump(mode="json"),
    )

    ev_genesis = base.history.audit_events["ev_genesis_edit"]
    updated_ev = ev_genesis.model_copy(
        update={"operations": list(ev_genesis.operations) + [op_record]}
    )
    new_audit_events = dict(base.history.audit_events)
    new_audit_events["ev_genesis_edit"] = updated_ev

    new_history = base.history.model_copy(update={"audit_events": new_audit_events})
    new_projection = base.projection.model_copy(
        update={"captions": list(base.projection.captions) + [cap2]}
    )
    unhashed = base.model_copy(update={"history": new_history, "projection": new_projection})
    return unhashed.model_copy(update={"timeline_hash": compute_timeline_hash(unhashed)})


def test_multi_caption_ambiguity_returns_clarification(base_timeline_state: TimelineState) -> None:
    state = _make_two_caption_state(base_timeline_state)
    provider = DeterministicMockPromptProvider()
    res = provider.propose("update caption: color #ff0000", state)
    assert res.kind == "needs_clarification"
    assert res.question == "Multiple captions exist. Which caption would you like to update?"
    assert len(res.options) == 2
    assert "cap_existing_01" in res.options[0]
    assert "cap_existing_02" in res.options[1]
    assert res.clarification_id is not None


def test_multi_caption_clarification_continuation_resolves_chosen_caption(
    base_timeline_state: TimelineState,
) -> None:
    state = _make_two_caption_state(base_timeline_state)
    provider = DeterministicMockPromptProvider()
    # Step 1: initial ambiguous prompt
    c1 = provider.propose("update caption: color #ff0000", state)
    assert c1.kind == "needs_clarification"

    # Step 2: continue with choice '2' (second caption)
    res = provider.propose(
        "update caption: color #ff0000",
        state,
        clarification_id=c1.clarification_id,
        clarification_response="2",
    )
    assert res.kind == "operations"
    assert len(res.canonical_operations) == 1
    op = res.canonical_operations[0]
    assert isinstance(op, UpdateCaptionOp)
    assert op.caption_id == "cap_existing_02"
    assert op.color_hex == "#ff0000"


def test_multi_caption_clarification_by_caption_id(
    base_timeline_state: TimelineState,
) -> None:
    state = _make_two_caption_state(base_timeline_state)
    provider = DeterministicMockPromptProvider()
    c1 = provider.propose("update caption: font size 28", state)
    assert c1.kind == "needs_clarification"

    res = provider.propose(
        "update caption: font size 28",
        state,
        clarification_id=c1.clarification_id,
        clarification_response="cap_existing_01",
    )
    assert res.kind == "operations"
    op = res.canonical_operations[0]
    assert isinstance(op, UpdateCaptionOp)
    assert op.caption_id == "cap_existing_01"
    assert op.font_size == 28


def test_multi_caption_clarification_rejects_invalid_choice(
    base_timeline_state: TimelineState,
) -> None:
    state = _make_two_caption_state(base_timeline_state)
    provider = DeterministicMockPromptProvider()
    c1 = provider.propose("update caption: color #ff0000", state)

    # Choice 99 out of bounds
    res = provider.propose(
        "update caption: color #ff0000",
        state,
        clarification_id=c1.clarification_id,
        clarification_response="99",
    )
    assert res.kind == "rejection"
    assert res.rejection_code == ErrorCode.INVALID_REQUEST


def test_multi_caption_clarification_rejects_mismatched_clarification_id(
    base_timeline_state: TimelineState,
) -> None:
    state = _make_two_caption_state(base_timeline_state)
    provider = DeterministicMockPromptProvider()
    res = provider.propose(
        "update caption: color #ff0000",
        state,
        clarification_id="clarify_wrong_target_id",
        clarification_response="1",
    )
    assert res.kind == "rejection"
    assert res.rejection_code == ErrorCode.INVALID_REQUEST


def test_make_that_caption_red_single_caption(base_timeline_state: TimelineState) -> None:
    # base_timeline_state has exactly 1 caption: "cap_existing_01"
    provider = DeterministicMockPromptProvider()
    res = provider.propose("Make that caption red", base_timeline_state)
    assert res.kind == "operations"
    op = res.canonical_operations[0]
    assert isinstance(op, UpdateCaptionOp)
    assert op.caption_id == "cap_existing_01"
    assert op.color_hex == "#ff0000"


def test_make_that_caption_red_multiple_captions_needs_clarification(
    base_timeline_state: TimelineState,
) -> None:
    state = _make_two_caption_state(base_timeline_state)
    provider = DeterministicMockPromptProvider()
    res = provider.propose("Make that caption red", state)
    assert res.kind == "needs_clarification"
    assert res.clarification_id is not None

    # Resolve via clarification response
    res2 = provider.propose(
        "Make that caption red",
        state,
        clarification_id=res.clarification_id,
        clarification_response="1",
    )
    assert res2.kind == "operations"
    op = res2.canonical_operations[0]
    assert isinstance(op, UpdateCaptionOp)
    assert op.caption_id == "cap_existing_01"
    assert op.color_hex == "#ff0000"


def test_speed_up_time_range_worked_example_step4(
    base_timeline_state: TimelineState,
) -> None:
    provider = DeterministicMockPromptProvider()
    # base_timeline_state has duration 300 frames (10 seconds @ 30fps)
    # Speed up 0:02 to 0:04 by 2x (2s=60f, 4s=120f)
    res = provider.propose("Speed up from 0:02 to 0:04 by 2x", base_timeline_state)
    assert res.kind == "operations"
    assert len(res.canonical_operations) == 1
    op = res.canonical_operations[0]
    assert isinstance(op, SetSpeedOp)
    assert op.speed.as_fraction() == 2
    assert op.target_slices[0].src_frames.start_frame == 60
    assert op.target_slices[0].src_frames.end_frame == 120
    assert "current time policy" in res.summary
