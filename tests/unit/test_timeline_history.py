"""Unit, branch, replay, compensation, and immutability tests for `timeline.history` (M3C.2)."""

from __future__ import annotations

import pytest

from shared.canonical import canonical_json_text, verify_timeline_hash
from shared.contracts import (
    AuditEvent,
    BranchRecord,
    CompensateEventRecord,
    ErrorCode,
    FrameInterval,
    HistoryStore,
    OperationRecord,
    OpType,
    PositiveRational,
    RevokeCompensationRecord,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WordToken,
)
from timeline.history import (
    _compute_suppressed_ops,
    build_genesis_state,
    compensate_event,
    record_edit,
    redo,
    replay_history,
    restore_to_event,
    revoke_compensation,
    undo,
)

DUMMY_HASH = "a" * 64


def _word(word_id: str, text: str, start: int, end: int) -> WordToken:
    return WordToken(
        word_id=word_id,
        text=text,
        norm_text=text.lower(),
        src_frames=FrameInterval(start_frame=start, end_frame=end),
        confidence=0.99,
    )


def _op(
    op_id: str,
    op_type: OpType,
    payload: dict[str, object],
    *,
    depends_on: list[str] | None = None,
) -> OperationRecord:
    return OperationRecord(
        op_id=op_id,
        op_type=op_type,
        depends_on_op_ids=depends_on or [],
        payload=payload,
    )


def _genesis_timeline(*, has_audio: bool = True) -> TimelineState:
    fps = PositiveRational(num=30, den=1)
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _word("w1", "hello", 10, 30),
            _word("w2", "um", 40, 60),
            _word("w3", "world", 70, 100),
        ],
    )
    seed = TimelineState(
        project_id="proj_m3c2",
        time_policy="current",
        source=SourceMedia(
            media_id="med_1",
            sha256=DUMMY_HASH,
            width=1920,
            height=1080,
            fps=fps,
            duration_frames=120,
            sample_rate=48_000,
            duration_samples=192_000 if has_audio else 0,
            has_audio=has_audio,
            was_vfr=False,
        ),
        transcript_versions=[tv1],
        active_transcript_version=1,
        history=HistoryStore(
            audit_events={},
            branches={"br_main": BranchRecord(branch_id="br_main", event_ids=[], cursor=-1)},
            active_branch_id="br_main",
        ),
        projection=TimelineProjection(duration_frames=0, duration_samples=0, segments=[]),
        timeline_hash=DUMMY_HASH,
    )
    return build_genesis_state(seed)


def test_initial_history_state_and_record_edit_and_immutability() -> None:
    st0 = _genesis_timeline()
    before_st0 = canonical_json_text(st0)

    assert verify_timeline_hash(st0) is True
    assert st0.projection.duration_frames == 120
    assert st0.history.branches["br_main"].cursor == -1
    assert st0.history.audit_events == {}

    op1 = _op(
        "op_cut_1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 40, "end_frame": 60},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op1], "Cut middle filler")
    assert r1.ok is True
    assert r1.event_id == "ev_0001"
    assert r1.branch_id == "br_main"
    assert r1.state.projection.duration_frames == 100
    assert r1.state.history.branches["br_main"].event_ids == ["ev_0001"]
    assert r1.state.history.branches["br_main"].cursor == 0
    assert verify_timeline_hash(r1.state) is True
    # Input state strictly unchanged
    assert canonical_json_text(st0) == before_st0


def test_undo_redo_single_and_multiple_steps_and_invalid_bounds() -> None:
    st0 = _genesis_timeline()
    # Invalid undo/redo at genesis
    bad_u0 = undo(st0)
    assert bad_u0.ok is False and bad_u0.errors[0].code == ErrorCode.NOTHING_TO_UNDO
    bad_r0 = redo(st0)
    assert bad_r0.ok is False and bad_r0.errors[0].code == ErrorCode.NOTHING_TO_REDO

    op1 = _op(
        "op_cut_1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op1], "Trim first 20 frames")
    assert r1.ok is True and r1.state.projection.duration_frames == 100

    op2 = _op(
        "op_spd_2",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001.p0",
                    "src_frames": {"start_frame": 20, "end_frame": 120},
                }
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    r2 = record_edit(r1.state, [op2], "Speed up 2x")
    assert r2.ok is True and r2.state.projection.duration_frames == 50

    # Undo 1 step -> back to 100 frames
    u1 = undo(r2.state, steps=1)
    assert u1.ok is True
    assert u1.state.projection.duration_frames == 100
    assert u1.state.history.branches["br_main"].cursor == 0
    assert verify_timeline_hash(u1.state) is True

    # Redo 1 step -> back to 50 frames (identical projection to r2)
    rd1 = redo(u1.state, steps=1)
    assert rd1.ok is True
    assert rd1.state.projection.duration_frames == 50
    assert canonical_json_text(rd1.state) == canonical_json_text(r2.state)

    # Undo 2 steps -> back to genesis 120 frames
    u2 = undo(r2.state, steps=2)
    assert u2.ok is True
    assert u2.state.projection.duration_frames == 120
    assert u2.state.history.branches["br_main"].cursor == -1

    # Invalid undo past genesis & invalid redo past head
    assert undo(u2.state, steps=1).errors[0].code == ErrorCode.NOTHING_TO_UNDO
    assert redo(r2.state, steps=1).errors[0].code == ErrorCode.NOTHING_TO_REDO

    # Redo 2 steps -> back to 50 frames
    rd2 = redo(u2.state, steps=2)
    assert rd2.ok is True
    assert rd2.state.projection.duration_frames == 50
    assert canonical_json_text(rd2.state) == canonical_json_text(r2.state)


def test_undo_then_new_edit_forks_branch_and_preserves_redo_branch() -> None:
    st0 = _genesis_timeline()
    op1 = _op(
        "op_e1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op1], "Edit 1")
    op2 = _op(
        "op_e2",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001.p0",
                    "src_frames": {"start_frame": 20, "end_frame": 40},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r2 = record_edit(r1.state, [op2], "Edit 2")
    u1 = undo(r2.state, steps=1)
    assert u1.ok is True and u1.state.history.branches["br_main"].redo_available is True

    # New edit after undo forks br_0001 while preserving br_main with ev_0002 intact
    op3 = _op(
        "op_e3_fork",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_fork",
            "text": "Forked",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    r_fork = record_edit(u1.state, [op3], "Forked caption edit")
    assert r_fork.ok is True
    assert r_fork.branch_id == "br_0001"
    assert r_fork.state.history.active_branch_id == "br_0001"
    assert r_fork.state.history.branches["br_0001"].event_ids == ["ev_0001", "ev_0003"]
    assert r_fork.state.history.branches["br_main"].event_ids == ["ev_0001", "ev_0002"]
    assert len(r_fork.state.projection.captions) == 1
    assert verify_timeline_hash(r_fork.state) is True


def test_compensate_event_revoke_compensation_and_deterministic_replay() -> None:
    st0 = _genesis_timeline()
    op1 = _op(
        "op_cap_add",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_1",
            "text": "Hello",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 5,
        },
    )
    r1 = record_edit(st0, [op1], "Add caption")
    op2 = _op(
        "op_cap_upd",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_1", "depends_on_op_ids": ["op_cap_add"], "text": "Hello!"},
        depends_on=["op_cap_add"],
    )
    r2 = record_edit(r1.state, [op2], "Update caption")
    assert r2.ok is True and r2.state.projection.captions[0].text == "Hello!"

    # REJECT_IF_DEPENDENTS rejects suppressing ev_0001 because ev_0002 depends on it
    c_rej = compensate_event(
        r2.state, "ev_0001", mode="SUPPRESS", cascade_policy="REJECT_IF_DEPENDENTS"
    )
    assert c_rej.ok is False
    assert c_rej.errors[0].code == ErrorCode.DEPENDENCY_CONFLICT
    assert c_rej.state is r2.state

    # WARN_AND_SKIP_DEPENDENTS suppresses ev_0001 and skips dependent ev_0002 during replay
    c_warn = compensate_event(
        r2.state, "ev_0001", mode="SUPPRESS", cascade_policy="WARN_AND_SKIP_DEPENDENTS"
    )
    assert c_warn.ok is True
    assert c_warn.state.projection.captions == []
    assert any(w.code == "DEPENDENT_OPERATIONS_SKIPPED" for w in c_warn.warnings)
    assert verify_timeline_hash(c_warn.state) is True

    # Revoking comp_0001 restores both caption add and update cleanly
    rev = revoke_compensation(c_warn.state, "comp_0001")
    assert rev.ok is True
    assert len(rev.state.projection.captions) == 1
    assert rev.state.projection.captions[0].text == "Hello!"
    assert verify_timeline_hash(rev.state) is True

    # Deterministic replay produces identical canonical state and hash
    rep_1 = replay_history(rev.state)
    rep_2 = replay_history(rev.state)
    assert rep_1.ok and rep_2.ok
    assert rep_1.state.timeline_hash == rev.state.timeline_hash
    assert canonical_json_text(rep_1.state) == canonical_json_text(rep_2.state)


def test_restore_to_event_preserves_subsequent_history_and_rejects_invalid_target() -> None:
    st0 = _genesis_timeline()
    op1 = _op(
        "op_r1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op1], "Edit 1")
    op2 = _op(
        "op_r2",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001.p0",
                    "src_frames": {"start_frame": 20, "end_frame": 40},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r2 = record_edit(r1.state, [op2], "Edit 2")
    assert r2.state.projection.duration_frames == 80

    # Restore to ev_0001 -> duration 100, ev_0002 preserved for redo
    rest_1 = restore_to_event(r2.state, "ev_0001")
    assert rest_1.ok is True
    assert rest_1.state.projection.duration_frames == 100
    assert rest_1.state.history.branches["br_main"].event_ids == ["ev_0001", "ev_0002"]
    assert rest_1.state.history.branches["br_main"].cursor == 0
    assert verify_timeline_hash(rest_1.state) is True

    # Redo after restore recovers ev_0002
    after_redo = redo(rest_1.state, steps=1)
    assert after_redo.ok is True
    assert after_redo.state.projection.duration_frames == 80

    # Restore to genesis (None) -> duration 120
    rest_gen = restore_to_event(r2.state, None)
    assert rest_gen.ok is True
    assert rest_gen.state.projection.duration_frames == 120
    assert rest_gen.state.history.branches["br_main"].cursor == -1

    # Invalid restore target -> EVENT_NOT_FOUND, input unchanged
    bad_rest = restore_to_event(r2.state, "ev_nonexistent")
    assert bad_rest.ok is False
    assert bad_rest.errors[0].code == ErrorCode.EVENT_NOT_FOUND
    assert bad_rest.state is r2.state

    with pytest.raises(TypeError):
        undo("not_a_state")  # type: ignore[arg-type]


def test_compensation_precedence_suppress_reinstate_and_layering() -> None:
    st0 = _genesis_timeline()
    op1 = _op(
        "op_cut_a",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op1], "Cut 0..20")
    assert r1.state.projection.duration_frames == 100

    # 1. SUPPRESS followed by REINSTATE
    c_sup1 = compensate_event(r1.state, "ev_0001", mode="SUPPRESS", target_op_ids=["op_cut_a"])
    assert c_sup1.ok is True
    # op_cut_a suppressed -> duration back to 120
    assert c_sup1.state.projection.duration_frames == 120

    c_reinst = compensate_event(
        c_sup1.state, "ev_0001", mode="REINSTATE", target_op_ids=["op_cut_a"]
    )
    assert c_reinst.ok is True
    # op_cut_a reinstated -> duration back to 100
    assert c_reinst.state.projection.duration_frames == 100

    # 2. REINSTATE followed by SUPPRESS
    c_sup2 = compensate_event(
        c_reinst.state, "ev_0001", mode="SUPPRESS", target_op_ids=["op_cut_a"]
    )
    assert c_sup2.ok is True
    # op_cut_a suppressed again -> duration back to 120
    assert c_sup2.state.projection.duration_frames == 120

    # Revoking c_sup2 leaves c_reinst as active latest -> duration 100
    c_sup2_comp_id = c_sup2.state.history.audit_events[c_sup2.event_id].compensation.compensation_id  # type: ignore[union-attr]
    rev_sup2 = revoke_compensation(c_sup2.state, c_sup2_comp_id)
    assert rev_sup2.ok is True
    assert rev_sup2.state.projection.duration_frames == 100

    # Revoking c_reinst leaves c_sup1 as active latest -> duration 120
    c_reinst_comp_id = c_reinst.state.history.audit_events[
        c_reinst.event_id
    ].compensation.compensation_id  # type: ignore[union-attr]
    rev_reinst = revoke_compensation(rev_sup2.state, c_reinst_comp_id)
    assert rev_reinst.ok is True
    assert rev_reinst.state.projection.duration_frames == 120

    # Revoking c_sup1 leaves no compensations active -> duration 100
    c_sup1_comp_id = c_sup1.state.history.audit_events[c_sup1.event_id].compensation.compensation_id  # type: ignore[union-attr]
    rev_sup1 = revoke_compensation(rev_reinst.state, c_sup1_comp_id)
    assert rev_sup1.ok is True
    assert rev_sup1.state.projection.duration_frames == 100


def test_two_suppress_compensations_and_overlapping_target_ops() -> None:
    st0 = _genesis_timeline()
    op1 = _op(
        "op_cap_1",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_1",
            "text": "First caption",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 5,
        },
    )
    op2 = _op(
        "op_cap_2",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_2",
            "text": "Second caption",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    r1 = record_edit(st0, [op1, op2], "Add two captions")
    assert r1.ok is True
    assert len(r1.state.projection.captions) == 2

    # Compensation 1: SUPPRESS op_cap_1
    c1 = compensate_event(
        r1.state,
        "ev_0001",
        mode="SUPPRESS",
        target_op_ids=["op_cap_1"],
        compensation_id="comp_1",
    )
    assert c1.ok is True
    # op_cap_1 suppressed -> only cap_2 remains
    assert len(c1.state.projection.captions) == 1
    assert c1.state.projection.captions[0].caption_id == "cap_2"

    # Compensation 2: SUPPRESS both op_cap_1 and op_cap_2 (overlapping target operation IDs)
    c2 = compensate_event(
        c1.state,
        "ev_0001",
        mode="SUPPRESS",
        target_op_ids=["op_cap_1", "op_cap_2"],
        compensation_id="comp_2",
    )
    assert c2.ok is True
    # Both captions suppressed -> empty
    assert len(c2.state.projection.captions) == 0

    # Revoke comp_1 while comp_2 remains active:
    # op_cap_1 is STILL targeted by active comp_2 -> remains suppressed!
    rev_1 = revoke_compensation(c2.state, "comp_1")
    assert rev_1.ok is True
    assert len(rev_1.state.projection.captions) == 0
    assert verify_timeline_hash(rev_1.state) is True

    # Revoke comp_2: now neither compensation is active -> both captions restored!
    rev_2 = revoke_compensation(rev_1.state, "comp_2")
    assert rev_2.ok is True
    assert len(rev_2.state.projection.captions) == 2
    assert [c.caption_id for c in rev_2.state.projection.captions] == ["cap_1", "cap_2"]
    assert verify_timeline_hash(rev_2.state) is True

    # Also test two SUPPRESS compensations targeting the exact same op in _compute_suppressed_ops
    ev_same_comp1 = AuditEvent(
        event_id="ev_s1",
        parent_event_id="ev_0001",
        branch_id="br_main",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Suppress cap_1 first",
        compensation=CompensateEventRecord(
            compensation_id="c_same_1",
            target_event_id="ev_0001",
            target_op_ids=["op_cap_1"],
            mode="SUPPRESS",
        ),
    )
    ev_same_comp2 = AuditEvent(
        event_id="ev_s2",
        parent_event_id="ev_s1",
        branch_id="br_main",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Suppress cap_1 second",
        compensation=CompensateEventRecord(
            compensation_id="c_same_2",
            target_event_id="ev_0001",
            target_op_ids=["op_cap_1"],
            mode="SUPPRESS",
        ),
    )
    ev_rev_same1 = AuditEvent(
        event_id="ev_r1",
        parent_event_id="ev_s2",
        branch_id="br_main",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke first compensation c_same_1",
        revocation=RevokeCompensationRecord(
            compensation_id="rev_s1",
            target_compensation_id="c_same_1",
        ),
    )
    ev_rev_same2 = AuditEvent(
        event_id="ev_r2",
        parent_event_id="ev_r1",
        branch_id="br_main",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke second compensation c_same_2",
        revocation=RevokeCompensationRecord(
            compensation_id="rev_s2",
            target_compensation_id="c_same_2",
        ),
    )
    test_events = {
        "ev_0001": r1.state.history.audit_events["ev_0001"],
        "ev_s1": ev_same_comp1,
        "ev_s2": ev_same_comp2,
        "ev_r1": ev_rev_same1,
        "ev_r2": ev_rev_same2,
    }
    # Both active -> suppressed
    assert _compute_suppressed_ops(["ev_0001", "ev_s1", "ev_s2"], test_events) == {"op_cap_1"}
    # Revoking first while second remains active -> still suppressed!
    assert _compute_suppressed_ops(["ev_0001", "ev_s1", "ev_s2", "ev_r1"], test_events) == {
        "op_cap_1"
    }
    # Revoking second as well -> no longer suppressed!
    assert (
        _compute_suppressed_ops(["ev_0001", "ev_s1", "ev_s2", "ev_r1", "ev_r2"], test_events)
        == set()
    )


def test_compensation_scoping_reinstate_cannot_cancel_unrelated_active_suppress() -> None:
    st0 = _genesis_timeline()
    # Event 1: cut 0..20 (op_e1)
    op_e1 = _op(
        "op_e1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op_e1], "Edit 1")

    # Event 2: caption on w3 (op_e2)
    op_e2 = _op(
        "op_e2",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_e2",
            "text": "Caption E2",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    r2 = record_edit(r1.state, [op_e2], "Edit 2")
    assert len(r2.state.projection.captions) == 1
    assert r2.state.projection.duration_frames == 100

    # Suppress ev_0001 (op_e1) -> duration 120
    c_sup_e1 = compensate_event(r2.state, "ev_0001", mode="SUPPRESS", target_op_ids=["op_e1"])
    assert c_sup_e1.ok is True
    assert c_sup_e1.state.projection.duration_frames == 120

    # Suppress ev_0002 (op_e2) -> captions empty
    c_sup_e2 = compensate_event(c_sup_e1.state, "ev_0002", mode="SUPPRESS", target_op_ids=["op_e2"])
    assert c_sup_e2.ok is True
    assert len(c_sup_e2.state.projection.captions) == 0

    # Now verify scoping in _compute_suppressed_ops:
    # A REINSTATE targeting ev_0001 whose target_op_ids inadvertently includes op_e2
    # MUST NOT unsuppress op_e2 (which belongs to ev_0002).
    active_eids = list(c_sup_e2.state.history.branches["br_main"].event_ids)
    events = dict(c_sup_e2.state.history.audit_events)

    rogue_reinst = AuditEvent(
        event_id="ev_reinst_rogue",
        parent_event_id=active_eids[-1],
        branch_id="br_main",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Reinstate ev_0001 with leaked op_e2",
        compensation=CompensateEventRecord(
            compensation_id="comp_rogue",
            target_event_id="ev_0001",
            target_op_ids=["op_e1", "op_e2"],  # op_e2 does NOT belong to ev_0001
            mode="REINSTATE",
        ),
    )
    events["ev_reinst_rogue"] = rogue_reinst
    test_eids = [*active_eids, "ev_reinst_rogue"]

    suppressed = _compute_suppressed_ops(test_eids, events)
    # op_e1 from ev_0001 was reinstated (not in suppressed)
    assert "op_e1" not in suppressed
    # op_e2 from ev_0002 MUST REMAIN in suppressed (unrelated active SUPPRESS preserved!)
    assert "op_e2" in suppressed


def test_compensation_and_revocation_across_undo_redo_and_branch_forks() -> None:
    st0 = _genesis_timeline()
    op1 = _op(
        "op_c1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op1], "Cut 0..20")
    c1 = compensate_event(r1.state, "ev_0001", mode="SUPPRESS", compensation_id="comp_x1")
    assert c1.ok is True
    assert c1.state.projection.duration_frames == 120

    # Undo 1 step: cursor moves back to ev_0001, comp_x1 is beyond cursor -> cut is active again (100)
    u1 = undo(c1.state, steps=1)
    assert u1.ok is True
    assert u1.state.projection.duration_frames == 100
    assert u1.state.history.branches["br_main"].cursor == 0

    # Redo 1 step: recovers comp_x1 -> duration 120
    rd1 = redo(u1.state, steps=1)
    assert rd1.ok is True
    assert rd1.state.projection.duration_frames == 120

    # Undo again to cursor 0, then fork a new branch by recording an edit
    u2 = undo(rd1.state, steps=1)
    assert u2.ok is True
    op_fork = _op(
        "op_cap_fork",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_fork",
            "text": "Branch caption",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 5,
        },
    )
    r_fork = record_edit(u2.state, [op_fork], "Add caption on forked branch")
    assert r_fork.ok is True
    fork_bid = r_fork.branch_id
    assert fork_bid != "br_main"
    # Forked branch does not have comp_x1 in its event_ids
    assert "ev_0002" not in r_fork.state.history.branches[fork_bid].event_ids
    assert r_fork.state.history.branches["br_main"].event_ids == ["ev_0001", "ev_0002"]

    # Attempting to revoke comp_x1 on the forked branch fails (not in branch ancestry)
    bad_rev = revoke_compensation(r_fork.state, "comp_x1")
    assert bad_rev.ok is False
    assert bad_rev.errors[0].code == ErrorCode.COMPENSATION_NOT_FOUND


def test_restore_to_event_comprehensive_semantics_and_branch_fork() -> None:
    st0 = _genesis_timeline()
    op1 = _op(
        "op_1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r1 = record_edit(st0, [op1], "Cut 1")
    op2 = _op(
        "op_2",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_0001.p0",
                    "src_frames": {"start_frame": 20, "end_frame": 40},
                }
            ],
            "snap_to_silence": False,
        },
    )
    r2 = record_edit(r1.state, [op2], "Cut 2")
    assert r2.state.projection.duration_frames == 80

    all_event_ids_before = set(r2.state.history.audit_events.keys())
    assert all_event_ids_before == {"ev_0001", "ev_0002"}

    # 1. Restore preserves 100% of audit events in HistoryStore
    res_1 = restore_to_event(r2.state, "ev_0001")
    assert res_1.ok is True
    assert set(res_1.state.history.audit_events.keys()) == all_event_ids_before
    assert res_1.state.history.branches["br_main"].event_ids == ["ev_0001", "ev_0002"]

    # 2. Restore changes ONLY active branch cursor (-1 <= cursor <= head) and projection
    assert res_1.state.history.branches["br_main"].cursor == 0
    assert res_1.state.projection.duration_frames == 100
    assert verify_timeline_hash(res_1.state) is True

    # 3. Redo after restore recovers the subsequent events
    after_redo = redo(res_1.state, steps=1)
    assert after_redo.ok is True
    assert after_redo.state.projection.duration_frames == 80
    assert after_redo.state.history.branches["br_main"].cursor == 1

    # 4. A new edit after restore forks a new branch with the exact prefix and new event
    res_back = restore_to_event(r2.state, "ev_0001")
    op_new = _op(
        "op_fork_cap",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_f",
            "text": "Fork",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    r_new_fork = record_edit(res_back.state, [op_new], "Fork edit after restore")
    assert r_new_fork.ok is True
    new_bid = r_new_fork.branch_id
    assert new_bid != "br_main"
    assert r_new_fork.state.history.branches[new_bid].event_ids == ["ev_0001", "ev_0003"]
    assert r_new_fork.state.history.branches["br_main"].event_ids == ["ev_0001", "ev_0002"]

    # 5. Restore to genesis works (target_event_id=None -> cursor=-1, genesis projection 120 frames)
    res_gen = restore_to_event(r2.state, None)
    assert res_gen.ok is True
    assert res_gen.state.history.branches["br_main"].cursor == -1
    assert res_gen.state.projection.duration_frames == 120
    assert set(res_gen.state.history.audit_events.keys()) == all_event_ids_before

    # 6. Invalid and non-ancestor targets are rejected:
    # Non-ancestor event belonging only to an alternate branch
    res_non_ancestor = restore_to_event(r_new_fork.state, "ev_0002")
    assert res_non_ancestor.ok is False
    assert res_non_ancestor.errors[0].code == ErrorCode.EVENT_NOT_FOUND

    # Non-existent event
    res_non_existent = restore_to_event(r2.state, "ev_9999")
    assert res_non_existent.ok is False
    assert res_non_existent.errors[0].code == ErrorCode.EVENT_NOT_FOUND

    # Invalid target types (bool, empty str, non-str)
    res_bool = restore_to_event(r2.state, True)  # type: ignore[arg-type]
    assert res_bool.ok is False
    assert res_bool.errors[0].code == ErrorCode.INVALID_REQUEST

    res_empty = restore_to_event(r2.state, "")
    assert res_empty.ok is False
    assert res_empty.errors[0].code == ErrorCode.INVALID_REQUEST

    res_int = restore_to_event(r2.state, 123)  # type: ignore[arg-type]
    assert res_int.ok is False
    assert res_int.errors[0].code == ErrorCode.INVALID_REQUEST
