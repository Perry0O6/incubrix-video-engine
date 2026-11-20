"""Comprehensive unit tests for M3B semantic operation validation (`timeline.validation`)."""

from __future__ import annotations

import pytest

from shared.canonical import canonical_json_text
from shared.contracts import (
    AuditEvent,
    BranchRecord,
    CaptionItem,
    CompensateEventRecord,
    ContentAnchor,
    ErrorCode,
    FrameInterval,
    HistoryStore,
    OperationRecord,
    OpType,
    PositiveRational,
    ProjectedSegment,
    RevokeCompensationRecord,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WordCorrectionEntry,
    WordToken,
)
from shared.ids import validate_id
from timeline.validation import (
    ValidationContext,
    _format_validation_anchor_id,
    validate_operation,
    validate_operations,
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


def _seg(
    seg_id: str,
    start: int,
    end: int,
    pres_start: int,
    word_ids: list[str],
) -> ProjectedSegment:
    length = end - start
    return ProjectedSegment(
        segment_instance_id=seg_id,
        lineage_root_id="seg_root",
        src_frames=FrameInterval(start_frame=start, end_frame=end),
        pres_frames=FrameInterval(start_frame=pres_start, end_frame=pres_start + length),
        output_frames=length,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=word_ids,
    )


def _base_state(
    *,
    transcript_versions: list[TranscriptVersion] | None = None,
    active_transcript_version: int = 1,
    segments: list[ProjectedSegment] | None = None,
    captions: list[CaptionItem] | None = None,
    has_audio: bool = True,
    duration_frames: int = 200,
    audit_events: dict[str, AuditEvent] | None = None,
    branch_event_ids: list[str] | None = None,
    cursor: int = -1,
) -> TimelineState:
    tvs = transcript_versions or [
        TranscriptVersion(
            version=1,
            parent_version=None,
            stt_provider="mock",
            words=[
                _word("w1", "hello", 10, 30),
                _word("w2", "um", 30, 50),
                _word("w3", "world", 60, 90),
            ],
        )
    ]
    segs = (
        segments
        if segments is not None
        else [
            _seg("seg_1", 0, 100, 0, ["w1", "w2", "w3"]),
            _seg("seg_2", 100, 200, 100, []),
        ]
    )
    events = audit_events or {}
    eids = branch_event_ids or []
    return TimelineState(
        project_id="proj_m3b",
        time_policy="current",
        source=SourceMedia(
            media_id="med_1",
            sha256=DUMMY_HASH,
            width=1920,
            height=1080,
            fps=PositiveRational(num=30, den=1),
            duration_frames=duration_frames,
            duration_samples=320_000 if has_audio else 0,
            has_audio=has_audio,
            was_vfr=False,
        ),
        transcript_versions=tvs,
        active_transcript_version=active_transcript_version,
        history=HistoryStore(
            audit_events=events,
            branches={"br_main": BranchRecord(branch_id="br_main", event_ids=eids, cursor=cursor)},
            active_branch_id="br_main",
        ),
        projection=TimelineProjection(
            duration_frames=sum(s.output_frames for s in segs),
            duration_samples=0,
            segments=segs,
            captions=captions or [],
        ),
        timeline_hash=DUMMY_HASH,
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


# ---------------------------------------------------------------------------
# 1. Range / Structural Timeline Operations (CUT, KEEP, REORDER, DUPLICATE, SPEED)
# ---------------------------------------------------------------------------
def test_cut_range_valid_missing_silence_out_of_bounds_and_empty_timeline() -> None:
    st = _base_state()
    ctx = ValidationContext(silence_intervals=(FrameInterval(start_frame=0, end_frame=10),))

    # Valid with snap_to_silence=True and valid context
    op_ok = _op(
        "op_cut_1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 20}}
            ],
            "snap_to_silence": True,
        },
    )
    assert validate_operation(op_ok, st, context=ctx).valid is True

    # Missing silence evidence when snap_to_silence=True -> IMPOSSIBLE_OPERATION
    res_no_ctx = validate_operation(op_ok, st)
    assert res_no_ctx.valid is False
    assert res_no_ctx.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION

    # Out-of-bounds silence evidence -> INVALID_TIME_RANGE
    bad_ctx = ValidationContext(silence_intervals=(FrameInterval(start_frame=190, end_frame=250),))
    res_bad_sil = validate_operation(op_ok, st, context=bad_ctx)
    assert res_bad_sil.valid is False
    assert res_bad_sil.errors[0].code == ErrorCode.INVALID_TIME_RANGE

    # Slice within global source media [0, 200) but OUTSIDE seg_1 [0, 100) -> INVALID_TIME_RANGE
    op_outside_seg = _op(
        "op_cut_2",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_1",
                    "src_frames": {"start_frame": 110, "end_frame": 150},
                }
            ],
            "snap_to_silence": False,
        },
    )
    res_outside = validate_operation(op_outside_seg, st)
    assert res_outside.valid is False
    assert res_outside.errors[0].code == ErrorCode.INVALID_TIME_RANGE

    # Cutting all frames -> EMPTY_TIMELINE_REJECTED
    op_empty = _op(
        "op_cut_all",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_1",
                    "src_frames": {"start_frame": 0, "end_frame": 100},
                },
                {
                    "segment_instance_id": "seg_2",
                    "src_frames": {"start_frame": 100, "end_frame": 200},
                },
            ],
            "snap_to_silence": False,
        },
    )
    res_empty = validate_operation(op_empty, st)
    assert res_empty.valid is False
    assert res_empty.errors[0].code == ErrorCode.EMPTY_TIMELINE_REJECTED


def test_keep_only_reorder_duplicate_and_set_speed_including_multi_occurrence() -> None:
    # Same source range [0, 100) appearing in two duplicated projected occurrences
    st = _base_state(
        segments=[
            _seg("seg_a", 0, 100, 0, ["w1"]),
            _seg("seg_b", 0, 100, 100, ["w1"]),
        ]
    )

    op_keep = _op(
        "op_keep",
        OpType.KEEP_ONLY_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_b", "src_frames": {"start_frame": 10, "end_frame": 40}}
            ]
        },
    )
    assert validate_operation(op_keep, st).valid is True

    op_reorder_ok = _op(
        "op_reord_ok",
        OpType.REORDER_SEGMENTS,
        {
            "move_slices": [
                {"segment_instance_id": "seg_b", "src_frames": {"start_frame": 0, "end_frame": 100}}
            ],
            "insert_before_instance_id": "seg_a",
        },
    )
    assert validate_operation(op_reorder_ok, st).valid is True

    # Overlapping move_slices in same segment -> OVERLAPPING_REORDER_TARGET
    op_reorder_ov = _op(
        "op_reord_ov",
        OpType.REORDER_SEGMENTS,
        {
            "move_slices": [
                {"segment_instance_id": "seg_a", "src_frames": {"start_frame": 0, "end_frame": 60}},
                {
                    "segment_instance_id": "seg_a",
                    "src_frames": {"start_frame": 40, "end_frame": 80},
                },
            ]
        },
    )
    res_ov = validate_operation(op_reorder_ov, st)
    assert res_ov.valid is False
    assert res_ov.errors[0].code == ErrorCode.OVERLAPPING_REORDER_TARGET

    # Duplicate valid & missing insert_before_instance_id
    op_dup_ok = _op(
        "op_dup_ok",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": "seg_a", "src_frames": {"start_frame": 0, "end_frame": 50}}
            ],
            "insert_before_instance_id": "seg_b",
        },
    )
    assert validate_operation(op_dup_ok, st).valid is True

    op_dup_bad = _op(
        "op_dup_bad",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": "seg_a", "src_frames": {"start_frame": 0, "end_frame": 50}}
            ],
            "insert_before_instance_id": "seg_missing",
        },
    )
    res_dup_bad = validate_operation(op_dup_bad, st)
    assert res_dup_bad.valid is False
    assert res_dup_bad.errors[0].code == ErrorCode.SEGMENT_INSTANCE_NOT_FOUND

    # SET_SPEED valid
    op_spd = _op(
        "op_spd",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_a", "src_frames": {"start_frame": 0, "end_frame": 50}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    assert validate_operation(op_spd, st).valid is True


# ---------------------------------------------------------------------------
# 2. Word-Anchored Audio Effects (MUTE_WORDS, BLEEP_WORDS) & Lineage Integration
# ---------------------------------------------------------------------------
def test_mute_and_bleep_words_audio_stream_and_lineage_cases() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _word("w_split", "cannot", 0, 20),
            _word("w_del_split", "filler", 20, 40),
            _word("w_partial_split", "badsplit", 40, 60),
            _word("w_remerge", "remerge", 60, 80),
            _word("w_cut", "hidden", 120, 140),
        ],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[
            _word("w_sp1", "can", 0, 10),
            _word("w_sp2", "not", 10, 20),
            _word("w_ds1", "fil", 20, 30),
            _word("w_ds2", "ler", 30, 40),
            _word("w_ps1", "bad", 40, 50),
            _word("w_ps2", "split", 50, 60),
            _word("w_rm1", "re", 60, 70),
            _word("w_rm2", "merge", 70, 80),
            _word("w_cut", "hidden", 120, 140),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="SPLIT", source_word_ids=["w_split"], target_word_ids=["w_sp1", "w_sp2"]
            ),
            WordCorrectionEntry(
                kind="SPLIT", source_word_ids=["w_del_split"], target_word_ids=["w_ds1", "w_ds2"]
            ),
            WordCorrectionEntry(
                kind="SPLIT",
                source_word_ids=["w_partial_split"],
                target_word_ids=["w_ps1", "w_ps2"],
            ),
            WordCorrectionEntry(
                kind="SPLIT", source_word_ids=["w_remerge"], target_word_ids=["w_rm1", "w_rm2"]
            ),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_cut"], target_word_ids=["w_cut"]
            ),
        ],
    )
    tv3 = TranscriptVersion(
        version=3,
        parent_version=2,
        stt_provider="mock",
        words=[
            _word("w_sp1", "can", 0, 10),
            _word("w_sp2", "not", 10, 20),
            _word("w_ps2", "split", 50, 60),
            _word("w_remerged", "remerge", 60, 80),
            _word("w_cut", "hidden", 120, 140),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_sp1"], target_word_ids=["w_sp1"]
            ),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_sp2"], target_word_ids=["w_sp2"]
            ),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_ds1"], target_word_ids=[]),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_ds2"], target_word_ids=[]),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_ps1"], target_word_ids=[]),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_ps2"], target_word_ids=["w_ps2"]
            ),
            WordCorrectionEntry(
                kind="MERGED",
                source_word_ids=["w_rm1", "w_rm2"],
                target_word_ids=["w_remerged"],
            ),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_cut"], target_word_ids=["w_cut"]
            ),
        ],
    )
    st = _base_state(
        transcript_versions=[tv1, tv2, tv3],
        active_transcript_version=3,
        segments=[_seg("seg_1", 0, 100, 0, ["w_sp1", "w_sp2", "w_ps2", "w_remerged"])],
    )

    def _mute(op_id: str, wid: str, tv: int = 1) -> OperationRecord:
        return _op(
            op_id,
            OpType.MUTE_WORDS,
            {
                "effect_id": f"fx_{op_id}",
                "word_ids": [wid],
                "transcript_version": tv,
                "fallback_src_frames": {"start_frame": 0, "end_frame": 50},
            },
        )

    # Split with surviving descendants -> valid
    assert validate_operation(_mute("m_split", "w_split"), st).valid is True
    # Split followed by genuine merge -> valid
    assert validate_operation(_mute("m_remerge", "w_remerge"), st).valid is True
    # Split with all descendants deleted -> IMPOSSIBLE_OPERATION (no silent fallback)
    res_all_del = validate_operation(_mute("m_all_del", "w_del_split"), st)
    assert res_all_del.valid is False
    assert res_all_del.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
    # Split followed by partial delete -> INVALID_TRANSCRIPT_CORRECTION (via M3A)
    res_part_del = validate_operation(_mute("m_part_del", "w_partial_split"), st)
    assert res_part_del.valid is False
    assert res_part_del.errors[0].code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION
    # Hidden-by-cut anchor -> IMPOSSIBLE_OPERATION
    res_cut = validate_operation(_mute("m_cut", "w_cut"), st)
    assert res_cut.valid is False
    assert res_cut.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
    # Invalid transcript version -> NO_TRANSCRIPT_AVAILABLE
    res_bad_tv = validate_operation(_mute("m_tv", "w_split", tv=9), st)
    assert res_bad_tv.valid is False
    assert res_bad_tv.errors[0].code == ErrorCode.NO_TRANSCRIPT_AVAILABLE

    # BLEEP_WORDS on video without audio -> NO_AUDIO_STREAM
    st_no_audio = _base_state(has_audio=False)
    op_bleep = _op(
        "op_bleep",
        OpType.BLEEP_WORDS,
        {
            "effect_id": "fx_bleep",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "freq_hz": 1000,
        },
    )
    res_no_audio = validate_operation(op_bleep, st_no_audio)
    assert res_no_audio.valid is False
    assert res_no_audio.errors[0].code == ErrorCode.NO_AUDIO_STREAM


# ---------------------------------------------------------------------------
# 3. Caption Lifecycle (ADD_CAPTION, UPDATE_CAPTION, AUTO_CAPTION)
# ---------------------------------------------------------------------------
def test_caption_lifecycle_and_dependency_conflicts() -> None:
    add_cap_op = _op(
        "ev1:op_add_cap",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_1",
            "text": "Hello",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 10,
        },
    )
    non_cap_op = _op(
        "ev1:op_speed",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 50}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    ev1 = AuditEvent(
        event_id="ev1",
        parent_event_id=None,
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Add caption and speed",
        operations=[add_cap_op, non_cap_op],
    )
    cap_item = CaptionItem(
        caption_id="cap_1",
        text="Hello",
        anchor=ContentAnchor(
            anchor_id="anc_cap_1",
            transcript_version=1,
            word_ids=["w1"],
            original_word_outcomes={"w1": "PRESERVED"},
            original_word_lineage={"w1": ["w1"]},
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=30),
        ),
        min_duration_frames=10,
    )

    # Empty captions -> NO_CAPTION_EXISTS
    st_empty_cap = _base_state()
    op_upd_empty = _op(
        "op_upd_1",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_1", "depends_on_op_ids": ["ev1:op_add_cap"], "text": "Hi"},
    )
    res_no_cap = validate_operation(op_upd_empty, st_empty_cap)
    assert res_no_cap.valid is False
    assert any(e.code == ErrorCode.NO_CAPTION_EXISTS for e in res_no_cap.errors)

    # With existing caption & history
    st = _base_state(
        captions=[cap_item],
        audit_events={"ev1": ev1},
        branch_event_ids=["ev1"],
        cursor=0,
    )
    op_upd_ok = _op(
        "op_upd_ok",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_1", "depends_on_op_ids": ["ev1:op_add_cap"], "text": "Hi"},
    )
    assert validate_operation(op_upd_ok, st).valid is True

    # Missing caption_id when other captions exist -> CAPTION_NOT_FOUND
    op_upd_missing = _op(
        "op_upd_missing",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_other", "depends_on_op_ids": ["ev1:op_add_cap"], "text": "Hi"},
    )
    res_missing = validate_operation(op_upd_missing, st)
    assert res_missing.valid is False
    assert any(e.code == ErrorCode.CAPTION_NOT_FOUND for e in res_missing.errors)

    # Non-caption op in UpdateCaptionOp.depends_on_op_ids -> DEPENDENCY_CONFLICT
    op_upd_wrong_dep = _op(
        "op_upd_wrong_dep",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_1", "depends_on_op_ids": ["ev1:op_speed"], "text": "Hi"},
    )
    res_wrong = validate_operation(op_upd_wrong_dep, st)
    assert res_wrong.valid is False
    assert res_wrong.errors[0].code == ErrorCode.DEPENDENCY_CONFLICT

    # Range-based ADD_CAPTION (word_ids=[]) and AUTO_CAPTION valid
    op_add_range = _op(
        "op_add_range",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_2",
            "text": "Title",
            "word_ids": [],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 100, "end_frame": 150},
            "min_duration_frames": 10,
        },
    )
    assert validate_operation(op_add_range, st).valid is True

    op_auto = _op(
        "op_auto",
        OpType.AUTO_CAPTION,
        {"transcript_version": 1, "max_words_per_cue": 6, "min_duration_frames": 10},
    )
    assert validate_operation(op_auto, st).valid is True


# ---------------------------------------------------------------------------
# 4. External Evidence Ops (REMOVE_FILLERS, REMOVE_SILENCES, ADD_BGM_DUCKING)
# ---------------------------------------------------------------------------
def test_external_evidence_fillers_silences_and_bgm() -> None:
    st = _base_state()

    # REMOVE_FILLERS: valid, missing evidence, wrong version
    op_fill = _op("op_fill", OpType.REMOVE_FILLERS, {"word_ids": ["w2"], "transcript_version": 1})
    ctx_ok = ValidationContext(
        silence_intervals=(FrameInterval(start_frame=0, end_frame=10),),
        available_bgm_asset_ids=frozenset({"bgm_1"}),
        filler_word_ids_by_version={1: frozenset({"w2"})},
    )
    assert validate_operation(op_fill, st, context=ctx_ok).valid is True
    assert validate_operation(op_fill, st).errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
    ctx_wrong_ver = ValidationContext(filler_word_ids_by_version={2: frozenset({"w2"})})
    assert (
        validate_operation(op_fill, st, context=ctx_wrong_ver).errors[0].code
        == ErrorCode.IMPOSSIBLE_OPERATION
    )

    # REMOVE_SILENCES: valid & missing evidence
    op_sil = _op("op_sil", OpType.REMOVE_SILENCES, {"min_silence_frames": 5, "keep_pad_frames": 1})
    assert validate_operation(op_sil, st, context=ctx_ok).valid is True
    assert validate_operation(op_sil, st).errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION

    # ADD_BGM_DUCKING: valid, missing BGM asset, missing audio
    op_bgm = _op("op_bgm", OpType.ADD_BGM_DUCKING, {"track_id": "trk_1", "bgm_asset_id": "bgm_1"})
    assert validate_operation(op_bgm, st, context=ctx_ok).valid is True
    ctx_no_bgm = ValidationContext(available_bgm_asset_ids=frozenset({"bgm_other"}))
    assert (
        validate_operation(op_bgm, st, context=ctx_no_bgm).errors[0].code
        == ErrorCode.IMPOSSIBLE_OPERATION
    )
    assert (
        validate_operation(op_bgm, _base_state(has_audio=False), context=ctx_ok).errors[0].code
        == ErrorCode.NO_AUDIO_STREAM
    )


# ---------------------------------------------------------------------------
# 5. History Control (UNDO, REDO, COMPENSATE_EVENT, REVOKE_COMPENSATION)
# ---------------------------------------------------------------------------
def test_history_undo_redo_compensate_and_revoke_ancestry() -> None:
    op_e1 = _op(
        "e1:op_0",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 50}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    ev1 = AuditEvent(
        event_id="ev1",
        parent_event_id=None,
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Speed up",
        operations=[op_e1],
    )
    ev2 = AuditEvent(
        event_id="ev2",
        parent_event_id="ev1",
        branch_id="br_main",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Suppress ev1",
        compensation=CompensateEventRecord(
            compensation_id="comp_1",
            target_event_id="ev1",
            mode="SUPPRESS",
        ),
    )
    ev3 = AuditEvent(
        event_id="ev3",
        parent_event_id="ev2",
        branch_id="br_main",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke comp_1",
        revocation=RevokeCompensationRecord(
            compensation_id="rev_1",
            target_compensation_id="comp_1",
        ),
    )

    # Cursor at 1 (ev1, ev2 active; ev3 ahead for redo)
    st = _base_state(
        audit_events={"ev1": ev1, "ev2": ev2, "ev3": ev3},
        branch_event_ids=["ev1", "ev2", "ev3"],
        cursor=1,
    )

    assert validate_operation(_op("u_ok", OpType.UNDO, {"steps": 2}), st).valid is True
    assert (
        validate_operation(_op("u_bad", OpType.UNDO, {"steps": 3}), st).errors[0].code
        == ErrorCode.NOTHING_TO_UNDO
    )
    assert validate_operation(_op("r_ok", OpType.REDO, {"steps": 1}), st).valid is True
    assert (
        validate_operation(_op("r_bad", OpType.REDO, {"steps": 2}), st).errors[0].code
        == ErrorCode.NOTHING_TO_REDO
    )

    # ev1 is currently suppressed by comp_1 -> REINSTATE is valid, duplicate SUPPRESS fails
    op_reinst = _op(
        "c_reinst",
        OpType.COMPENSATE_EVENT,
        {"compensation_id": "comp_2", "target_event_id": "ev1", "mode": "REINSTATE"},
    )
    assert validate_operation(op_reinst, st).valid is True

    op_dup_sup = _op(
        "c_sup_dup",
        OpType.COMPENSATE_EVENT,
        {"compensation_id": "comp_3", "target_event_id": "ev1", "mode": "SUPPRESS"},
    )
    assert validate_operation(op_dup_sup, st).errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION

    # Targeting event ahead of cursor -> EVENT_NOT_FOUND
    op_future = _op(
        "c_future",
        OpType.COMPENSATE_EVENT,
        {"compensation_id": "comp_4", "target_event_id": "ev3", "mode": "SUPPRESS"},
    )
    assert validate_operation(op_future, st).errors[0].code == ErrorCode.EVENT_NOT_FOUND

    # Revoking active comp_1 -> valid; revoking missing comp -> COMPENSATION_NOT_FOUND
    op_rev_ok = _op(
        "rv_ok",
        OpType.REVOKE_COMPENSATION,
        {"compensation_id": "rev_new", "target_compensation_id": "comp_1"},
    )
    assert validate_operation(op_rev_ok, st).valid is True

    op_rev_missing = _op(
        "rv_miss",
        OpType.REVOKE_COMPENSATION,
        {"compensation_id": "rev_new2", "target_compensation_id": "comp_unknown"},
    )
    assert validate_operation(op_rev_missing, st).errors[0].code == ErrorCode.COMPENSATION_NOT_FOUND


# ---------------------------------------------------------------------------
# 6. Batch Dependencies, Cycles, Ordering, and Deep Non-Mutation
# ---------------------------------------------------------------------------
def test_batch_dependency_cycles_ordering_and_non_mutation() -> None:
    st = _base_state()
    before_state = canonical_json_text(st)

    op_a = _op(
        "op_a",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 20}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["op_b"],
    )
    op_b = _op(
        "op_b",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 20, "end_frame": 40}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["op_a"],
    )
    before_a = canonical_json_text(op_a)
    before_b = canonical_json_text(op_b)

    batch_cycle = validate_operations([op_a, op_b], st)
    assert batch_cycle.valid is False
    assert [r.op_id for r in batch_cycle.results] == ["op_a", "op_b"]
    assert any(e.code == ErrorCode.DEPENDENCY_CONFLICT for e in batch_cycle.batch_errors)
    assert all(not r.valid for r in batch_cycle.results)

    # Valid ordered batch: op_1 -> op_2
    op_1 = _op(
        "op_1",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_batch",
            "text": "First",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 10,
        },
    )
    op_2 = _op(
        "op_2",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_batch", "depends_on_op_ids": ["op_1"], "text": "Second"},
        depends_on=["op_1"],
    )
    batch_ok = validate_operations([op_1, op_2], st)
    assert batch_ok.valid is True
    assert [r.op_id for r in batch_ok.results] == ["op_1", "op_2"]

    # Non-mutation guarantee
    assert canonical_json_text(st) == before_state
    assert canonical_json_text(op_a) == before_a
    assert canonical_json_text(op_b) == before_b


def test_validation_context_rejects_invalid_types() -> None:
    with pytest.raises(TypeError):
        ValidationContext(
            filler_word_ids_by_version={True: frozenset({"w1"})}  # type: ignore[dict-item]
        )
    with pytest.raises(ValueError):
        ValidationContext(filler_word_ids_by_version={0: frozenset({"w1"})})


def test_batch_invalid_add_caption_cannot_satisfy_update_caption() -> None:
    st = _base_state()
    before_state = canonical_json_text(st)

    # Invalid ADD_CAPTION: references unknown word_id
    bad_add = _op(
        "op_bad_add",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_failed",
            "text": "Broken",
            "word_ids": ["w_nonexistent"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 10,
        },
    )
    upd = _op(
        "op_upd_after_bad_add",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_failed", "depends_on_op_ids": ["op_bad_add"], "text": "Updated"},
        depends_on=["op_bad_add"],
    )
    before_add = canonical_json_text(bad_add)
    before_upd = canonical_json_text(upd)

    batch = validate_operations([bad_add, upd], st)
    assert batch.valid is False
    assert [r.op_id for r in batch.results] == ["op_bad_add", "op_upd_after_bad_add"]
    assert batch.results[0].valid is False
    assert batch.results[1].valid is False
    upd_codes = {e.code for e in batch.results[1].errors}
    assert ErrorCode.DEPENDENCY_CONFLICT in upd_codes
    assert ErrorCode.NO_CAPTION_EXISTS in upd_codes

    assert canonical_json_text(st) == before_state
    assert canonical_json_text(bad_add) == before_add
    assert canonical_json_text(upd) == before_upd


def test_batch_failed_prerequisite_and_transitive_dependency_failure() -> None:
    st = _base_state()
    before_state = canonical_json_text(st)

    # 1. Invalid earlier op (missing segment) -> dependent op must fail with DEPENDENCY_CONFLICT
    bad_speed = _op(
        "op_bad_speed",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_missing",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    dep_after_bad = _op(
        "op_dep_after_bad",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 20}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["op_bad_speed"],
    )
    batch_1 = validate_operations([bad_speed, dep_after_bad], st)
    assert batch_1.valid is False
    assert batch_1.results[0].valid is False
    assert batch_1.results[1].valid is False
    assert any(e.code == ErrorCode.DEPENDENCY_CONFLICT for e in batch_1.results[1].errors)

    # 2. Op failing due to its own dependency error cannot satisfy a third op
    op_missing_dep = _op(
        "op_first",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 20}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["nonexistent_op"],
    )
    op_second = _op(
        "op_second",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 20, "end_frame": 40}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["op_first"],
    )
    op_third = _op(
        "op_third",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 40, "end_frame": 60}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["op_second"],
    )
    batch_chain = validate_operations([op_missing_dep, op_second, op_third], st)
    assert batch_chain.valid is False
    assert all(not r.valid for r in batch_chain.results)
    assert all(
        any(e.code == ErrorCode.DEPENDENCY_CONFLICT for e in r.errors) for r in batch_chain.results
    )

    # 3. Valid earlier op remains a valid prerequisite
    op_ok_1 = _op(
        "op_ok_1",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 20}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    op_ok_2 = _op(
        "op_ok_2",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 20, "end_frame": 40}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["op_ok_1"],
    )
    batch_ok = validate_operations([op_ok_1, op_ok_2], st)
    assert batch_ok.valid is True
    assert all(r.valid for r in batch_ok.results)
    assert canonical_json_text(st) == before_state


def test_compensation_and_revocation_shared_id_uniqueness() -> None:
    op_e1 = _op(
        "e1:op_0",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 50}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    ev1 = AuditEvent(
        event_id="ev1",
        parent_event_id=None,
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Speed up",
        operations=[op_e1],
    )
    ev2 = AuditEvent(
        event_id="ev2",
        parent_event_id="ev1",
        branch_id="br_main",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Suppress ev1",
        compensation=CompensateEventRecord(
            compensation_id="cid_comp_1",
            target_event_id="ev1",
            mode="SUPPRESS",
        ),
    )
    ev3 = AuditEvent(
        event_id="ev3",
        parent_event_id="ev2",
        branch_id="br_main",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke cid_comp_1",
        revocation=RevokeCompensationRecord(
            compensation_id="cid_rev_1",
            target_compensation_id="cid_comp_1",
        ),
    )
    ev4 = AuditEvent(
        event_id="ev4",
        parent_event_id="ev3",
        branch_id="br_main",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Suppress ev1 again",
        compensation=CompensateEventRecord(
            compensation_id="cid_comp_2",
            target_event_id="ev1",
            mode="SUPPRESS",
        ),
    )
    st = _base_state(
        audit_events={"ev1": ev1, "ev2": ev2, "ev3": ev3, "ev4": ev4},
        branch_event_ids=["ev1", "ev2", "ev3", "ev4"],
        cursor=3,
    )

    # Duplicate compensation ID -> DEPENDENCY_CONFLICT
    r_dup_comp = validate_operation(
        _op(
            "c_dup",
            OpType.COMPENSATE_EVENT,
            {"compensation_id": "cid_comp_1", "target_event_id": "ev1", "mode": "REINSTATE"},
        ),
        st,
    )
    assert r_dup_comp.valid is False
    assert any(e.code == ErrorCode.DEPENDENCY_CONFLICT for e in r_dup_comp.errors)

    # Duplicate revocation ID -> DEPENDENCY_CONFLICT
    r_dup_rev = validate_operation(
        _op(
            "rv_dup",
            OpType.REVOKE_COMPENSATION,
            {"compensation_id": "cid_rev_1", "target_compensation_id": "cid_comp_2"},
        ),
        st,
    )
    assert r_dup_rev.valid is False
    assert any(e.code == ErrorCode.DEPENDENCY_CONFLICT for e in r_dup_rev.errors)

    # Compensation ID colliding with existing revocation ID -> DEPENDENCY_CONFLICT
    r_cross_1 = validate_operation(
        _op(
            "c_cross",
            OpType.COMPENSATE_EVENT,
            {"compensation_id": "cid_rev_1", "target_event_id": "ev1", "mode": "REINSTATE"},
        ),
        st,
    )
    assert r_cross_1.valid is False
    assert any(e.code == ErrorCode.DEPENDENCY_CONFLICT for e in r_cross_1.errors)

    # Revocation ID colliding with existing compensation ID -> DEPENDENCY_CONFLICT
    r_cross_2 = validate_operation(
        _op(
            "rv_cross",
            OpType.REVOKE_COMPENSATION,
            {"compensation_id": "cid_comp_1", "target_compensation_id": "cid_comp_2"},
        ),
        st,
    )
    assert r_cross_2.valid is False
    assert any(e.code == ErrorCode.DEPENDENCY_CONFLICT for e in r_cross_2.errors)

    # Distinct IDs remain valid
    r_ok_comp = validate_operation(
        _op(
            "c_fresh",
            OpType.COMPENSATE_EVENT,
            {"compensation_id": "cid_comp_fresh", "target_event_id": "ev1", "mode": "REINSTATE"},
        ),
        st,
    )
    assert r_ok_comp.valid is True

    r_ok_rev = validate_operation(
        _op(
            "rv_fresh",
            OpType.REVOKE_COMPENSATION,
            {"compensation_id": "cid_rev_fresh", "target_compensation_id": "cid_comp_2"},
        ),
        st,
    )
    assert r_ok_rev.valid is True


def test_compensation_cascade_warn_reject_and_partial_suppression() -> None:
    op_a = _op(
        "e1:op_a",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 30}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    op_b = _op(
        "e1:op_b",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_a",
            "text": "Cap A",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 10,
        },
    )
    op_c = _op(
        "e1:op_c",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 30, "end_frame": 60}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    op_dep_z = _op(
        "e2:dep_z",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 60, "end_frame": 80}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["e1:op_a"],
    )
    op_dep_a = _op(
        "e2:dep_a",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_a", "depends_on_op_ids": ["e1:op_b"], "text": "Updated"},
    )
    ev1 = AuditEvent(
        event_id="ev1",
        parent_event_id=None,
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Base ops",
        operations=[op_a, op_b, op_c],
    )
    ev2 = AuditEvent(
        event_id="ev2",
        parent_event_id="ev1",
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Dependents",
        operations=[op_dep_z, op_dep_a],
    )
    cap_item = CaptionItem(
        caption_id="cap_a",
        text="Cap A",
        anchor=ContentAnchor(
            anchor_id="anc_cap_a",
            transcript_version=1,
            word_ids=["w1"],
            original_word_outcomes={"w1": "PRESERVED"},
            original_word_lineage={"w1": ["w1"]},
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=30),
        ),
        min_duration_frames=10,
    )
    st = _base_state(
        captions=[cap_item],
        audit_events={"ev1": ev1, "ev2": ev2},
        branch_event_ids=["ev1", "ev2"],
        cursor=1,
    )
    before_state = canonical_json_text(st)

    # 1. Partial suppression of op_c (no dependents) -> valid with NO warnings
    r_no_dep = validate_operation(
        _op(
            "c_no_dep",
            OpType.COMPENSATE_EVENT,
            {
                "compensation_id": "comp_c",
                "target_event_id": "ev1",
                "target_op_ids": ["e1:op_c"],
                "mode": "SUPPRESS",
                "cascade_policy": "WARN_AND_SKIP_DEPENDENTS",
            },
        ),
        st,
    )
    assert r_no_dep.valid is True
    assert r_no_dep.warnings == ()

    # 2. Partial suppression of op_a under WARN_AND_SKIP_DEPENDENTS -> valid + structured warning
    r_warn_a = validate_operation(
        _op(
            "c_warn_a",
            OpType.COMPENSATE_EVENT,
            {
                "compensation_id": "comp_a",
                "target_event_id": "ev1",
                "target_op_ids": ["e1:op_a"],
                "mode": "SUPPRESS",
                "cascade_policy": "WARN_AND_SKIP_DEPENDENTS",
            },
        ),
        st,
    )
    assert r_warn_a.valid is True
    assert len(r_warn_a.warnings) == 1
    w_a = r_warn_a.warnings[0]
    assert w_a.code == "DEPENDENT_OPERATIONS_SKIPPED"
    assert w_a.target_id == "ev1"
    assert w_a.details["target_event_id"] == "ev1"
    assert w_a.details["dependent_op_ids"] == ["e2:dep_z"]
    assert w_a.details["selected_op_ids"] == ["e1:op_a"]
    assert w_a.details["suppressed_op_ids"] == ["e1:op_a"]

    # 3. Multiple selected ops (op_a, op_b) -> sorted dependents [e2:dep_a, e2:dep_z]
    r_warn_multi = validate_operation(
        _op(
            "c_warn_multi",
            OpType.COMPENSATE_EVENT,
            {
                "compensation_id": "comp_ab",
                "target_event_id": "ev1",
                "target_op_ids": ["e1:op_b", "e1:op_a"],
                "mode": "SUPPRESS",
                "cascade_policy": "WARN_AND_SKIP_DEPENDENTS",
            },
        ),
        st,
    )
    assert r_warn_multi.valid is True
    assert r_warn_multi.warnings[0].details["dependent_op_ids"] == ["e2:dep_a", "e2:dep_z"]
    assert r_warn_multi.warnings[0].details["selected_op_ids"] == ["e1:op_a", "e1:op_b"]

    # 4. REJECT_IF_DEPENDENTS on op_b (caption-specific UPDATE_CAPTION dep) -> DEPENDENCY_CONFLICT
    r_rej_b = validate_operation(
        _op(
            "c_rej_b",
            OpType.COMPENSATE_EVENT,
            {
                "compensation_id": "comp_rej_b",
                "target_event_id": "ev1",
                "target_op_ids": ["e1:op_b"],
                "mode": "SUPPRESS",
                "cascade_policy": "REJECT_IF_DEPENDENTS",
            },
        ),
        st,
    )
    assert r_rej_b.valid is False
    assert r_rej_b.errors[0].code == ErrorCode.DEPENDENCY_CONFLICT
    assert r_rej_b.errors[0].details["target_event_id"] == "ev1"
    assert r_rej_b.errors[0].details["dependent_op_ids"] == ["e2:dep_a"]
    assert r_rej_b.errors[0].details["selected_op_ids"] == ["e1:op_b"]

    # 5. Partially suppressed selection (ev3 suppresses op_c; selecting [op_c, op_a] still allowed)
    ev3 = AuditEvent(
        event_id="ev3",
        parent_event_id="ev2",
        branch_id="br_main",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Suppress op_c",
        compensation=CompensateEventRecord(
            compensation_id="comp_sup_c",
            target_event_id="ev1",
            target_op_ids=["e1:op_c"],
            mode="SUPPRESS",
        ),
    )
    st_part = _base_state(
        captions=[cap_item],
        audit_events={"ev1": ev1, "ev2": ev2, "ev3": ev3},
        branch_event_ids=["ev1", "ev2", "ev3"],
        cursor=2,
    )
    r_part_sup = validate_operation(
        _op(
            "c_part_sup",
            OpType.COMPENSATE_EVENT,
            {
                "compensation_id": "comp_ca",
                "target_event_id": "ev1",
                "target_op_ids": ["e1:op_c", "e1:op_a"],
                "mode": "SUPPRESS",
                "cascade_policy": "WARN_AND_SKIP_DEPENDENTS",
            },
        ),
        st_part,
    )
    assert r_part_sup.valid is True
    assert r_part_sup.warnings[0].details["dependent_op_ids"] == ["e2:dep_z"]

    # Reinstating op_c (suppressed) -> valid; reinstating op_a (not suppressed) -> fails
    assert (
        validate_operation(
            _op(
                "c_reinst_c",
                OpType.COMPENSATE_EVENT,
                {
                    "compensation_id": "comp_reinst_c",
                    "target_event_id": "ev1",
                    "target_op_ids": ["e1:op_c"],
                    "mode": "REINSTATE",
                },
            ),
            st_part,
        ).valid
        is True
    )
    assert (
        validate_operation(
            _op(
                "c_reinst_a",
                OpType.COMPENSATE_EVENT,
                {
                    "compensation_id": "comp_reinst_a",
                    "target_event_id": "ev1",
                    "target_op_ids": ["e1:op_a"],
                    "mode": "REINSTATE",
                },
            ),
            st_part,
        )
        .errors[0]
        .code
        == ErrorCode.IMPOSSIBLE_OPERATION
    )
    assert canonical_json_text(st) == before_state


def test_batch_compensation_dependency_scanning_rules() -> None:
    op_hist_speed = _op(
        "e1:speed",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 30}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    op_hist_cap = _op(
        "e1:cap",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_hist",
            "text": "Original",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 10,
        },
    )
    ev1 = AuditEvent(
        event_id="ev1",
        parent_event_id=None,
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Historical ops",
        operations=[op_hist_speed, op_hist_cap],
    )
    cap_item = CaptionItem(
        caption_id="cap_hist",
        text="Original",
        anchor=ContentAnchor(
            anchor_id="anc_hist",
            transcript_version=1,
            word_ids=["w1"],
            original_word_outcomes={"w1": "PRESERVED"},
            original_word_lineage={"w1": ["w1"]},
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=30),
        ),
        min_duration_frames=10,
    )
    st = _base_state(
        captions=[cap_item],
        audit_events={"ev1": ev1},
        branch_event_ids=["ev1"],
        cursor=0,
    )
    before_state = canonical_json_text(st)

    # 1. Valid earlier batch op depending on e1:speed -> REJECT_IF_DEPENDENTS rejects
    b_dep_ok = _op(
        "b_dep_ok",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 30, "end_frame": 50}}
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["e1:speed"],
    )
    comp_rej = _op(
        "b_comp_rej",
        OpType.COMPENSATE_EVENT,
        {
            "compensation_id": "comp_b1",
            "target_event_id": "ev1",
            "target_op_ids": ["e1:speed"],
            "mode": "SUPPRESS",
            "cascade_policy": "REJECT_IF_DEPENDENTS",
        },
    )
    res_1 = validate_operations([b_dep_ok, comp_rej], st)
    assert res_1.valid is False
    assert res_1.results[0].valid is True
    assert res_1.results[1].valid is False
    assert res_1.results[1].errors[0].code == ErrorCode.DEPENDENCY_CONFLICT
    assert res_1.results[1].errors[0].details["dependent_op_ids"] == ["b_dep_ok"]

    # 2. Invalid earlier batch op depending on e1:speed -> must NOT trigger false rejection
    b_dep_bad = _op(
        "b_dep_bad",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_missing",
                    "src_frames": {"start_frame": 0, "end_frame": 20},
                }
            ],
            "speed": {"num": 2, "den": 1},
        },
        depends_on=["e1:speed"],
    )
    res_2 = validate_operations([b_dep_bad, comp_rej], st)
    assert res_2.results[0].valid is False
    assert res_2.results[1].valid is True

    # 3. Future batch op depending on e1:speed -> must NOT reject earlier compensation
    res_3 = validate_operations([comp_rej, b_dep_ok], st)
    assert res_3.results[0].valid is True
    assert res_3.results[1].valid is True

    # 4. Valid earlier caption update depending on e1:cap -> detected by WARN & REJECT
    b_cap_upd = _op(
        "b_cap_upd",
        OpType.UPDATE_CAPTION,
        {"caption_id": "cap_hist", "depends_on_op_ids": ["e1:cap"], "text": "Changed"},
    )
    comp_cap_warn = _op(
        "b_comp_cap_warn",
        OpType.COMPENSATE_EVENT,
        {
            "compensation_id": "comp_b_cap",
            "target_event_id": "ev1",
            "target_op_ids": ["e1:cap"],
            "mode": "SUPPRESS",
            "cascade_policy": "WARN_AND_SKIP_DEPENDENTS",
        },
    )
    res_4 = validate_operations([b_cap_upd, comp_cap_warn], st)
    assert res_4.valid is True
    assert len(res_4.results[1].warnings) == 1
    assert res_4.results[1].warnings[0].code == "DEPENDENT_OPERATIONS_SKIPPED"
    assert res_4.results[1].warnings[0].details["dependent_op_ids"] == ["b_cap_upd"]

    # 5. Valid earlier unrelated batch op -> must NOT cause rejection or warning
    b_unrelated = _op(
        "b_unrelated",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 50, "end_frame": 70}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    res_5 = validate_operations([b_unrelated, comp_rej], st)
    assert res_5.valid is True
    assert res_5.results[1].warnings == ()
    assert canonical_json_text(st) == before_state


def test_audit_c_remove_silences_validation_is_segmentation_independent() -> None:
    # Full silence [20, 40) (len 20 >= min 15), keep_pad=2 -> global cut [22, 38).
    # Splitting footage inside silence at frame 30 produces two 10-frame overlaps (< 15),
    # yet validation must still evaluate the full silence interval identically.
    tv_60 = [
        TranscriptVersion(
            version=1,
            parent_version=None,
            stt_provider="mock",
            words=[_word("w1", "hello", 5, 20), _word("w2", "world", 40, 55)],
        )
    ]
    ctx = ValidationContext(silence_intervals=(FrameInterval(start_frame=20, end_frame=40),))
    op_sil = _op(
        "op_sil_split",
        OpType.REMOVE_SILENCES,
        {"min_silence_frames": 15, "keep_pad_frames": 2},
    )

    st_split = _base_state(
        transcript_versions=tv_60,
        segments=[
            _seg("s_left", 0, 30, 0, ["w1"]),
            _seg("s_right", 30, 60, 30, ["w2"]),
        ],
        duration_frames=60,
    )
    assert validate_operation(op_sil, st_split, context=ctx).valid is True

    # Entire timeline [22, 38) covered by cut [22, 38) -> EMPTY_TIMELINE_REJECTED even if split
    st_all_sil_split = _base_state(
        transcript_versions=tv_60,
        segments=[
            _seg("s_l", 22, 30, 0, []),
            _seg("s_r", 30, 38, 8, []),
        ],
        duration_frames=60,
    )
    res_empty = validate_operation(op_sil, st_all_sil_split, context=ctx)
    assert res_empty.valid is False
    assert res_empty.errors[0].code == ErrorCode.EMPTY_TIMELINE_REJECTED


def test_r7_max_length_op_id_validation_anchor_stays_bounded() -> None:
    st = _base_state()
    max_op_id = "o" * 128
    max_op_id_alt = ("o" * 127) + "p"
    ctx = ValidationContext(filler_word_ids_by_version={1: frozenset({"w2"})})

    # Helper invariants: ordinary-length preserved, 128-char bounded, deterministic, distinct
    assert _format_validation_anchor_id("op_1") == "val_op_1"
    id_a1 = _format_validation_anchor_id(max_op_id)
    id_a2 = _format_validation_anchor_id(max_op_id)
    id_b = _format_validation_anchor_id(max_op_id_alt)
    assert len(id_a1) <= 128 and len(id_b) <= 128
    assert validate_id(id_a1) == id_a1
    assert validate_id(id_b) == id_b
    assert id_a1 == id_a2
    assert id_a1 != id_b

    op_rf = _op(max_op_id, OpType.REMOVE_FILLERS, {"word_ids": ["w2"], "transcript_version": 1})
    op_rf_alt = _op(
        max_op_id_alt, OpType.REMOVE_FILLERS, {"word_ids": ["w2"], "transcript_version": 1}
    )
    assert validate_operation(op_rf, st, context=ctx).valid is True
    assert validate_operation(op_rf_alt, st, context=ctx).valid is True

    op_mute = _op(
        "m" * 128,
        OpType.MUTE_WORDS,
        {
            "effect_id": "fx_long_op",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
        },
    )
    assert validate_operation(op_mute, st).valid is True


def test_r7_validation_predicts_specific_instance_multi_fragment_split() -> None:
    cap_span = CaptionItem(
        caption_id="cap_span",
        text="hello world",
        anchor=ContentAnchor(
            anchor_id="anc_cap_span",
            transcript_version=1,
            word_ids=["w1", "w3"],
            original_word_outcomes={"w1": "PRESERVED", "w3": "PRESERVED"},
            original_word_lineage={"w1": ["w1"], "w3": ["w3"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_1",
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=90),
            status="BOUND",
        ),
        min_duration_frames=5,
    )
    st = _base_state(captions=[cap_span])

    # Cutting [30, 60) bisects cap_span across seg_1.p0 and seg_1.p1 -> rejected at validation
    op_cut = _op(
        "op_cut_bisect",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 30, "end_frame": 60}}
            ],
            "snap_to_silence": False,
        },
    )
    res_cut = validate_operation(op_cut, st)
    assert res_cut.valid is False
    assert res_cut.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
    assert res_cut.errors[0].details["reason"] == (
        "specific_instance_anchor_split_across_multiple_fragments"
    )
    assert res_cut.errors[0].details["matching_fragment_ids"] == ["seg_1.p0", "seg_1.p1"]

    # Partial reorder moving [60, 100) also bisects cap_span -> rejected at validation
    op_reord = _op(
        "op_reord_bisect",
        OpType.REORDER_SEGMENTS,
        {
            "move_slices": [
                {
                    "segment_instance_id": "seg_1",
                    "src_frames": {"start_frame": 60, "end_frame": 100},
                }
            ],
            "insert_before_instance_id": "seg_2",
        },
    )
    res_reord = validate_operation(op_reord, st)
    assert res_reord.valid is False
    assert res_reord.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
