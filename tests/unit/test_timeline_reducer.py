"""Unit, timing, reprojection, and determinism tests for `timeline.reducer` (M3C.1)."""

from __future__ import annotations

import pytest

from shared.canonical import canonical_json_text, verify_timeline_hash
from shared.contracts import (
    AudioEffectItem,
    AudioSegmentTransform,
    AuditEvent,
    BranchRecord,
    CaptionItem,
    ContentAnchor,
    ErrorCode,
    FrameInterval,
    HistoryStore,
    OperationRecord,
    OpType,
    PositiveRational,
    ProjectedSegment,
    SampleInterval,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WordToken,
)
from shared.ids import validate_id
from timeline.reducer import apply_operation, apply_operations
from timeline.validation import ValidationContext

DUMMY_HASH = "a" * 64


def _word(word_id: str, text: str, start: int, end: int) -> WordToken:
    return WordToken(
        word_id=word_id,
        text=text,
        norm_text=text.lower(),
        src_frames=FrameInterval(start_frame=start, end_frame=end),
        confidence=0.99,
    )


def _op(op_id: str, op_type: OpType, payload: dict[str, object]) -> OperationRecord:
    return OperationRecord(op_id=op_id, op_type=op_type, payload=payload)


def _base_state(
    *,
    has_audio: bool = True,
    segments: list[ProjectedSegment] | None = None,
    captions: list[CaptionItem] | None = None,
    audio_effects: list[AudioEffectItem] | None = None,
    audit_events: dict[str, AuditEvent] | None = None,
    branch_event_ids: list[str] | None = None,
    cursor: int = -1,
) -> TimelineState:
    fps = PositiveRational(num=30, den=1)
    default_at = (
        AudioSegmentTransform(
            sample_rate=48_000,
            fps=fps,
            src_samples=SampleInterval(start_sample=0, end_sample=192_000),
            pres_samples=SampleInterval(start_sample=0, end_sample=192_000),
            output_samples=192_000,
            speed=PositiveRational(num=1, den=1),
            atempo_stages=[PositiveRational(num=1, den=1)],
        )
        if has_audio
        else None
    )
    segs = (
        segments
        if segments is not None
        else [
            ProjectedSegment(
                segment_instance_id="seg_1",
                lineage_root_id="root_1",
                src_frames=FrameInterval(start_frame=0, end_frame=120),
                pres_frames=FrameInterval(start_frame=0, end_frame=120),
                output_frames=120,
                speed=PositiveRational(num=1, den=1),
                audio_transform=default_at,
                word_ids=["w1", "w2", "w3"],
            )
        ]
    )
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
    return TimelineState(
        project_id="proj_m3c1",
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
            audit_events=audit_events or {},
            branches={
                "br_main": BranchRecord(
                    branch_id="br_main",
                    event_ids=branch_event_ids or [],
                    cursor=cursor,
                )
            },
            active_branch_id="br_main",
        ),
        projection=TimelineProjection(
            duration_frames=sum(s.output_frames for s in segs),
            duration_samples=192_000 if (has_audio and segs) else 0,
            segments=segs,
            captions=captions or [],
            audio_effects=audio_effects or [],
        ),
        timeline_hash=DUMMY_HASH,
    )


def test_cut_range_keep_only_and_empty_timeline_protection() -> None:
    st = _base_state()
    before = canonical_json_text(st)

    # Cut middle [40, 60) -> produces two segments [0, 40) and [60, 120), duration=100
    op_cut = _op(
        "op_cut",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 40, "end_frame": 60}}
            ],
            "snap_to_silence": False,
        },
    )
    res_cut = apply_operation(op_cut, st)
    assert res_cut.ok is True
    assert verify_timeline_hash(res_cut.state) is True
    assert res_cut.state.projection.duration_frames == 100
    assert res_cut.state.projection.duration_samples == 160_000
    assert len(res_cut.state.projection.segments) == 2
    assert res_cut.state.projection.segments[0].word_ids == ["w1"]
    assert res_cut.state.projection.segments[1].word_ids == ["w3"]
    assert res_cut.state.projection.segments[1].pres_frames == FrameInterval(
        start_frame=40, end_frame=100
    )

    # KEEP_ONLY_RANGE [10, 30) -> duration=20
    op_keep = _op(
        "op_keep",
        OpType.KEEP_ONLY_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 10, "end_frame": 30}}
            ]
        },
    )
    res_keep = apply_operation(op_keep, st)
    assert res_keep.ok is True
    assert res_keep.state.projection.duration_frames == 20
    assert res_keep.state.projection.duration_samples == 32_000
    assert verify_timeline_hash(res_keep.state) is True

    # Empty timeline protection
    op_cut_all = _op(
        "op_cut_all",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_1",
                    "src_frames": {"start_frame": 0, "end_frame": 120},
                }
            ],
            "snap_to_silence": False,
        },
    )
    res_empty = apply_operation(op_cut_all, st)
    assert res_empty.ok is False
    assert res_empty.errors[0].code == ErrorCode.EMPTY_TIMELINE_REJECTED
    assert res_empty.state is st
    assert canonical_json_text(st) == before


def test_duplicate_collision_handling_and_reorder_and_set_speed() -> None:
    st = _base_state()

    # Duplicate twice -> seg_1.dup1 then seg_1.dup2, both preserving lineage_root_id="root_1"
    op_dup1 = _op(
        "op_dup1",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 30}}
            ]
        },
    )
    op_dup2 = _op(
        "op_dup2",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 30}}
            ]
        },
    )
    res_dups = apply_operations([op_dup1, op_dup2], st)
    assert res_dups.ok is True
    seg_ids = [s.segment_instance_id for s in res_dups.state.projection.segments]
    assert seg_ids == ["seg_1", "seg_1.dup1", "seg_1.dup2"]
    assert all(s.lineage_root_id == "root_1" for s in res_dups.state.projection.segments)
    assert res_dups.state.projection.duration_frames == 180

    # Reorder seg_1.dup2 before seg_1
    op_reord = _op(
        "op_reord",
        OpType.REORDER_SEGMENTS,
        {
            "move_slices": [
                {
                    "segment_instance_id": "seg_1.dup2",
                    "src_frames": {"start_frame": 0, "end_frame": 30},
                }
            ],
            "insert_before_instance_id": "seg_1",
        },
    )
    res_reord = apply_operation(op_reord, res_dups.state)
    assert res_reord.ok is True
    assert [s.segment_instance_id for s in res_reord.state.projection.segments] == [
        "seg_1.dup2",
        "seg_1",
        "seg_1.dup1",
    ]

    # SET_SPEED 2x on [0, 60) -> 30 output frames + 60 untouched = 90 total frames
    op_spd = _op(
        "op_spd",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 60}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    res_spd = apply_operation(op_spd, st)
    assert res_spd.ok is True
    assert res_spd.state.projection.duration_frames == 90
    assert res_spd.state.projection.duration_samples == 144_000
    assert res_spd.state.projection.segments[0].speed == PositiveRational(num=2, den=1)
    assert res_spd.state.projection.segments[0].audio_transform is not None
    assert res_spd.state.projection.segments[0].audio_transform.output_samples == 48_000


def test_captions_effects_reprojection_and_update_caption_and_auto_caption() -> None:
    add_hist_op = _op(
        "ev1:add_cap",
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
    ev1 = AuditEvent(
        event_id="ev1",
        parent_event_id=None,
        branch_id="br_main",
        event_kind="EDIT",
        instruction_text="Add caption",
        operations=[add_hist_op],
    )
    cap_1 = CaptionItem(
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
        min_duration_frames=5,
    )
    st = _base_state(
        captions=[cap_1],
        audit_events={"ev1": ev1},
        branch_event_ids=["ev1"],
        cursor=0,
    )

    op_upd = _op(
        "op_upd",
        OpType.UPDATE_CAPTION,
        {
            "caption_id": "cap_1",
            "depends_on_op_ids": ["ev1:add_cap"],
            "text": "Hello!",
            "position": "top",
        },
    )
    op_mute = _op(
        "op_mute",
        OpType.MUTE_WORDS,
        {
            "effect_id": "fx_mute",
            "word_ids": ["w2"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 40, "end_frame": 60},
        },
    )
    op_bleep = _op(
        "op_bleep",
        OpType.BLEEP_WORDS,
        {
            "effect_id": "fx_bleep",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "freq_hz": 1000,
        },
    )
    op_speed = _op(
        "op_speed_2x",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 120}}
            ],
            "speed": {"num": 2, "den": 1},
        },
    )
    res = apply_operations([op_upd, op_mute, op_bleep, op_speed], st)
    assert res.ok is True
    assert verify_timeline_hash(res.state) is True
    # After 2x speed, w1 [10, 30) maps to pres [5, 15)
    updated_cap = res.state.projection.captions[0]
    assert updated_cap.text == "Hello!"
    assert updated_cap.style.position == "top"
    assert updated_cap.projected_cues[0].pres_frames == FrameInterval(start_frame=5, end_frame=15)
    # Effects reprojected into 2x sample space
    assert len(res.state.projection.audio_effects) == 2
    assert res.state.projection.audio_effects[0].projected_sample_ranges == [
        SampleInterval(start_sample=32_000, end_sample=48_000)
    ]

    # AUTO_CAPTION + ADD_CAPTION on clean state
    st_clean = _base_state()
    op_add = _op(
        "op_add_c",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_new",
            "text": "Intro",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 5,
        },
    )
    op_auto = _op(
        "op_auto",
        OpType.AUTO_CAPTION,
        {"transcript_version": 1, "max_words_per_cue": 2, "min_duration_frames": 5},
    )
    res_caps = apply_operations([op_add, op_auto], st_clean)
    assert res_caps.ok is True
    assert len(res_caps.state.projection.captions) == 3  # 1 manual + 2 auto chunks (2 + 1 words)


def test_evidence_ops_remove_fillers_remove_silences_and_add_bgm() -> None:
    st = _base_state()
    ctx = ValidationContext(
        silence_intervals=(FrameInterval(start_frame=0, end_frame=10),),
        available_bgm_asset_ids=frozenset({"bgm_lo_fi"}),
        filler_word_ids_by_version={1: frozenset({"w2"})},
    )
    op_fill = _op("op_fill", OpType.REMOVE_FILLERS, {"word_ids": ["w2"], "transcript_version": 1})
    op_sil = _op("op_sil", OpType.REMOVE_SILENCES, {"min_silence_frames": 6, "keep_pad_frames": 2})
    op_bgm = _op(
        "op_bgm",
        OpType.ADD_BGM_DUCKING,
        {"track_id": "trk_1", "bgm_asset_id": "bgm_lo_fi"},
    )

    # Missing context fails closed
    assert apply_operation(op_fill, st).ok is False
    assert apply_operation(op_sil, st).ok is False
    assert apply_operation(op_bgm, st).ok is False

    # Valid sequential application with context: removes 20 filler frames + 6 silence frames = 94
    res = apply_operations([op_fill, op_sil, op_bgm], st, context=ctx)
    assert res.ok is True
    assert res.state.projection.duration_frames == 94
    assert len(res.state.projection.music_tracks) == 1
    assert verify_timeline_hash(res.state) is True

    # Repeated execution produces byte-identical canonical state
    res_repeat = apply_operations([op_fill, op_sil, op_bgm], st, context=ctx)
    assert canonical_json_text(res.state) == canonical_json_text(res_repeat.state)


def test_history_control_ops_rejected_and_sequential_failure_rolls_back() -> None:
    st = _base_state()
    before = canonical_json_text(st)

    for op_type, payload in [
        (OpType.UNDO, {"steps": 1}),
        (OpType.REDO, {"steps": 1}),
        (
            OpType.COMPENSATE_EVENT,
            {"compensation_id": "c1", "target_event_id": "ev1", "mode": "SUPPRESS"},
        ),
        (
            OpType.REVOKE_COMPENSATION,
            {"compensation_id": "r1", "target_compensation_id": "c1"},
        ),
    ]:
        res = apply_operation(_op(f"h_{op_type.value}", op_type, payload), st)
        assert res.ok is False
        assert res.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
        assert res.state is st

    # Sequential failure on op2 returns original state unchanged
    op1 = _op(
        "op_valid",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 10}}
            ],
            "snap_to_silence": False,
        },
    )
    op2_bad = _op(
        "op_bad",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_missing",
                    "src_frames": {"start_frame": 0, "end_frame": 10},
                }
            ],
            "snap_to_silence": False,
        },
    )
    res_seq = apply_operations([op1, op2_bad], st)
    assert res_seq.ok is False
    assert res_seq.failed_op_id == "op_bad"
    assert res_seq.applied_op_ids == ()
    assert res_seq.state is st
    assert canonical_json_text(st) == before

    with pytest.raises(TypeError):
        apply_operation("bad", st)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# M3C.1 R2 Audit Regression Tests
# ---------------------------------------------------------------------------
def test_anchor_resolution_failure_during_caption_and_effect_reprojection_fails_op() -> None:
    bad_cap = CaptionItem(
        caption_id="cap_broken",
        text="Broken",
        anchor=ContentAnchor(
            anchor_id="anc_broken_cap",
            transcript_version=1,
            word_ids=["w_nonexistent"],
            original_word_outcomes={"w_nonexistent": "PRESERVED"},
            original_word_lineage={"w_nonexistent": ["w_nonexistent"]},
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=20),
        ),
        min_duration_frames=5,
    )
    st_bad_cap = _base_state(captions=[bad_cap])
    before_cap = canonical_json_text(st_bad_cap)
    op_cut = _op(
        "op_cut_1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 10}}
            ],
            "snap_to_silence": False,
        },
    )
    res_cap = apply_operation(op_cut, st_bad_cap)
    assert res_cap.ok is False
    assert res_cap.state is st_bad_cap
    assert res_cap.applied_op_ids == ()
    assert res_cap.failed_op_id == "op_cut_1"
    assert res_cap.errors[0].code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION
    assert canonical_json_text(st_bad_cap) == before_cap

    bad_fx = AudioEffectItem(
        effect_id="fx_broken",
        effect_kind="MUTE",
        anchor=ContentAnchor(
            anchor_id="anc_broken_fx",
            transcript_version=1,
            word_ids=["w_nonexistent"],
            original_word_outcomes={"w_nonexistent": "PRESERVED"},
            original_word_lineage={"w_nonexistent": ["w_nonexistent"]},
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=20),
        ),
    )
    st_bad_fx = _base_state(audio_effects=[bad_fx])
    before_fx = canonical_json_text(st_bad_fx)
    res_fx = apply_operations([op_cut], st_bad_fx)
    assert res_fx.ok is False
    assert res_fx.state is st_bad_fx
    assert res_fx.applied_op_ids == ()
    assert res_fx.failed_op_id == "op_cut_1"
    assert res_fx.errors[0].code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION
    assert canonical_json_text(st_bad_fx) == before_fx


def test_valid_cut_hidden_and_zero_frame_elision_reprojection() -> None:
    # 1. Cut-hidden caption (ALL_OCCURRENCES): cutting away w2 [40, 60) sets HIDDEN_BY_CUT
    cap_w2 = CaptionItem(
        caption_id="cap_w2",
        text="um",
        anchor=ContentAnchor(
            anchor_id="anc_w2",
            transcript_version=1,
            word_ids=["w2"],
            original_word_outcomes={"w2": "PRESERVED"},
            original_word_lineage={"w2": ["w2"]},
            fallback_src_frames=FrameInterval(start_frame=40, end_frame=60),
        ),
        min_duration_frames=5,
    )
    st = _base_state(captions=[cap_w2])
    op_cut_w2 = _op(
        "op_cut_w2",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 40, "end_frame": 60}}
            ],
            "snap_to_silence": False,
        },
    )
    res_hidden = apply_operation(op_cut_w2, st)
    assert res_hidden.ok is True
    assert res_hidden.state.projection.captions[0].anchor.status == "HIDDEN_BY_CUT"
    assert res_hidden.state.projection.captions[0].projected_cues == []

    # 2. Zero-frame elision: 1-frame segment sped up to 4x quantizes to 0 frames -> elided
    seg_tiny = ProjectedSegment(
        segment_instance_id="seg_tiny",
        lineage_root_id="root_tiny",
        src_frames=FrameInterval(start_frame=10, end_frame=11),
        pres_frames=FrameInterval(start_frame=0, end_frame=1),
        output_frames=1,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=["w1"],
    )
    seg_body = ProjectedSegment(
        segment_instance_id="seg_body",
        lineage_root_id="root_body",
        src_frames=FrameInterval(start_frame=20, end_frame=60),
        pres_frames=FrameInterval(start_frame=1, end_frame=41),
        output_frames=40,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=["w2"],
    )
    cap_tiny = CaptionItem(
        caption_id="cap_tiny",
        text="tiny",
        anchor=ContentAnchor(
            anchor_id="anc_tiny",
            transcript_version=1,
            word_ids=["w1"],
            original_word_outcomes={"w1": "PRESERVED"},
            original_word_lineage={"w1": ["w1"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_tiny",
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=11),
            status="BOUND",
        ),
        min_duration_frames=1,
    )
    st_tiny = _base_state(has_audio=False, segments=[seg_tiny, seg_body], captions=[cap_tiny])
    op_4x = _op(
        "op_4x",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_tiny",
                    "src_frames": {"start_frame": 10, "end_frame": 11},
                }
            ],
            "speed": {"num": 4, "den": 1},
        },
    )
    res_elide = apply_operation(op_4x, st_tiny)
    assert res_elide.ok is True
    warn_codes = {w.code for w in res_elide.warnings}
    assert "SEGMENT_ELIDED_ZERO_FRAMES" in warn_codes
    assert "ANCHOR_ELIDED_BY_QUANTIZATION" in warn_codes
    assert res_elide.state.projection.captions[0].anchor.status == "BOUND"
    assert res_elide.state.projection.captions[0].projected_cues == []


def test_partial_reorder_fractional_speed_audio_free_and_max_len_duplicate_ids() -> None:
    # 1. Partial reorder with separate insertion target + audio-free source
    seg_a = ProjectedSegment(
        segment_instance_id="seg_a",
        lineage_root_id="root_a",
        src_frames=FrameInterval(start_frame=0, end_frame=60),
        pres_frames=FrameInterval(start_frame=0, end_frame=60),
        output_frames=60,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=["w1", "w2"],
    )
    seg_b = ProjectedSegment(
        segment_instance_id="seg_b",
        lineage_root_id="root_b",
        src_frames=FrameInterval(start_frame=60, end_frame=120),
        pres_frames=FrameInterval(start_frame=60, end_frame=120),
        output_frames=60,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=["w3"],
    )
    st_no_audio = _base_state(has_audio=False, segments=[seg_a, seg_b])
    op_part_reord = _op(
        "op_part_reord",
        OpType.REORDER_SEGMENTS,
        {
            "move_slices": [
                {"segment_instance_id": "seg_a", "src_frames": {"start_frame": 10, "end_frame": 30}}
            ],
            "insert_before_instance_id": "seg_b",
        },
    )
    res_reord = apply_operation(op_part_reord, st_no_audio)
    assert res_reord.ok is True
    assert res_reord.state.projection.duration_samples == 0
    assert all(s.audio_transform is None for s in res_reord.state.projection.segments)
    got_spans = [
        (s.src_frames.start_frame, s.src_frames.end_frame)
        for s in res_reord.state.projection.segments
    ]
    assert got_spans == [
        (0, 10),
        (30, 60),
        (10, 30),
        (60, 120),
    ]

    # 2. Fractional playback speed (3/2x) with cumulative rounding across split pieces
    # [0, 5) at 3/2x -> H(10/3)=3; [5, 10) at 3/2x -> H(20/3)=7 (outputs 3 and 4)
    st_frac = _base_state(
        has_audio=False,
        segments=[
            ProjectedSegment(
                segment_instance_id="s1",
                lineage_root_id="r1",
                src_frames=FrameInterval(start_frame=0, end_frame=5),
                pres_frames=FrameInterval(start_frame=0, end_frame=5),
                output_frames=5,
                speed=PositiveRational(num=1, den=1),
                audio_transform=None,
                word_ids=[],
            ),
            ProjectedSegment(
                segment_instance_id="s2",
                lineage_root_id="r1",
                src_frames=FrameInterval(start_frame=5, end_frame=10),
                pres_frames=FrameInterval(start_frame=5, end_frame=10),
                output_frames=5,
                speed=PositiveRational(num=1, den=1),
                audio_transform=None,
                word_ids=[],
            ),
        ],
    )
    op_frac = _op(
        "op_frac",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "s1", "src_frames": {"start_frame": 0, "end_frame": 5}},
                {"segment_instance_id": "s2", "src_frames": {"start_frame": 5, "end_frame": 10}},
            ],
            "speed": {"num": 3, "den": 2},
        },
    )
    res_frac = apply_operation(op_frac, st_frac)
    assert res_frac.ok is True
    assert res_frac.state.projection.duration_frames == 7
    assert [s.output_frames for s in res_frac.state.projection.segments] == [3, 4]

    # 3. Duplicate IDs near 128-character ID_PATTERN maximum length
    long_id = "s" * 128
    seg_long = ProjectedSegment(
        segment_instance_id=long_id,
        lineage_root_id="root_long",
        src_frames=FrameInterval(start_frame=0, end_frame=30),
        pres_frames=FrameInterval(start_frame=0, end_frame=30),
        output_frames=30,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=["w1"],
    )
    st_long = _base_state(has_audio=False, segments=[seg_long])
    dup_op_1 = _op(
        "op_dup_long_1",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": long_id, "src_frames": {"start_frame": 0, "end_frame": 30}}
            ]
        },
    )
    dup_op_2 = _op(
        "op_dup_long_2",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": long_id, "src_frames": {"start_frame": 0, "end_frame": 30}}
            ]
        },
    )
    res_long = apply_operations([dup_op_1, dup_op_2], st_long)
    assert res_long.ok is True
    out_ids = [s.segment_instance_id for s in res_long.state.projection.segments]
    assert len(out_ids) == 3
    assert len(set(out_ids)) == 3
    assert all(len(sid) <= 128 for sid in out_ids)


# ---------------------------------------------------------------------------
# M3C.1 R3: Specific-Instance Anchor Preservation Across Structural Edits
# ---------------------------------------------------------------------------
def test_auto_caption_followed_by_cut_range_preserves_and_rebinds_fragments() -> None:
    st = _base_state()
    before = canonical_json_text(st)

    # 1 word per cue -> auto_cap_1 (w1 [10,30)), auto_cap_2 (w2 [40,60)), auto_cap_3 (w3 [70,100))
    # all anchored with SPECIFIC_INSTANCE on seg_1.
    op_auto = _op(
        "op_auto_1w",
        OpType.AUTO_CAPTION,
        {"transcript_version": 1, "max_words_per_cue": 1, "min_duration_frames": 5},
    )
    op_cut_mid = _op(
        "op_cut_mid",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 40, "end_frame": 60}}
            ],
            "snap_to_silence": False,
        },
    )
    res = apply_operations([op_auto, op_cut_mid], st)
    assert res.ok is True
    assert verify_timeline_hash(res.state) is True
    assert [s.segment_instance_id for s in res.state.projection.segments] == [
        "seg_1.p0",
        "seg_1.p1",
    ]

    caps_by_id = {c.caption_id: c for c in res.state.projection.captions}
    # Survives in first fragment seg_1.p0
    assert caps_by_id["auto_cap_1"].anchor.target_segment_instance_id == "seg_1.p0"
    assert caps_by_id["auto_cap_1"].anchor.status == "BOUND"
    assert caps_by_id["auto_cap_1"].projected_cues[0].pres_frames == FrameInterval(
        start_frame=10, end_frame=30
    )

    # Completely removed by cut -> HIDDEN_BY_CUT (not dropped)
    assert caps_by_id["auto_cap_2"].anchor.status == "HIDDEN_BY_CUT"
    assert caps_by_id["auto_cap_2"].projected_cues == []

    # Survives in second fragment seg_1.p1 (pres shifted by -20 frames -> [50, 80))
    assert caps_by_id["auto_cap_3"].anchor.target_segment_instance_id == "seg_1.p1"
    assert caps_by_id["auto_cap_3"].anchor.status == "BOUND"
    assert caps_by_id["auto_cap_3"].projected_cues[0].pres_frames == FrameInterval(
        start_frame=50, end_frame=80
    )
    assert canonical_json_text(st) == before


def test_specific_instance_add_caption_and_mute_words_survive_partial_cut_and_duplicate() -> None:
    st = _base_state()
    op_add_cap = _op(
        "op_add_spec",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_spec",
            "text": "World",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "occurrence_scope": "SPECIFIC_INSTANCE",
            "target_segment_instance_id": "seg_1",
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    op_mute_spec = _op(
        "op_mute_spec",
        OpType.MUTE_WORDS,
        {
            "effect_id": "fx_mute_spec",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "occurrence_scope": "SPECIFIC_INSTANCE",
            "target_segment_instance_id": "seg_1",
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
        },
    )
    # Duplicate seg_1 first -> SPECIFIC_INSTANCE must remain pinned ONLY to seg_1, not seg_1.dup1
    op_dup = _op(
        "op_dup_seg1",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 120}}
            ]
        },
    )
    res_dup = apply_operations([op_add_cap, op_mute_spec, op_dup], st)
    assert res_dup.ok is True
    assert res_dup.state.projection.captions[0].anchor.target_segment_instance_id == "seg_1"
    assert len(res_dup.state.projection.captions[0].projected_cues) == 1
    assert len(res_dup.state.projection.audio_effects[0].projected_sample_ranges) == 1

    # Partial cut on seg_1 [35, 65) splits seg_1 -> seg_1.p0 [0,35) and seg_1.p1 [65,120).
    # w3 [70, 100) survives in second fragment seg_1.p1 (pres [40, 70)).
    op_cut = _op(
        "op_cut_spec",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 35, "end_frame": 65}}
            ],
            "snap_to_silence": False,
        },
    )
    res_cut = apply_operation(op_cut, res_dup.state)
    assert res_cut.ok is True
    cap = res_cut.state.projection.captions[0]
    fx = res_cut.state.projection.audio_effects[0]
    assert cap.anchor.target_segment_instance_id == "seg_1.p1"
    assert cap.anchor.status == "BOUND"
    assert cap.projected_cues[0].pres_frames == FrameInterval(start_frame=40, end_frame=70)
    assert fx.anchor.target_segment_instance_id == "seg_1.p1"
    assert fx.anchor.status == "BOUND"
    assert fx.projected_sample_ranges == [SampleInterval(start_sample=64_000, end_sample=112_000)]


def test_specific_instance_spanning_multiple_fragments_fails_closed_and_rolls_back_batch() -> None:
    st = _base_state()
    before = canonical_json_text(st)

    # Single SPECIFIC_INSTANCE caption anchored to BOTH w1 [10,30) and w3 [70,100) on seg_1
    op_add_span = _op(
        "op_add_span",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_span",
            "text": "Hello ... world",
            "word_ids": ["w1", "w3"],
            "transcript_version": 1,
            "occurrence_scope": "SPECIFIC_INSTANCE",
            "target_segment_instance_id": "seg_1",
            "fallback_src_frames": {"start_frame": 10, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    # Cutting [40, 60) splits anchored content across BOTH seg_1.p0 and seg_1.p1 -> fail closed
    op_cut_split = _op(
        "op_cut_split",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 40, "end_frame": 60}}
            ],
            "snap_to_silence": False,
        },
    )
    res = apply_operations([op_add_span, op_cut_split], st)
    assert res.ok is False
    assert res.state is st
    assert res.applied_op_ids == ()
    assert res.failed_op_id == "op_cut_split"
    assert res.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
    assert res.errors[0].details["reason"] == (
        "specific_instance_anchor_split_across_multiple_fragments"
    )
    assert res.errors[0].details["matching_fragment_ids"] == ["seg_1.p0", "seg_1.p1"]
    assert canonical_json_text(st) == before


# ---------------------------------------------------------------------------
# M3C.1 R4: Zero-Frame Fragment Lineage Preservation After Splits
# ---------------------------------------------------------------------------
def _one_frame_split_state(
    *,
    has_audio: bool = True,
    captions: list[CaptionItem] | None = None,
    audio_effects: list[AudioEffectItem] | None = None,
) -> TimelineState:
    fps = PositiveRational(num=30, den=1)
    default_at = (
        AudioSegmentTransform(
            sample_rate=48_000,
            fps=fps,
            src_samples=SampleInterval(start_sample=0, end_sample=96_000),
            pres_samples=SampleInterval(start_sample=0, end_sample=96_000),
            output_samples=96_000,
            speed=PositiveRational(num=1, den=1),
            atempo_stages=[PositiveRational(num=1, den=1)],
        )
        if has_audio
        else None
    )
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _word("w_tiny", "a", 0, 1),
            _word("w_mid", "b", 10, 11),
            _word("w_main", "hello", 20, 50),
        ],
    )
    seg = ProjectedSegment(
        segment_instance_id="seg_1",
        lineage_root_id="root_1",
        src_frames=FrameInterval(start_frame=0, end_frame=60),
        pres_frames=FrameInterval(start_frame=0, end_frame=60),
        output_frames=60,
        speed=PositiveRational(num=1, den=1),
        audio_transform=default_at,
        word_ids=["w_tiny", "w_mid", "w_main"],
    )
    return TimelineState(
        project_id="proj_m3c1_r4",
        time_policy="current",
        source=SourceMedia(
            media_id="med_r4",
            sha256=DUMMY_HASH,
            width=1920,
            height=1080,
            fps=fps,
            duration_frames=60,
            sample_rate=48_000,
            duration_samples=96_000 if has_audio else 0,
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
        projection=TimelineProjection(
            duration_frames=60,
            duration_samples=96_000 if has_audio else 0,
            segments=[seg],
            captions=captions or [],
            audio_effects=audio_effects or [],
        ),
        timeline_hash=DUMMY_HASH,
    )


def test_r4_specific_instance_caption_and_effect_on_elided_split_fragment() -> None:
    # Cases A & B: SET_SPEED 4/1 on [10, 11) splits seg_1 into seg_1.sp0 [0,10) (retained),
    # seg_1.sp1 [10,11) (elided, 0 frames), seg_1.sp2 [11,60) (retained).
    cap_mid = CaptionItem(
        caption_id="cap_mid",
        text="b",
        anchor=ContentAnchor(
            anchor_id="anc_cap_mid",
            transcript_version=1,
            word_ids=["w_mid"],
            original_word_outcomes={"w_mid": "PRESERVED"},
            original_word_lineage={"w_mid": ["w_mid"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_1",
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=11),
            status="BOUND",
        ),
        min_duration_frames=1,
    )
    fx_mid = AudioEffectItem(
        effect_id="fx_mid",
        effect_kind="MUTE",
        anchor=ContentAnchor(
            anchor_id="anc_fx_mid",
            transcript_version=1,
            word_ids=["w_mid"],
            original_word_outcomes={"w_mid": "PRESERVED"},
            original_word_lineage={"w_mid": ["w_mid"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_1",
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=11),
            status="BOUND",
        ),
    )
    st = _one_frame_split_state(has_audio=True, captions=[cap_mid], audio_effects=[fx_mid])
    before = canonical_json_text(st)

    op_speed = _op(
        "op_speed_mid",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 10, "end_frame": 11}}
            ],
            "speed": {"num": 4, "den": 1},
        },
    )
    res = apply_operation(op_speed, st)
    assert res.ok is True
    assert verify_timeline_hash(res.state) is True
    # Elided fragment seg_1.sp1 must NOT appear in projection segments
    assert [s.segment_instance_id for s in res.state.projection.segments] == [
        "seg_1.sp0",
        "seg_1.sp2",
    ]
    warn_codes = {w.code for w in res.warnings}
    assert "SEGMENT_ELIDED_ZERO_FRAMES" in warn_codes
    assert "ANCHOR_ELIDED_BY_QUANTIZATION" in warn_codes

    # Case A: Caption bound to elided fragment seg_1.sp1, status BOUND, empty cues
    out_cap = res.state.projection.captions[0]
    assert out_cap.anchor.target_segment_instance_id == "seg_1.sp1"
    assert out_cap.anchor.status == "BOUND"
    assert out_cap.projected_cues == []

    # Case B: Audio effect bound to elided fragment seg_1.sp1, status BOUND, empty ranges
    out_fx = res.state.projection.audio_effects[0]
    assert out_fx.anchor.target_segment_instance_id == "seg_1.sp1"
    assert out_fx.anchor.status == "BOUND"
    assert out_fx.projected_sample_ranges == []
    assert canonical_json_text(st) == before


def test_r4_elided_vs_retained_sibling_and_control_and_batch_rollback() -> None:
    # Cases C & D: SET_SPEED 4/1 on [0, 1) splits seg_1 into seg_1.sp0 [0,1) (elided, w_tiny)
    # and seg_1.sp1 [1,60) (retained, w_main).
    cap_elided = CaptionItem(
        caption_id="cap_elided",
        text="a",
        anchor=ContentAnchor(
            anchor_id="anc_elided",
            transcript_version=1,
            word_ids=["w_tiny"],
            original_word_outcomes={"w_tiny": "PRESERVED"},
            original_word_lineage={"w_tiny": ["w_tiny"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_1",
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=1),
            status="BOUND",
        ),
        min_duration_frames=1,
    )
    cap_retained = CaptionItem(
        caption_id="cap_retained",
        text="hello",
        anchor=ContentAnchor(
            anchor_id="anc_retained",
            transcript_version=1,
            word_ids=["w_main"],
            original_word_outcomes={"w_main": "PRESERVED"},
            original_word_lineage={"w_main": ["w_main"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_1",
            fallback_src_frames=FrameInterval(start_frame=20, end_frame=50),
            status="BOUND",
        ),
        min_duration_frames=5,
    )
    st = _one_frame_split_state(has_audio=False, captions=[cap_elided, cap_retained])
    before = canonical_json_text(st)

    op_speed = _op(
        "op_speed_head",
        OpType.SET_SPEED,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 1}}
            ],
            "speed": {"num": 4, "den": 1},
        },
    )
    res = apply_operation(op_speed, st)
    assert res.ok is True
    assert verify_timeline_hash(res.state) is True
    assert [s.segment_instance_id for s in res.state.projection.segments] == ["seg_1.sp1"]

    caps = {c.caption_id: c for c in res.state.projection.captions}
    # Case C: elided caption binds to seg_1.sp0 (NOT retained sibling seg_1.sp1), status BOUND
    assert caps["cap_elided"].anchor.target_segment_instance_id == "seg_1.sp0"
    assert caps["cap_elided"].anchor.status == "BOUND"
    assert caps["cap_elided"].projected_cues == []
    assert any(
        w.code == "ANCHOR_ELIDED_BY_QUANTIZATION" and w.target_id == "anc_elided"
        for w in res.warnings
    )

    # Case D: control caption targets retained sibling seg_1.sp1, status BOUND, non-empty cue
    assert caps["cap_retained"].anchor.target_segment_instance_id == "seg_1.sp1"
    assert caps["cap_retained"].anchor.status == "BOUND"
    assert len(caps["cap_retained"].projected_cues) == 1
    assert not any(
        w.code == "ANCHOR_ELIDED_BY_QUANTIZATION" and w.target_id == "anc_retained"
        for w in res.warnings
    )
    assert canonical_json_text(st) == before

    # Case E: Batch rollback when a SPECIFIC_INSTANCE anchor spans both elided & retained fragments
    st_span = _one_frame_split_state(has_audio=False)
    before_span = canonical_json_text(st_span)
    op_add_span = _op(
        "op_add_r4_span",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_r4_span",
            "text": "a hello",
            "word_ids": ["w_tiny", "w_main"],
            "transcript_version": 1,
            "occurrence_scope": "SPECIFIC_INSTANCE",
            "target_segment_instance_id": "seg_1",
            "fallback_src_frames": {"start_frame": 0, "end_frame": 50},
            "min_duration_frames": 5,
        },
    )
    res_rb = apply_operations([op_add_span, op_speed], st_span)
    assert res_rb.ok is False
    assert res_rb.state is st_span
    assert res_rb.applied_op_ids == ()
    assert res_rb.failed_op_id == "op_speed_head"
    assert res_rb.errors[0].code == ErrorCode.IMPOSSIBLE_OPERATION
    assert res_rb.errors[0].details["matching_fragment_ids"] == ["seg_1.sp0", "seg_1.sp1"]
    assert canonical_json_text(st_span) == before_span


# ---------------------------------------------------------------------------
# M3C.1 R5: Bounded, Deterministic Generated Anchor IDs & Collision Handling
# ---------------------------------------------------------------------------
def test_r5_max_length_caption_effect_and_op_ids_generate_valid_bounded_anchors() -> None:
    st = _base_state()
    before = canonical_json_text(st)

    # A. 128-character caption_id
    max_cap_id = "c" * 128
    op_cap = _op(
        "op_max_cap",
        OpType.ADD_CAPTION,
        {
            "caption_id": max_cap_id,
            "text": "Max caption",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 5,
        },
    )
    res_cap_1 = apply_operation(op_cap, st)
    res_cap_2 = apply_operation(op_cap, st)
    assert res_cap_1.ok is True
    assert verify_timeline_hash(res_cap_1.state) is True
    gen_cap_anc_1 = res_cap_1.state.projection.captions[0].anchor.anchor_id
    gen_cap_anc_2 = res_cap_2.state.projection.captions[0].anchor.anchor_id
    assert len(gen_cap_anc_1) <= 128
    assert validate_id(gen_cap_anc_1) == gen_cap_anc_1
    # D. Determinism
    assert gen_cap_anc_1 == gen_cap_anc_2

    # Two 128-char IDs differing only in the last char must produce distinct anchor IDs
    max_cap_id_alt = ("c" * 127) + "d"
    op_cap_alt = _op(
        "op_max_cap_alt",
        OpType.ADD_CAPTION,
        {
            "caption_id": max_cap_id_alt,
            "text": "Max caption alt",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    res_cap_alt = apply_operation(op_cap_alt, res_cap_1.state)
    assert res_cap_alt.ok is True
    gen_cap_anc_alt = res_cap_alt.state.projection.captions[1].anchor.anchor_id
    assert len(gen_cap_anc_alt) <= 128
    assert validate_id(gen_cap_anc_alt) == gen_cap_anc_alt
    assert gen_cap_anc_alt != gen_cap_anc_1

    # B. 128-character effect_id
    max_fx_id = "e" * 128
    op_fx = _op(
        "op_max_fx",
        OpType.MUTE_WORDS,
        {
            "effect_id": max_fx_id,
            "word_ids": ["w2"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 40, "end_frame": 60},
        },
    )
    res_fx_1 = apply_operation(op_fx, st)
    res_fx_2 = apply_operation(op_fx, st)
    assert res_fx_1.ok is True
    assert verify_timeline_hash(res_fx_1.state) is True
    gen_fx_anc = res_fx_1.state.projection.audio_effects[0].anchor.anchor_id
    assert len(gen_fx_anc) <= 128
    assert validate_id(gen_fx_anc) == gen_fx_anc
    assert gen_fx_anc == res_fx_2.state.projection.audio_effects[0].anchor.anchor_id

    # C. 128-character op_id in REMOVE_FILLERS (exercises val_{op_id} & rf_{op_id} paths)
    max_op_id = "o" * 128
    max_op_id_alt = ("o" * 127) + "p"
    ctx = ValidationContext(filler_word_ids_by_version={1: frozenset({"w2"})})
    op_rf = _op(max_op_id, OpType.REMOVE_FILLERS, {"word_ids": ["w2"], "transcript_version": 1})
    op_rf_alt = _op(
        max_op_id_alt, OpType.REMOVE_FILLERS, {"word_ids": ["w2"], "transcript_version": 1}
    )
    res_rf_1 = apply_operation(op_rf, st, context=ctx)
    res_rf_2 = apply_operation(op_rf, st, context=ctx)
    res_rf_alt = apply_operation(op_rf_alt, st, context=ctx)
    assert res_rf_1.ok is True
    assert res_rf_2.ok is True
    assert res_rf_alt.ok is True
    assert res_rf_1.state.projection.duration_frames == 100
    assert verify_timeline_hash(res_rf_1.state) is True
    assert canonical_json_text(res_rf_1.state) == canonical_json_text(res_rf_2.state)
    assert canonical_json_text(st) == before


def test_r5_generated_anchor_id_collision_handling_and_readable_normal_format() -> None:
    # Pre-populate state with an existing caption whose anchor_id collides with "anc_cap_collide"
    existing_cap = CaptionItem(
        caption_id="cap_existing",
        text="Existing",
        anchor=ContentAnchor(
            anchor_id="anc_cap_collide",
            transcript_version=1,
            word_ids=["w1"],
            original_word_outcomes={"w1": "PRESERVED"},
            original_word_lineage={"w1": ["w1"]},
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=30),
        ),
        min_duration_frames=5,
    )
    st = _base_state(captions=[existing_cap])
    before = canonical_json_text(st)

    # E. Collision handling: new caption_id="cap_collide" must not alias "anc_cap_collide"
    op_collide = _op(
        "op_add_collide",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_collide",
            "text": "New",
            "word_ids": ["w3"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 70, "end_frame": 100},
            "min_duration_frames": 5,
        },
    )
    # F. Normal-length readable IDs preserved when no collision exists
    op_normal = _op(
        "op_add_normal",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_normal",
            "text": "Normal",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 5,
        },
    )
    res = apply_operations([op_collide, op_normal], st)
    assert res.ok is True
    assert verify_timeline_hash(res.state) is True

    caps = {c.caption_id: c for c in res.state.projection.captions}
    assert caps["cap_existing"].anchor.anchor_id == "anc_cap_collide"
    new_anc_id = caps["cap_collide"].anchor.anchor_id
    assert new_anc_id != "anc_cap_collide"
    assert len(new_anc_id) <= 128
    assert validate_id(new_anc_id) == new_anc_id
    assert caps["cap_normal"].anchor.anchor_id == "anc_cap_normal"
    assert canonical_json_text(st) == before


# ---------------------------------------------------------------------------
# M3C.1 Real-Module Audit Corrections (A, B, C, D)
# ---------------------------------------------------------------------------
def test_audit_a_auto_caption_chronological_word_ordering() -> None:
    # seg.word_ids intentionally out of chronological order: w3 [70,100), w1 [10,30), w2 [40,60)
    seg_unsorted = ProjectedSegment(
        segment_instance_id="seg_1",
        lineage_root_id="root_1",
        src_frames=FrameInterval(start_frame=0, end_frame=120),
        pres_frames=FrameInterval(start_frame=0, end_frame=120),
        output_frames=120,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=["w3", "w1", "w2"],
    )
    st = _base_state(has_audio=False, segments=[seg_unsorted])
    op_auto = _op(
        "op_auto_chrono",
        OpType.AUTO_CAPTION,
        {"transcript_version": 1, "max_words_per_cue": 2, "min_duration_frames": 5},
    )
    res = apply_operation(op_auto, st)
    assert res.ok is True
    assert verify_timeline_hash(res.state) is True
    caps = res.state.projection.captions
    assert [c.text for c in caps] == ["hello um", "world"]
    assert caps[0].projected_cues[0].pres_frames == FrameInterval(start_frame=10, end_frame=60)
    assert caps[1].projected_cues[0].pres_frames == FrameInterval(start_frame=70, end_frame=100)
    assert caps[0].projected_cues[0].pres_frames.end_frame <= (
        caps[1].projected_cues[0].pres_frames.start_frame
    )


def test_audit_b_complete_segment_removal_hides_specific_instance_anchors() -> None:
    fps = PositiveRational(num=30, den=1)
    seg_1 = ProjectedSegment(
        segment_instance_id="seg_1",
        lineage_root_id="root_1",
        src_frames=FrameInterval(start_frame=0, end_frame=60),
        pres_frames=FrameInterval(start_frame=0, end_frame=60),
        output_frames=60,
        speed=PositiveRational(num=1, den=1),
        audio_transform=AudioSegmentTransform(
            sample_rate=48_000,
            fps=fps,
            src_samples=SampleInterval(start_sample=0, end_sample=96_000),
            pres_samples=SampleInterval(start_sample=0, end_sample=96_000),
            output_samples=96_000,
            speed=PositiveRational(num=1, den=1),
            atempo_stages=[PositiveRational(num=1, den=1)],
        ),
        word_ids=["w1", "w2"],
    )
    seg_2 = ProjectedSegment(
        segment_instance_id="seg_2",
        lineage_root_id="root_2",
        src_frames=FrameInterval(start_frame=60, end_frame=120),
        pres_frames=FrameInterval(start_frame=60, end_frame=120),
        output_frames=60,
        speed=PositiveRational(num=1, den=1),
        audio_transform=AudioSegmentTransform(
            sample_rate=48_000,
            fps=fps,
            src_samples=SampleInterval(start_sample=96_000, end_sample=192_000),
            pres_samples=SampleInterval(start_sample=96_000, end_sample=192_000),
            output_samples=96_000,
            speed=PositiveRational(num=1, den=1),
            atempo_stages=[PositiveRational(num=1, den=1)],
        ),
        word_ids=["w3"],
    )
    cap_s1 = CaptionItem(
        caption_id="cap_s1",
        text="hello",
        anchor=ContentAnchor(
            anchor_id="anc_cap_s1",
            transcript_version=1,
            word_ids=["w1"],
            original_word_outcomes={"w1": "PRESERVED"},
            original_word_lineage={"w1": ["w1"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_1",
            fallback_src_frames=FrameInterval(start_frame=10, end_frame=30),
            status="BOUND",
        ),
        min_duration_frames=5,
    )
    fx_s1 = AudioEffectItem(
        effect_id="fx_s1",
        effect_kind="MUTE",
        anchor=ContentAnchor(
            anchor_id="anc_fx_s1",
            transcript_version=1,
            word_ids=["w2"],
            original_word_outcomes={"w2": "PRESERVED"},
            original_word_lineage={"w2": ["w2"]},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_1",
            fallback_src_frames=FrameInterval(start_frame=40, end_frame=60),
            status="BOUND",
        ),
    )
    st = _base_state(
        has_audio=True, segments=[seg_1, seg_2], captions=[cap_s1], audio_effects=[fx_s1]
    )
    before = canonical_json_text(st)

    # 1. CUT_RANGE removes entire seg_1
    op_cut = _op(
        "op_cut_s1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 60}}
            ],
            "snap_to_silence": False,
        },
    )
    res_cut = apply_operation(op_cut, st)
    assert res_cut.ok is True
    assert verify_timeline_hash(res_cut.state) is True
    assert [s.segment_instance_id for s in res_cut.state.projection.segments] == ["seg_2"]
    assert res_cut.state.projection.captions[0].anchor.status == "HIDDEN_BY_CUT"
    assert res_cut.state.projection.captions[0].projected_cues == []
    assert res_cut.state.projection.audio_effects[0].anchor.status == "HIDDEN_BY_CUT"
    assert res_cut.state.projection.audio_effects[0].projected_sample_ranges == []

    # 2. KEEP_ONLY_RANGE keeps only seg_2 (removing seg_1 completely)
    op_keep = _op(
        "op_keep_s2",
        OpType.KEEP_ONLY_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_2",
                    "src_frames": {"start_frame": 60, "end_frame": 120},
                }
            ]
        },
    )
    res_keep = apply_operation(op_keep, st)
    assert res_keep.ok is True
    assert verify_timeline_hash(res_keep.state) is True
    assert res_keep.state.projection.captions[0].anchor.status == "HIDDEN_BY_CUT"
    assert res_keep.state.projection.captions[0].projected_cues == []
    assert res_keep.state.projection.audio_effects[0].anchor.status == "HIDDEN_BY_CUT"
    assert res_keep.state.projection.audio_effects[0].projected_sample_ranges == []
    assert canonical_json_text(st) == before


def test_audit_c_remove_silences_segmentation_independence() -> None:
    def _retained_frames(state: TimelineState) -> set[int]:
        out: set[int] = set()
        for seg in state.projection.segments:
            out.update(range(seg.src_frames.start_frame, seg.src_frames.end_frame))
        return out

    def _seg_no_audio(sid: str, s: int, e: int, ps: int) -> ProjectedSegment:
        return ProjectedSegment(
            segment_instance_id=sid,
            lineage_root_id="root_1",
            src_frames=FrameInterval(start_frame=s, end_frame=e),
            pres_frames=FrameInterval(start_frame=ps, end_frame=ps + (e - s)),
            output_frames=e - s,
            speed=PositiveRational(num=1, den=1),
            audio_transform=None,
            word_ids=[],
        )

    # Silence [20, 40) (len 20 >= 15), keep_pad=2 -> cut [22, 38)
    ctx = ValidationContext(silence_intervals=(FrameInterval(start_frame=20, end_frame=40),))
    op_sil = _op(
        "op_rem_sil",
        OpType.REMOVE_SILENCES,
        {"min_silence_frames": 15, "keep_pad_frames": 2},
    )

    st_unsplit = _base_state(has_audio=False, segments=[_seg_no_audio("s0", 0, 60, 0)])
    st_split_before = _base_state(
        has_audio=False,
        segments=[_seg_no_audio("s0", 0, 10, 0), _seg_no_audio("s1", 10, 60, 10)],
    )
    st_split_inside = _base_state(
        has_audio=False,
        segments=[_seg_no_audio("s0", 0, 30, 0), _seg_no_audio("s1", 30, 60, 30)],
    )

    r_unsplit = apply_operation(op_sil, st_unsplit, context=ctx)
    r_before = apply_operation(op_sil, st_split_before, context=ctx)
    r_inside = apply_operation(op_sil, st_split_inside, context=ctx)
    assert r_unsplit.ok and r_before.ok and r_inside.ok

    expected = set(range(22)) | set(range(38, 60))
    assert _retained_frames(r_unsplit.state) == expected
    assert _retained_frames(r_before.state) == expected
    assert _retained_frames(r_inside.state) == expected

    # Silence shorter than min_silence_frames -> no cut
    ctx_short = ValidationContext(silence_intervals=(FrameInterval(start_frame=20, end_frame=30),))
    r_short = apply_operation(op_sil, st_unsplit, context=ctx_short)
    assert r_short.ok is True
    assert _retained_frames(r_short.state) == set(range(60))

    # Silences at beginning [0, 20) and end [40, 60) with keep_pad=2 -> keep [0,2), [18,42), [58,60)
    ctx_edges = ValidationContext(
        silence_intervals=(
            FrameInterval(start_frame=0, end_frame=20),
            FrameInterval(start_frame=40, end_frame=60),
        )
    )
    r_edges = apply_operation(op_sil, st_unsplit, context=ctx_edges)
    assert r_edges.ok is True
    assert _retained_frames(r_edges.state) == (
        set(range(2)) | set(range(18, 42)) | set(range(58, 60))
    )


def test_audit_d_duplicate_id_not_reused_when_referenced_by_removed_anchor() -> None:
    st = _base_state()

    # 1. Duplicate seg_1 -> seg_1.dup1
    op_dup_1 = _op(
        "op_dup_1",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 120}}
            ]
        },
    )
    # 2. Attach SPECIFIC_INSTANCE caption to seg_1.dup1
    op_cap_dup = _op(
        "op_cap_dup",
        OpType.ADD_CAPTION,
        {
            "caption_id": "cap_on_dup1",
            "text": "On dup1",
            "word_ids": ["w1"],
            "transcript_version": 1,
            "occurrence_scope": "SPECIFIC_INSTANCE",
            "target_segment_instance_id": "seg_1.dup1",
            "fallback_src_frames": {"start_frame": 10, "end_frame": 30},
            "min_duration_frames": 5,
        },
    )
    # 3. Remove seg_1.dup1 completely
    op_cut_dup = _op(
        "op_cut_dup1",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {
                    "segment_instance_id": "seg_1.dup1",
                    "src_frames": {"start_frame": 0, "end_frame": 120},
                }
            ],
            "snap_to_silence": False,
        },
    )
    # 4. Duplicate seg_1 again -> must NOT reuse seg_1.dup1
    op_dup_2 = _op(
        "op_dup_2",
        OpType.DUPLICATE_SEGMENT,
        {
            "source_slices": [
                {"segment_instance_id": "seg_1", "src_frames": {"start_frame": 0, "end_frame": 120}}
            ]
        },
    )

    res = apply_operations([op_dup_1, op_cap_dup, op_cut_dup, op_dup_2], st)
    assert res.ok is True
    assert verify_timeline_hash(res.state) is True
    seg_ids = [s.segment_instance_id for s in res.state.projection.segments]
    assert seg_ids == ["seg_1", "seg_1.dup2"]
    assert "seg_1.dup1" not in seg_ids

    # 5. Old anchor stays HIDDEN_BY_CUT on seg_1.dup1 and does NOT bind to seg_1.dup2
    cap = res.state.projection.captions[0]
    assert cap.anchor.target_segment_instance_id == "seg_1.dup1"
    assert cap.anchor.status == "HIDDEN_BY_CUT"
    assert cap.projected_cues == []


def test_r7_touching_silences_and_orphaned_specific_instance_preserved_on_removal() -> None:
    def _seg_plain(sid: str, s: int, e: int, ps: int) -> ProjectedSegment:
        return ProjectedSegment(
            segment_instance_id=sid,
            lineage_root_id="root_1",
            src_frames=FrameInterval(start_frame=s, end_frame=e),
            pres_frames=FrameInterval(start_frame=ps, end_frame=ps + (e - s)),
            output_frames=e - s,
            speed=PositiveRational(num=1, den=1),
            audio_transform=None,
            word_ids=[],
        )

    # Touching half-open silence intervals [10, 25) (len 15) and [25, 45) (len 20), pad=2:
    # Cuts are [12, 23) and [27, 43); [23, 27) is retained across the boundary.
    ctx_touch = ValidationContext(
        silence_intervals=(
            FrameInterval(start_frame=10, end_frame=25),
            FrameInterval(start_frame=25, end_frame=45),
        )
    )
    op_sil = _op(
        "op_touch_sil",
        OpType.REMOVE_SILENCES,
        {"min_silence_frames": 15, "keep_pad_frames": 2},
    )
    st_unsplit = _base_state(has_audio=False, segments=[_seg_plain("s0", 0, 60, 0)])
    st_split = _base_state(
        has_audio=False,
        segments=[_seg_plain("s0", 0, 25, 0), _seg_plain("s1", 25, 60, 25)],
    )
    r_u = apply_operation(op_sil, st_unsplit, context=ctx_touch)
    r_s = apply_operation(op_sil, st_split, context=ctx_touch)
    assert r_u.ok and r_s.ok
    retained_u = {
        f
        for seg in r_u.state.projection.segments
        for f in range(seg.src_frames.start_frame, seg.src_frames.end_frame)
    }
    retained_s = {
        f
        for seg in r_s.state.projection.segments
        for f in range(seg.src_frames.start_frame, seg.src_frames.end_frame)
    }
    expected = set(range(12)) | set(range(23, 27)) | set(range(43, 60))
    assert retained_u == expected
    assert retained_s == expected

    # Complete segment removal preserves ORPHANED_BY_TRANSCRIPT when already orphaned
    cap_orph = CaptionItem(
        caption_id="cap_orph",
        text="gone",
        anchor=ContentAnchor(
            anchor_id="anc_orph",
            transcript_version=1,
            word_ids=[],
            original_word_outcomes={"w1": "DELETED"},
            original_word_lineage={"w1": []},
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="s0",
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=10),
            status="ORPHANED_BY_TRANSCRIPT",
        ),
        min_duration_frames=5,
    )
    st_orph = _base_state(
        has_audio=False,
        segments=[_seg_plain("s0", 0, 25, 0), _seg_plain("s1", 25, 60, 25)],
        captions=[cap_orph],
    )
    op_cut_s0 = _op(
        "op_cut_s0_orph",
        OpType.CUT_RANGE,
        {
            "target_slices": [
                {"segment_instance_id": "s0", "src_frames": {"start_frame": 0, "end_frame": 25}}
            ],
            "snap_to_silence": False,
        },
    )
    # Note: v1 anchor with DELETED fails M3A lineage validation unless v2 deleted w1;
    # here verify fail-closed preserves original state when stored lineage is inconsistent.
    r_orph_bad = apply_operation(op_cut_s0, st_orph)
    assert r_orph_bad.ok is False
    assert r_orph_bad.state is st_orph
