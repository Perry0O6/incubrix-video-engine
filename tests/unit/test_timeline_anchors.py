"""Unit, lineage, policy, and determinism tests for `timeline.anchors`."""

from __future__ import annotations

import pytest

from shared.canonical import canonical_json_text
from shared.contracts import (
    BranchRecord,
    ContentAnchor,
    ErrorCode,
    FrameInterval,
    HistoryStore,
    OccurrenceSlice,
    PositiveRational,
    ProjectedSegment,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TimePolicy,
    TranscriptVersion,
    WordCorrectionEntry,
    WordToken,
)
from timeline.anchors import resolve_anchor

DUMMY_HASH = "a" * 64


def _word(word_id: str, text: str, start: int, end: int) -> WordToken:
    return WordToken(
        word_id=word_id,
        text=text,
        norm_text=text.lower(),
        src_frames=FrameInterval(start_frame=start, end_frame=end),
        confidence=0.99,
    )


def _segment(
    seg_id: str,
    start: int,
    end: int,
    pres_start: int,
    word_ids: list[str],
    *,
    root_id: str = "seg_root",
) -> ProjectedSegment:
    length = end - start
    return ProjectedSegment(
        segment_instance_id=seg_id,
        lineage_root_id=root_id,
        src_frames=FrameInterval(start_frame=start, end_frame=end),
        pres_frames=FrameInterval(start_frame=pres_start, end_frame=pres_start + length),
        output_frames=length,
        speed=PositiveRational(num=1, den=1),
        audio_transform=None,
        word_ids=word_ids,
    )


def _state(
    *,
    transcript_versions: list[TranscriptVersion],
    active_transcript_version: int,
    segments: list[ProjectedSegment],
    time_policy: TimePolicy = "current",
    duration_frames: int = 300,
) -> TimelineState:
    total_pres = sum(seg.output_frames for seg in segments)
    return TimelineState(
        project_id="proj_m3a",
        time_policy=time_policy,
        source=SourceMedia(
            media_id="med_001",
            sha256=DUMMY_HASH,
            width=1920,
            height=1080,
            fps=PositiveRational(num=30, den=1),
            duration_frames=duration_frames,
            duration_samples=0,
            has_audio=False,
            was_vfr=False,
        ),
        transcript_versions=transcript_versions,
        active_transcript_version=active_transcript_version,
        history=HistoryStore(
            audit_events={},
            branches={"br_main": BranchRecord(branch_id="br_main", event_ids=[], cursor=-1)},
            active_branch_id="br_main",
        ),
        projection=TimelineProjection(
            duration_frames=total_pres,
            duration_samples=0,
            segments=segments,
        ),
        timeline_hash=DUMMY_HASH,
    )


def _word_anchor(
    word_ids: list[str],
    *,
    anchor_id: str = "anc_01",
    transcript_version: int = 1,
    outcomes: dict[str, str] | None = None,
    lineage: dict[str, list[str]] | None = None,
    occurrence_scope: str = "ALL_OCCURRENCES",
    target_segment_instance_id: str | None = None,
    fallback: tuple[int, int] = (0, 30),
    status: str = "BOUND",
) -> ContentAnchor:
    final_outcomes = outcomes if outcomes is not None else {wid: "PRESERVED" for wid in word_ids}
    final_lineage = lineage if lineage is not None else {wid: [wid] for wid in word_ids}
    return ContentAnchor(
        anchor_id=anchor_id,
        transcript_version=transcript_version,
        word_ids=word_ids,
        original_word_outcomes=final_outcomes,  # type: ignore[arg-type]
        original_word_lineage=final_lineage,
        occurrence_scope=occurrence_scope,  # type: ignore[arg-type]
        target_segment_instance_id=target_segment_instance_id,
        fallback_src_frames=FrameInterval(start_frame=fallback[0], end_frame=fallback[1]),
        status=status,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Basic Resolution
# ---------------------------------------------------------------------------
def test_basic_single_word_and_multiple_words_in_one_segment() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "hello", 10, 30), _word("w2", "world", 35, 60)],
    )
    st = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[_segment("seg_1", 0, 100, 0, ["w1", "w2"])],
    )

    res_one = resolve_anchor(_word_anchor(["w1"]), st)
    assert res_one.ok is True
    assert res_one.status == "BOUND"
    assert res_one.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=10, end_frame=30),
        ),
    )

    res_two = resolve_anchor(_word_anchor(["w1", "w2"]), st)
    assert res_two.ok is True
    assert res_two.status == "BOUND"
    assert res_two.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=10, end_frame=30),
        ),
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=35, end_frame=60),
        ),
    )


def test_partial_source_frame_intersection_and_no_intersection_and_empty_projection() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "boundary", 20, 50)],
    )

    # Partial overlap with segment [30, 80) -> [30, 50)
    st_partial = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[_segment("seg_1", 30, 80, 0, ["w1"])],
    )
    res_partial = resolve_anchor(_word_anchor(["w1"]), st_partial)
    assert res_partial.ok is True
    assert res_partial.status == "BOUND"
    assert res_partial.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=30, end_frame=50),
        ),
    )

    # Overlapping src_frames WITHOUT word_id membership -> must NOT produce a slice
    st_no_membership = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[_segment("seg_1", 0, 100, 0, [])],
    )
    res_no_member = resolve_anchor(_word_anchor(["w1"]), st_no_membership)
    assert res_no_member.ok is True
    assert res_no_member.status == "HIDDEN_BY_CUT"
    assert res_no_member.slices == ()

    # Disjoint src_frames even if word_id listed -> empty intersection -> HIDDEN_BY_CUT
    st_disjoint = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[_segment("seg_1", 50, 100, 0, ["w1"])],
    )
    res_disjoint = resolve_anchor(_word_anchor(["w1"]), st_disjoint)
    assert res_disjoint.ok is True
    assert res_disjoint.status == "HIDDEN_BY_CUT"
    assert res_disjoint.slices == ()

    # Empty projection -> HIDDEN_BY_CUT
    st_empty = _state(transcript_versions=[tv1], active_transcript_version=1, segments=[])
    res_empty = resolve_anchor(_word_anchor(["w1"]), st_empty)
    assert res_empty.ok is True
    assert res_empty.status == "HIDDEN_BY_CUT"
    assert res_empty.slices == ()


# ---------------------------------------------------------------------------
# Occurrence Scope & Deterministic Ordering
# ---------------------------------------------------------------------------
def test_occurrence_scope_all_and_specific_and_missing_instance() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "repeat", 10, 40)],
    )
    # Note seg_b appears before seg_a in projection order to verify projection-order sorting.
    st = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[
            _segment("seg_b", 0, 50, 0, ["w1"]),
            _segment("seg_a", 0, 50, 50, ["w1"]),
        ],
    )

    res_all = resolve_anchor(_word_anchor(["w1"], occurrence_scope="ALL_OCCURRENCES"), st)
    assert res_all.ok is True
    assert res_all.status == "BOUND"
    assert [s.segment_instance_id for s in res_all.slices] == ["seg_b", "seg_a"]

    res_specific = resolve_anchor(
        _word_anchor(
            ["w1"],
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_a",
        ),
        st,
    )
    assert res_specific.ok is True
    assert res_specific.status == "BOUND"
    assert [s.segment_instance_id for s in res_specific.slices] == ["seg_a"]

    res_missing = resolve_anchor(
        _word_anchor(
            ["w1"],
            occurrence_scope="SPECIFIC_INSTANCE",
            target_segment_instance_id="seg_missing",
        ),
        st,
    )
    assert res_missing.ok is False
    assert res_missing.status == "FAILED"
    assert res_missing.slices == ()
    assert res_missing.error is not None
    assert res_missing.error.code == ErrorCode.SEGMENT_INSTANCE_NOT_FOUND


# ---------------------------------------------------------------------------
# Transcript Lineage (Unchanged, Replaced, Split, Merged, Partial, Deleted, Chain)
# ---------------------------------------------------------------------------
def test_transcript_lineage_unchanged_replaced_split_merged_and_multiversion_chain() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _word("w_keep", "keep", 0, 10),
            _word("w_rep", "teh", 10, 20),
            _word("w_split", "cannot", 20, 40),
            _word("w_m1", "new", 40, 50),
            _word("w_m2", "york", 50, 60),
            _word("w_del", "um", 60, 70),
        ],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[
            _word("w_keep", "keep", 0, 10),
            _word("w_rep", "the", 10, 20),
            _word("w_sp1", "can", 20, 30),
            _word("w_sp2", "not", 30, 40),
            _word("w_merged", "NewYork", 40, 60),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="UNCHANGED",
                source_word_ids=["w_keep"],
                target_word_ids=["w_keep"],
            ),
            WordCorrectionEntry(
                kind="REPLACED_TEXT",
                source_word_ids=["w_rep"],
                target_word_ids=["w_rep"],
            ),
            WordCorrectionEntry(
                kind="SPLIT",
                source_word_ids=["w_split"],
                target_word_ids=["w_sp1", "w_sp2"],
            ),
            WordCorrectionEntry(
                kind="MERGED",
                source_word_ids=["w_m1", "w_m2"],
                target_word_ids=["w_merged"],
            ),
            WordCorrectionEntry(
                kind="DELETED",
                source_word_ids=["w_del"],
                target_word_ids=[],
            ),
        ],
    )
    tv3 = TranscriptVersion(
        version=3,
        parent_version=2,
        stt_provider="mock",
        words=[
            _word("w_keep", "keep", 0, 10),
            _word("w_rep", "the", 10, 20),
            _word("w_sp1a", "ca", 20, 25),
            _word("w_sp1b", "n", 25, 30),
            _word("w_sp2", "not", 30, 40),
            _word("w_merged", "NewYork", 40, 60),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="UNCHANGED",
                source_word_ids=["w_keep"],
                target_word_ids=["w_keep"],
            ),
            WordCorrectionEntry(
                kind="UNCHANGED",
                source_word_ids=["w_rep"],
                target_word_ids=["w_rep"],
            ),
            WordCorrectionEntry(
                kind="SPLIT",
                source_word_ids=["w_sp1"],
                target_word_ids=["w_sp1a", "w_sp1b"],
            ),
            WordCorrectionEntry(
                kind="UNCHANGED",
                source_word_ids=["w_sp2"],
                target_word_ids=["w_sp2"],
            ),
            WordCorrectionEntry(
                kind="UNCHANGED",
                source_word_ids=["w_merged"],
                target_word_ids=["w_merged"],
            ),
        ],
    )

    st = _state(
        transcript_versions=[tv1, tv2, tv3],
        active_transcript_version=3,
        segments=[
            _segment(
                "seg_1",
                0,
                100,
                0,
                ["w_keep", "w_rep", "w_sp1a", "w_sp1b", "w_sp2", "w_merged"],
            )
        ],
    )

    # Unchanged and replaced text preserve IDs
    res_rep = resolve_anchor(_word_anchor(["w_keep", "w_rep"], transcript_version=1), st)
    assert res_rep.ok is True
    assert res_rep.status == "BOUND"
    assert res_rep.resolved_word_ids == ("w_keep", "w_rep")

    # Multi-version split chain: w_split -> (w_sp1, w_sp2) -> (w_sp1a, w_sp1b, w_sp2)
    res_split = resolve_anchor(_word_anchor(["w_split"], transcript_version=1), st)
    assert res_split.ok is True
    assert res_split.status == "BOUND"
    assert res_split.resolved_word_ids == ("w_sp1a", "w_sp1b", "w_sp2")
    assert res_split.original_word_outcomes["w_split"] == "SPLIT"
    assert [(s.src_frames.start_frame, s.src_frames.end_frame) for s in res_split.slices] == [
        (20, 25),
        (25, 30),
        (30, 40),
    ]

    # Merged words resolve to single merged target ID (deduplicated slice)
    res_merged = resolve_anchor(_word_anchor(["w_m1", "w_m2"], transcript_version=1), st)
    assert res_merged.ok is True
    assert res_merged.status == "BOUND"
    assert res_merged.resolved_word_ids == ("w_merged",)
    assert res_merged.original_word_outcomes["w_m1"] == "MERGED"
    assert res_merged.original_word_outcomes["w_m2"] == "MERGED"
    assert len(res_merged.slices) == 1
    assert res_merged.slices[0].src_frames == FrameInterval(start_frame=40, end_frame=60)

    # Partially deleted anchor -> PARTIAL
    res_partial = resolve_anchor(_word_anchor(["w_keep", "w_del"], transcript_version=1), st)
    assert res_partial.ok is True
    assert res_partial.status == "PARTIAL"
    assert res_partial.resolved_word_ids == ("w_keep",)
    assert len(res_partial.slices) == 1

    # Fully deleted anchor -> ORPHANED_BY_TRANSCRIPT (never falls back to fallback_src_frames)
    res_deleted = resolve_anchor(
        _word_anchor(["w_del"], transcript_version=1, fallback=(0, 100)),
        st,
    )
    assert res_deleted.ok is True
    assert res_deleted.status == "ORPHANED_BY_TRANSCRIPT"
    assert res_deleted.slices == ()


def test_split_with_partial_deletion_fails_without_misclassifying_or_falling_back() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "cannot", 10, 40)],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[_word("w2", "can", 10, 25), _word("w3", "not", 25, 40)],
        correction_entries=[
            WordCorrectionEntry(
                kind="SPLIT",
                source_word_ids=["w1"],
                target_word_ids=["w2", "w3"],
            )
        ],
    )
    tv3 = TranscriptVersion(
        version=3,
        parent_version=2,
        stt_provider="mock",
        words=[_word("w3", "not", 25, 40)],
        correction_entries=[
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w2"], target_word_ids=[]),
            WordCorrectionEntry(kind="UNCHANGED", source_word_ids=["w3"], target_word_ids=["w3"]),
        ],
    )
    st = _state(
        transcript_versions=[tv1, tv2, tv3],
        active_transcript_version=3,
        segments=[_segment("seg_1", 0, 100, 0, ["w3"])],
    )

    # v1 anchor migrated to v3 -> unrepresentable partially surviving split -> FAILED (no fallback)
    res = resolve_anchor(_word_anchor(["w1"], transcript_version=1, fallback=(0, 100)), st)
    assert res.ok is False
    assert res.status == "FAILED"
    assert res.slices == ()
    assert res.error is not None
    assert res.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION

    # Pre-stored anchor falsely claiming MERGED at v3 must also fail lineage validation
    bad_stored = _word_anchor(
        ["w3"],
        transcript_version=3,
        outcomes={"w1": "MERGED"},
        lineage={"w1": ["w3"]},
        fallback=(0, 100),
    )
    res_stored = resolve_anchor(bad_stored, st)
    assert res_stored.ok is False
    assert res_stored.status == "FAILED"
    assert res_stored.slices == ()
    assert res_stored.error is not None
    assert res_stored.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION


def test_split_then_merge_and_merge_then_split_and_fully_deleted_split() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _word("w_sm", "cannot", 0, 20),
            _word("w_ms1", "new", 20, 30),
            _word("w_ms2", "york", 30, 40),
            _word("w_sd", "filler", 40, 60),
        ],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[
            _word("w_sm_a", "can", 0, 10),
            _word("w_sm_b", "not", 10, 20),
            _word("w_ms_m", "NewYork", 20, 40),
            _word("w_sd_a", "fil", 40, 50),
            _word("w_sd_b", "ler", 50, 60),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="SPLIT",
                source_word_ids=["w_sm"],
                target_word_ids=["w_sm_a", "w_sm_b"],
            ),
            WordCorrectionEntry(
                kind="MERGED",
                source_word_ids=["w_ms1", "w_ms2"],
                target_word_ids=["w_ms_m"],
            ),
            WordCorrectionEntry(
                kind="SPLIT",
                source_word_ids=["w_sd"],
                target_word_ids=["w_sd_a", "w_sd_b"],
            ),
        ],
    )
    tv3 = TranscriptVersion(
        version=3,
        parent_version=2,
        stt_provider="mock",
        words=[
            _word("w_sm_remerged", "cannot", 0, 20),
            _word("w_ms_s1", "New", 20, 30),
            _word("w_ms_s2", "York", 30, 40),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="MERGED",
                source_word_ids=["w_sm_a", "w_sm_b"],
                target_word_ids=["w_sm_remerged"],
            ),
            WordCorrectionEntry(
                kind="SPLIT",
                source_word_ids=["w_ms_m"],
                target_word_ids=["w_ms_s1", "w_ms_s2"],
            ),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_sd_a"], target_word_ids=[]),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_sd_b"], target_word_ids=[]),
        ],
    )
    st = _state(
        transcript_versions=[tv1, tv2, tv3],
        active_transcript_version=3,
        segments=[_segment("seg_1", 0, 100, 0, ["w_sm_remerged", "w_ms_s1", "w_ms_s2"])],
    )

    # SPLIT followed by genuine MERGED -> MERGED
    res_sm = resolve_anchor(_word_anchor(["w_sm"], transcript_version=1), st)
    assert res_sm.ok is True
    assert res_sm.status == "BOUND"
    assert res_sm.original_word_outcomes["w_sm"] == "MERGED"
    assert res_sm.resolved_word_ids == ("w_sm_remerged",)
    assert res_sm.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=0, end_frame=20),
        ),
    )

    # MERGED followed by SPLIT -> SPLIT
    res_ms = resolve_anchor(_word_anchor(["w_ms1", "w_ms2"], transcript_version=1), st)
    assert res_ms.ok is True
    assert res_ms.status == "BOUND"
    assert res_ms.original_word_outcomes["w_ms1"] == "SPLIT"
    assert res_ms.original_word_outcomes["w_ms2"] == "SPLIT"
    assert res_ms.resolved_word_ids == ("w_ms_s1", "w_ms_s2")
    assert [(s.src_frames.start_frame, s.src_frames.end_frame) for s in res_ms.slices] == [
        (20, 30),
        (30, 40),
    ]

    # SPLIT followed by deletion of ALL descendants -> DELETED / ORPHANED_BY_TRANSCRIPT
    res_sd = resolve_anchor(_word_anchor(["w_sd"], transcript_version=1, fallback=(0, 100)), st)
    assert res_sd.ok is True
    assert res_sd.status == "ORPHANED_BY_TRANSCRIPT"
    assert res_sd.original_word_outcomes["w_sd"] == "DELETED"
    assert res_sd.slices == ()


def test_invalid_target_word_id_and_inconsistent_stored_lineage_fail() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "one", 0, 20), _word("w2", "two", 20, 40)],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[_word("w1", "one", 0, 20), _word("w2", "two", 20, 40)],
        correction_entries=[
            WordCorrectionEntry(kind="UNCHANGED", source_word_ids=["w1"], target_word_ids=["w1"]),
            WordCorrectionEntry(kind="UNCHANGED", source_word_ids=["w2"], target_word_ids=["w2"]),
        ],
    )
    st = _state(
        transcript_versions=[tv1, tv2],
        active_transcript_version=2,
        segments=[_segment("seg_1", 0, 50, 0, ["w1", "w2"])],
    )

    # Non-existent word ID -> explicit failure, no fallback
    res_unknown = resolve_anchor(
        _word_anchor(["w_does_not_exist"], transcript_version=1, fallback=(0, 50)),
        st,
    )
    assert res_unknown.ok is False
    assert res_unknown.status == "FAILED"
    assert res_unknown.slices == ()
    assert res_unknown.error is not None
    assert res_unknown.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION

    # Inconsistent stored lineage: claims w1 SPLIT into [w1, w2] in v2, contradicting UNCHANGED
    bad_lineage_anchor = _word_anchor(
        ["w1", "w2"],
        transcript_version=2,
        outcomes={"w1": "SPLIT"},
        lineage={"w1": ["w1", "w2"]},
        fallback=(0, 50),
    )
    res_bad = resolve_anchor(bad_lineage_anchor, st)
    assert res_bad.ok is False
    assert res_bad.status == "FAILED"
    assert res_bad.slices == ()
    assert res_bad.error is not None
    assert res_bad.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION


# ---------------------------------------------------------------------------
# Time Policy (current vs original), Cuts, Quantization, and Fallback
# ---------------------------------------------------------------------------
def test_time_policy_current_vs_original_without_resurrecting_cuts() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "hello", 10, 40), _word("w_cut", "gone", 60, 90)],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[_word("w1", "hello!", 15, 45), _word("w_cut", "gone", 60, 90)],
        correction_entries=[
            WordCorrectionEntry(
                kind="REPLACED_TEXT",
                source_word_ids=["w1"],
                target_word_ids=["w1"],
            ),
            WordCorrectionEntry(
                kind="UNCHANGED",
                source_word_ids=["w_cut"],
                target_word_ids=["w_cut"],
            ),
        ],
    )
    # Segment only covers [0, 50); w_cut [60, 90) was removed by cut.
    segs = [_segment("seg_1", 0, 50, 0, ["w1"])]
    st_current = _state(
        transcript_versions=[tv1, tv2],
        active_transcript_version=2,
        segments=segs,
        time_policy="current",
    )
    st_original = _state(
        transcript_versions=[tv1, tv2],
        active_transcript_version=2,
        segments=segs,
        time_policy="original",
    )

    anc_v1 = _word_anchor(["w1"], transcript_version=1)
    res_curr = resolve_anchor(anc_v1, st_current)
    res_orig = resolve_anchor(anc_v1, st_original)

    assert res_curr.ok is True and res_curr.resolved_transcript_version == 2
    assert res_curr.slices[0].src_frames == FrameInterval(start_frame=15, end_frame=45)

    assert res_orig.ok is True and res_orig.resolved_transcript_version == 1
    assert res_orig.slices[0].src_frames == FrameInterval(start_frame=10, end_frame=40)

    # Neither policy resurrects cut content
    anc_cut = _word_anchor(["w_cut"], transcript_version=1)
    res_cut_curr = resolve_anchor(anc_cut, st_current)
    res_cut_orig = resolve_anchor(anc_cut, st_original)
    assert res_cut_curr.ok is True and res_cut_curr.status == "HIDDEN_BY_CUT"
    assert res_cut_curr.slices == ()
    assert res_cut_orig.ok is True and res_cut_orig.status == "HIDDEN_BY_CUT"
    assert res_cut_orig.slices == ()


def test_zero_frame_quantization_remains_distinct_from_cut_hiding() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "tiny", 0, 1)],
    )
    st = _state(transcript_versions=[tv1], active_transcript_version=1, segments=[])
    anchor = _word_anchor(
        ["w1"],
        occurrence_scope="SPECIFIC_INSTANCE",
        target_segment_instance_id="seg_zero",
        fallback=(0, 1),
        status="BOUND",
    )

    res = resolve_anchor(anchor, st, elided_zero_frame_segment_ids={"seg_zero"})
    assert res.ok is True
    assert res.status == "BOUND"
    assert res.status != "HIDDEN_BY_CUT"
    assert res.slices == ()
    assert len(res.warnings) == 1
    assert res.warnings[0].code == "ANCHOR_ELIDED_BY_QUANTIZATION"
    assert anchor.status == "BOUND"


def test_range_based_anchor_uses_fallback_while_word_anchor_never_falls_back() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "spoken", 10, 20)],
    )
    st = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[_segment("seg_1", 0, 100, 0, ["w1"])],
    )

    range_anchor = ContentAnchor(
        anchor_id="anc_range",
        transcript_version=1,
        word_ids=[],
        original_word_outcomes={},
        original_word_lineage={},
        occurrence_scope="ALL_OCCURRENCES",
        target_segment_instance_id=None,
        fallback_src_frames=FrameInterval(start_frame=40, end_frame=80),
        status="BOUND",
    )
    res_range = resolve_anchor(range_anchor, st)
    assert res_range.ok is True
    assert res_range.is_range_anchor is True
    assert res_range.status == "BOUND"
    assert res_range.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=40, end_frame=80),
        ),
    )

    # Failed word-based anchor MUST NOT fall back to fallback_src_frames
    bad_word_anchor = _word_anchor(["w_missing"], fallback=(40, 80))
    res_word = resolve_anchor(bad_word_anchor, st)
    assert res_word.ok is False
    assert res_word.status == "FAILED"
    assert res_word.slices == ()


# ---------------------------------------------------------------------------
# Determinism, Purity, and Input Type Safety
# ---------------------------------------------------------------------------
def test_determinism_dict_order_invariance_and_purity() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "alpha", 10, 20), _word("w2", "beta", 25, 35)],
    )
    st = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[_segment("seg_1", 0, 100, 0, ["w1", "w2"])],
    )
    before_state_json = canonical_json_text(st)

    anchor_a = _word_anchor(
        ["w1", "w2"],
        outcomes={"w1": "PRESERVED", "w2": "PRESERVED"},
        lineage={"w1": ["w1"], "w2": ["w2"]},
    )
    anchor_b = _word_anchor(
        ["w2", "w1"],
        outcomes={"w2": "PRESERVED", "w1": "PRESERVED"},
        lineage={"w2": ["w2"], "w1": ["w1"]},
    )
    before_anchor_json = canonical_json_text(anchor_a)

    res_a1 = resolve_anchor(anchor_a, st)
    res_a2 = resolve_anchor(anchor_a, st)
    res_b = resolve_anchor(anchor_b, st)

    assert res_a1 == res_a2
    assert res_a1.slices == res_b.slices
    assert res_a1.resolved_word_ids == res_b.resolved_word_ids
    assert list(res_a1.original_word_outcomes.items()) == list(res_b.original_word_outcomes.items())
    for sl in res_a1.slices:
        assert type(sl.src_frames.start_frame) is int
        assert type(sl.src_frames.end_frame) is int

    # Inputs remain completely unchanged
    assert canonical_json_text(st) == before_state_json
    assert canonical_json_text(anchor_a) == before_anchor_json


def test_resolve_anchor_rejects_invalid_input_types() -> None:
    with pytest.raises(TypeError):
        resolve_anchor("not_an_anchor", "not_a_state")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# R5: Complete Transcript Lineage Integrity & Original-Policy Audit
# ---------------------------------------------------------------------------
def test_incomplete_source_mapping_and_unknown_correction_source_fail_globally() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "good", 0, 20), _word("w2", "omitted", 20, 40)],
    )
    # 1. Incomplete source mapping: w2 omitted from v2 correction_entries (constructed bypassing
    # TimelineState validator to ensure resolve_anchor independently audits chain integrity).
    tv2_incomplete = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[_word("w1", "good", 0, 20)],
        correction_entries=[
            WordCorrectionEntry(kind="UNCHANGED", source_word_ids=["w1"], target_word_ids=["w1"])
        ],
    )
    base = _state(
        transcript_versions=[tv1],
        active_transcript_version=1,
        segments=[_segment("seg_1", 0, 100, 0, ["w1"])],
    )
    st_incomplete = TimelineState.model_construct(
        schema_version=base.schema_version,
        project_id=base.project_id,
        time_policy="current",
        source=base.source,
        transcript_versions=[tv1, tv2_incomplete],
        active_transcript_version=2,
        history=base.history,
        projection=base.projection,
        timeline_hash=base.timeline_hash,
    )
    # Anchor references w1 (correctly mapped), yet chain corruption must still fail closed.
    res_inc = resolve_anchor(
        _word_anchor(["w1"], transcript_version=1, fallback=(0, 50)), st_incomplete
    )
    assert res_inc.ok is False
    assert res_inc.status == "FAILED"
    assert res_inc.slices == ()
    assert res_inc.error is not None
    assert res_inc.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION
    assert res_inc.error.details["missing_source_word_ids"] == ["w2"]

    # 2. Unknown correction source: correction entry references w_ghost not in parent v1.
    tv2_unknown = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[
            _word("w1", "good", 0, 20),
            _word("w2", "omitted", 20, 40),
            _word("w_ghost", "ghost", 40, 50),
        ],
        correction_entries=[
            WordCorrectionEntry(kind="UNCHANGED", source_word_ids=["w1"], target_word_ids=["w1"]),
            WordCorrectionEntry(kind="UNCHANGED", source_word_ids=["w2"], target_word_ids=["w2"]),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_ghost"], target_word_ids=["w_ghost"]
            ),
        ],
    )
    st_unknown = TimelineState.model_construct(
        schema_version=base.schema_version,
        project_id=base.project_id,
        time_policy="current",
        source=base.source,
        transcript_versions=[tv1, tv2_unknown],
        active_transcript_version=2,
        history=base.history,
        projection=base.projection,
        timeline_hash=base.timeline_hash,
    )
    res_unk = resolve_anchor(
        _word_anchor(["w1"], transcript_version=1, fallback=(0, 50)), st_unknown
    )
    assert res_unk.ok is False
    assert res_unk.status == "FAILED"
    assert res_unk.slices == ()
    assert res_unk.error is not None
    assert res_unk.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION
    assert res_unk.error.details["unknown_source_word_ids"] == ["w_ghost"]


def test_ambiguous_origin_version_fails_closed_when_resolution_differs() -> None:
    # v1: w1, w_x
    # v2: MERGED [w1, w_x] -> [w1] (w1 exists in BOTH v1 and v2)
    # v3: SPLIT [w1] -> [w2, w3]   (both v1->v3 and v2->v3 match stored SPLIT {w1: [w2, w3]})
    # v4: DELETED w2, UNCHANGED w3 (v1->v4 has saw_merge=True => MERGED; v2->v4 has
    #     saw_merge=False => unrepresentable SPLIT! Ambiguity changes resolution -> fail closed.)
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[_word("w1", "a", 0, 10), _word("w_x", "b", 10, 20)],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[_word("w1", "ab", 0, 20)],
        correction_entries=[
            WordCorrectionEntry(
                kind="MERGED", source_word_ids=["w1", "w_x"], target_word_ids=["w1"]
            )
        ],
    )
    tv3 = TranscriptVersion(
        version=3,
        parent_version=2,
        stt_provider="mock",
        words=[_word("w2", "a", 0, 10), _word("w3", "b", 10, 20)],
        correction_entries=[
            WordCorrectionEntry(kind="SPLIT", source_word_ids=["w1"], target_word_ids=["w2", "w3"])
        ],
    )
    tv4 = TranscriptVersion(
        version=4,
        parent_version=3,
        stt_provider="mock",
        words=[_word("w3", "b", 10, 20)],
        correction_entries=[
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w2"], target_word_ids=[]),
            WordCorrectionEntry(kind="UNCHANGED", source_word_ids=["w3"], target_word_ids=["w3"]),
        ],
    )
    st = _state(
        transcript_versions=[tv1, tv2, tv3, tv4],
        active_transcript_version=4,
        segments=[_segment("seg_1", 0, 50, 0, ["w3"])],
        time_policy="current",
    )
    ambiguous_anchor = _word_anchor(
        ["w2", "w3"],
        transcript_version=3,
        outcomes={"w1": "SPLIT"},
        lineage={"w1": ["w2", "w3"]},
        fallback=(0, 50),
    )
    res = resolve_anchor(ambiguous_anchor, st)
    assert res.ok is False
    assert res.status == "FAILED"
    assert res.slices == ()
    assert res.error is not None
    assert res.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION
    assert res.error.details["reason"] == "ambiguous_origin_version"
    assert res.error.details["matching_origin_versions"] == [1, 2]


def test_original_policy_subsequent_split_merge_deletion_and_partial_split() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _word("w_sp", "cannot", 0, 20),
            _word("w_m1", "new", 20, 30),
            _word("w_m2", "york", 30, 40),
            _word("w_del", "um", 40, 50),
            _word("w_ps", "partial", 50, 70),
        ],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[
            _word("w_sp1", "can", 0, 12),
            _word("w_sp2", "not", 12, 22),
            _word("w_merged", "NewYork", 20, 40),
            _word("w_ps1", "par", 50, 60),
            _word("w_ps2", "tial", 60, 70),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="SPLIT", source_word_ids=["w_sp"], target_word_ids=["w_sp1", "w_sp2"]
            ),
            WordCorrectionEntry(
                kind="MERGED", source_word_ids=["w_m1", "w_m2"], target_word_ids=["w_merged"]
            ),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_del"], target_word_ids=[]),
            WordCorrectionEntry(
                kind="SPLIT", source_word_ids=["w_ps"], target_word_ids=["w_ps1", "w_ps2"]
            ),
        ],
    )
    tv3 = TranscriptVersion(
        version=3,
        parent_version=2,
        stt_provider="mock",
        words=[
            _word("w_sp1", "can", 0, 12),
            _word("w_sp2", "not", 12, 22),
            _word("w_merged", "NewYork", 20, 40),
            _word("w_ps2", "tial", 60, 70),
        ],
        correction_entries=[
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_sp1"], target_word_ids=["w_sp1"]
            ),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_sp2"], target_word_ids=["w_sp2"]
            ),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_merged"], target_word_ids=["w_merged"]
            ),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_ps1"], target_word_ids=[]),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_ps2"], target_word_ids=["w_ps2"]
            ),
        ],
    )
    st = _state(
        transcript_versions=[tv1, tv2, tv3],
        active_transcript_version=3,
        segments=[_segment("seg_1", 0, 100, 0, ["w_sp1", "w_sp2", "w_merged", "w_ps2"])],
        time_policy="original",
    )

    # 4. Original-policy subsequent split: retains original v1 [0, 20) coordinates
    res_sp = resolve_anchor(_word_anchor(["w_sp"], transcript_version=1), st)
    assert res_sp.ok is True
    assert res_sp.status == "BOUND"
    assert res_sp.resolved_transcript_version == 1
    assert res_sp.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=0, end_frame=20),
        ),
    )

    # 5. Original-policy subsequent merge: matches merged descendant without duplicating slices
    res_m = resolve_anchor(_word_anchor(["w_m1", "w_m2"], transcript_version=1), st)
    assert res_m.ok is True
    assert res_m.status == "BOUND"
    assert res_m.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=20, end_frame=30),
        ),
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=30, end_frame=40),
        ),
    )

    # 6. Original-policy descendant deletion: does not reappear; classified ORPHANED_BY_TRANSCRIPT
    res_del = resolve_anchor(_word_anchor(["w_del"], transcript_version=1, fallback=(0, 100)), st)
    assert res_del.ok is True
    assert res_del.status == "ORPHANED_BY_TRANSCRIPT"
    assert res_del.slices == ()

    # 7. Original-policy split followed by partial deletion -> deterministic failure (no fallback)
    res_ps = resolve_anchor(_word_anchor(["w_ps"], transcript_version=1, fallback=(0, 100)), st)
    assert res_ps.ok is False
    assert res_ps.status == "FAILED"
    assert res_ps.slices == ()
    assert res_ps.error is not None
    assert res_ps.error.code == ErrorCode.INVALID_TRANSCRIPT_CORRECTION


# ---------------------------------------------------------------------------
# R6: Transcript Deletion vs Timeline Cut Classification Precedence
# ---------------------------------------------------------------------------
def test_r6_transcript_deletion_precedes_cut_hiding_cases_a_through_e() -> None:
    tv1 = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="mock",
        words=[
            _word("w_del", "removed", 0, 20),
            _word("w_cut", "cut_word", 20, 40),
            _word("w_vis", "visible", 50, 70),
            _word("w_del2", "also_removed", 70, 90),
        ],
    )
    tv2 = TranscriptVersion(
        version=2,
        parent_version=1,
        stt_provider="mock",
        words=[
            _word("w_cut", "cut_word", 20, 40),
            _word("w_vis", "visible", 50, 70),
        ],
        correction_entries=[
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_del"], target_word_ids=[]),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_cut"], target_word_ids=["w_cut"]
            ),
            WordCorrectionEntry(
                kind="UNCHANGED", source_word_ids=["w_vis"], target_word_ids=["w_vis"]
            ),
            WordCorrectionEntry(kind="DELETED", source_word_ids=["w_del2"], target_word_ids=[]),
        ],
    )
    # Projection retains only [45, 100) containing w_vis; w_cut [20, 40) is hidden by cut.
    seg = _segment("seg_1", 45, 100, 0, ["w_vis"])
    st_orig = _state(
        transcript_versions=[tv1, tv2],
        active_transcript_version=2,
        segments=[seg],
        time_policy="original",
    )
    st_curr = _state(
        transcript_versions=[tv1, tv2],
        active_transcript_version=2,
        segments=[seg],
        time_policy="current",
    )

    # Case A: v1 anchor, w_del deleted in v2, w_cut survives but cut -> PARTIAL
    anc_a = _word_anchor(["w_del", "w_cut"], transcript_version=1, fallback=(0, 40))
    res_a_orig = resolve_anchor(anc_a, st_orig)
    assert res_a_orig.ok is True
    assert res_a_orig.status == "PARTIAL"
    assert res_a_orig.resolved_transcript_version == 1
    assert res_a_orig.slices == ()

    res_a_curr = resolve_anchor(anc_a, st_curr)
    assert res_a_curr.ok is True
    assert res_a_curr.status == "PARTIAL"
    assert res_a_curr.resolved_transcript_version == 2
    assert res_a_curr.slices == ()

    # Case B: Two-word anchor already at v2 with w_del deleted, w_cut hidden by cut -> PARTIAL
    anc_b = _word_anchor(
        ["w_cut"],
        transcript_version=2,
        outcomes={"w_del": "DELETED", "w_cut": "PRESERVED"},
        lineage={"w_del": [], "w_cut": ["w_cut"]},
        fallback=(0, 40),
        status="PARTIAL",
    )
    res_b_curr = resolve_anchor(anc_b, st_curr)
    assert res_b_curr.ok is True
    assert res_b_curr.status == "PARTIAL"
    assert res_b_curr.resolved_transcript_version == 2
    assert res_b_curr.slices == ()

    res_b_orig = resolve_anchor(anc_b, st_orig)
    assert res_b_orig.ok is True
    assert res_b_orig.status == "PARTIAL"
    assert res_b_orig.resolved_transcript_version == 2
    assert res_b_orig.slices == ()

    # Case C: Two-word anchor (v1), w_del deleted in v2, w_vis visible -> PARTIAL + non-empty slice
    anc_c = _word_anchor(["w_del", "w_vis"], transcript_version=1, fallback=(0, 70))
    res_c_orig = resolve_anchor(anc_c, st_orig)
    assert res_c_orig.ok is True
    assert res_c_orig.status == "PARTIAL"
    assert res_c_orig.resolved_transcript_version == 1
    assert res_c_orig.slices == (
        OccurrenceSlice(
            segment_instance_id="seg_1",
            src_frames=FrameInterval(start_frame=50, end_frame=70),
        ),
    )

    # Case D: No transcript deletions, all words hidden by timeline cuts -> HIDDEN_BY_CUT
    anc_d = _word_anchor(["w_cut"], transcript_version=1, fallback=(20, 40))
    res_d_orig = resolve_anchor(anc_d, st_orig)
    assert res_d_orig.ok is True
    assert res_d_orig.status == "HIDDEN_BY_CUT"
    assert res_d_orig.resolved_transcript_version == 1
    assert res_d_orig.slices == ()

    res_d_curr = resolve_anchor(anc_d, st_curr)
    assert res_d_curr.ok is True
    assert res_d_curr.status == "HIDDEN_BY_CUT"
    assert res_d_curr.resolved_transcript_version == 2
    assert res_d_curr.slices == ()

    # Case E: All words deleted in subsequent transcript history -> ORPHANED_BY_TRANSCRIPT
    anc_e = _word_anchor(["w_del", "w_del2"], transcript_version=1, fallback=(0, 90))
    res_e_orig = resolve_anchor(anc_e, st_orig)
    assert res_e_orig.ok is True
    assert res_e_orig.status == "ORPHANED_BY_TRANSCRIPT"
    assert res_e_orig.resolved_transcript_version == 1
    assert res_e_orig.slices == ()

    res_e_curr = resolve_anchor(anc_e, st_curr)
    assert res_e_curr.ok is True
    assert res_e_curr.status == "ORPHANED_BY_TRANSCRIPT"
    assert res_e_curr.resolved_transcript_version == 2
    assert res_e_curr.slices == ()
