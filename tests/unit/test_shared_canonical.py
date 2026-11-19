"""Unit, determinism, immutability, and regression tests for `shared.canonical`."""

from __future__ import annotations

import datetime
import math
from decimal import Decimal

import pytest

from shared.canonical import (
    canonical_json_bytes,
    canonical_json_text,
    canonical_sha256,
    compute_timeline_hash,
    verify_timeline_hash,
)
from shared.contracts import (
    AudioSegmentTransform,
    AuditEvent,
    BranchRecord,
    ErrorCode,
    ErrorDetail,
    FrameInterval,
    FrozenDict,
    FrozenList,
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

DUMMY_HASH = "a" * 64
ALT_HASH = "f" * 64


def _make_sample_timeline_state(
    *,
    timeline_hash: str = DUMMY_HASH,
    word_text: str = "welcome",
    instruction_text: str = "Cut first second",
) -> TimelineState:
    return TimelineState(
        project_id="proj_001",
        source=SourceMedia(
            media_id="med_001",
            sha256=DUMMY_HASH,
            width=1920,
            height=1080,
            fps=PositiveRational(num=30, den=1),
            duration_frames=900,
            duration_samples=1_440_000,
            has_audio=True,
            was_vfr=False,
        ),
        transcript_versions=[
            TranscriptVersion(
                version=1,
                parent_version=None,
                stt_provider="mock",
                words=[
                    WordToken(
                        word_id="w_000001",
                        text=word_text,
                        norm_text=word_text.lower(),
                        src_frames=FrameInterval(start_frame=0, end_frame=30),
                        src_samples=SampleInterval(start_sample=0, end_sample=48_000),
                        confidence=0.98,
                    )
                ],
            )
        ],
        active_transcript_version=1,
        history=HistoryStore(
            audit_events={
                "ev_0001": AuditEvent(
                    event_id="ev_0001",
                    parent_event_id=None,
                    branch_id="br_0001",
                    event_kind="EDIT",
                    instruction_text=instruction_text,
                    operations=[
                        OperationRecord(
                            op_id="ev_0001:op_0",
                            op_type=OpType.CUT_RANGE,
                            payload={
                                "target_slices": [
                                    {
                                        "segment_instance_id": "seg_0001",
                                        "src_frames": {"start_frame": 0, "end_frame": 30},
                                    }
                                ],
                                "snap_to_silence": True,
                            },
                        )
                    ],
                )
            },
            branches={
                "br_0001": BranchRecord(
                    branch_id="br_0001",
                    event_ids=["ev_0001"],
                    cursor=0,
                )
            },
            active_branch_id="br_0001",
        ),
        projection=TimelineProjection(
            duration_frames=870,
            duration_samples=1_392_000,
            segments=[
                ProjectedSegment(
                    segment_instance_id="seg_0001.s1_0_0",
                    lineage_root_id="seg_0001",
                    src_frames=FrameInterval(start_frame=30, end_frame=900),
                    pres_frames=FrameInterval(start_frame=0, end_frame=870),
                    output_frames=870,
                    speed=PositiveRational(num=1, den=1),
                    audio_transform=AudioSegmentTransform(
                        sample_rate=48_000,
                        fps=PositiveRational(num=30, den=1),
                        src_samples=SampleInterval(start_sample=48_000, end_sample=1_440_000),
                        pres_samples=SampleInterval(start_sample=0, end_sample=1_392_000),
                        output_samples=1_392_000,
                        speed=PositiveRational(num=1, den=1),
                        atempo_stages=[PositiveRational(num=1, den=1)],
                    ),
                    word_ids=[],
                )
            ],
        ),
        timeline_hash=timeline_hash,
    )


# ---------------------------------------------------------------------------
# Required Golden Vectors A, B, C
# ---------------------------------------------------------------------------
def test_golden_vectors_a_b_c() -> None:
    # Vector A
    va = {"b": 2, "a": 1}
    assert canonical_json_text(va) == '{"a":1,"b":2}'
    assert canonical_json_bytes(va) == b'{"a":1,"b":2}'
    assert (
        canonical_sha256(va) == "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"
    )

    # Vector B
    vb = {"z": 3, "a": {"y": 2, "x": 1}}
    assert canonical_json_text(vb) == '{"a":{"x":1,"y":2},"z":3}'
    assert (
        canonical_sha256(vb) == "f80735c375180d651e7c5350543887a94bbef5ed349bb2ab7209fcc0758f66e4"
    )

    # Vector C
    assert canonical_json_text({}) == "{}"
    assert (
        canonical_sha256({}) == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    )


# ---------------------------------------------------------------------------
# Serialization Semantics (FrozenDict/List, Order, Unicode, -0.0, Rejections)
# ---------------------------------------------------------------------------
def test_canonical_serialization_rules_and_frozen_containers() -> None:
    # Dictionary insertion order does not affect output or hash
    assert canonical_sha256({"b": 2, "a": 1}) == canonical_sha256({"a": 1, "b": 2})

    # Array order changes hash; tuples serialize as JSON arrays
    assert canonical_json_text((3, 1, 2)) == "[3,1,2]"
    assert canonical_sha256((3, 1, 2)) == canonical_sha256([3, 1, 2])
    assert canonical_sha256([1, 2, 3]) != canonical_sha256([3, 1, 2])

    # FrozenDict and FrozenList support
    frozen_obj = FrozenDict({"z": FrozenList([2, 1]), "a": FrozenDict({"y": True, "x": None})})
    assert canonical_json_text(frozen_obj) == '{"a":{"x":null,"y":true},"z":[2,1]}'

    # Negative zero preserved verbatim as -0.0
    assert canonical_json_text(-0.0) == "-0.0"
    assert canonical_json_text(0.0) == "0.0"
    assert canonical_sha256(-0.0) != canonical_sha256(0.0)

    # UTF-8 without ASCII escaping and without Unicode normalization
    nfc = "Caf\u00e9"
    nfd = "Cafe\u0301"
    assert canonical_json_text(nfc) == '"Caf\u00e9"'
    assert canonical_json_bytes(nfc) == '"Café"'.encode()
    assert canonical_sha256(nfc) != canonical_sha256(nfd)

    # Pydantic model support via model_dump(mode="json")
    rat = PositiveRational(num=30000, den=1001)
    assert canonical_json_text(rat) == '{"den":1001,"num":30000}'
    assert canonical_sha256(rat) == canonical_sha256(rat)


@pytest.mark.parametrize(
    "invalid_json_val",
    [
        math.nan,
        math.inf,
        -math.inf,
        {"nested": [math.nan]},
    ],
)
def test_canonical_rejects_invalid_json_values_with_value_error(invalid_json_val: object) -> None:
    with pytest.raises(ValueError):
        canonical_json_text(invalid_json_val)


@pytest.mark.parametrize(
    "unsupported_obj",
    [
        {1: "non_string_key"},
        {"nested": {2: "bad_key"}},
        {1, 2, 3},
        frozenset({"a", "b"}),
        b"raw_bytes",
        Decimal("1.5"),
        datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        object(),
    ],
)
def test_canonical_rejects_unsupported_types_with_type_error(unsupported_obj: object) -> None:
    with pytest.raises(TypeError):
        canonical_json_text(unsupported_obj)


def test_canonical_rejects_sets_and_frozensets_inside_pydantic_models() -> None:
    # deep_freeze converts {1, 2} inside ErrorDetail.details to frozenset({1, 2}).
    # canonical_json_text must reject it with TypeError rather than letting
    # model_dump(mode="json") silently serialize it as an array.
    err_with_set = ErrorDetail(
        code=ErrorCode.INVALID_REQUEST,
        message="has set",
        retryable=False,
        details={"bad": {1, 2}},
    )
    with pytest.raises(TypeError):
        canonical_json_text(err_with_set)


# ---------------------------------------------------------------------------
# TimelineState Hashing, Verification, Determinism & Immutability
# ---------------------------------------------------------------------------
def test_timeline_hash_excludes_only_top_level_hash_and_detects_all_changes() -> None:
    state_a = _make_sample_timeline_state(timeline_hash=DUMMY_HASH)
    state_b = _make_sample_timeline_state(timeline_hash=ALT_HASH)

    digest_a = compute_timeline_hash(state_a)
    digest_b = compute_timeline_hash(state_b)
    assert digest_a == digest_b
    assert len(digest_a) == 64

    # Repeated stability
    assert compute_timeline_hash(state_a) == digest_a

    # verify_timeline_hash returns False on mismatch and True on match
    assert verify_timeline_hash(state_a) is False
    verified_state = state_a.model_copy(update={"timeline_hash": digest_a})
    assert verify_timeline_hash(verified_state) is True

    # Changing audit history changes hash
    state_diff_history = _make_sample_timeline_state(
        timeline_hash=digest_a,
        instruction_text="Cut opening second",
    )
    assert compute_timeline_hash(state_diff_history) != digest_a
    assert verify_timeline_hash(state_diff_history) is False

    # Changing transcript data changes hash
    state_diff_transcript = _make_sample_timeline_state(
        timeline_hash=digest_a,
        word_text="hello",
    )
    assert compute_timeline_hash(state_diff_transcript) != digest_a
    assert verify_timeline_hash(state_diff_transcript) is False


def test_compute_and_verify_timeline_hash_reject_non_timeline_state() -> None:
    with pytest.raises(TypeError):
        compute_timeline_hash({"not": "a_timeline_state"})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        verify_timeline_hash({"not": "a_timeline_state"})  # type: ignore[arg-type]
