"""Comprehensive Step 0 shared contract validation & regression test suite.

Includes regression tests for independent review findings:
- Deep immutability of nested lists & dicts (AuditEvent.operations, OperationRecord.payload,
  BranchRecord.event_ids, HistoryStore.audit_events, ErrorDetail.details).
- HistoryStore branch ownership, valid shared-ancestor forks, invalid branch membership,
  unreachable events, broken ancestry, and parent_event_id cycle rejection.
- OperationRecord canonical OpType enforcement and payload-vs-type cross-validation for all 17 ops.
- README.md verbatim listing of all 33 canonical ErrorCode values.
- Independent positive and negative validation against both Pydantic v2 and JSON Schema Draft 2020-12.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import TypeAdapter, ValidationError

from shared.contracts import (
    AudioSegmentTransform,
    AuditEvent,
    BranchRecord,
    CanonicalOperation,
    CompensateEventRecord,
    ContentAnchor,
    ErrorCode,
    ErrorDetail,
    ErrorEnvelope,
    FrameInterval,
    HistoryStore,
    InstructionResponse,
    JobResultLinks,
    JobStatusResponse,
    OperationRecord,
    OpType,
    OutputManifest,
    PositiveRational,
    ProjectedSegment,
    ProviderVersionInfo,
    RevokeCompensationRecord,
    RightsInfo,
    SampleInterval,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WordCorrectionEntry,
    WordToken,
)

OP_ADAPTER: TypeAdapter[CanonicalOperation] = TypeAdapter(CanonicalOperation)
REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "timeline.schema.json"
README_PATH = REPO_ROOT / "README.md"
DUMMY_HASH = "a" * 64
FPS_30 = PositiveRational(num=30, den=1)
FPS_NTSC = PositiveRational(num=30000, den=1001)

VALID_CUT_PAYLOAD: dict[str, Any] = {
    "target_slices": [
        {
            "segment_instance_id": "seg_0001",
            "src_frames": {"start_frame": 0, "end_frame": 30},
        }
    ],
    "snap_to_silence": True,
}

ALL_17_OP_PAYLOADS: list[dict[str, Any]] = [
    {
        "op_type": "CUT_RANGE",
        "target_slices": [
            {"segment_instance_id": "seg_0001", "src_frames": {"start_frame": 0, "end_frame": 900}}
        ],
        "snap_to_silence": True,
    },
    {
        "op_type": "KEEP_ONLY_RANGE",
        "target_slices": [
            {
                "segment_instance_id": "seg_0001",
                "src_frames": {"start_frame": 300, "end_frame": 1200},
            }
        ],
    },
    {
        "op_type": "REORDER_SEGMENTS",
        "move_slices": [
            {
                "segment_instance_id": "seg_0002",
                "src_frames": {"start_frame": 900, "end_frame": 1500},
            }
        ],
        "insert_before_instance_id": "seg_0001",
    },
    {
        "op_type": "DUPLICATE_SEGMENT",
        "source_slices": [
            {"segment_instance_id": "seg_0001", "src_frames": {"start_frame": 0, "end_frame": 300}}
        ],
        "insert_before_instance_id": None,
    },
    {
        "op_type": "SET_SPEED",
        "target_slices": [
            {
                "segment_instance_id": "seg_0001",
                "src_frames": {"start_frame": 1800, "end_frame": 2700},
            }
        ],
        "speed": {"num": 2, "den": 1},
    },
    {
        "op_type": "MUTE_WORDS",
        "effect_id": "fx_0001",
        "word_ids": ["w_000014"],
        "transcript_version": 1,
        "occurrence_scope": "SPECIFIC_INSTANCE",
        "target_segment_instance_id": "seg_0001.DUP3_0",
        "fallback_src_frames": {"start_frame": 120, "end_frame": 150},
    },
    {
        "op_type": "BLEEP_WORDS",
        "effect_id": "fx_0002",
        "word_ids": ["w_000020"],
        "transcript_version": 1,
        "occurrence_scope": "ALL_OCCURRENCES",
        "target_segment_instance_id": None,
        "fallback_src_frames": {"start_frame": 200, "end_frame": 225},
        "freq_hz": 1000,
    },
    {
        "op_type": "ADD_CAPTION",
        "caption_id": "cap_0001",
        "text": "Welcome!",
        "word_ids": ["w_000084", "w_000085", "w_000086", "w_000087"],
        "transcript_version": 1,
        "occurrence_scope": "ALL_OCCURRENCES",
        "target_segment_instance_id": None,
        "fallback_src_frames": {"start_frame": 1260, "end_frame": 1320},
        "min_duration_frames": 21,
    },
    {
        "op_type": "UPDATE_CAPTION",
        "caption_id": "cap_0001",
        "depends_on_op_ids": ["ev_0001:op_0"],
        "color_hex": "#FF0000",
    },
    {
        "op_type": "AUTO_CAPTION",
        "transcript_version": 1,
        "max_words_per_cue": 6,
        "min_duration_frames": 21,
    },
    {"op_type": "REMOVE_FILLERS", "word_ids": ["w_000003", "w_000019"], "transcript_version": 1},
    {"op_type": "REMOVE_SILENCES", "min_silence_frames": 45, "keep_pad_frames": 4},
    {
        "op_type": "ADD_BGM_DUCKING",
        "track_id": "bgm_0001",
        "bgm_asset_id": "asset_bgm_01",
        "volume_db": -18.0,
        "duck_db": -12.0,
        "attack_samples": 2400,
        "release_samples": 14400,
    },
    {"op_type": "UNDO", "steps": 1},
    {"op_type": "REDO", "steps": 1},
    {
        "op_type": "COMPENSATE_EVENT",
        "compensation_id": "ev_0005:comp",
        "target_event_id": "ev_0002",
        "target_op_ids": None,
        "mode": "SUPPRESS",
        "cascade_policy": "WARN_AND_SKIP_DEPENDENTS",
    },
    {
        "op_type": "REVOKE_COMPENSATION",
        "compensation_id": "ev_0006:comp",
        "target_compensation_id": "ev_0005:comp",
    },
]


def _make_valid_timeline_state() -> TimelineState:
    return TimelineState(
        project_id="proj_001",
        source=SourceMedia(
            media_id="med_001",
            sha256=DUMMY_HASH,
            width=1920,
            height=1080,
            fps=FPS_NTSC,
            duration_frames=900,
            duration_samples=1441440,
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
                        text="welcome",
                        norm_text="welcome",
                        src_frames=FrameInterval(start_frame=0, end_frame=30),
                        src_samples=SampleInterval(start_sample=0, end_sample=48048),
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
                    instruction_text="Cut first second",
                    operations=[
                        OperationRecord(
                            op_id="ev_0001:op_0",
                            op_type=OpType.CUT_RANGE,
                            payload=VALID_CUT_PAYLOAD,
                        )
                    ],
                ),
                "ev_0002": AuditEvent(
                    event_id="ev_0002",
                    parent_event_id="ev_0001",
                    branch_id="br_0001",
                    event_kind="COMPENSATE_EVENT",
                    instruction_text="Put intro back",
                    compensation=CompensateEventRecord(
                        compensation_id="ev_0002:comp",
                        target_event_id="ev_0001",
                        mode="SUPPRESS",
                    ),
                ),
                "ev_0003": AuditEvent(
                    event_id="ev_0003",
                    parent_event_id="ev_0002",
                    branch_id="br_0001",
                    event_kind="REVOKE_COMPENSATION",
                    instruction_text="Revoke intro restore",
                    revocation=RevokeCompensationRecord(
                        compensation_id="ev_0003:comp",
                        target_compensation_id="ev_0002:comp",
                    ),
                ),
            },
            branches={
                "br_0001": BranchRecord(
                    branch_id="br_0001",
                    event_ids=["ev_0001", "ev_0002", "ev_0003"],
                    cursor=2,
                )
            },
            active_branch_id="br_0001",
        ),
        projection=TimelineProjection(
            duration_frames=870,
            duration_samples=1393392,
            segments=[
                ProjectedSegment(
                    segment_instance_id="seg_0001.R1_0",
                    lineage_root_id="seg_0001",
                    src_frames=FrameInterval(start_frame=30, end_frame=900),
                    pres_frames=FrameInterval(start_frame=0, end_frame=870),
                    output_frames=870,
                    speed=PositiveRational(num=1, den=1),
                    audio_transform=AudioSegmentTransform(
                        sample_rate=48000,
                        fps=FPS_NTSC,
                        src_samples=SampleInterval(start_sample=48048, end_sample=1441440),
                        pres_samples=SampleInterval(start_sample=0, end_sample=1393392),
                        output_samples=1393392,
                        speed=PositiveRational(num=1, den=1),
                        atempo_stages=[PositiveRational(num=1, den=1)],
                    ),
                    word_ids=[],
                )
            ],
        ),
        timeline_hash=DUMMY_HASH,
    )


# ---------------------------------------------------------------------------
# 1. Deep Immutability Regression Tests
# ---------------------------------------------------------------------------
def test_deep_immutability_blocks_nested_list_and_dict_mutations() -> None:
    state = _make_valid_timeline_state()
    ev1 = state.history.audit_events["ev_0001"]
    op0 = ev1.operations[0]
    branch = state.history.branches["br_0001"]

    with pytest.raises(TypeError):
        ev1.operations.append(op0)
    with pytest.raises(TypeError):
        op0.payload["x"] = 2
    with pytest.raises(TypeError):
        op0.payload["target_slices"].append({})
    with pytest.raises(TypeError):
        op0.payload["target_slices"][0]["segment_instance_id"] = "hacked"
    with pytest.raises(TypeError):
        branch.event_ids.append("ev_9999")
    with pytest.raises(TypeError):
        state.history.audit_events["ev_9999"] = ev1

    err = ErrorDetail(
        code=ErrorCode.INVALID_REQUEST, message="bad", retryable=False, details={"k": [1, 2]}
    )
    with pytest.raises(TypeError):
        err.details["k"] = "mutated"
    with pytest.raises(TypeError):
        err.details["k"].append(3)

    # Verify JSON serialization still works identically after deep freezing
    serialized = state.model_dump_json()
    reparsed = TimelineState.model_validate_json(serialized)
    assert reparsed == state


# ---------------------------------------------------------------------------
# 2. All 17 Canonical Operations & OperationRecord Strict Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("payload", ALL_17_OP_PAYLOADS)
def test_all_17_canonical_operations_and_operation_records_validate(
    payload: dict[str, Any],
) -> None:
    op = OP_ADAPTER.validate_python(payload)
    assert op.op_type == payload["op_type"]
    assert OP_ADAPTER.validate_json(op.model_dump_json()) == op

    op_type = OpType(payload["op_type"])
    body = {k: v for k, v in payload.items() if k != "op_type"}
    rec = OperationRecord(op_id="ev_0001:op_0", op_type=op_type, payload=body)
    assert rec.op_type == op_type
    assert OperationRecord.model_validate_json(rec.model_dump_json()) == rec


def test_operation_record_rejects_unknown_op_type_and_mismatched_payload() -> None:
    assert len(list(OpType)) == 17
    with pytest.raises(ValidationError):
        OperationRecord(op_id="ev_1:op_0", op_type="NOT_A_CANONICAL_OPERATION", payload={})  # type: ignore[arg-type]
    # Wrong payload fields for CUT_RANGE
    with pytest.raises(ValidationError):
        OperationRecord(op_id="ev_1:op_0", op_type=OpType.CUT_RANGE, payload={"steps": 1})
    # Contradictory op_type inside payload
    with pytest.raises(ValidationError):
        OperationRecord(
            op_id="ev_1:op_0", op_type=OpType.UNDO, payload={"op_type": "REDO", "steps": 1}
        )
    # Speed out of [1/4, 4/1] inside SET_SPEED payload
    with pytest.raises(ValidationError):
        OperationRecord(
            op_id="ev_1:op_0",
            op_type=OpType.SET_SPEED,
            payload={
                "target_slices": [
                    {
                        "segment_instance_id": "seg_0001",
                        "src_frames": {"start_frame": 0, "end_frame": 30},
                    }
                ],
                "speed": {"num": 10, "den": 1},
            },
        )


# ---------------------------------------------------------------------------
# 3. HistoryStore Branch Ownership, Shared Ancestors, Forks & Cycle Detection
# ---------------------------------------------------------------------------
def test_history_store_allows_valid_branch_fork_with_shared_ancestor() -> None:
    ev_a = AuditEvent(
        event_id="ev_A",
        parent_event_id=None,
        branch_id="br_1",
        event_kind="EDIT",
        instruction_text="Cut A",
        operations=[
            OperationRecord(op_id="ev_A:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
        ],
    )
    ev_b = AuditEvent(
        event_id="ev_B",
        parent_event_id="ev_A",
        branch_id="br_1",
        event_kind="EDIT",
        instruction_text="Cut B",
        operations=[
            OperationRecord(op_id="ev_B:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
        ],
    )
    ev_c = AuditEvent(
        event_id="ev_C",
        parent_event_id="ev_A",
        branch_id="br_2",
        event_kind="EDIT",
        instruction_text="Cut C after undoing B",
        operations=[
            OperationRecord(op_id="ev_C:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
        ],
    )
    store = HistoryStore(
        audit_events={"ev_A": ev_a, "ev_B": ev_b, "ev_C": ev_c},
        branches={
            "br_1": BranchRecord(branch_id="br_1", event_ids=["ev_A", "ev_B"], cursor=0),
            "br_2": BranchRecord(branch_id="br_2", event_ids=["ev_A", "ev_C"], cursor=1),
        },
        active_branch_id="br_2",
    )
    assert store.branches["br_2"].redo_available is False
    assert store.branches["br_1"].redo_available is True


def test_history_store_rejects_misowned_event_unreachable_event_and_cycles() -> None:
    # Bug regression: ev_A declares branch_id="br_A" but only appears in br_B
    ev_a = AuditEvent(
        event_id="ev_A",
        parent_event_id=None,
        branch_id="br_A",
        event_kind="EDIT",
        instruction_text="Cut A",
        operations=[
            OperationRecord(op_id="ev_A:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
        ],
    )
    with pytest.raises(ValidationError):
        HistoryStore(
            audit_events={"ev_A": ev_a},
            branches={
                "br_A": BranchRecord(branch_id="br_A", event_ids=[], cursor=-1),
                "br_B": BranchRecord(branch_id="br_B", event_ids=["ev_A"], cursor=0),
            },
            active_branch_id="br_B",
        )

    # Cycle detection: ev_1 -> ev_2 -> ev_1
    ev_1 = AuditEvent(
        event_id="ev_1",
        parent_event_id="ev_2",
        branch_id="br_1",
        event_kind="EDIT",
        instruction_text="Cut 1",
        operations=[
            OperationRecord(op_id="ev_1:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
        ],
    )
    ev_2 = AuditEvent(
        event_id="ev_2",
        parent_event_id="ev_1",
        branch_id="br_1",
        event_kind="EDIT",
        instruction_text="Cut 2",
        operations=[
            OperationRecord(op_id="ev_2:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
        ],
    )
    with pytest.raises(ValidationError):
        HistoryStore(
            audit_events={"ev_1": ev_1, "ev_2": ev_2},
            branches={"br_1": BranchRecord(branch_id="br_1", event_ids=["ev_1", "ev_2"], cursor=1)},
            active_branch_id="br_1",
        )

    # Compensation targeting non-ancestor sibling branch event rejected
    ev_root = AuditEvent(
        event_id="ev_root",
        parent_event_id=None,
        branch_id="br_1",
        event_kind="EDIT",
        instruction_text="Root",
        operations=[
            OperationRecord(
                op_id="ev_root:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD
            )
        ],
    )
    ev_sib = AuditEvent(
        event_id="ev_sib",
        parent_event_id="ev_root",
        branch_id="br_1",
        event_kind="EDIT",
        instruction_text="Sibling",
        operations=[
            OperationRecord(
                op_id="ev_sib:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD
            )
        ],
    )
    ev_bad_comp = AuditEvent(
        event_id="ev_comp",
        parent_event_id="ev_root",
        branch_id="br_2",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Bad cross-branch restore",
        compensation=CompensateEventRecord(
            compensation_id="ev_comp:comp", target_event_id="ev_sib", mode="SUPPRESS"
        ),
    )
    with pytest.raises(ValidationError):
        HistoryStore(
            audit_events={"ev_root": ev_root, "ev_sib": ev_sib, "ev_comp": ev_bad_comp},
            branches={
                "br_1": BranchRecord(branch_id="br_1", event_ids=["ev_root", "ev_sib"], cursor=1),
                "br_2": BranchRecord(branch_id="br_2", event_ids=["ev_root", "ev_comp"], cursor=1),
            },
            active_branch_id="br_2",
        )


# ---------------------------------------------------------------------------
# 4. ContentAnchor, AudioSegmentTransform, WordCorrectionEntry, Responses
# ---------------------------------------------------------------------------
def test_content_anchor_lineage_and_hidden_by_cut_rules() -> None:
    fb = FrameInterval(start_frame=0, end_frame=60)
    ok = ContentAnchor(
        anchor_id="anc_1",
        transcript_version=2,
        word_ids=["w_1a", "w_1b"],
        original_word_outcomes={"w_1": "SPLIT", "w_2": "DELETED"},
        original_word_lineage={"w_1": ["w_1a", "w_1b"], "w_2": []},
        fallback_src_frames=fb,
        status="PARTIAL",
    )
    assert ok.status == "PARTIAL"
    with pytest.raises(ValidationError):
        ContentAnchor(
            anchor_id="anc_bad",
            transcript_version=2,
            word_ids=[],
            original_word_outcomes={"w_1": "DELETED"},
            original_word_lineage={"w_1": []},
            fallback_src_frames=fb,
            status="HIDDEN_BY_CUT",
        )


def test_audio_segment_transform_rational_bounds() -> None:
    ok = AudioSegmentTransform(
        sample_rate=48000,
        fps=FPS_30,
        src_samples=SampleInterval(start_sample=0, end_sample=48000),
        pres_samples=SampleInterval(start_sample=0, end_sample=12000),
        output_samples=12000,
        speed=PositiveRational(num=4, den=1),
        atempo_stages=[PositiveRational(num=2, den=1), PositiveRational(num=2, den=1)],
    )
    assert ok.output_samples == 12000
    with pytest.raises(ValidationError):
        AudioSegmentTransform(
            sample_rate=48000,
            fps=FPS_30,
            src_samples=SampleInterval(start_sample=0, end_sample=48000),
            pres_samples=SampleInterval(start_sample=0, end_sample=30000),
            output_samples=30000,
            speed=PositiveRational(num=2, den=1),
            atempo_stages=[PositiveRational(num=2, den=1)],
        )


@pytest.mark.parametrize(
    "entry_kwargs",
    [
        {"kind": "UNCHANGED", "source_word_ids": ["w_1"], "target_word_ids": ["w_1"]},
        {"kind": "REPLACED_TEXT", "source_word_ids": ["w_1"], "target_word_ids": ["w_1"]},
        {"kind": "SPLIT", "source_word_ids": ["w_1"], "target_word_ids": ["w_1a", "w_1b"]},
        {"kind": "MERGED", "source_word_ids": ["w_1", "w_2"], "target_word_ids": ["w_12"]},
        {"kind": "DELETED", "source_word_ids": ["w_1"], "target_word_ids": []},
        {"kind": "INSERTED", "source_word_ids": [], "target_word_ids": ["w_new"]},
    ],
)
def test_word_correction_all_6_kinds(entry_kwargs: dict[str, Any]) -> None:
    assert WordCorrectionEntry(**entry_kwargs).kind == entry_kwargs["kind"]


def test_instruction_and_job_status_response_invariants() -> None:
    with pytest.raises(ValidationError):
        InstructionResponse(
            status="applied",
            time_policy="current",
            operations=[],
            summary="Missing ops",
            before_duration_frames=900,
            after_duration_frames=900,
            duration_s=30.0,
            timeline_hash=DUMMY_HASH,
        )
    ok_job = JobStatusResponse(
        job_id="job_1",
        project_id="proj_1",
        job_type="render",
        status="succeeded",
        progress=100,
        result=JobResultLinks(video_url="https://s3.local/out.mp4"),
    )
    assert ok_job.progress == 100
    with pytest.raises(ValidationError):
        JobStatusResponse(
            job_id="job_1", project_id="proj_1", job_type="render", status="succeeded", progress=100
        )


# ---------------------------------------------------------------------------
# 5. README Canonical Error-Code Consistency
# ---------------------------------------------------------------------------
def test_readme_lists_all_canonical_error_codes_verbatim() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    missing = [code.value for code in ErrorCode if f"`{code.value}`" not in readme_text]
    assert not missing, f"README.md is missing canonical ErrorCode entries: {missing}"


# ---------------------------------------------------------------------------
# 6. Independent Positive & Negative Pydantic + JSON Schema Validation
# ---------------------------------------------------------------------------
def test_json_schema_and_pydantic_independent_positive_and_negative() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)

    state = _make_valid_timeline_state()
    valid_doc = json.loads(state.model_dump_json())
    jsonschema.validate(instance=valid_doc, schema=schema)

    # Enforced by BOTH: non-canonical OperationRecord.op_type
    bad_op = copy.deepcopy(valid_doc)
    bad_op["history"]["audit_events"]["ev_0001"]["operations"][0]["op_type"] = (
        "NOT_A_CANONICAL_OPERATION"
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_op, schema=schema)
    with pytest.raises(ValidationError):
        TimelineState.model_validate(bad_op)

    # Enforced by BOTH: non-canonical AuditEvent.event_kind
    bad_kind = copy.deepcopy(valid_doc)
    bad_kind["history"]["audit_events"]["ev_0002"]["event_kind"] = "COMPENSATE"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_kind, schema=schema)
    with pytest.raises(ValidationError):
        TimelineState.model_validate(bad_kind)

    # Enforced by Pydantic ONLY: unreduced rational & mismatched op payload
    bad_rat = copy.deepcopy(valid_doc)
    bad_rat["source"]["fps"] = {"num": 60, "den": 2}
    jsonschema.validate(instance=bad_rat, schema=schema)
    with pytest.raises(ValidationError):
        TimelineState.model_validate(bad_rat)

    # Smoke check ErrorEnvelope & OutputManifest
    env = ErrorEnvelope(
        error=ErrorDetail(code=ErrorCode.UNSAFE_URL_BLOCKED, message="Blocked", retryable=False)
    )
    assert env.error.code == "UNSAFE_URL_BLOCKED"
    manifest = OutputManifest(
        project_id="proj_001",
        job_id="job_001",
        timeline_hash=DUMMY_HASH,
        providers=[
            ProviderVersionInfo(
                stage="stt",
                provider="faster-whisper",
                model_id="Systran/faster-whisper-small",
                version="1.2.1",
                licence="MIT",
            )
        ],
        seed=42,
        cost_estimate_usd=0.0,
        rights=RightsInfo(
            commercial_use_verified=True, ai_generated_media=False, source_media_sha256=DUMMY_HASH
        ),
    )
    assert manifest.manifest_version == "1.0.0"


# ---------------------------------------------------------------------------
# 7. model_copy() Deep Immutability & Re-Validation Regression Tests (R3)
# ---------------------------------------------------------------------------
def test_model_copy_without_updates_preserves_deep_immutability() -> None:
    op = OperationRecord(op_id="ev_1:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
    shallow = op.model_copy()
    deep_cloned = op.model_copy(deep=True)

    assert shallow == op
    assert deep_cloned == op
    with pytest.raises(TypeError):
        shallow.payload["target_slices"].append({})
    with pytest.raises(TypeError):
        deep_cloned.payload["target_slices"][0]["segment_instance_id"] = "mutated"


def test_model_copy_with_valid_update_and_nested_structures_freezes_copy_and_preserves_original() -> (
    None
):
    err = ErrorDetail(
        code=ErrorCode.INVALID_REQUEST,
        message="initial",
        retryable=False,
        details={"tags": ["a"], "meta": {"count": 1}},
    )
    clone = err.model_copy(
        update={
            "message": "updated",
            "details": {"tags": ["b", "c"], "meta": {"count": 2, "nested": [10, 20]}},
        }
    )

    # Original remains completely unchanged
    assert err.message == "initial"
    assert err.details["tags"] == ["a"]
    assert err.details["meta"]["count"] == 1

    # Clone has updated values and deeply frozen nested collections
    assert clone.message == "updated"
    assert clone.details["tags"] == ["b", "c"]
    with pytest.raises(TypeError):
        clone.details["tags"].append("d")
    with pytest.raises(TypeError):
        clone.details["meta"]["count"] = 99
    with pytest.raises(TypeError):
        clone.details["meta"]["nested"].append(30)

    # JSON serialization and model re-validation still work
    assert ErrorDetail.model_validate_json(clone.model_dump_json()) == clone


def test_model_copy_rejects_invalid_updates_and_reproduction_case() -> None:
    op = OperationRecord(op_id="ev_1:op_0", op_type=OpType.UNDO, payload={"steps": 1})

    # Exact reproduction case from independent review: extra key "injected" in UNDO payload
    with pytest.raises(ValidationError):
        op.model_copy(update={"payload": {"steps": 1, "injected": [1, 2]}})

    # Invalid field value type (strict=True)
    with pytest.raises(ValidationError):
        op.model_copy(update={"payload": {"steps": "not_an_int"}})

    # Unknown top-level field (extra="forbid")
    with pytest.raises(ValidationError):
        op.model_copy(update={"nonexistent_field": 123})

    # Valid update succeeds, freezes payload, and leaves original untouched
    updated_op = op.model_copy(update={"payload": {"steps": 2}})
    assert op.payload["steps"] == 1
    assert updated_op.payload["steps"] == 2
    with pytest.raises(TypeError):
        updated_op.payload["steps"] = 99
    assert OperationRecord.model_validate_json(updated_op.model_dump_json()) == updated_op


# ---------------------------------------------------------------------------
# 7. Controlled Contract Correction Regression Tests
# ---------------------------------------------------------------------------
def test_history_store_compensation_and_revocation_identity_separation() -> None:
    # 1. Positive: Valid compensation and revocation chain
    ev_root = AuditEvent(
        event_id="ev_01",
        parent_event_id=None,
        branch_id="br_01",
        event_kind="EDIT",
        instruction_text="Initial edit",
        operations=[
            OperationRecord(op_id="ev_01:op_0", op_type=OpType.CUT_RANGE, payload=VALID_CUT_PAYLOAD)
        ],
    )
    ev_comp = AuditEvent(
        event_id="ev_02",
        parent_event_id="ev_01",
        branch_id="br_01",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Compensate edit",
        compensation=CompensateEventRecord(
            compensation_id="comp_01",
            target_event_id="ev_01",
            mode="SUPPRESS",
        ),
    )
    ev_rev = AuditEvent(
        event_id="ev_03",
        parent_event_id="ev_02",
        branch_id="br_01",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke compensation",
        revocation=RevokeCompensationRecord(
            compensation_id="rev_01",
            target_compensation_id="comp_01",
        ),
    )
    valid_store = HistoryStore(
        audit_events={"ev_01": ev_root, "ev_02": ev_comp, "ev_03": ev_rev},
        branches={
            "br_01": BranchRecord(
                branch_id="br_01",
                event_ids=["ev_01", "ev_02", "ev_03"],
                cursor=2,
            )
        },
        active_branch_id="br_01",
    )
    assert valid_store.audit_events["ev_02"].compensation.compensation_id == "comp_01"

    # 2. Negative: REVOKE_COMPENSATION targeting an unknown compensation ID
    ev_rev_unknown = AuditEvent(
        event_id="ev_03_bad",
        parent_event_id="ev_02",
        branch_id="br_01",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke unknown",
        revocation=RevokeCompensationRecord(
            compensation_id="rev_01",
            target_compensation_id="comp_nonexistent",
        ),
    )
    with pytest.raises(ValidationError, match="targets missing compensation_id"):
        HistoryStore(
            audit_events={"ev_01": ev_root, "ev_02": ev_comp, "ev_03_bad": ev_rev_unknown},
            branches={
                "br_01": BranchRecord(
                    branch_id="br_01", event_ids=["ev_01", "ev_02", "ev_03_bad"], cursor=2
                )
            },
            active_branch_id="br_01",
        )

    # 3. Negative: REVOKE_COMPENSATION targeting another revocation (revocation of revocation)
    ev_rev_2 = AuditEvent(
        event_id="ev_04_meta",
        parent_event_id="ev_03",
        branch_id="br_01",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke the revocation",
        revocation=RevokeCompensationRecord(
            compensation_id="rev_02",
            target_compensation_id="rev_01",  # Targets another revocation!
        ),
    )
    with pytest.raises(ValidationError, match="targets revocation"):
        HistoryStore(
            audit_events={
                "ev_01": ev_root,
                "ev_02": ev_comp,
                "ev_03": ev_rev,
                "ev_04_meta": ev_rev_2,
            },
            branches={
                "br_01": BranchRecord(
                    branch_id="br_01",
                    event_ids=["ev_01", "ev_02", "ev_03", "ev_04_meta"],
                    cursor=3,
                )
            },
            active_branch_id="br_01",
        )

    # 4. Negative: REVOKE_COMPENSATION targeting a compensation on a divergent/non-ancestor branch
    ev_fork_comp = AuditEvent(
        event_id="ev_fork_02",
        parent_event_id="ev_01",
        branch_id="br_fork",
        event_kind="COMPENSATE_EVENT",
        instruction_text="Fork compensation",
        compensation=CompensateEventRecord(
            compensation_id="comp_fork",
            target_event_id="ev_01",
            mode="SUPPRESS",
        ),
    )
    ev_bad_branch_rev = AuditEvent(
        event_id="ev_main_02",
        parent_event_id="ev_01",
        branch_id="br_01",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Revoke fork comp from main branch",
        revocation=RevokeCompensationRecord(
            compensation_id="rev_main",
            target_compensation_id="comp_fork",
        ),
    )
    with pytest.raises(ValidationError, match="is not an ancestor"):
        HistoryStore(
            audit_events={
                "ev_01": ev_root,
                "ev_fork_02": ev_fork_comp,
                "ev_main_02": ev_bad_branch_rev,
            },
            branches={
                "br_01": BranchRecord(
                    branch_id="br_01", event_ids=["ev_01", "ev_main_02"], cursor=1
                ),
                "br_fork": BranchRecord(
                    branch_id="br_fork", event_ids=["ev_01", "ev_fork_02"], cursor=1
                ),
            },
            active_branch_id="br_01",
        )

    # 5. Negative: Duplicate ID across compensation and revocation
    ev_rev_colliding_id = AuditEvent(
        event_id="ev_03_coll",
        parent_event_id="ev_02",
        branch_id="br_01",
        event_kind="REVOKE_COMPENSATION",
        instruction_text="Colliding ID",
        revocation=RevokeCompensationRecord(
            compensation_id="comp_01",  # Collides with comp_01 from ev_02
            target_compensation_id="comp_other",
        ),
    )
    with pytest.raises(ValidationError, match="Duplicate compensation_id"):
        HistoryStore(
            audit_events={"ev_01": ev_root, "ev_02": ev_comp, "ev_03_coll": ev_rev_colliding_id},
            branches={
                "br_01": BranchRecord(
                    branch_id="br_01", event_ids=["ev_01", "ev_02", "ev_03_coll"], cursor=2
                )
            },
            active_branch_id="br_01",
        )


def test_timeline_state_source_media_bounds() -> None:
    state = _make_valid_timeline_state()

    # 1. Positive: valid state passes (duration_frames=900, duration_samples=1441440)
    assert state.source.duration_frames == 900
    assert state.source.duration_samples == 1441440

    # 2. Negative: Transcript word src_frames.end_frame exceeds source.duration_frames
    bad_word_tv = [
        TranscriptVersion(
            version=1,
            parent_version=None,
            stt_provider="mock",
            words=[
                WordToken(
                    word_id="w_000001",
                    text="out_of_bounds",
                    norm_text="out_of_bounds",
                    src_frames=FrameInterval(start_frame=890, end_frame=901),  # 901 > 900
                    src_samples=SampleInterval(start_sample=0, end_sample=48048),
                    confidence=0.95,
                )
            ],
        )
    ]
    with pytest.raises(ValidationError, match="exceeds source.duration_frames"):
        state.model_copy(update={"transcript_versions": bad_word_tv})

    # 3. Negative: Transcript word src_samples.end_sample exceeds source.duration_samples
    bad_sample_tv = [
        TranscriptVersion(
            version=1,
            parent_version=None,
            stt_provider="mock",
            words=[
                WordToken(
                    word_id="w_000001",
                    text="bad_samples",
                    norm_text="bad_samples",
                    src_frames=FrameInterval(start_frame=0, end_frame=30),
                    src_samples=SampleInterval(start_sample=0, end_sample=1441441),  # > 1441440
                    confidence=0.95,
                )
            ],
        )
    ]
    with pytest.raises(ValidationError, match="exceeds source.duration_samples"):
        state.model_copy(update={"transcript_versions": bad_sample_tv})

    # 4. Negative: WordToken specifies src_samples when source.has_audio is False
    no_audio_source = state.source.model_copy(update={"has_audio": False, "duration_samples": 0})
    seg_no_audio = state.projection.segments[0].model_copy(update={"audio_transform": None})
    proj_no_audio = state.projection.model_copy(
        update={"segments": [seg_no_audio], "duration_samples": 0}
    )
    with pytest.raises(
        ValidationError, match="specifies src_samples but source.has_audio is False"
    ):
        state.model_copy(update={"source": no_audio_source, "projection": proj_no_audio})

    # 5. Negative: Projected segment src_frames.end_frame exceeds source.duration_frames
    bad_seg_frames = state.projection.segments[0].model_copy(
        update={
            "src_frames": FrameInterval(start_frame=30, end_frame=905),  # 905 > 900
            "pres_frames": FrameInterval(start_frame=0, end_frame=875),
            "output_frames": 875,
        }
    )
    with pytest.raises(ValidationError, match="exceeds source.duration_frames"):
        state.model_copy(
            update={
                "projection": state.projection.model_copy(update={"segments": [bad_seg_frames]})
            }
        )

    # 6. Negative: Segment audio_transform src_samples.end_sample exceeds source.duration_samples
    bad_audio_src = state.projection.segments[0].audio_transform.model_copy(
        update={
            "src_samples": SampleInterval(start_sample=48048, end_sample=1441445),
            "pres_samples": SampleInterval(start_sample=0, end_sample=1393397),
            "output_samples": 1393397,
        }
    )
    bad_seg_audio = state.projection.segments[0].model_copy(
        update={"audio_transform": bad_audio_src}
    )
    with pytest.raises(ValidationError, match="exceeds source.duration_samples"):
        state.model_copy(
            update={"projection": state.projection.model_copy(update={"segments": [bad_seg_audio]})}
        )


def test_projected_segment_unity_speed_frame_count() -> None:
    # 1. Positive: speed 1:1 with matching output_frames and src_frames.frame_count
    seg_ok = ProjectedSegment(
        segment_instance_id="seg_01",
        lineage_root_id="root_01",
        src_frames=FrameInterval(start_frame=0, end_frame=120),  # frame_count = 120
        pres_frames=FrameInterval(start_frame=0, end_frame=120),
        output_frames=120,
        speed=PositiveRational(num=1, den=1),
    )
    assert seg_ok.output_frames == 120

    # 2. Negative: speed 1:1 with output_frames != src_frames.frame_count
    with pytest.raises(ValidationError, match="At speed 1:1, output_frames"):
        ProjectedSegment(
            segment_instance_id="seg_02",
            lineage_root_id="root_01",
            src_frames=FrameInterval(start_frame=0, end_frame=120),  # frame_count = 120
            pres_frames=FrameInterval(start_frame=0, end_frame=60),
            output_frames=60,  # 60 != 120 at speed 1:1
            speed=PositiveRational(num=1, den=1),
        )

    # 3. Positive: non-unity speed (e.g. 2:1) is not restricted by the 1:1 check
    seg_speed_2 = ProjectedSegment(
        segment_instance_id="seg_03",
        lineage_root_id="root_01",
        src_frames=FrameInterval(start_frame=0, end_frame=120),  # frame_count = 120
        pres_frames=FrameInterval(start_frame=0, end_frame=60),
        output_frames=60,  # 120 / 2 = 60
        speed=PositiveRational(num=2, den=1),
    )
    assert seg_speed_2.speed.num == 2
