"""Integration tests for M8.2 prompt-to-operation execution via ProjectTimelineService."""

from __future__ import annotations

from pathlib import Path

import pytest

from api.idempotency import FileBackedIdempotencyStore, execute_idempotent
from api.prompts.mock import DeterministicMockPromptProvider
from api.schemas import (
    CreateAnalysisSnapshotRequest,
    CreateProjectRequest,
    ExecuteInstructionRequest,
)
from api.services.projects import ProjectTimelineService
from api.storage import FileSystemProjectStore
from shared.contracts import (
    ErrorCode,
    FrameInterval,
    PositiveRational,
    SourceMedia,
    TranscriptVersion,
    WordToken,
)
from shared.contracts.operations import (
    AddBgmDuckingOp,
    AddCaptionOp,
    CutRangeOp,
    RedoOp,
    RemoveFillersOp,
    RemoveSilencesOp,
    SetSpeedOp,
    UndoOp,
)


@pytest.fixture
def project_environment(
    tmp_path: Path,
) -> tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]:
    """Initialize FileSystemProjectStore, ProjectTimelineService, and a transcribed project."""
    store_dir = tmp_path / "storage"
    p_store = FileSystemProjectStore(store_dir)
    i_store = FileBackedIdempotencyStore(store_dir)
    p_service = ProjectTimelineService(p_store, prompt_provider=DeterministicMockPromptProvider())

    project_id = "proj_prompt_int_01"
    source = SourceMedia(
        media_id="med_int_01",
        sha256="1" * 64,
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
            word_id="w_world_2",
            text="world",
            norm_text="world",
            src_frames=FrameInterval(start_frame=120, end_frame=140),
            confidence=0.97,
        ),
    ]
    transcript = TranscriptVersion(
        version=1,
        parent_version=None,
        stt_provider="whisper-base",
        words=words,
    )

    p_service.create_project(
        CreateProjectRequest(
            project_id=project_id,
            source=source,
            transcript_version=transcript,
            time_policy="current",
        )
    )
    return p_service, i_store, project_id


class TestPromptSuccessfulEdits:
    """Verify natural-language instructions successfully apply edits to the timeline."""

    def test_cut_first_seconds_applied_and_persisted(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial = p_service.get_project(project_id)
        assert initial.duration_frames == 300

        # Execute cut first 2s (60 frames at 30fps)
        req = ExecuteInstructionRequest(instruction_text="cut first 2s")
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "applied"
        assert len(res.operations) == 1
        assert isinstance(res.operations[0], CutRangeOp)
        assert res.before_duration_frames == 300
        assert res.after_duration_frames == 240
        assert res.duration_s == 8.0

        # Verify state in storage evolved
        updated = p_service.get_project(project_id)
        assert updated.duration_frames == 240
        assert updated.timeline_hash == res.timeline_hash
        assert updated.event_count == 1

    def test_set_speed_applied_and_persisted(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        req = ExecuteInstructionRequest(instruction_text="set speed to 2x")
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "applied"
        assert isinstance(res.operations[0], SetSpeedOp)
        assert res.before_duration_frames == 300
        assert res.after_duration_frames == 150
        assert res.duration_s == 5.0

        updated = p_service.get_project(project_id)
        assert updated.duration_frames == 150
        assert updated.timeline_hash == res.timeline_hash

    def test_add_caption_applied_and_persisted(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        req = ExecuteInstructionRequest(instruction_text="add caption 'Welcome' from 1s to 3s")
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "applied"
        assert isinstance(res.operations[0], AddCaptionOp)
        assert res.operations[0].text == "Welcome"

        timeline = p_service.get_timeline(project_id)
        assert len(timeline.projection.captions) == 1
        assert timeline.projection.captions[0].text == "Welcome"

    def test_sequential_prompt_edits_build_history(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment

        # Edit 1: Cut first 1s (30 frames)
        res1 = p_service.execute_instruction(
            project_id, ExecuteInstructionRequest(instruction_text="cut first 1s")
        )
        assert res1.after_duration_frames == 270

        # Edit 2: Set speed to 2x on remaining frames (270 / 2 = 135)
        res2 = p_service.execute_instruction(
            project_id, ExecuteInstructionRequest(instruction_text="set speed to 2x")
        )
        assert res2.after_duration_frames == 135

        history = p_service.get_history(project_id)
        assert len(history.audit_events) == 2
        active_branch = history.branches[history.active_branch_id]
        assert active_branch.cursor == 1
        assert len(active_branch.event_ids) == 2


class TestPromptClarifications:
    """Verify underspecified or ambiguous prompts never mutate timeline state or history."""

    def test_vague_instruction_does_not_mutate_state_or_history(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial_summary = p_service.get_project(project_id)

        req = ExecuteInstructionRequest(instruction_text="cut the video")
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "needs_clarification"
        assert not res.operations
        assert res.question is not None
        assert len(res.options) >= 2
        assert res.clarification_id is not None
        assert res.before_duration_frames == res.after_duration_frames == 300
        assert res.timeline_hash == initial_summary.timeline_hash

        # Verify zero mutation in storage
        after_summary = p_service.get_project(project_id)
        assert after_summary.timeline_hash == initial_summary.timeline_hash
        assert after_summary.event_count == 0

    def test_repeated_word_clarification_cycle(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial_hash = p_service.get_project(project_id).timeline_hash

        # "world" appears twice: prompt triggers clarification
        res1 = p_service.execute_instruction(
            project_id, ExecuteInstructionRequest(instruction_text="mute word 'world'")
        )
        assert res1.status == "needs_clarification"
        assert res1.timeline_hash == initial_hash
        clarify_id = res1.clarification_id
        assert clarify_id is not None

        # Resolve clarification with "All occurrences"
        res2 = p_service.execute_instruction(
            project_id,
            ExecuteInstructionRequest(
                instruction_text="mute word 'world'",
                clarification_id=clarify_id,
                clarification_response="All occurrences",
            ),
        )
        assert res2.status == "applied"
        assert res2.timeline_hash != initial_hash

        timeline = p_service.get_timeline(project_id)
        assert len(timeline.projection.audio_effects) == 1


class TestPromptRejections:
    """Verify invalid or unsupported instructions reject safely without state mutation."""

    def test_unsupported_instruction_rejected_without_mutation(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial = p_service.get_project(project_id)

        req = ExecuteInstructionRequest(instruction_text="convert video to 3D")
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "rejected"
        assert not res.operations
        assert res.rejection_code == ErrorCode.INVALID_REQUEST
        assert "unsupported" in (res.rejection_reason or "").lower()
        assert res.before_duration_frames == res.after_duration_frames == initial.duration_frames
        assert res.timeline_hash == initial.timeline_hash

        # Assert no events saved
        assert p_service.get_project(project_id).event_count == 0

    def test_speed_out_of_bounds_rejected_without_mutation(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial = p_service.get_project(project_id)

        req = ExecuteInstructionRequest(instruction_text="speed up by 10x")
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "rejected"
        assert res.rejection_code == ErrorCode.INVALID_REQUEST
        assert "outside" in (res.rejection_reason or "").lower()
        assert p_service.get_project(project_id).timeline_hash == initial.timeline_hash


class TestPromptEvidenceBackedOperations:
    """Verify operations requiring AnalysisSnapshot evidence fail closed when missing and record when present."""

    def test_remove_fillers_requires_snapshot_evidence(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial = p_service.get_project(project_id)

        # Calling remove fillers without snapshot ID fails closed
        req = ExecuteInstructionRequest(instruction_text="remove fillers")
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "rejected"
        assert res.rejection_code == ErrorCode.IMPOSSIBLE_OPERATION
        assert p_service.get_project(project_id).timeline_hash == initial.timeline_hash

    def test_remove_fillers_with_valid_snapshot_records_evidence(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment

        # Register real analysis snapshot
        snap = p_service.create_analysis_snapshot(
            project_id,
            CreateAnalysisSnapshotRequest(
                transcript_version=1,
                filler_word_ids=["w_um"],
            ),
        )

        req = ExecuteInstructionRequest(
            instruction_text="remove fillers",
            analysis_snapshot_id=snap.snapshot_id,
        )
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "applied"
        assert len(res.operations) == 1
        assert isinstance(res.operations[0], RemoveFillersOp)

        # Verify event evidence links snapshot to the audit event
        history = p_service.get_history(project_id)
        latest_event_id = list(history.audit_events.keys())[-1]
        linked_snap = p_service._store.get_event_evidence(project_id, latest_event_id)
        assert linked_snap == snap.snapshot_id

    def test_remove_silences_with_valid_snapshot(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment

        snap = p_service.create_analysis_snapshot(
            project_id,
            CreateAnalysisSnapshotRequest(
                silence_intervals=[FrameInterval(start_frame=50, end_frame=60)],
            ),
        )

        req = ExecuteInstructionRequest(
            instruction_text="remove silences longer than 0.5s",
            analysis_snapshot_id=snap.snapshot_id,
        )
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "applied"
        assert isinstance(res.operations[0], RemoveSilencesOp)

    def test_add_bgm_with_valid_snapshot(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment

        snap = p_service.create_analysis_snapshot(
            project_id,
            CreateAnalysisSnapshotRequest(
                available_bgm_asset_ids=["bgm_energetic", "bgm_calm"],
            ),
        )

        req = ExecuteInstructionRequest(
            instruction_text="add bgm bgm_energetic",
            analysis_snapshot_id=snap.snapshot_id,
        )
        res = p_service.execute_instruction(project_id, req)

        assert res.status == "applied"
        assert isinstance(res.operations[0], AddBgmDuckingOp)
        assert res.operations[0].bgm_asset_id == "bgm_energetic"

        timeline = p_service.get_timeline(project_id)
        assert len(timeline.projection.music_tracks) == 1
        assert timeline.projection.music_tracks[0].bgm_asset_id == "bgm_energetic"


class TestPromptHistoryOperations:
    """Verify natural-language undo and redo commands operate on timeline cursor and state."""

    def test_undo_and_redo_prompt_instructions(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial = p_service.get_project(project_id)
        assert initial.duration_frames == 300

        # Step 1: Apply cut
        res_cut = p_service.execute_instruction(
            project_id, ExecuteInstructionRequest(instruction_text="cut first 2s")
        )
        assert res_cut.status == "applied"
        assert res_cut.after_duration_frames == 240
        cut_hash = res_cut.timeline_hash

        # Step 2: Undo edit
        res_undo = p_service.execute_instruction(
            project_id, ExecuteInstructionRequest(instruction_text="undo")
        )
        assert res_undo.status == "applied"
        assert len(res_undo.operations) == 1
        assert isinstance(res_undo.operations[0], UndoOp)
        assert res_undo.after_duration_frames == 300
        # State duration and projection restored
        proj = p_service.get_project(project_id)
        assert proj.duration_frames == initial.duration_frames
        assert proj.timeline_hash == res_undo.timeline_hash

        # Step 3: Redo edit
        res_redo = p_service.execute_instruction(
            project_id, ExecuteInstructionRequest(instruction_text="redo")
        )
        assert res_redo.status == "applied"
        assert len(res_redo.operations) == 1
        assert isinstance(res_redo.operations[0], RedoOp)
        assert res_redo.after_duration_frames == 240
        assert res_redo.timeline_hash == cut_hash

    def test_undo_with_nothing_to_undo_rejects_without_mutation(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        initial = p_service.get_project(project_id)

        res = p_service.execute_instruction(
            project_id, ExecuteInstructionRequest(instruction_text="undo")
        )
        assert res.status == "rejected"
        assert not res.operations
        assert res.rejection_code == ErrorCode.NOTHING_TO_UNDO
        assert res.timeline_hash == initial.timeline_hash
        assert p_service.get_project(project_id).event_count == 0


class TestPromptIdempotencyAndConcurrency:
    """Verify idempotent replay, duplicate protection, and stale hash rejection."""

    def test_idempotent_replay_preserves_response_and_does_not_duplicate_edits(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, i_store, project_id = project_environment
        req = ExecuteInstructionRequest(instruction_text="cut first 1s")

        def run_call():
            return execute_idempotent(
                i_store,
                scope=f"instruction:{project_id}",
                raw_key="idem_key_cut_01",
                required=True,
                request_payload=req,
                operation=lambda: (
                    200,
                    p_service.execute_instruction(project_id, req).model_dump(mode="json"),
                ),
            )

        # Call 1: Original execution
        out1 = run_call()
        assert not out1.replayed
        assert out1.status_code == 200
        body1 = out1.body

        # Call 2: Replay identical request with same idempotency key
        out2 = run_call()
        assert out2.replayed
        assert out2.status_code == 200
        assert out2.body == body1

        # Confirm exactly 1 edit event was recorded in history
        history = p_service.get_history(project_id)
        assert len(history.audit_events) == 1

    def test_expected_timeline_hash_mismatch_prevents_stale_edits(
        self, project_environment: tuple[ProjectTimelineService, FileBackedIdempotencyStore, str]
    ) -> None:
        p_service, _, project_id = project_environment
        stale_hash = "f" * 64

        req = ExecuteInstructionRequest(
            instruction_text="cut first 1s",
            expected_timeline_hash=stale_hash,
        )
        with pytest.raises(Exception) as exc_info:
            p_service.execute_instruction(project_id, req)

        assert "Timeline state has changed" in str(exc_info.value)
        assert p_service.get_project(project_id).event_count == 0
