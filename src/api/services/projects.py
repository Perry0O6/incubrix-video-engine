"""Domain integration service connecting API routes to M1–M4 timeline & history engines."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from api.errors import error_detail_to_app_error
from api.prompts import DeterministicMockPromptProvider, PromptProvider
from api.schemas import (
    AnalysisSnapshotListResponse,
    AnalysisSnapshotResponse,
    CreateAnalysisSnapshotRequest,
    CreateProjectRequest,
    ExecuteInstructionRequest,
    ProjectSummaryResponse,
    RestoreEventRequest,
    SubmitOperationsRequest,
    SubmitOperationsResponse,
    TimelineHistoryResponse,
    UndoRedoRequest,
    compute_evidence_hash,
    operation_requires_evidence,
    snapshot_to_validation_context,
    verify_snapshot_integrity,
)
from api.storage import ProjectStore
from shared.canonical import compute_timeline_hash
from shared.contracts import (
    AppError,
    AuditEvent,
    BranchRecord,
    CompensateEventRecord,
    ErrorCode,
    ErrorDetail,
    HistoryStore,
    OperationRecord,
    OpType,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
    WarningItem,
)
from shared.contracts.operations import CanonicalOperation, CompensateEventOp, RedoOp, UndoOp
from shared.contracts.responses import InstructionResponse
from shared.ids import validate_id
from timeline.history import (
    HistoryResult,
    _all_compensation_ids,
    _all_operation_ids,
    _allocate_sequential_id,
    _append_event_to_history,
    _compute_suppressed_ops,
    build_genesis_state,
    record_edit,
    translate_op_lineage,
)
from timeline.reducer import apply_operation
from timeline.validation import ValidationContext, validate_operation


def _summarize_project(state: TimelineState) -> ProjectSummaryResponse:
    return ProjectSummaryResponse(
        project_id=state.project_id,
        time_policy=state.time_policy,
        source=state.source,
        active_transcript_version=state.active_transcript_version,
        active_branch_id=state.history.active_branch_id,
        event_count=len(state.history.audit_events),
        duration_frames=state.projection.duration_frames,
        duration_samples=state.projection.duration_samples,
        timeline_hash=state.timeline_hash,
    )


def _check_expected_hash(state: TimelineState, expected_hash: str | None) -> None:
    if expected_hash is not None and state.timeline_hash != expected_hash:
        raise AppError(
            ErrorCode.VERSION_CONFLICT,
            "Timeline state has changed since expected_timeline_hash was observed.",
            http_status=409,
            retryable=True,
            details={
                "expected_timeline_hash": expected_hash,
                "current_timeline_hash": state.timeline_hash,
            },
        )


def _raise_on_history_failure(result: HistoryResult) -> None:
    if result.ok:
        return
    if result.errors:
        raise error_detail_to_app_error(result.errors[0])
    raise AppError(
        ErrorCode.INVALID_REQUEST,
        "Timeline history operation was rejected.",
        http_status=400,
    )


class ProjectTimelineService:
    """Thin orchestration layer delegating all timeline logic to M1–M4 modules."""

    def __init__(
        self,
        store: ProjectStore,
        prompt_provider: PromptProvider | None = None,
    ) -> None:
        self._store = store
        self._prompt_provider = prompt_provider or DeterministicMockPromptProvider()

    def _load_or_404(self, project_id: str) -> TimelineState:
        try:
            validate_id(project_id)
        except ValueError as exc:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid project_id: {exc}",
                http_status=400,
            ) from exc
        state = self._store.get(project_id)
        if state is None:
            raise AppError(
                ErrorCode.PROJECT_NOT_FOUND,
                f"Project '{project_id}' was not found.",
                http_status=404,
                details={"project_id": project_id},
            )
        return state

    def create_project(self, request: CreateProjectRequest) -> ProjectSummaryResponse:
        tv = request.transcript_version or TranscriptVersion(
            version=1,
            parent_version=None,
            stt_provider="untranscribed",
            words=[],
        )
        seed_state = TimelineState(
            project_id=request.project_id,
            time_policy=request.time_policy,
            source=request.source,
            transcript_versions=[tv],
            active_transcript_version=tv.version,
            history=HistoryStore(
                audit_events={},
                branches={
                    "br_main": BranchRecord(branch_id="br_main", event_ids=[], cursor=-1),
                },
                active_branch_id="br_main",
            ),
            projection=TimelineProjection(
                duration_frames=0,
                duration_samples=0,
                segments=[],
            ),
            timeline_hash=request.source.sha256,
        )
        genesis = build_genesis_state(seed_state)
        final_state = genesis.model_copy(update={"timeline_hash": compute_timeline_hash(genesis)})
        with self._store.project_lock(request.project_id):
            self._store.create(final_state)
        return _summarize_project(final_state)

    def verify_initial_transcript_eligible(
        self,
        state: TimelineState,
        *,
        expected_timeline_hash: str | None = None,
    ) -> None:
        """Verify project is an untouched genesis project eligible for initial transcript v1."""
        _check_expected_hash(state, expected_timeline_hash)
        has_history = bool(state.history.audit_events) or any(
            bool(branch.event_ids) or branch.cursor != -1
            for branch in state.history.branches.values()
        )
        if has_history:
            raise AppError(
                ErrorCode.VERSION_CONFLICT,
                f"Project '{state.project_id}' already has edit history; initial transcription "
                f"is only permitted before edits.",
                http_status=409,
                details={"project_id": state.project_id, "reason": "project_already_edited"},
            )
        if (
            len(state.transcript_versions) != 1
            or state.active_transcript_version != 1
            or state.transcript_versions[0].stt_provider != "untranscribed"
            or len(state.transcript_versions[0].words) != 0
        ):
            raise AppError(
                ErrorCode.VERSION_CONFLICT,
                f"Project '{state.project_id}' already has a persisted transcript.",
                http_status=409,
                details={"project_id": state.project_id, "reason": "transcript_already_exists"},
            )

    def attach_initial_transcript(
        self,
        project_id: str,
        transcript: TranscriptVersion,
        *,
        expected_timeline_hash: str | None = None,
    ) -> TimelineState:
        """Atomically attach initial TranscriptVersion 1 on an untouched genesis project."""
        if transcript.version != 1 or transcript.parent_version is not None:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                "Initial transcript must be version 1 with parent_version=None.",
                http_status=400,
                details={"reason": "invalid_initial_transcript_version"},
            )
        with self._store.project_lock(project_id):
            state = self._load_or_404(project_id)
            self.verify_initial_transcript_eligible(
                state,
                expected_timeline_hash=expected_timeline_hash,
            )
            candidate = state.model_copy(
                update={
                    "transcript_versions": [transcript],
                    "active_transcript_version": 1,
                }
            )
            genesis = build_genesis_state(candidate)
            final_state = genesis.model_copy(
                update={"timeline_hash": compute_timeline_hash(genesis)}
            )
            self._store.save_project_edit(final_state, already_locked=True)
            return final_state

    def get_project(self, project_id: str) -> ProjectSummaryResponse:
        return _summarize_project(self._load_or_404(project_id))

    def get_timeline(self, project_id: str) -> TimelineState:
        return self._load_or_404(project_id)

    def get_history(self, project_id: str) -> TimelineHistoryResponse:
        state = self._load_or_404(project_id)
        return TimelineHistoryResponse(
            project_id=state.project_id,
            active_branch_id=state.history.active_branch_id,
            branches=dict(state.history.branches),
            audit_events=dict(state.history.audit_events),
            timeline_hash=state.timeline_hash,
        )

    def create_analysis_snapshot(
        self, project_id: str, request: CreateAnalysisSnapshotRequest
    ) -> AnalysisSnapshotResponse:
        self._load_or_404(project_id)
        snap_id = (
            request.snapshot_id
            if request.snapshot_id is not None
            else f"snap_{uuid.uuid4().hex[:12]}"
        )
        try:
            validate_id(snap_id)
        except ValueError as exc:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid snapshot_id: {exc}",
                http_status=400,
            ) from exc

        silences = (
            list(request.silence_intervals) if request.silence_intervals is not None else None
        )
        fillers_by_v: dict[str, list[str]] | None = None
        if request.filler_word_ids_by_version is not None:
            fillers_by_v = {
                str(v): sorted(set(ids)) for v, ids in request.filler_word_ids_by_version.items()
            }
        elif request.filler_word_ids is not None:
            tv = str(request.transcript_version or 1)
            fillers_by_v = {tv: sorted(set(request.filler_word_ids))}

        flat_fillers = (
            sorted(set(request.filler_word_ids)) if request.filler_word_ids is not None else None
        )
        bgm = (
            sorted(set(request.available_bgm_asset_ids))
            if request.available_bgm_asset_ids is not None
            else None
        )

        ev_hash = compute_evidence_hash(
            silence_intervals=silences,
            filler_word_ids_by_version=fillers_by_v,
            available_bgm_asset_ids=bgm,
        )

        snapshot = AnalysisSnapshotResponse(
            snapshot_id=snap_id,
            project_id=project_id,
            transcript_version=request.transcript_version,
            silence_intervals=silences,
            filler_word_ids=flat_fillers,
            filler_word_ids_by_version=fillers_by_v,
            available_bgm_asset_ids=bgm,
            evidence_hash=ev_hash,
        )
        self._store.save_analysis_snapshot(snapshot)
        return snapshot

    def get_analysis_snapshot(self, project_id: str, snapshot_id: str) -> AnalysisSnapshotResponse:
        self._load_or_404(project_id)
        try:
            validate_id(snapshot_id)
        except ValueError as exc:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Invalid snapshot_id: {exc}",
                http_status=400,
            ) from exc
        snap = self._store.get_analysis_snapshot(project_id, snapshot_id)
        if snap is None:
            raise AppError(
                ErrorCode.INVALID_REQUEST,
                f"Analysis snapshot '{snapshot_id}' not found.",
                http_status=404,
                details={"snapshot_id": snapshot_id, "reason": "snapshot_not_found"},
            )
        verify_snapshot_integrity(snap)
        return snap

    def list_analysis_snapshots(self, project_id: str) -> AnalysisSnapshotListResponse:
        self._load_or_404(project_id)
        snaps = self._store.list_analysis_snapshots(project_id)
        return AnalysisSnapshotListResponse(project_id=project_id, snapshots=snaps)

    def submit_operations(
        self, project_id: str, request: SubmitOperationsRequest
    ) -> SubmitOperationsResponse:
        with self._store.project_lock(project_id):
            state = self._load_or_404(project_id)
            _check_expected_hash(state, request.expected_timeline_hash)
            before_frames = state.projection.duration_frames

            context: ValidationContext | None = None
            if request.analysis_snapshot_id is not None:
                snap = self._store.get_analysis_snapshot(project_id, request.analysis_snapshot_id)
                if snap is None:
                    raise AppError(
                        ErrorCode.INVALID_REQUEST,
                        f"Analysis snapshot '{request.analysis_snapshot_id}' not found.",
                        http_status=404,
                        details={
                            "snapshot_id": request.analysis_snapshot_id,
                            "reason": "snapshot_not_found",
                        },
                    )
                verify_snapshot_integrity(snap)
                context = snapshot_to_validation_context(snap)

            res = record_edit(state, request.operations, request.instruction_text, context=context)
            _raise_on_history_failure(res)

            target_event_id: str | None = None
            target_snapshot_id: str | None = None
            if res.event_id is not None and request.analysis_snapshot_id is not None:
                target_event_id = res.event_id
                target_snapshot_id = request.analysis_snapshot_id

            self._store.save_project_edit(
                res.state,
                event_id=target_event_id,
                snapshot_id=target_snapshot_id,
                already_locked=True,
                prev_timeline_hash=state.timeline_hash,
            )
            return SubmitOperationsResponse(
                project_id=project_id,
                event_id=res.event_id,
                branch_id=res.branch_id or res.state.history.active_branch_id,
                before_duration_frames=before_frames,
                after_duration_frames=res.state.projection.duration_frames,
                timeline_hash=res.state.timeline_hash,
                warnings=list(res.warnings),
                timeline=res.state,
                analysis_snapshot_id=request.analysis_snapshot_id,
            )

    def execute_instruction(
        self,
        project_id: str,
        request: ExecuteInstructionRequest,
    ) -> InstructionResponse:
        """Parse natural-language instruction and apply via M1–M4 engines (M8.2)."""
        with self._store.project_lock(project_id):
            state = self._load_or_404(project_id)
            _check_expected_hash(state, request.expected_timeline_hash)

            # Retrieve real analysis snapshot if requested
            snapshot: AnalysisSnapshotResponse | None = None
            if request.analysis_snapshot_id is not None:
                snapshot = self._store.get_analysis_snapshot(
                    project_id, request.analysis_snapshot_id
                )
                if snapshot is None:
                    raise AppError(
                        ErrorCode.INVALID_REQUEST,
                        f"Analysis snapshot '{request.analysis_snapshot_id}' not found.",
                        http_status=404,
                        details={
                            "snapshot_id": request.analysis_snapshot_id,
                            "reason": "snapshot_not_found",
                        },
                    )
                verify_snapshot_integrity(snapshot)

            # Generate proposal via PromptProvider
            proposal = self._prompt_provider.propose(
                request.instruction_text,
                state,
                analysis_snapshot_id=request.analysis_snapshot_id,
                analysis_snapshot=snapshot,
                clarification_id=request.clarification_id,
                clarification_response=request.clarification_response,
            )

            fps = state.source.fps.as_fraction()
            curr_frames = state.projection.duration_frames
            curr_dur_s = float(curr_frames / fps) if fps > 0 else 0.0

            # 1. Needs Clarification (zero timeline mutation)
            if proposal.kind == "needs_clarification":
                return InstructionResponse(
                    status="needs_clarification",
                    time_policy=state.time_policy,
                    operations=[],
                    summary=proposal.summary,
                    before_duration_frames=curr_frames,
                    after_duration_frames=curr_frames,
                    duration_s=curr_dur_s,
                    warnings=[],
                    question=proposal.question,
                    options=proposal.options,
                    clarification_id=proposal.clarification_id,
                    timeline_hash=state.timeline_hash,
                )

            # 2. Rejection (zero timeline mutation)
            if proposal.kind == "rejection":
                return InstructionResponse(
                    status="rejected",
                    time_policy=state.time_policy,
                    operations=[],
                    summary=proposal.summary,
                    before_duration_frames=curr_frames,
                    after_duration_frames=curr_frames,
                    duration_s=curr_dur_s,
                    warnings=[],
                    rejection_code=proposal.rejection_code,
                    rejection_reason=proposal.rejection_reason,
                    conflicting_op_id=proposal.conflicting_op_id,
                    timeline_hash=state.timeline_hash,
                )

            # 3. History Command (undo / redo / compensate)
            if proposal.kind == "history":
                try:
                    if proposal.history_op == "undo":
                        h_res = self.undo_timeline(
                            project_id,
                            UndoRedoRequest(
                                steps=proposal.history_steps,
                                expected_timeline_hash=state.timeline_hash,
                            ),
                        )
                        h_op: CanonicalOperation = UndoOp(steps=proposal.history_steps)
                    elif proposal.history_op == "redo":
                        h_res = self.redo_timeline(
                            project_id,
                            UndoRedoRequest(
                                steps=proposal.history_steps,
                                expected_timeline_hash=state.timeline_hash,
                            ),
                        )
                        h_op = RedoOp(steps=proposal.history_steps)
                    elif proposal.history_op == "compensate":
                        if not proposal.target_event_id:
                            raise AppError(
                                ErrorCode.INVALID_REQUEST,
                                "Compensate history operation requires target_event_id.",
                                http_status=400,
                            )
                        h_res, comp_canonical = self.compensate_timeline(
                            project_id,
                            proposal.target_event_id,
                            expected_timeline_hash=state.timeline_hash,
                            instruction_text=request.instruction_text,
                        )
                        h_op = comp_canonical
                    else:
                        raise AppError(
                            ErrorCode.INVALID_REQUEST,
                            f"Unsupported history operation: {proposal.history_op}",
                            http_status=400,
                        )
                except AppError as exc:
                    return InstructionResponse(
                        status="rejected",
                        time_policy=state.time_policy,
                        operations=[],
                        summary=proposal.summary,
                        before_duration_frames=curr_frames,
                        after_duration_frames=curr_frames,
                        duration_s=curr_dur_s,
                        warnings=[],
                        rejection_code=exc.detail.code,
                        rejection_reason=exc.detail.message,
                        timeline_hash=state.timeline_hash,
                    )

                after_frames = h_res.after_duration_frames
                return InstructionResponse(
                    status="applied",
                    time_policy=state.time_policy,
                    operations=[h_op],
                    summary=proposal.summary,
                    before_duration_frames=h_res.before_duration_frames,
                    after_duration_frames=after_frames,
                    duration_s=float(after_frames / fps) if fps > 0 else 0.0,
                    warnings=h_res.warnings,
                    timeline_hash=h_res.timeline_hash,
                )

            # 4. Operations (applied via existing submit_operations)
            submit_req = SubmitOperationsRequest(
                instruction_text=request.instruction_text,
                operations=proposal.operations,
                expected_timeline_hash=state.timeline_hash,
                analysis_snapshot_id=proposal.analysis_snapshot_id,
            )
            submit_res = self.submit_operations(project_id, submit_req)
            after_frames = submit_res.after_duration_frames
            return InstructionResponse(
                status="applied",
                time_policy=state.time_policy,
                operations=proposal.canonical_operations,
                summary=proposal.summary,
                before_duration_frames=submit_res.before_duration_frames,
                after_duration_frames=after_frames,
                duration_s=float(after_frames / fps) if fps > 0 else 0.0,
                warnings=submit_res.warnings,
                timeline_hash=submit_res.timeline_hash,
            )

    def _replay_with_evidence(
        self,
        project_id: str,
        cursor_state: TimelineState,
    ) -> HistoryResult:
        base = build_genesis_state(cursor_state)
        history = cursor_state.history
        branch = history.branches[history.active_branch_id]
        active_event_ids = list(branch.event_ids[: branch.cursor + 1])
        audit_events = dict(history.audit_events)
        suppressed_ops = _compute_suppressed_ops(active_event_ids, audit_events)
        event_evidence_map = self._store.get_all_event_evidence(project_id)

        replay_events: dict[str, AuditEvent] = {}
        replay_branch_ids: list[str] = []
        replay_state = cursor_state.model_copy(
            update={
                "projection": base.projection,
                "history": HistoryStore(
                    audit_events={},
                    branches={
                        branch.branch_id: BranchRecord(
                            branch_id=branch.branch_id,
                            event_ids=[],
                            cursor=-1,
                        )
                    },
                    active_branch_id=branch.branch_id,
                ),
            }
        )

        skipped_ops: set[str] = set(suppressed_ops)
        warnings: list[WarningItem] = []

        for eid in active_event_ids:
            ev = audit_events[eid]
            if ev.event_kind == "EDIT":
                event_snapshot_id = event_evidence_map.get(eid)
                event_context: ValidationContext | None = None
                ev_requires_evidence = any(operation_requires_evidence(op) for op in ev.operations)

                if event_snapshot_id is not None:
                    snap = self._store.get_analysis_snapshot(project_id, event_snapshot_id)
                    if snap is None:
                        raise AppError(
                            ErrorCode.IMPOSSIBLE_OPERATION,
                            f"Historical analysis snapshot '{event_snapshot_id}' for event '{eid}' is missing.",
                            http_status=409,
                            details={
                                "event_id": eid,
                                "snapshot_id": event_snapshot_id,
                                "reason": "missing_historical_evidence",
                            },
                        )
                    verify_snapshot_integrity(snap)
                    event_context = snapshot_to_validation_context(snap)
                elif ev_requires_evidence:
                    raise AppError(
                        ErrorCode.IMPOSSIBLE_OPERATION,
                        f"Event '{eid}' requires analysis evidence but no snapshot was recorded.",
                        http_status=409,
                        details={"event_id": eid, "reason": "missing_historical_evidence"},
                    )

                for op in ev.operations:
                    if op.op_id in suppressed_ops:
                        continue
                    op_deps = set(op.depends_on_op_ids)
                    if op.op_type == OpType.UPDATE_CAPTION:
                        payload_deps = (
                            op.payload.get("depends_on_op_ids", [])
                            if isinstance(op.payload, dict)
                            else getattr(op.payload, "depends_on_op_ids", [])
                        )
                        op_deps.update(payload_deps)
                    blocked_deps = sorted(op_deps & skipped_ops)
                    if blocked_deps:
                        skipped_ops.add(op.op_id)
                        warnings.append(
                            WarningItem(
                                code="DEPENDENT_OPERATIONS_SKIPPED",
                                message=(
                                    f"Skipped operation '{op.op_id}' during replay because "
                                    f"dependencies {blocked_deps} were suppressed."
                                ),
                                target_id=op.op_id,
                                details={
                                    "op_id": op.op_id,
                                    "event_id": eid,
                                    "blocked_by_op_ids": blocked_deps,
                                },
                            )
                        )
                        continue

                    translated_op, unmap_reason = translate_op_lineage(op, replay_state)
                    if translated_op is None:
                        cascade_policy = "WARN_AND_SKIP_DEPENDENTS"
                        for active_eid in active_event_ids:
                            a_ev = audit_events.get(active_eid)
                            if (
                                a_ev
                                and a_ev.compensation
                                and a_ev.compensation.cascade_policy == "REJECT_IF_DEPENDENTS"
                            ):
                                cascade_policy = "REJECT_IF_DEPENDENTS"
                                break

                        if cascade_policy == "REJECT_IF_DEPENDENTS":
                            return HistoryResult(
                                ok=False,
                                state=cursor_state,
                                branch_id=branch.branch_id,
                                warnings=tuple(warnings),
                                errors=(
                                    ErrorDetail(
                                        code=ErrorCode.DEPENDENCY_CONFLICT,
                                        message=(
                                            f"Operation '{op.op_id}' could not be safely "
                                            f"mapped to active timeline: {unmap_reason}"
                                        ),
                                        op_id=op.op_id,
                                    ),
                                ),
                            )
                        else:
                            skipped_ops.add(op.op_id)
                            warnings.append(
                                WarningItem(
                                    code="DEPENDENT_OPERATIONS_SKIPPED",
                                    message=(
                                        f"Skipped operation '{op.op_id}' during replay because "
                                        f"target source range is missing or incomplete: {unmap_reason}"
                                    ),
                                    target_id=op.op_id,
                                    details={"op_id": op.op_id, "reason": unmap_reason},
                                )
                            )
                            continue

                    step = apply_operation(translated_op, replay_state, context=event_context)
                    warnings.extend(step.warnings)
                    if not step.ok:
                        return HistoryResult(
                            ok=False,
                            state=cursor_state,
                            branch_id=branch.branch_id,
                            warnings=tuple(warnings),
                            errors=step.errors,
                        )
                    replay_state = step.state

            replay_events[eid] = ev.model_copy(update={"branch_id": branch.branch_id})
            replay_branch_ids.append(eid)
            prefix_history = HistoryStore(
                audit_events=dict(replay_events),
                branches={
                    branch.branch_id: BranchRecord(
                        branch_id=branch.branch_id,
                        event_ids=list(replay_branch_ids),
                        cursor=len(replay_branch_ids) - 1,
                    )
                },
                active_branch_id=branch.branch_id,
            )
            replay_state = replay_state.model_copy(update={"history": prefix_history})

        unhashed_final = cursor_state.model_copy(update={"projection": replay_state.projection})
        final_hash = compute_timeline_hash(unhashed_final)
        final_state = unhashed_final.model_copy(update={"timeline_hash": final_hash})
        return HistoryResult(
            ok=True,
            state=final_state,
            branch_id=branch.branch_id,
            warnings=tuple(warnings),
            errors=(),
        )

    def undo_timeline(self, project_id: str, request: UndoRedoRequest) -> SubmitOperationsResponse:
        with self._store.project_lock(project_id):
            state = self._load_or_404(project_id)
            _check_expected_hash(state, request.expected_timeline_hash)
            before_frames = state.projection.duration_frames

            branch = state.history.branches[state.history.active_branch_id]
            undoable = branch.cursor + 1
            if undoable <= 0 or request.steps > undoable:
                raise AppError(
                    ErrorCode.NOTHING_TO_UNDO,
                    f"UNDO requested {request.steps} step(s), but only {undoable} "
                    f"event(s) can be undone on branch '{branch.branch_id}'.",
                    http_status=400,
                    details={
                        "branch_id": branch.branch_id,
                        "cursor": branch.cursor,
                        "requested_steps": request.steps,
                    },
                )

            new_branch = branch.model_copy(update={"cursor": branch.cursor - request.steps})
            new_branches = dict(state.history.branches)
            new_branches[branch.branch_id] = new_branch
            new_history = state.history.model_copy(update={"branches": new_branches})
            cursor_state = state.model_copy(update={"history": new_history})

            res = self._replay_with_evidence(project_id, cursor_state)
            _raise_on_history_failure(res)
            self._store.save(res.state)
            return SubmitOperationsResponse(
                project_id=project_id,
                event_id=res.event_id,
                branch_id=res.branch_id or res.state.history.active_branch_id,
                before_duration_frames=before_frames,
                after_duration_frames=res.state.projection.duration_frames,
                timeline_hash=res.state.timeline_hash,
                warnings=list(res.warnings),
                timeline=res.state,
            )

    def redo_timeline(self, project_id: str, request: UndoRedoRequest) -> SubmitOperationsResponse:
        with self._store.project_lock(project_id):
            state = self._load_or_404(project_id)
            _check_expected_hash(state, request.expected_timeline_hash)
            before_frames = state.projection.duration_frames

            branch = state.history.branches[state.history.active_branch_id]
            redoable = (len(branch.event_ids) - 1) - branch.cursor
            if redoable <= 0 or request.steps > redoable:
                raise AppError(
                    ErrorCode.NOTHING_TO_REDO,
                    f"REDO requested {request.steps} step(s), but only {redoable} "
                    f"event(s) can be redone on branch '{branch.branch_id}'.",
                    http_status=400,
                    details={
                        "branch_id": branch.branch_id,
                        "cursor": branch.cursor,
                        "requested_steps": request.steps,
                    },
                )

            new_branch = branch.model_copy(update={"cursor": branch.cursor + request.steps})
            new_branches = dict(state.history.branches)
            new_branches[branch.branch_id] = new_branch
            new_history = state.history.model_copy(update={"branches": new_branches})
            cursor_state = state.model_copy(update={"history": new_history})

            res = self._replay_with_evidence(project_id, cursor_state)
            _raise_on_history_failure(res)
            self._store.save(res.state)
            return SubmitOperationsResponse(
                project_id=project_id,
                event_id=res.event_id,
                branch_id=res.branch_id or res.state.history.active_branch_id,
                before_duration_frames=before_frames,
                after_duration_frames=res.state.projection.duration_frames,
                timeline_hash=res.state.timeline_hash,
                warnings=list(res.warnings),
                timeline=res.state,
            )

    def restore_timeline(
        self, project_id: str, request: RestoreEventRequest
    ) -> SubmitOperationsResponse:
        with self._store.project_lock(project_id):
            state = self._load_or_404(project_id)
            _check_expected_hash(state, request.expected_timeline_hash)
            before_frames = state.projection.duration_frames

            branch = state.history.branches[state.history.active_branch_id]
            if (
                request.target_event_id is not None
                and request.target_event_id not in branch.event_ids
            ):
                raise AppError(
                    ErrorCode.EVENT_NOT_FOUND,
                    f"Restore target event '{request.target_event_id}' not found on active "
                    f"branch '{branch.branch_id}'.",
                    http_status=404,
                    details={
                        "target_event_id": request.target_event_id,
                        "branch_id": branch.branch_id,
                    },
                )

            new_cursor = (
                branch.event_ids.index(request.target_event_id)
                if request.target_event_id is not None
                else -1
            )
            new_branch = branch.model_copy(update={"cursor": new_cursor})
            new_branches = dict(state.history.branches)
            new_branches[branch.branch_id] = new_branch
            new_history = state.history.model_copy(update={"branches": new_branches})
            cursor_state = state.model_copy(update={"history": new_history})

            res = self._replay_with_evidence(project_id, cursor_state)
            _raise_on_history_failure(res)
            self._store.save(res.state)
            return SubmitOperationsResponse(
                project_id=project_id,
                event_id=res.event_id,
                branch_id=res.branch_id or res.state.history.active_branch_id,
                before_duration_frames=before_frames,
                after_duration_frames=res.state.projection.duration_frames,
                timeline_hash=res.state.timeline_hash,
                warnings=list(res.warnings),
                timeline=res.state,
            )

    def compensate_timeline(
        self,
        project_id: str,
        target_event_id: str,
        *,
        mode: str = "SUPPRESS",
        target_op_ids: Sequence[str] | None = None,
        cascade_policy: str = "WARN_AND_SKIP_DEPENDENTS",
        instruction_text: str = "Compensate event",
        expected_timeline_hash: str | None = None,
    ) -> tuple[SubmitOperationsResponse, CompensateEventOp]:
        with self._store.project_lock(project_id):
            state = self._load_or_404(project_id)
            _check_expected_hash(state, expected_timeline_hash)
            before_frames = state.projection.duration_frames

            branch = state.history.branches[state.history.active_branch_id]
            active_event_ids = list(branch.event_ids[: branch.cursor + 1])
            if target_event_id not in active_event_ids:
                raise AppError(
                    ErrorCode.EVENT_NOT_FOUND,
                    f"Compensate target event '{target_event_id}' not found on active "
                    f"branch '{branch.branch_id}' within current cursor.",
                    http_status=404,
                    details={
                        "target_event_id": target_event_id,
                        "branch_id": branch.branch_id,
                    },
                )

            # Check if target event is already suppressed
            suppressed = _compute_suppressed_ops(active_event_ids, state.history.audit_events)
            target_ev = state.history.audit_events[target_event_id]
            if (
                mode == "SUPPRESS"
                and target_ev.operations
                and all(op.op_id in suppressed for op in target_ev.operations)
            ):
                raise AppError(
                    ErrorCode.IMPOSSIBLE_OPERATION,
                    f"Target event '{target_event_id}' is already suppressed.",
                    http_status=409,
                    details={"target_event_id": target_event_id},
                )

            comp_id = _allocate_sequential_id("comp", _all_compensation_ids(state.history))
            op_id = _allocate_sequential_id("cmd_comp", _all_operation_ids(state.history))
            payload: dict[str, object] = {
                "compensation_id": comp_id,
                "target_event_id": target_event_id,
                "mode": mode,
                "cascade_policy": cascade_policy,
            }
            if target_op_ids is not None:
                payload["target_op_ids"] = list(target_op_ids)

            comp_op = OperationRecord(op_id=op_id, op_type=OpType.COMPENSATE_EVENT, payload=payload)
            val = validate_operation(comp_op, state)
            if not val.valid:
                err = val.errors[0] if val.errors else None
                msg = err.message if err else "Validation failed for compensate operation"
                code = err.code if err else ErrorCode.INVALID_REQUEST
                raise AppError(code, msg, http_status=400)

            comp_record = CompensateEventRecord(
                compensation_id=comp_id,
                target_event_id=target_event_id,
                target_op_ids=list(target_op_ids) if target_op_ids is not None else None,
                mode=mode,  # type: ignore[arg-type]
                cascade_policy=cascade_policy,  # type: ignore[arg-type]
            )
            new_history, new_event_id, _target_branch_id = _append_event_to_history(
                state.history,
                event_kind="COMPENSATE_EVENT",
                instruction_text=instruction_text,
                compensation=comp_record,
            )
            next_state = state.model_copy(update={"history": new_history})

            res = self._replay_with_evidence(project_id, next_state)
            _raise_on_history_failure(res)
            self._store.save(res.state)

            canonical_op = CompensateEventOp(
                compensation_id=comp_id,
                target_event_id=target_event_id,
                target_op_ids=list(target_op_ids) if target_op_ids is not None else None,
                mode=mode,  # type: ignore[arg-type]
                cascade_policy=cascade_policy,  # type: ignore[arg-type]
            )
            resp = SubmitOperationsResponse(
                project_id=project_id,
                event_id=new_event_id,
                branch_id=res.branch_id or res.state.history.active_branch_id,
                before_duration_frames=before_frames,
                after_duration_frames=res.state.projection.duration_frames,
                timeline_hash=res.state.timeline_hash,
                warnings=list(res.warnings),
                timeline=res.state,
            )
            return resp, canonical_op
