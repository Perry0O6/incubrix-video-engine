"""Deterministic mock natural-language instruction engine (M8.2 Checkpoint 2)."""

from __future__ import annotations

import hashlib
import re
from fractions import Fraction
from typing import Any

from api.prompts.base import InstructionProposal, PromptProvider
from api.schemas import AnalysisSnapshotResponse, verify_snapshot_integrity
from shared.contracts import (
    AppError,
    AuditEvent,
    ErrorCode,
    FrameInterval,
    OperationRecord,
    OpType,
    PositiveRational,
    TimelineState,
    WordToken,
)
from shared.contracts.models import CaptionStyle, OccurrenceSlice
from shared.contracts.operations import (
    AddBgmDuckingOp,
    AddCaptionOp,
    AutoCaptionOp,
    BleepWordsOp,
    CanonicalOperation,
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
from timeline.history import _compute_suppressed_ops
from timeline.projection import map_presentation_boundary_to_source


def _make_id(prefix: str, *keys: Any) -> str:
    """Generate a deterministic identifier matching ID_PATTERN."""
    seed = ":".join(str(k) for k in keys)
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


NAMED_COLORS: dict[str, str] = {
    "red": "#ff0000",
    "green": "#00ff00",
    "blue": "#0000ff",
    "white": "#ffffff",
    "black": "#000000",
    "yellow": "#ffff00",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
    "orange": "#ffa500",
    "purple": "#800080",
    "gray": "#808080",
    "grey": "#808080",
}


def _parse_time_spec_to_seconds(val: str) -> float:
    """Parse time string like '1:30', '90', '12.5s' into seconds."""
    clean = val.strip().lower().rstrip("s").rstrip("sec")
    if ":" in clean:
        parts = clean.split(":")
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    return float(clean)


def _build_op_record(
    op_id: str,
    canonical_op: CanonicalOperation,
    *,
    depends_on_op_ids: list[str] | None = None,
) -> OperationRecord:
    """Wrap a typed CanonicalOperation into a validated OperationRecord."""
    return OperationRecord(
        op_id=op_id,
        op_type=OpType(canonical_op.op_type),
        depends_on_op_ids=depends_on_op_ids or [],
        payload=canonical_op.model_dump(mode="json"),
    )


def _find_cut_candidates(
    state: TimelineState, keyword: str | None = None
) -> list[tuple[str, AuditEvent]]:
    """Identify active-branch cut events that removed content matching keyword or intro."""
    active_branch = state.history.branches.get(state.history.active_branch_id)
    if not active_branch:
        return []
    active_event_ids = list(active_branch.event_ids[: active_branch.cursor + 1])
    audit_events = state.history.audit_events
    suppressed_ops = _compute_suppressed_ops(active_event_ids, audit_events)

    candidates: list[tuple[str, AuditEvent]] = []
    for eid in active_event_ids:
        ev = audit_events.get(eid)
        if not ev or ev.event_kind != "EDIT":
            continue
        for op in ev.operations:
            if op.op_type == OpType.CUT_RANGE:
                if op.op_id in suppressed_ops:
                    continue  # already suppressed/compensated
                txt = (ev.instruction_text or "").lower()
                slices = op.payload.get("target_slices", [])
                starts_at_zero = any(
                    (
                        s.get("src_frames", {}).get("start_frame") == 0
                        if isinstance(s, dict)
                        else getattr(getattr(s, "src_frames", None), "start_frame", None) == 0
                    )
                    for s in slices
                )
                if keyword in ("intro", "beginning", "start", None):
                    if starts_at_zero or any(
                        k in txt for k in ("intro", "beginning", "start", "first")
                    ):
                        candidates.append((eid, ev))
                        break
                elif keyword and keyword in txt:
                    candidates.append((eid, ev))
                    break
    return candidates


class DeterministicMockPromptProvider(PromptProvider):
    """Deterministic natural language instruction parser for M8.2.

    Translates supported natural-language editing instructions into strictly typed
    InstructionProposal objects without mutating timeline state.
    """

    def propose(
        self,
        instruction: str,
        state: TimelineState,
        *,
        analysis_snapshot_id: str | None = None,
        analysis_snapshot: AnalysisSnapshotResponse | None = None,
        clarification_id: str | None = None,
        clarification_response: str | None = None,
    ) -> InstructionProposal:
        """Parse natural language instruction into an InstructionProposal."""
        clean_text = instruction.strip()
        if not clean_text:
            return InstructionProposal(
                kind="rejection",
                summary="Empty instruction text",
                rejection_code=ErrorCode.INVALID_REQUEST,
                rejection_reason="Instruction text cannot be empty.",
            )

        # Snapshot consistency: if both ID and object are supplied, require exact match
        if (
            analysis_snapshot_id is not None
            and analysis_snapshot is not None
            and analysis_snapshot_id != analysis_snapshot.snapshot_id
        ):
            return InstructionProposal(
                kind="rejection",
                summary="Analysis snapshot ID mismatch",
                rejection_code=ErrorCode.INVALID_REQUEST,
                rejection_reason=(
                    f"Provided analysis_snapshot_id '{analysis_snapshot_id}' does not match "
                    f"analysis_snapshot.snapshot_id '{analysis_snapshot.snapshot_id}'."
                ),
            )

        # Integrity verification if snapshot is provided
        if analysis_snapshot is not None:
            try:
                verify_snapshot_integrity(analysis_snapshot)
            except AppError as exc:
                return InstructionProposal(
                    kind="rejection",
                    summary="Corrupt analysis snapshot evidence",
                    rejection_code=exc.detail.code,
                    rejection_reason=f"Analysis snapshot integrity check failed: {exc.detail.message}",
                )

        lower = clean_text.lower()

        # 1. History Commands (Undo / Redo)
        undo_match = re.match(r"^undo(?:\s+last\s+edit)?(?:\s+(\d+)\s*steps?)?$", lower)
        if undo_match:
            steps = int(undo_match.group(1)) if undo_match.group(1) else 1
            return InstructionProposal(
                kind="history",
                summary=f"Undo last {steps} edit(s)",
                history_op="undo",
                history_steps=steps,
            )

        redo_match = re.match(r"^redo(?:\s+edit)?(?:\s+(\d+)\s*steps?)?$", lower)
        if redo_match:
            steps = int(redo_match.group(1)) if redo_match.group(1) else 1
            return InstructionProposal(
                kind="history",
                summary=f"Redo {steps} edit(s)",
                history_op="redo",
                history_steps=steps,
            )

        # 1b. Selective Restoration / Compensate Commands
        # Matches "Actually, put the intro back", "Put the intro back", "Restore the deleted intro",
        # "Restore the intro", "Put back the intro", "Bring back the intro", "Restore intro", etc.
        intro_restore_patterns = (
            r"^(?:actually,?\s+)?(?:please\s+)?(?:"
            r"put\s+(?:back\s+)?(?:the\s+)?intro(?:\s+back)?|"
            r"restore\s+(?:the\s+)?(?:deleted\s+)?intro|"
            r"bring\s+back\s+(?:the\s+)?intro|"
            r"undelete\s+(?:the\s+)?intro|"
            r"put\s+(?:back\s+)?(?:the\s+)?beginning(?:\s+back)?|"
            r"restore\s+(?:the\s+)?(?:deleted\s+)?beginning"
            r")$"
        )
        is_restore_intro = bool(re.match(intro_restore_patterns, lower))
        is_clarify_restore = bool(clarification_id and "restore_intro" in clarification_id)

        if is_restore_intro or is_clarify_restore:
            candidates = _find_cut_candidates(state, "intro")
            if not candidates:
                return InstructionProposal(
                    kind="rejection",
                    summary="No deleted intro event found",
                    rejection_code=ErrorCode.EVENT_NOT_FOUND,
                    rejection_reason="No active deleted intro event was found to restore on the timeline.",
                )

            target_eid: str | None = None
            if len(candidates) == 1:
                target_eid = candidates[0][0]
            elif clarification_response:
                resp_lower = clarification_response.strip().lower()
                for eid, ev in candidates:
                    if eid.lower() in resp_lower or (
                        ev.instruction_text and ev.instruction_text.lower() in resp_lower
                    ):
                        target_eid = eid
                        break
                if target_eid is None:
                    if "1" in resp_lower or "first" in resp_lower:
                        target_eid = candidates[0][0]
                    elif "2" in resp_lower or "second" in resp_lower:
                        target_eid = candidates[1][0]
                if target_eid is None:
                    return InstructionProposal(
                        kind="rejection",
                        summary="Unmatched clarification response",
                        rejection_code=ErrorCode.EVENT_NOT_FOUND,
                        rejection_reason=f"Clarification response '{clarification_response}' did not match any intro cut event.",
                    )
            else:
                options = [f"Restore event {eid}: {ev.instruction_text}" for eid, ev in candidates]
                return InstructionProposal(
                    kind="needs_clarification",
                    summary="Multiple intro cuts found. Please clarify which event to restore.",
                    question="Multiple cut events affected the intro. Which event would you like to restore?",
                    options=options,
                    clarification_id=_make_id("clarify", state.project_id, "restore_intro"),
                )

            return InstructionProposal(
                kind="history",
                summary=f"Restore deleted intro by compensating event {target_eid}",
                history_op="compensate",
                target_event_id=target_eid,
            )

        # 1c. Explicit Event Restoration / Reversion
        # Matches "restore event ev_...", "compensate event ev_..."
        event_comp_match = re.match(
            r"^(?:actually,?\s+)?(?:please\s+)?(?:restore|compensate|revert|undo)\s+(?:event\s+)?([a-zA-Z0-9_\-]+)$",
            lower,
        )
        if event_comp_match:
            candidate_id = event_comp_match.group(1)
            active_branch = state.history.branches.get(state.history.active_branch_id)
            active_eids = (
                list(active_branch.event_ids[: active_branch.cursor + 1]) if active_branch else []
            )
            if candidate_id in active_eids:
                return InstructionProposal(
                    kind="history",
                    summary=f"Compensate event {candidate_id}",
                    history_op="compensate",
                    target_event_id=candidate_id,
                )
            elif candidate_id in state.history.audit_events:
                return InstructionProposal(
                    kind="rejection",
                    summary=f"Event '{candidate_id}' is not on active branch cursor",
                    rejection_code=ErrorCode.EVENT_NOT_FOUND,
                    rejection_reason=f"Event '{candidate_id}' is not currently active on branch '{state.history.active_branch_id}'.",
                )

        # 2. Vague / Under-specified Instructions requiring clarification
        if lower in ("cut", "cut video", "cut the video", "trim", "trim video"):
            return InstructionProposal(
                kind="needs_clarification",
                summary="Clarify cut time range",
                question="What part of the video would you like to cut?",
                options=["Cut first 5 seconds", "Cut last 5 seconds", "Cut specific frame range"],
                clarification_id=_make_id("clarify", state.project_id, "cut_range"),
            )

        if lower in ("delete", "delete something", "remove something"):
            return InstructionProposal(
                kind="needs_clarification",
                summary="Clarify deletion target",
                question="What would you like to delete?",
                options=[
                    "Delete filler words",
                    "Delete pauses / silences",
                    "Cut a specific segment",
                ],
                clarification_id=_make_id("clarify", state.project_id, "delete_target"),
            )

        if lower in ("mute", "mute word", "mute a word"):
            return InstructionProposal(
                kind="needs_clarification",
                summary="Clarify mute target word",
                question="Which word would you like to mute?",
                options=["Specify word from transcript", "Cancel"],
                clarification_id=_make_id("clarify", state.project_id, "mute_target"),
            )

        if lower in ("bleep", "bleep word", "bleep a word"):
            return InstructionProposal(
                kind="needs_clarification",
                summary="Clarify bleep target word",
                question="Which word would you like to bleep?",
                options=["Specify word from transcript", "Cancel"],
                clarification_id=_make_id("clarify", state.project_id, "bleep_target"),
            )

        if lower in ("speed", "set speed", "change speed", "speed up", "slow down"):
            return InstructionProposal(
                kind="needs_clarification",
                summary="Clarify speed multiplier",
                question="What speed multiplier would you like to set?",
                options=["2x (speed up)", "1.5x (speed up)", "0.5x (slow down)"],
                clarification_id=_make_id("clarify", state.project_id, "speed_mult"),
            )

        fps = state.source.fps.as_fraction()
        total_pres_frames = state.projection.duration_frames

        # 3. Cut / Trim instructions
        cut_first_s = re.match(
            r"^(?:cut|trim)\s+(?:the\s+)?first\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)(?:\s+snap(?:\s+to\s+silence)?)?$",
            lower,
        )
        cut_last_s = re.match(
            r"^cut\s+(?:the\s+)?last\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)(?:\s+snap(?:\s+to\s+silence)?)?$",
            lower,
        )
        cut_first_f = re.match(
            r"^(?:cut|trim)\s+(?:the\s+)?first\s+(\d+)\s*(?:f|frames?)(?:\s+snap(?:\s+to\s+silence)?)?$",
            lower,
        )
        cut_range_f = re.match(
            r"^cut\s+frames?\s+(\d+)\s*(?:to|-)\s*(\d+)(?:\s+snap(?:\s+to\s+silence)?)?$",
            lower,
        )
        cut_range_s = re.match(
            r"^cut\s+(?:from\s+)?(\d+(?:\.\d+)?)\s*(?:s|sec)?\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)(?:\s+snap(?:\s+to\s+silence)?)?$",
            lower,
        )

        if cut_first_s or cut_last_s or cut_first_f or cut_range_f or cut_range_s:
            if not state.projection.segments:
                return InstructionProposal(
                    kind="rejection",
                    summary="Timeline is empty",
                    rejection_code=ErrorCode.EMPTY_TIMELINE_REJECTED,
                    rejection_reason="Timeline has no active segments to cut.",
                )

            start_f = 0
            end_f = 0
            if cut_first_s:
                sec = float(cut_first_s.group(1))
                start_f = 0
                end_f = min(total_pres_frames, round(sec * fps))
            elif cut_last_s:
                sec = float(cut_last_s.group(1))
                end_f = total_pres_frames
                start_f = max(0, total_pres_frames - round(sec * fps))
            elif cut_first_f:
                start_f = 0
                end_f = min(total_pres_frames, int(cut_first_f.group(1)))
            elif cut_range_f:
                start_f = int(cut_range_f.group(1))
                end_f = min(total_pres_frames, int(cut_range_f.group(2)))
            elif cut_range_s:
                s1 = float(cut_range_s.group(1))
                s2 = float(cut_range_s.group(2))
                start_f = round(s1 * fps)
                end_f = min(total_pres_frames, round(s2 * fps))

            if start_f >= end_f:
                return InstructionProposal(
                    kind="rejection",
                    summary="Invalid cut frame interval",
                    rejection_code=ErrorCode.INVALID_TIME_RANGE,
                    rejection_reason=f"Cut range [{start_f}, {end_f}) is empty or invalid.",
                )

            slices = self._map_pres_range_to_slices(state, start_f, end_f)
            if not slices:
                return InstructionProposal(
                    kind="rejection",
                    summary="Cut range does not overlap segments",
                    rejection_code=ErrorCode.INVALID_TIME_RANGE,
                    rejection_reason=f"Cut range [{start_f}, {end_f}) does not overlap any active segments.",
                )

            snap_to_silence = "snap" in lower
            if snap_to_silence and (
                analysis_snapshot is None or not analysis_snapshot.silence_intervals
            ):
                return InstructionProposal(
                    kind="rejection",
                    summary="Missing silence evidence for snap-to-silence",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason="Cutting with snap_to_silence requires an AnalysisSnapshot with silence intervals.",
                )

            op = CutRangeOp(target_slices=slices, snap_to_silence=snap_to_silence)
            op_id = _make_id("op_cut", state.project_id, start_f, end_f)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Cut presentation frames [{start_f}, {end_f}) ({state.time_policy} time policy)",
                operations=[record],
                canonical_operations=[op],
                analysis_snapshot_id=analysis_snapshot_id if snap_to_silence else None,
            )

        # Cut word / topic instruction (e.g. "remove the part about pricing" or "cut the part about pricing")
        cut_topic_match = re.match(
            r"^(?:remove|cut)\s+(?:the\s+(?:part|section|segment)\s+about\s+|about\s+|section\s+about\s+)['\"]?([a-zA-Z0-9_\'-]+)['\"]?$",
            lower,
        )
        if cut_topic_match:
            raw_target = cut_topic_match.group(1).strip("'\"")
            if raw_target not in (
                "intro",
                "outro",
                "first",
                "last",
                "everything",
                "all",
                "frames",
                "seconds",
                "sec",
                "word",
            ):
                return self._handle_cut_topic(
                    target_topic=raw_target,
                    state=state,
                    clarification_id=clarification_id,
                    clarification_response=clarification_response,
                )

        # 4. Keep Only Range instructions
        keep_range_f = re.match(r"^keep\s+only\s+frames?\s+(\d+)\s*(?:to|-)\s*(\d+)$", lower)
        keep_first_s = re.match(
            r"^keep\s+only\s+first\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)$", lower
        )
        keep_range_s = re.match(
            r"^keep\s+only\s+(?:from\s+)?(\d+(?:\.\d+)?)\s*(?:s|sec)?\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?)$",
            lower,
        )

        if keep_range_f or keep_first_s or keep_range_s:
            if not state.projection.segments:
                return InstructionProposal(
                    kind="rejection",
                    summary="Timeline is empty",
                    rejection_code=ErrorCode.EMPTY_TIMELINE_REJECTED,
                    rejection_reason="Timeline has no active segments to keep.",
                )

            start_f = 0
            end_f = 0
            if keep_range_f:
                start_f = int(keep_range_f.group(1))
                end_f = min(total_pres_frames, int(keep_range_f.group(2)))
            elif keep_first_s:
                sec = float(keep_first_s.group(1))
                start_f = 0
                end_f = min(total_pres_frames, round(sec * fps))
            elif keep_range_s:
                s1 = float(keep_range_s.group(1))
                s2 = float(keep_range_s.group(2))
                start_f = round(s1 * fps)
                end_f = min(total_pres_frames, round(s2 * fps))

            if start_f >= end_f:
                return InstructionProposal(
                    kind="rejection",
                    summary="Invalid keep frame interval",
                    rejection_code=ErrorCode.INVALID_TIME_RANGE,
                    rejection_reason=f"Keep range [{start_f}, {end_f}) is empty or invalid.",
                )

            slices = self._map_pres_range_to_slices(state, start_f, end_f)
            if not slices:
                return InstructionProposal(
                    kind="rejection",
                    summary="Keep range does not overlap segments",
                    rejection_code=ErrorCode.INVALID_TIME_RANGE,
                    rejection_reason=f"Keep range [{start_f}, {end_f}) does not overlap any active segments.",
                )

            op = KeepOnlyRangeOp(target_slices=slices)
            op_id = _make_id("op_keep", state.project_id, start_f, end_f)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Keep only presentation frames [{start_f}, {end_f})",
                operations=[record],
                canonical_operations=[op],
            )

        # 5. Set Speed instructions
        speed_range_match1 = re.match(
            r"^(?:speed\s*up|slow\s*down|set\s+speed)\s+(?:from\s+)?(\d+(?::\d+)?(?:\.\d+)?)\s*(?:s|sec)?\s*(?:to|-)\s*(\d+(?::\d+)?(?:\.\d+)?)\s*(?:s|sec)?\s*(?:by|to)\s*(\d+(?:\.\d+)?)\s*x?$",
            lower,
        )
        speed_range_match2 = re.match(
            r"^(?:(?:set\s+)?speed\s+(?:to\s+)?|speed\s*up\s*(?:by\s+)?|slow\s*down\s*(?:to\s+|by\s+)?)(\d+(?:\.\d+)?)\s*x?\s+(?:from\s+)?(\d+(?::\d+)?(?:\.\d+)?)\s*(?:s|sec)?\s*(?:to|-)\s*(\d+(?::\d+)?(?:\.\d+)?)\s*(?:s|sec)?$",
            lower,
        )
        speed_match = re.match(
            r"^(?:(?:set\s+)?speed\s+(?:to\s+)?|speed\s*up\s*(?:by\s+)?|slow\s*down\s*(?:to\s+|by\s+)?)(\d+(?:\.\d+)?)\s*x?(?:\s+(?:on|for)\s+segment\s+(\d+))?$",
            lower,
        )
        if speed_range_match1 or speed_range_match2:
            if speed_range_match1:
                s1_raw, s2_raw, mult_raw = speed_range_match1.groups()
            else:
                mult_raw, s1_raw, s2_raw = speed_range_match2.groups()
            mult_val = float(mult_raw)
            frac = Fraction(mult_val).limit_denominator(100)
            if frac < Fraction(1, 4) or frac > Fraction(4, 1):
                return InstructionProposal(
                    kind="rejection",
                    summary="Speed multiplier out of bounds",
                    rejection_code=ErrorCode.INVALID_REQUEST,
                    rejection_reason=f"Playback speed {mult_val}x is outside allowed range [1/4, 4/1] ([0.25x, 4.0x]).",
                )
            speed = PositiveRational(num=frac.numerator, den=frac.denominator)
            s1_sec = _parse_time_spec_to_seconds(s1_raw)
            s2_sec = _parse_time_spec_to_seconds(s2_raw)
            start_f = round(s1_sec * fps)
            end_f = min(total_pres_frames, round(s2_sec * fps))
            if start_f >= end_f:
                return InstructionProposal(
                    kind="rejection",
                    summary="Invalid speed frame interval",
                    rejection_code=ErrorCode.INVALID_TIME_RANGE,
                    rejection_reason=f"Speed range [{start_f}, {end_f}) is empty or invalid.",
                )
            target_slices = self._map_pres_range_to_slices(state, start_f, end_f)
            if not target_slices:
                return InstructionProposal(
                    kind="rejection",
                    summary="Speed range does not overlap segments",
                    rejection_code=ErrorCode.INVALID_TIME_RANGE,
                    rejection_reason=f"Speed range [{start_f}, {end_f}) does not overlap any active segments.",
                )
            op = SetSpeedOp(target_slices=target_slices, speed=speed)
            op_id = _make_id(
                "op_speed", state.project_id, start_f, end_f, frac.numerator, frac.denominator
            )
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Set playback speed to {mult_val}x from {s1_raw} to {s2_raw} ({state.time_policy} time policy)",
                operations=[record],
                canonical_operations=[op],
            )
        elif speed_match:
            mult_val = float(speed_match.group(1))
            frac = Fraction(mult_val).limit_denominator(100)
            if frac < Fraction(1, 4) or frac > Fraction(4, 1):
                return InstructionProposal(
                    kind="rejection",
                    summary="Speed multiplier out of bounds",
                    rejection_code=ErrorCode.INVALID_REQUEST,
                    rejection_reason=f"Playback speed {mult_val}x is outside allowed range [1/4, 4/1] ([0.25x, 4.0x]).",
                )

            speed = PositiveRational(num=frac.numerator, den=frac.denominator)
            seg_idx_str = speed_match.group(2)
            if seg_idx_str:
                seg_idx = int(seg_idx_str) - 1
                if seg_idx < 0 or seg_idx >= len(state.projection.segments):
                    return InstructionProposal(
                        kind="rejection",
                        summary="Segment index out of range",
                        rejection_code=ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
                        rejection_reason=f"Segment index {int(seg_idx_str)} is out of range (total segments: {len(state.projection.segments)}).",
                    )
                target_seg = state.projection.segments[seg_idx]
                target_slices = [
                    OccurrenceSlice(
                        segment_instance_id=target_seg.segment_instance_id,
                        src_frames=target_seg.src_frames,
                    )
                ]
            else:
                target_slices = [
                    OccurrenceSlice(
                        segment_instance_id=s.segment_instance_id,
                        src_frames=s.src_frames,
                    )
                    for s in state.projection.segments
                ]

            if not target_slices:
                return InstructionProposal(
                    kind="rejection",
                    summary="No active segments for speed adjustment",
                    rejection_code=ErrorCode.EMPTY_TIMELINE_REJECTED,
                    rejection_reason="Timeline has no active segments to adjust speed.",
                )

            op = SetSpeedOp(target_slices=target_slices, speed=speed)
            op_id = _make_id("op_speed", state.project_id, frac.numerator, frac.denominator)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Set playback speed to {mult_val}x",
                operations=[record],
                canonical_operations=[op],
            )

        # 6. Reorder Segments instructions
        reorder_match = re.match(
            r"^(?:move|reorder)\s+segment\s+(\d+)\s+(?:to\s+)?before\s+(?:segment\s+)?(\d+)$",
            lower,
        )
        if reorder_match:
            src_idx = int(reorder_match.group(1)) - 1
            before_idx = int(reorder_match.group(2)) - 1
            n_segs = len(state.projection.segments)
            if src_idx < 0 or src_idx >= n_segs:
                return InstructionProposal(
                    kind="rejection",
                    summary="Source segment index out of range",
                    rejection_code=ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
                    rejection_reason=f"Source segment {src_idx + 1} not found (total segments: {n_segs}).",
                )
            if before_idx < 0 or before_idx >= n_segs:
                return InstructionProposal(
                    kind="rejection",
                    summary="Target segment index out of range",
                    rejection_code=ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
                    rejection_reason=f"Target segment {before_idx + 1} not found (total segments: {n_segs}).",
                )

            src_seg = state.projection.segments[src_idx]
            before_seg = state.projection.segments[before_idx]
            op = ReorderSegmentsOp(
                move_slices=[
                    OccurrenceSlice(
                        segment_instance_id=src_seg.segment_instance_id,
                        src_frames=src_seg.src_frames,
                    )
                ],
                insert_before_instance_id=before_seg.segment_instance_id,
            )
            op_id = _make_id("op_reorder", state.project_id, src_idx, before_idx)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Move segment {src_idx + 1} before segment {before_idx + 1}",
                operations=[record],
                canonical_operations=[op],
            )

        # 7. Duplicate Segment instructions
        dup_match = re.match(
            r"^(?:duplicate|repeat)\s+(?:the\s+)?(?:first\s+segment|segment\s+(\d+)|(\d+)(?:st|nd|rd|th)?\s+segment)$",
            lower,
        )
        if dup_match:
            idx_str = dup_match.group(1) or dup_match.group(2)
            seg_idx = (int(idx_str) - 1) if idx_str else 0
            n_segs = len(state.projection.segments)
            if seg_idx < 0 or seg_idx >= n_segs:
                return InstructionProposal(
                    kind="rejection",
                    summary="Segment index out of range",
                    rejection_code=ErrorCode.SEGMENT_INSTANCE_NOT_FOUND,
                    rejection_reason=f"Segment {seg_idx + 1} not found in projection (total: {n_segs}).",
                )

            src_seg = state.projection.segments[seg_idx]
            op = DuplicateSegmentOp(
                source_slices=[
                    OccurrenceSlice(
                        segment_instance_id=src_seg.segment_instance_id,
                        src_frames=src_seg.src_frames,
                    )
                ],
                insert_before_instance_id=None,
            )
            op_id = _make_id("op_dup", state.project_id, seg_idx)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Duplicate segment {seg_idx + 1}",
                operations=[record],
                canonical_operations=[op],
            )

        # 8. Mute Words instructions
        mute_match = re.match(
            r"^mute\s+(?:all\s+occurrences\s+of\s+)?(?:word\s+)?['\"]?([a-zA-Z0-9_\'-]+)['\"]?$",
            lower,
        )
        if mute_match:
            target_word = mute_match.group(1).lower().strip("'\"")
            return self._handle_word_audio_effect(
                effect_kind="MUTE",
                target_word=target_word,
                instruction=clean_text,
                state=state,
                clarification_id=clarification_id,
                clarification_response=clarification_response,
            )

        # 9. Bleep Words instructions
        bleep_match = re.match(
            r"^bleep\s+(?:all\s+occurrences\s+of\s+)?(?:word\s+)?['\"]?([a-zA-Z0-9_\'-]+)['\"]?(?:\s+at\s+(\d+)\s*hz)?$",
            lower,
        )
        if bleep_match:
            target_word = bleep_match.group(1).lower().strip("'\"")
            freq_str = bleep_match.group(2)
            freq_hz = int(freq_str) if freq_str else 1000
            if freq_hz < 200 or freq_hz > 4000:
                return InstructionProposal(
                    kind="rejection",
                    summary="Bleep frequency out of range",
                    rejection_code=ErrorCode.INVALID_REQUEST,
                    rejection_reason=f"Bleep frequency {freq_hz} Hz is outside allowed range [200, 4000] Hz.",
                )

            return self._handle_word_audio_effect(
                effect_kind="BLEEP",
                target_word=target_word,
                instruction=clean_text,
                state=state,
                freq_hz=freq_hz,
                clarification_id=clarification_id,
                clarification_response=clarification_response,
            )

        # 10. Auto Caption instructions
        if lower in (
            "auto caption",
            "auto captions",
            "generate captions",
            "generate subtitles",
            "auto subtitles",
        ):
            active_tv = state.active_transcript_version
            if active_tv > len(state.transcript_versions):
                return InstructionProposal(
                    kind="rejection",
                    summary="Active transcript version invalid",
                    rejection_code=ErrorCode.NO_TRANSCRIPT_AVAILABLE,
                    rejection_reason=f"Active transcript version {active_tv} does not exist.",
                )
            tv = state.transcript_versions[active_tv - 1]
            if not tv.words or tv.stt_provider == "untranscribed":
                return InstructionProposal(
                    kind="rejection",
                    summary="Untranscribed project cannot auto-caption",
                    rejection_code=ErrorCode.NO_TRANSCRIPT_AVAILABLE,
                    rejection_reason="Active transcript is empty or untranscribed; cannot generate auto captions.",
                )

            op = AutoCaptionOp(
                transcript_version=active_tv,
                max_words_per_cue=6,
                min_duration_frames=12,
            )
            op_id = _make_id("op_autocap", state.project_id, active_tv)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary="Generate auto-captions from active transcript",
                operations=[record],
                canonical_operations=[op],
            )

        # 11. Add Caption instructions
        cap_match = re.match(
            r"^add\s+(?:a\s+)?caption\s+['\"]([^'\"]+)['\"]"
            r"(?:\s+(?:from|at)\s+(\d+(?:\.\d+)?)\s*(?:s|sec)?\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec)?)?"
            r"(?:\s+(?:on\s+word|when\s+I\s+say)\s+['\"]?([a-zA-Z0-9_\'!?.-]+(?:\s+[a-zA-Z0-9_\'!?.-]+)*)['\"]?)?$",
            clean_text,
            re.IGNORECASE,
        )
        if cap_match:
            cap_text = cap_match.group(1).strip()
            from_s = cap_match.group(2)
            to_s = cap_match.group(3)
            on_word = cap_match.group(4).strip("'\"") if cap_match.group(4) else None
            return self._handle_add_caption(
                caption_text=cap_text,
                from_s=from_s,
                to_s=to_s,
                on_word=on_word,
                instruction=clean_text,
                state=state,
                clarification_id=clarification_id,
                clarification_response=clarification_response,
            )

        # 12. Update Caption instructions
        update_cap_match = re.match(
            r"^(?:update|change)\s+caption(?:\s+['\"]?([a-zA-Z0-9._:-]+)['\"]?)?:\s*(.+)$",
            clean_text,
            re.IGNORECASE,
        )
        make_cap_match = re.match(
            r"^(?:make|change|set)\s+(?:that\s+|the\s+)?caption(?:\s+['\"]?([a-zA-Z0-9._:-]+)['\"]?)?\s+(.+)$",
            clean_text,
            re.IGNORECASE,
        )
        if update_cap_match:
            cap_id_arg = update_cap_match.group(1)
            patch_text = update_cap_match.group(2).strip()
            return self._handle_update_caption(
                target_caption_id=cap_id_arg,
                patch_str=patch_text,
                state=state,
                clarification_id=clarification_id,
                clarification_response=clarification_response,
            )
        elif make_cap_match:
            cap_id_arg = make_cap_match.group(1)
            raw_patch = make_cap_match.group(2).strip()
            return self._handle_update_caption(
                target_caption_id=cap_id_arg,
                patch_str=raw_patch,
                state=state,
                clarification_id=clarification_id,
                clarification_response=clarification_response,
            )

        # 13. Remove Fillers instructions
        if lower in (
            "remove fillers",
            "delete fillers",
            "remove filler words",
            "delete filler words",
        ):
            if analysis_snapshot is None:
                return InstructionProposal(
                    kind="rejection",
                    summary="Missing analysis snapshot for filler removal",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason="Operation REMOVE_FILLERS requires an AnalysisSnapshot with filler words.",
                )

            active_tv = state.active_transcript_version
            fillers: list[str] | None = None
            if analysis_snapshot.filler_word_ids_by_version:
                fillers = analysis_snapshot.filler_word_ids_by_version.get(str(active_tv))
            if not fillers and analysis_snapshot.filler_word_ids:
                fillers = analysis_snapshot.filler_word_ids

            if not fillers:
                return InstructionProposal(
                    kind="rejection",
                    summary="No filler words identified in analysis snapshot",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason="No filler words identified in analysis snapshot for active transcript version.",
                )

            op = RemoveFillersOp(
                word_ids=sorted(set(fillers)),
                transcript_version=active_tv,
            )
            op_id = _make_id("op_fillers", state.project_id, active_tv, len(fillers))
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Remove {len(fillers)} filler word(s) from transcript v{active_tv}",
                operations=[record],
                canonical_operations=[op],
                analysis_snapshot_id=analysis_snapshot_id or analysis_snapshot.snapshot_id,
            )

        # 14. Remove Silences instructions
        silence_match = re.match(
            r"^(?:remove|cut|delete)\s+silences?(?:\s+(?:longer\s+than|>)\s*(\d+(?:\.\d+)?)\s*(?:s|sec|seconds?|f|frames?))?$",
            lower,
        )
        if silence_match or lower in ("cut pauses", "delete pauses", "remove pauses"):
            if analysis_snapshot is None or not analysis_snapshot.silence_intervals:
                return InstructionProposal(
                    kind="rejection",
                    summary="Missing silence evidence in analysis snapshot",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason="Operation REMOVE_SILENCES requires an AnalysisSnapshot with silence intervals.",
                )

            min_silence_frames = 15
            if silence_match and silence_match.group(1):
                val_str = silence_match.group(1)
                unit_str = silence_match.group(0)
                if "f" in unit_str or "frame" in unit_str:
                    min_silence_frames = max(1, int(float(val_str)))
                else:
                    min_silence_frames = max(1, round(float(val_str) * fps))

            op = RemoveSilencesOp(
                min_silence_frames=min_silence_frames,
                keep_pad_frames=4,
            )
            op_id = _make_id("op_silences", state.project_id, min_silence_frames)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Remove silences longer than {min_silence_frames} frames",
                operations=[record],
                canonical_operations=[op],
                analysis_snapshot_id=analysis_snapshot_id or analysis_snapshot.snapshot_id,
            )

        # 15. Add BGM Ducking instructions
        bgm_match = re.match(
            r"^add\s+bgm(?:\s+track)?(?:\s+['\"]?([a-zA-Z0-9._:-]+)['\"]?)?$", lower
        )
        if bgm_match or lower.startswith("add background music"):
            if analysis_snapshot is None:
                return InstructionProposal(
                    kind="rejection",
                    summary="Missing analysis snapshot for BGM ducking",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason="Adding background music requires an AnalysisSnapshot with available BGM assets.",
                )

            available_bgm = analysis_snapshot.available_bgm_asset_ids or []
            if not available_bgm:
                return InstructionProposal(
                    kind="rejection",
                    summary="No available BGM assets in analysis snapshot",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason="No BGM assets available in analysis snapshot.",
                )

            asset_arg = bgm_match.group(1) if bgm_match else None
            # Check clarification response
            if clarification_id and clarification_response:
                matched_asset = next(
                    (
                        a
                        for a in available_bgm
                        if a.lower() == clarification_response.strip().lower()
                    ),
                    None,
                )
                if matched_asset:
                    asset_arg = matched_asset

            if not asset_arg:
                opts = list(available_bgm)
                if len(opts) < 2:
                    opts.append("Cancel")
                return InstructionProposal(
                    kind="needs_clarification",
                    summary="Clarify BGM asset selection",
                    question="Which background music asset would you like to add?",
                    options=opts,
                    clarification_id=_make_id("clarify", state.project_id, "bgm_asset"),
                )

            # Match against available_bgm_asset_ids fail-closed
            matched_asset = next((a for a in available_bgm if a.lower() == asset_arg.lower()), None)
            if not matched_asset:
                return InstructionProposal(
                    kind="rejection",
                    summary="Requested BGM asset not available",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason=f"Requested BGM asset '{asset_arg}' is not in available assets: {available_bgm}.",
                )

            op = AddBgmDuckingOp(
                track_id=f"trk_{matched_asset}",
                bgm_asset_id=matched_asset,
                volume_db=-18.0,
                duck_db=-12.0,
                attack_samples=2400,
                release_samples=14400,
            )
            op_id = _make_id("op_bgm", state.project_id, matched_asset)
            record = _build_op_record(op_id, op)
            return InstructionProposal(
                kind="operations",
                summary=f"Add BGM track '{matched_asset}' with speech ducking",
                operations=[record],
                canonical_operations=[op],
                analysis_snapshot_id=analysis_snapshot_id or analysis_snapshot.snapshot_id,
            )

        # 16. Unsupported or Unrecognized instructions (Fail-closed)
        return InstructionProposal(
            kind="rejection",
            summary=f"Unsupported instruction: {clean_text[:40]}",
            rejection_code=ErrorCode.INVALID_REQUEST,
            rejection_reason=f"Instruction '{clean_text}' requests unsupported capability or could not be parsed.",
        )

    def _map_pres_range_to_slices(
        self, state: TimelineState, start_f: int, end_f: int
    ) -> list[OccurrenceSlice]:
        """Intersect presentation frame range [start_f, end_f) with active projected segments.

        Reuses the timeline engine's authoritative boundary mapping logic
        `map_presentation_boundary_to_source` to preserve exact rational arithmetic,
        endpoint guarantees, and cumulative quantization semantics without float approximation.
        """
        slices: list[OccurrenceSlice] = []
        for seg in state.projection.segments:
            inter_start = max(start_f, seg.pres_frames.start_frame)
            inter_end = min(end_f, seg.pres_frames.end_frame)
            if inter_start < inter_end:
                src_start = map_presentation_boundary_to_source(seg, inter_start)
                src_end = map_presentation_boundary_to_source(seg, inter_end)
                if src_start < src_end:
                    slices.append(
                        OccurrenceSlice(
                            segment_instance_id=seg.segment_instance_id,
                            src_frames=FrameInterval(start_frame=src_start, end_frame=src_end),
                        )
                    )
        return slices

    def _map_src_range_to_slices(
        self, state: TimelineState, start_f: int, end_f: int
    ) -> list[OccurrenceSlice]:
        """Intersect source frame range [start_f, end_f) with active projected segments."""
        slices: list[OccurrenceSlice] = []
        for seg in state.projection.segments:
            inter_start = max(start_f, seg.src_frames.start_frame)
            inter_end = min(end_f, seg.src_frames.end_frame)
            if inter_start < inter_end:
                slices.append(
                    OccurrenceSlice(
                        segment_instance_id=seg.segment_instance_id,
                        src_frames=FrameInterval(start_frame=inter_start, end_frame=inter_end),
                    )
                )
        return slices

    def _handle_cut_topic(
        self,
        *,
        target_topic: str,
        state: TimelineState,
        clarification_id: str | None = None,
        clarification_response: str | None = None,
    ) -> InstructionProposal:
        """Resolve transcript words for removing a topic (e.g. 'remove the part about pricing')."""
        active_tv = state.active_transcript_version
        if active_tv > len(state.transcript_versions):
            return InstructionProposal(
                kind="rejection",
                summary="Active transcript not found",
                rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                rejection_reason=f"Transcript version {active_tv} not found.",
            )
        tv = state.transcript_versions[active_tv - 1]
        matches = [
            w
            for w in tv.words
            if w.norm_text.lower() == target_topic.lower() or w.text.lower() == target_topic.lower()
        ]
        if not matches:
            return InstructionProposal(
                kind="rejection",
                summary=f"Topic '{target_topic}' not found in transcript",
                rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                rejection_reason=f"No mentions of '{target_topic}' were found in active transcript.",
            )

        chosen_words: list[WordToken] = []
        if len(matches) == 1:
            chosen_words = matches
        else:
            resolved = False
            if clarification_id and clarification_response:
                resp = clarification_response.strip().lower()
                if "all" in resp:
                    chosen_words = matches
                    resolved = True
                elif ("second" in resp or "2" in resp) and len(matches) >= 2:
                    chosen_words = [matches[1]]
                    resolved = True
                elif "first" in resp or "1" in resp:
                    chosen_words = [matches[0]]
                    resolved = True
                elif ("third" in resp or "3" in resp) and len(matches) >= 3:
                    chosen_words = [matches[2]]
                    resolved = True

            if not resolved:
                options = [
                    f"Occurrence {i + 1} at frame {w.src_frames.start_frame}"
                    for i, w in enumerate(matches)
                ] + ["All occurrences"]
                return InstructionProposal(
                    kind="needs_clarification",
                    summary=f"Clarify which mention of '{target_topic}' to remove",
                    question=f"{target_topic.capitalize()} is mentioned {len(matches)} times - which one, or all?",
                    options=options,
                    clarification_id=_make_id(
                        "clarify", state.project_id, "cut_topic", target_topic
                    ),
                )

        all_slices: list[OccurrenceSlice] = []
        for w in chosen_words:
            all_slices.extend(
                self._map_src_range_to_slices(
                    state, w.src_frames.start_frame, w.src_frames.end_frame
                )
            )

        if not all_slices:
            return InstructionProposal(
                kind="rejection",
                summary=f"Topic '{target_topic}' is not in active presentation timeline",
                rejection_code=ErrorCode.INVALID_TIME_RANGE,
                rejection_reason=f"Mentions of '{target_topic}' have already been cut or do not appear on timeline.",
            )

        op = CutRangeOp(target_slices=all_slices, snap_to_silence=False)
        op_id = _make_id(
            "op_cut_topic",
            state.project_id,
            target_topic,
            chosen_words[0].src_frames.start_frame,
        )
        record = _build_op_record(op_id, op)
        return InstructionProposal(
            kind="operations",
            summary=f"Remove content mentioning '{target_topic}'",
            operations=[record],
            canonical_operations=[op],
        )

    def _handle_word_audio_effect(
        self,
        *,
        effect_kind: str,
        target_word: str,
        instruction: str,
        state: TimelineState,
        freq_hz: int = 1000,
        clarification_id: str | None = None,
        clarification_response: str | None = None,
    ) -> InstructionProposal:
        """Resolve transcript words for MUTE_WORDS or BLEEP_WORDS with ambiguity handling."""
        active_tv = state.active_transcript_version
        if active_tv > len(state.transcript_versions):
            return InstructionProposal(
                kind="rejection",
                summary="Active transcript not found",
                rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                rejection_reason=f"Transcript version {active_tv} not found.",
            )

        tv = state.transcript_versions[active_tv - 1]
        if not tv.words or tv.stt_provider == "untranscribed":
            return InstructionProposal(
                kind="rejection",
                summary="Untranscribed project cannot target words",
                rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                rejection_reason="Project has no transcribed words in active transcript.",
            )

        matches = [
            w
            for w in tv.words
            if w.norm_text.lower() == target_word or w.text.lower() == target_word
        ]
        if not matches:
            return InstructionProposal(
                kind="rejection",
                summary=f"Word '{target_word}' not found",
                rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                rejection_reason=f"Word '{target_word}' was not found in active transcript version {active_tv}.",
            )

        explicit_all = (
            "all occurrences" in instruction.lower() or "every occurrence" in instruction.lower()
        )

        chosen_words: list[WordToken] = []
        scope = "ALL_OCCURRENCES"
        target_instance_id: str | None = None

        if len(matches) == 1 or explicit_all:
            chosen_words = matches
            scope = "ALL_OCCURRENCES"
            target_instance_id = None
        else:
            # Multiple matches without explicit all: check clarification_response
            resolved = False
            if clarification_id and clarification_response:
                resp_lower = clarification_response.strip().lower()
                if "all" in resp_lower:
                    chosen_words = matches
                    scope = "ALL_OCCURRENCES"
                    target_instance_id = None
                    resolved = True
                else:
                    occ_match = re.search(r"(?:occurrence\s+)?(\d+)", resp_lower)
                    if occ_match:
                        occ_idx = int(occ_match.group(1)) - 1
                        if 0 <= occ_idx < len(matches):
                            chosen_words = [matches[occ_idx]]
                            scope = "SPECIFIC_INSTANCE"
                            # Resolve segment containing this word
                            w = chosen_words[0]
                            seg = next(
                                (
                                    s
                                    for s in state.projection.segments
                                    if s.src_frames.start_frame <= w.src_frames.start_frame
                                    and w.src_frames.end_frame <= s.src_frames.end_frame
                                ),
                                None,
                            )
                            target_instance_id = seg.segment_instance_id if seg else None
                            if target_instance_id is None:
                                scope = "ALL_OCCURRENCES"
                            resolved = True

            if not resolved:
                fps = state.source.fps.as_fraction()
                options = ["All occurrences"] + [
                    f"Occurrence {i + 1} at frame {w.src_frames.start_frame} ({float(w.src_frames.start_frame / fps):.2f}s)"
                    for i, w in enumerate(matches)
                ]
                return InstructionProposal(
                    kind="needs_clarification",
                    summary=f"Clarify occurrence of word '{target_word}'",
                    question=f"Word '{target_word}' appears {len(matches)} times. Which occurrence would you like to target?",
                    options=options,
                    clarification_id=_make_id(
                        "clarify", state.project_id, target_word, len(matches)
                    ),
                )

        word_ids = [w.word_id for w in chosen_words]
        fallback_frames = FrameInterval(
            start_frame=min(w.src_frames.start_frame for w in chosen_words),
            end_frame=max(w.src_frames.end_frame for w in chosen_words),
        )

        eff_id = _make_id("eff", effect_kind.lower(), target_word, fallback_frames.start_frame)
        if effect_kind == "MUTE":
            op: CanonicalOperation = MuteWordsOp(
                effect_id=eff_id,
                word_ids=word_ids,
                transcript_version=active_tv,
                occurrence_scope=scope,  # type: ignore[arg-type]
                target_segment_instance_id=target_instance_id,
                fallback_src_frames=fallback_frames,
            )
        else:
            op = BleepWordsOp(
                effect_id=eff_id,
                word_ids=word_ids,
                transcript_version=active_tv,
                occurrence_scope=scope,  # type: ignore[arg-type]
                target_segment_instance_id=target_instance_id,
                fallback_src_frames=fallback_frames,
                freq_hz=freq_hz,
            )

        op_id = _make_id("op", effect_kind.lower(), target_word, eff_id)
        record = _build_op_record(op_id, op)
        return InstructionProposal(
            kind="operations",
            summary=f"{effect_kind} {len(word_ids)} instance(s) of word '{target_word}'",
            operations=[record],
            canonical_operations=[op],
        )

    def _handle_add_caption(
        self,
        *,
        caption_text: str,
        from_s: str | None,
        to_s: str | None,
        on_word: str | None,
        instruction: str,
        state: TimelineState,
        clarification_id: str | None,
        clarification_response: str | None,
    ) -> InstructionProposal:
        """Resolve caption placement without arbitrary fallback timing."""
        fps = state.source.fps.as_fraction()
        total_frames = state.projection.duration_frames

        word_ids: list[str] = []
        fallback_frames: FrameInterval | None = None

        if from_s is not None and to_s is not None:
            s1 = float(from_s)
            s2 = float(to_s)
            f1 = round(s1 * fps)
            f2 = min(total_frames, round(s2 * fps))
            if f1 >= f2:
                return InstructionProposal(
                    kind="rejection",
                    summary="Invalid caption time range",
                    rejection_code=ErrorCode.INVALID_TIME_RANGE,
                    rejection_reason=f"Caption time range [{f1}, {f2}) is empty or invalid.",
                )
            fallback_frames = FrameInterval(start_frame=f1, end_frame=f2)
        elif on_word is not None:
            active_tv = state.active_transcript_version
            if active_tv > len(state.transcript_versions):
                return InstructionProposal(
                    kind="rejection",
                    summary="Active transcript not found",
                    rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                    rejection_reason=f"Transcript version {active_tv} not found.",
                )
            tv = state.transcript_versions[active_tv - 1]
            phrase_tokens = [w.lower().strip("!?.,") for w in on_word.split()]
            if len(phrase_tokens) > 1:
                phrase_matches: list[list[WordToken]] = []
                for i in range(len(tv.words) - len(phrase_tokens) + 1):
                    window = tv.words[i : i + len(phrase_tokens)]
                    if all(
                        w.norm_text.lower().strip("!?.,") == pt
                        or w.text.lower().strip("!?.,") == pt
                        for w, pt in zip(window, phrase_tokens, strict=False)
                    ):
                        phrase_matches.append(window)
                if not phrase_matches:
                    return InstructionProposal(
                        kind="rejection",
                        summary=f"Phrase '{on_word}' not found for caption anchor",
                        rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                        rejection_reason=f"Phrase '{on_word}' was not found in active transcript version {active_tv}.",
                    )
                chosen_phrase = phrase_matches[0]
                word_ids = [w.word_id for w in chosen_phrase]
                fallback_frames = FrameInterval(
                    start_frame=chosen_phrase[0].src_frames.start_frame,
                    end_frame=chosen_phrase[-1].src_frames.end_frame,
                )
            else:
                matches = [
                    w
                    for w in tv.words
                    if w.norm_text.lower() == on_word.lower() or w.text.lower() == on_word.lower()
                ]
                if not matches:
                    return InstructionProposal(
                        kind="rejection",
                        summary=f"Word '{on_word}' not found for caption anchor",
                        rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                        rejection_reason=f"Word '{on_word}' was not found in active transcript version {active_tv}.",
                    )
                if len(matches) > 1 and not clarification_response:
                    options = ["All occurrences"] + [
                        f"Occurrence {i + 1} at frame {w.src_frames.start_frame}"
                        for i, w in enumerate(matches)
                    ]
                    return InstructionProposal(
                        kind="needs_clarification",
                        summary=f"Clarify word anchor for caption '{caption_text}'",
                        question=f"Word '{on_word}' appears {len(matches)} times. Which occurrence should anchor the caption?",
                        options=options,
                        clarification_id=_make_id("clarify", state.project_id, "cap_word", on_word),
                    )
                chosen = matches[0]
                word_ids = [chosen.word_id]
                fallback_frames = chosen.src_frames
        else:
            # Check clarification response
            if clarification_id and clarification_response:
                resp = clarification_response.strip().lower()
                if "entire" in resp or "whole" in resp:
                    fallback_frames = FrameInterval(start_frame=0, end_frame=max(1, total_frames))
                elif "first" in resp:
                    three_sec = min(total_frames, round(3 * fps))
                    fallback_frames = FrameInterval(start_frame=0, end_frame=max(1, three_sec))

            if fallback_frames is None:
                # Fails closed into clarification: no arbitrary fallback allowed
                return InstructionProposal(
                    kind="needs_clarification",
                    summary=f"Clarify placement for caption '{caption_text}'",
                    question=f"Where should caption '{caption_text}' be placed?",
                    options=["Entire video", "First 3 seconds", "Specify custom time range"],
                    clarification_id=_make_id(
                        "clarify", state.project_id, "cap_placement", caption_text
                    ),
                )

        caption_id = _make_id("cap", state.project_id, caption_text, fallback_frames.start_frame)
        min_dur = max(1, fallback_frames.frame_count)

        op = AddCaptionOp(
            caption_id=caption_id,
            text=caption_text,
            word_ids=word_ids,
            transcript_version=state.active_transcript_version,
            occurrence_scope="ALL_OCCURRENCES",
            target_segment_instance_id=None,
            fallback_src_frames=fallback_frames,
            style=CaptionStyle(),
            min_duration_frames=min_dur,
        )
        op_id = _make_id("op_add_cap", state.project_id, caption_id)
        record = _build_op_record(op_id, op)
        return InstructionProposal(
            kind="operations",
            summary=f"Add caption '{caption_text}'",
            operations=[record],
            canonical_operations=[op],
        )

    def _handle_update_caption(
        self,
        *,
        target_caption_id: str | None,
        patch_str: str,
        state: TimelineState,
        clarification_id: str | None = None,
        clarification_response: str | None = None,
    ) -> InstructionProposal:
        """Resolve caption update patches with proper history dependency chaining."""
        existing_captions = state.projection.captions
        if not existing_captions:
            return InstructionProposal(
                kind="rejection",
                summary="No captions exist to update",
                rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                rejection_reason="No captions exist on the timeline to update.",
            )

        target_cap = None
        if target_caption_id:
            target_cap = next(
                (c for c in existing_captions if c.caption_id == target_caption_id), None
            )
            if not target_cap:
                return InstructionProposal(
                    kind="rejection",
                    summary=f"Caption '{target_caption_id}' not found",
                    rejection_code=ErrorCode.INVALID_REQUEST,
                    rejection_reason=f"Caption '{target_caption_id}' does not exist on timeline.",
                )
        else:
            if len(existing_captions) == 1:
                target_cap = existing_captions[0]
            else:
                expected_clarify_id = _make_id("clarify", state.project_id, "update_cap_target")
                if clarification_id and clarification_response:
                    if clarification_id != expected_clarify_id:
                        return InstructionProposal(
                            kind="rejection",
                            summary="Invalid clarification ID",
                            rejection_code=ErrorCode.INVALID_REQUEST,
                            rejection_reason=f"Provided clarification_id '{clarification_id}' does not match active caption clarification prompt.",
                        )
                    resp = clarification_response.strip().lower()
                    if resp.isdigit():
                        idx = int(resp) - 1
                        if 0 <= idx < len(existing_captions):
                            target_cap = existing_captions[idx]
                    if target_cap is None:
                        target_cap = next(
                            (c for c in existing_captions if c.caption_id.lower() == resp),
                            None,
                        )
                    if target_cap is None:
                        target_cap = next(
                            (c for c in existing_captions if resp in c.text.lower()),
                            None,
                        )
                    if not target_cap:
                        return InstructionProposal(
                            kind="rejection",
                            summary="Invalid caption selection",
                            rejection_code=ErrorCode.INVALID_REQUEST,
                            rejection_reason=f"Clarification response '{clarification_response}' did not match any active caption.",
                        )
                elif clarification_id and not clarification_response:
                    return InstructionProposal(
                        kind="rejection",
                        summary="Missing clarification response",
                        rejection_code=ErrorCode.INVALID_REQUEST,
                        rejection_reason="Clarification response text is required when clarification_id is provided.",
                    )
                else:
                    options = [f"{c.caption_id}: {c.text}" for c in existing_captions]
                    return InstructionProposal(
                        kind="needs_clarification",
                        summary="Clarify which caption to update",
                        question="Multiple captions exist. Which caption would you like to update?",
                        options=options,
                        clarification_id=expected_clarify_id,
                    )

        # Trace depends_on_op_ids: find originating ADD_CAPTION or latest UPDATE_CAPTION
        # strictly from the active branch's event lineage up to the current history cursor.
        active_branch = state.history.branches.get(state.history.active_branch_id)
        depends_on: list[str] = []
        if active_branch is not None and active_branch.cursor >= 0:
            active_event_ids = active_branch.event_ids[: active_branch.cursor + 1]
            for eid in reversed(active_event_ids):
                ev = state.history.audit_events.get(eid)
                if ev is None:
                    continue
                for op_rec in ev.operations:
                    if op_rec.payload.get("caption_id") == target_cap.caption_id:
                        depends_on.append(op_rec.op_id)
                        break
                if depends_on:
                    break

        if not depends_on:
            return InstructionProposal(
                kind="rejection",
                summary="Cannot trace caption dependency on active branch",
                rejection_code=ErrorCode.IMPOSSIBLE_OPERATION,
                rejection_reason=(
                    f"Cannot find originating operation for caption '{target_cap.caption_id}' "
                    f"on active branch '{state.history.active_branch_id}'."
                ),
            )

        # Parse patch fields
        text: str | None = None
        font_size: int | None = None
        color_hex: str | None = None
        bg_color_hex: str | None = None
        position: Any = None

        lower_patch = patch_str.lower().strip()
        fs_match = re.search(r"font(?:\s*size)?\s*(?:to\s+|=)?\s*(\d+)", lower_patch)
        if fs_match:
            font_size = int(fs_match.group(1))

        color_match = re.search(
            r"(?:text\s+)?color\s*(?:to\s+|=)?\s*(#[0-9a-f]{6}|[a-zA-Z]+)", lower_patch
        )
        if color_match:
            raw_c = color_match.group(1).lower()
            if raw_c.startswith("#"):
                color_hex = raw_c
            elif raw_c in NAMED_COLORS:
                color_hex = NAMED_COLORS[raw_c]
        elif lower_patch in NAMED_COLORS:
            color_hex = NAMED_COLORS[lower_patch]
        elif re.match(r"^#[0-9a-f]{6}$", lower_patch):
            color_hex = lower_patch

        bg_match = re.search(
            r"bg(?:\s*color)?\s*(?:to\s+|=)?\s*(#[0-9a-f]{6}|[a-zA-Z]+)", lower_patch
        )
        if bg_match:
            raw_bg = bg_match.group(1).lower()
            if raw_bg.startswith("#"):
                bg_color_hex = raw_bg
            elif raw_bg in NAMED_COLORS:
                bg_color_hex = NAMED_COLORS[raw_bg]

        if "position bottom" in lower_patch or "bottom" in lower_patch:
            position = "bottom"
        elif "position top" in lower_patch or "top" in lower_patch:
            position = "top"
        elif "position center" in lower_patch or "center" in lower_patch:
            position = "center"

        text_match = re.search(r"(?:text\s+(?:to\s+|=)?\s*)?['\"]([^'\"]+)['\"]", patch_str)
        if text_match:
            text = text_match.group(1).strip()

        if all(v is None for v in (text, font_size, color_hex, bg_color_hex, position)):
            return InstructionProposal(
                kind="rejection",
                summary="No valid update fields parsed",
                rejection_code=ErrorCode.INVALID_REQUEST,
                rejection_reason=f"Could not parse valid caption updates from '{patch_str}'. Supported fields: text, font_size, color_hex, bg_color_hex, position.",
            )

        op = UpdateCaptionOp(
            caption_id=target_cap.caption_id,
            depends_on_op_ids=depends_on,
            text=text,
            font_size=font_size,
            color_hex=color_hex,
            bg_color_hex=bg_color_hex,
            position=position,
        )
        op_id = _make_id("op_update_cap", state.project_id, target_cap.caption_id)
        record = _build_op_record(op_id, op, depends_on_op_ids=depends_on)
        return InstructionProposal(
            kind="operations",
            summary=f"Update caption '{target_cap.caption_id}'",
            operations=[record],
            canonical_operations=[op],
        )
