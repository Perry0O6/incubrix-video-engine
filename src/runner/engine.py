"""M9 YAML Session Runner Engine.

Executes scripted YAML test sessions against the IncuBrix Video Engine API,
verifying editing operations, three-way responses, render workflows, and artifacts.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

from api.app import create_app
from api.config import APISettings
from runner.models import (
    OverallResults,
    RunSummary,
    SessionResult,
    SessionSpec,
    StepResult,
)
from shared.canonical import canonical_json_bytes
from shared.contracts import (
    FrameInterval,
    InstructionResponse,
    SpeakerInfo,
    TranscriptVersion,
    WordToken,
)

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _build_synthetic_media(dest: Path, duration_sec: float, fps: int = 30) -> Path:
    """Generate a valid, deterministic CFR MP4 with audio using FFmpeg."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if FFMPEG_AVAILABLE:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration={duration_sec}:size=128x64:rate={fps}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=48000:duration={duration_sec}",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(dest),
            ],
            check=True,
        )
    else:
        # Fallback dummy bytes if FFmpeg binary is absent in test environment
        dest.write_bytes(b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 1024)
    return dest


class SessionRunner:
    """Orchestrates loading, executing, and reporting of YAML-defined test sessions."""

    def __init__(self, output_dir: Path, *, base_storage_dir: Path | None = None) -> None:
        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_root = self.output_dir / "artifacts"
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.base_storage_dir = base_storage_dir or (self.output_dir / "sessions_data")

    def load_session(self, yaml_path: Path) -> SessionSpec:
        """Load and validate a single YAML session file."""
        content = yaml_path.read_text(encoding="utf-8")
        raw = yaml.safe_load(content)
        return SessionSpec.model_validate(raw)

    def discover_sessions(self, directory: Path) -> list[SessionSpec]:
        """Discover and load all *.yaml and *.yml session files in sorted order."""
        files = sorted([p for p in directory.glob("*.yaml")] + [p for p in directory.glob("*.yml")])
        return [self.load_session(p) for p in files]

    def run_session(self, session: SessionSpec) -> SessionResult:
        """Execute all steps in a single session, recording results and artifacts."""
        session_id = session.session_id
        session_artifacts = self.artifacts_root / session_id
        if session_artifacts.exists():
            shutil.rmtree(session_artifacts)
        session_artifacts.mkdir(parents=True, exist_ok=True)

        session_root = self.base_storage_dir / session_id
        if session_root.exists():
            shutil.rmtree(session_root)
        session_storage = session_root / "storage"
        session_media = session_root / "media"
        session_storage.mkdir(parents=True, exist_ok=True)
        session_media.mkdir(parents=True, exist_ok=True)

        # 1. Initialize isolated API container for this session
        settings = APISettings(
            environment="test",
            storage_dir=session_storage,
            media_root=session_media,
            allow_legacy_source_media_refs=False,
        )
        app = create_app(settings)
        client = TestClient(app, raise_server_exceptions=False)

        step_results: list[StepResult] = []
        overall_pass = True
        session_error: str | None = None

        try:
            # 2. Generate and intake source media
            src_spec = session.source
            dur_sec = max(1.0, src_spec.duration_frames / max(1, src_spec.fps_num))
            media_path = session_media / f"{session_id}_input.mp4"
            _build_synthetic_media(media_path, dur_sec, fps=src_spec.fps_num)

            with media_path.open("rb") as f:
                r_intake = client.post(
                    "/api/v1/media/intake",
                    data={"project_id": session_id, "time_policy": "current"},
                    files={"file": (media_path.name, f, "video/mp4")},
                    headers={"Idempotency-Key": f"k-intake-{session_id}"},
                )
            if r_intake.status_code != 201:
                return SessionResult(
                    session_id=session_id,
                    description=session.description,
                    pass_status=False,
                    error=f"Media intake failed with status {r_intake.status_code}: {r_intake.text}",
                )

            intake_data = r_intake.json()
            orig_sha256 = intake_data["original_sha256"]

            # 3. Attach transcript if specified
            if session.transcript is not None:
                tokens: list[WordToken] = []
                for w in session.transcript.words:
                    tokens.append(
                        WordToken(
                            word_id=w.word_id,
                            text=w.text,
                            norm_text=w.norm_text or w.text.lower(),
                            src_frames=FrameInterval(
                                start_frame=w.start_frame, end_frame=w.end_frame
                            ),
                            confidence=w.confidence,
                            speaker_id=w.speaker_id,
                        )
                    )
                speakers = [
                    SpeakerInfo(
                        speaker_id=s.speaker_id,
                        display_label=s.display_label,
                        role=s.role,
                    )
                    for s in session.transcript.speakers
                ]
                tv = TranscriptVersion(
                    version=session.transcript.version,
                    stt_provider=session.transcript.stt_provider,
                    words=tokens,
                    speakers=speakers,
                )
                app.state.container.project_service.attach_initial_transcript(session_id, tv)

            # 4. Register analysis snapshot if specified
            if session.snapshot is not None:
                snap_body: dict[str, Any] = {
                    "snapshot_id": session.snapshot.snapshot_id,
                    "silence_intervals": [
                        {"start_frame": s.start_frame, "end_frame": s.end_frame}
                        for s in session.snapshot.silence_intervals
                    ],
                    "filler_word_ids": session.snapshot.filler_word_ids,
                    "available_bgm_asset_ids": session.snapshot.available_bgm_asset_ids,
                }
                r_snap = client.post(
                    f"/api/v1/projects/{session_id}/analysis",
                    json=snap_body,
                    headers={"Idempotency-Key": f"k-snap-{session_id}"},
                )
                if r_snap.status_code != 201:
                    return SessionResult(
                        session_id=session_id,
                        description=session.description,
                        pass_status=False,
                        error=f"Snapshot registration failed: {r_snap.text}",
                    )

            # Save initial timeline snapshot
            r_initial_tl = client.get(f"/api/v1/projects/{session_id}/timeline")
            initial_tl_bytes = canonical_json_bytes(r_initial_tl.json())
            (session_artifacts / "initial_timeline.json").write_bytes(initial_tl_bytes)

            current_clarification_id: str | None = None

            # 5. Execute steps sequentially
            for idx, step in enumerate(session.steps):
                step_pass = True
                step_error: str | None = None

                req_body: dict[str, Any] = {
                    "instruction_text": step.instruction,
                }
                if step.analysis_snapshot_id:
                    req_body["analysis_snapshot_id"] = step.analysis_snapshot_id

                if step.clarification_response:
                    req_body["clarification_response"] = step.clarification_response
                    req_body["clarification_id"] = current_clarification_id

                if step.expected_timeline_hash:
                    req_body["expected_timeline_hash"] = step.expected_timeline_hash

                # Save request artifact
                (session_artifacts / f"step_{idx}_request.json").write_text(
                    json.dumps(req_body, indent=2), encoding="utf-8"
                )

                # Send instruction request
                r_step = client.post(
                    f"/api/v1/projects/{session_id}/instruction",
                    json=req_body,
                    headers={"Idempotency-Key": f"k-step-{session_id}-{idx}"},
                )

                # Save raw response artifact
                (session_artifacts / f"step_{idx}_response.json").write_text(
                    r_step.text, encoding="utf-8"
                )

                actual_status = ""
                ops_applied: list[str] = []
                tl_hash: str | None = None
                dur_frames: int | None = None
                dur_s: float | None = None
                rej_code: str | None = None
                rej_reason: str | None = None
                clarif_id: str | None = None

                expected_http_status = 200
                if step.expected_status in ("400", "404", "409", "413", "422", "500"):
                    expected_http_status = int(step.expected_status)

                if r_step.status_code != expected_http_status:
                    step_pass = False
                    step_error = f"Expected HTTP status {expected_http_status}, got {r_step.status_code}: {r_step.text}"
                    actual_status = f"HTTP_{r_step.status_code}"
                else:
                    if expected_http_status == 200:
                        inst_resp = InstructionResponse.model_validate_json(r_step.text)
                        actual_status = inst_resp.status
                        ops_applied = [
                            op.op_type if isinstance(op.op_type, str) else op.op_type.value
                            for op in inst_resp.operations
                        ]
                        tl_hash = inst_resp.timeline_hash
                        dur_frames = inst_resp.after_duration_frames
                        dur_s = inst_resp.duration_s
                        rej_code = (
                            inst_resp.rejection_code
                            if isinstance(inst_resp.rejection_code, str)
                            else (
                                inst_resp.rejection_code.value if inst_resp.rejection_code else None
                            )
                        )
                        rej_reason = inst_resp.rejection_reason
                        clarif_id = inst_resp.clarification_id

                        if actual_status == "needs_clarification":
                            current_clarification_id = clarif_id

                        if actual_status != step.expected_status:
                            step_pass = False
                            step_error = (
                                f"Expected status '{step.expected_status}', got '{actual_status}'"
                            )

                        if step.expected_operations and ops_applied != step.expected_operations:
                            step_pass = False
                            step_error = (
                                f"Expected operations {step.expected_operations}, got {ops_applied}"
                            )

                        if (
                            step.expected_rejection_code
                            and rej_code != step.expected_rejection_code
                        ):
                            step_pass = False
                            step_error = f"Expected rejection code {step.expected_rejection_code}, got {rej_code}"
                    else:
                        actual_status = str(r_step.status_code)
                        err_data = r_step.json().get("error", {})
                        rej_code = err_data.get("code")
                        rej_reason = err_data.get("message")

                # Save post-step timeline snapshot
                r_tl = client.get(f"/api/v1/projects/{session_id}/timeline")
                if r_tl.status_code == 200:
                    (session_artifacts / f"step_{idx}_timeline.json").write_bytes(
                        canonical_json_bytes(r_tl.json())
                    )

                # Execute render if requested and step succeeded
                render_result: dict[str, Any] | None = None
                if step.render and step_pass:
                    job_id = f"job_ren_{session_id}_{idx}"
                    ren_payload = {
                        "job_id": job_id,
                        "rights": {
                            "commercial_use_verified": True,
                            "ai_generated_media": False,
                            "source_media_sha256": orig_sha256,
                        },
                        "seed": 42,
                        "cost_estimate_usd": 0.0,
                        "execution_mode": "sync",
                        "render_config": {"video_preset": "ultrafast"},
                    }
                    r_ren = client.post(
                        f"/api/v1/projects/{session_id}/renders",
                        json=ren_payload,
                        headers={"Idempotency-Key": f"k-ren-{session_id}-{idx}"},
                    )
                    if r_ren.status_code != 201:
                        step_pass = False
                        step_error = f"Render submission failed: {r_ren.text}"
                    else:
                        r_dl = client.get(
                            f"/api/v1/projects/{session_id}/renders/{job_id}/download"
                        )
                        if r_dl.status_code != 200:
                            step_pass = False
                            step_error = f"Render download failed: {r_dl.status_code}"
                        else:
                            (session_artifacts / f"step_{idx}_output.mp4").write_bytes(r_dl.content)
                            ren_data = r_ren.json()
                            render_result = {
                                "job_id": job_id,
                                "status": "succeeded",
                                "output_sha256": ren_data.get("output_sha256"),
                                "video_url": f"/api/v1/projects/{session_id}/renders/{job_id}/download",
                                "bytes": len(r_dl.content),
                            }

                step_res = StepResult(
                    step_index=idx,
                    input_instruction=step.instruction,
                    expected_status=step.expected_status,
                    actual_status=actual_status,
                    operations_applied=ops_applied,
                    timeline_hash=tl_hash,
                    duration_frames=dur_frames,
                    duration=dur_s,
                    render_result=render_result,
                    rejection_code=rej_code,
                    rejection_reason=rej_reason,
                    clarification_id=clarif_id,
                    error_message=step_error,
                    pass_status=step_pass,
                )
                step_results.append(step_res)
                if not step_pass:
                    overall_pass = False

        except Exception as exc:  # noqa: BLE001
            overall_pass = False
            session_error = f"Unhandled exception in session: {exc}"

        return SessionResult(
            session_id=session_id,
            description=session.description,
            pass_status=overall_pass,
            steps=step_results,
            error=session_error,
        )

    def run_all(self, sessions: list[SessionSpec]) -> OverallResults:
        """Run all sessions and compile complete results.json and summary."""
        t0 = time.monotonic()
        results: list[SessionResult] = []
        total_steps = 0
        passed_sessions = 0

        for session in sessions:
            res = self.run_session(session)
            results.append(res)
            total_steps += len(res.steps)
            if res.pass_status:
                passed_sessions += 1

        duration = time.monotonic() - t0
        results_path = self.output_dir / "results.json"

        summary = RunSummary(
            total_sessions=len(sessions),
            passed_sessions=passed_sessions,
            failed_sessions=len(sessions) - passed_sessions,
            total_steps=total_steps,
            duration_seconds=round(duration, 3),
            results_path=str(results_path),
        )

        overall = OverallResults(summary=summary, sessions=results)
        results_path.write_text(overall.model_dump_json(indent=2, by_alias=True), encoding="utf-8")
        return overall
