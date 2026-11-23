"""Tests for M9 YAML Session Runner and Assessment Test Pack."""

from __future__ import annotations

from pathlib import Path

from runner.cli import main
from runner.engine import SessionRunner
from runner.models import OverallResults, SessionSpec, StepSpec


def test_discover_and_load_assessment_sessions() -> None:
    sessions_dir = Path("test_packs/assessment")
    assert sessions_dir.is_dir()

    runner = SessionRunner(Path("/tmp/test_runner_out"))
    sessions = runner.discover_sessions(sessions_dir)

    # Must contain at least 15 sessions (we have 17)
    assert len(sessions) >= 15

    # Verify session identifiers and valid structure
    session_ids = [s.session_id for s in sessions]
    assert len(session_ids) == len(set(session_ids)), "Duplicate session_ids detected"

    # Verify operation families represented across sessions
    all_instructions = [step.instruction.lower() for s in sessions for step in s.steps]
    assert any("cut" in inst for inst in all_instructions)
    assert any("speed" in inst for inst in all_instructions)
    assert any("mute" in inst for inst in all_instructions)
    assert any("bleep" in inst for inst in all_instructions)
    assert any("fillers" in inst for inst in all_instructions)
    assert any("pauses" in inst or "silence" in inst for inst in all_instructions)
    assert any("caption" in inst for inst in all_instructions)
    assert any("bgm" in inst for inst in all_instructions)
    assert any("undo" in inst for inst in all_instructions)


def test_session_runner_executes_all_assessment_sessions(tmp_path: Path) -> None:
    sessions_dir = Path("test_packs/assessment")
    out_dir = tmp_path / "assessment_results"

    runner = SessionRunner(out_dir)
    sessions = runner.discover_sessions(sessions_dir)
    overall = runner.run_all(sessions)

    # Verify all sessions passed with zero failures
    assert overall.summary.total_sessions >= 15
    assert overall.summary.passed_sessions == overall.summary.total_sessions
    assert overall.summary.failed_sessions == 0

    # Verify results.json exists and is valid
    results_file = out_dir / "results.json"
    assert results_file.is_file()
    loaded_results = OverallResults.model_validate_json(results_file.read_text(encoding="utf-8"))
    assert loaded_results.summary.passed_sessions == overall.summary.passed_sessions

    # Verify artifact preservation for every session
    artifacts_dir = out_dir / "artifacts"
    for s in sessions:
        s_dir = artifacts_dir / s.session_id
        assert s_dir.is_dir()
        assert (s_dir / "initial_timeline.json").is_file()
        for idx in range(len(s.steps)):
            assert (s_dir / f"step_{idx}_request.json").is_file()
            assert (s_dir / f"step_{idx}_response.json").is_file()
            assert (s_dir / f"step_{idx}_timeline.json").is_file()
            if s.steps[idx].render:
                assert (s_dir / f"step_{idx}_output.mp4").is_file()


def test_runner_handles_failing_session_gracefully(tmp_path: Path) -> None:
    out_dir = tmp_path / "failing_run"
    runner = SessionRunner(out_dir)

    # Deliberately mismatched expectation: expects 'applied' on an unparseable instruction
    failing_session = SessionSpec(
        session_id="session_deliberate_failure",
        description="Fails because expectation is wrong",
        steps=[
            StepSpec(
                instruction="fly to the moon and back",
                expected_status="applied",  # actual will be 'rejected'
            )
        ],
    )

    result = runner.run_session(failing_session)
    assert result.pass_status is False
    assert len(result.steps) == 1
    assert result.steps[0].pass_status is False
    assert result.steps[0].actual_status == "rejected"
    assert "Expected status 'applied'" in (result.steps[0].error_message or "")


def test_cli_execution_with_assessment_pack(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_results"
    exit_code = main(
        [
            "--sessions",
            "test_packs/assessment",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0
    assert (out_dir / "results.json").is_file()
