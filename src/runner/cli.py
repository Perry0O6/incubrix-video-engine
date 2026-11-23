"""CLI entry point for M9 YAML Session Runner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from runner.engine import SessionRunner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="IncuBrix Video Engine M9 YAML Session Runner and Assessment Test Pack"
    )
    parser.add_argument(
        "--sessions",
        "-s",
        type=Path,
        default=Path("test_packs/assessment"),
        help="Directory containing YAML session specifications (default: test_packs/assessment)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path(".incubrix_data/assessment_results"),
        help="Directory to write results.json and session artifacts (default: .incubrix_data/assessment_results)",
    )

    args = parser.parse_args(argv)
    sessions_dir: Path = args.sessions.resolve()
    output_dir: Path = args.output_dir.resolve()

    if not sessions_dir.is_dir():
        print(f"Error: Sessions directory '{sessions_dir}' does not exist.", file=sys.stderr)
        return 2

    runner = SessionRunner(output_dir)
    sessions = runner.discover_sessions(sessions_dir)

    if not sessions:
        print(f"Error: No YAML sessions found in '{sessions_dir}'.", file=sys.stderr)
        return 2

    print("\n======================================================================")
    print("  INCUBRIX VIDEO ENGINE — M9 YAML ASSESSMENT SESSION RUNNER")
    print("======================================================================")
    print(f"  Discovered sessions : {len(sessions)} in {sessions_dir}")
    print(f"  Output directory    : {output_dir}\n")

    overall = runner.run_all(sessions)

    print("\n----------------------------------------------------------------------")
    print("  SESSION EXECUTION RESULTS:")
    print("----------------------------------------------------------------------")

    for s in overall.sessions:
        status_tag = "[PASS]" if s.pass_status else "[FAIL]"
        print(f"  {status_tag} {s.session_id:<45} ({len(s.steps)} steps)")
        if not s.pass_status:
            if s.error:
                print(f"         Error: {s.error}")
            for step in s.steps:
                if not step.pass_status:
                    print(
                        f"         Step {step.step_index}: '{step.input_instruction}' -> {step.error_message}"
                    )

    print("\n======================================================================")
    print(
        f"  SUMMARY: {overall.summary.passed_sessions}/{overall.summary.total_sessions} sessions passed "
        f"({overall.summary.total_steps} total steps) in {overall.summary.duration_seconds}s"
    )
    print(f"  Results recorded to: {overall.summary.results_path}")
    print("======================================================================\n")

    return 0 if overall.summary.failed_sessions == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
