"""Unit and real-FFprobe tests for M8.0 Phase C bounded media inspection."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from api.media.inspector import MediaInspectionConfig, MediaInspector
from api.media.subprocess_runner import (
    BoundedSubprocessRunner,
    SubprocessResult,
)
from shared.contracts import AppError, ErrorCode


class _FakeRunner:
    """Deterministic fake subprocess runner for header and frame-stream tests."""

    def __init__(
        self,
        *,
        header_payload: dict[str, Any] | bytes | None = None,
        header_rc: int = 0,
        frame_lines: list[bytes] | None = None,
        frame_rc: int = 0,
    ) -> None:
        self._header_payload = header_payload
        self._header_rc = header_rc
        self._frame_lines = frame_lines or []
        self._frame_rc = frame_rc
        self.invocations: list[list[str]] = []

    def run(
        self,
        argv: Any,
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
    ) -> SubprocessResult:
        self.invocations.append(list(argv))
        if isinstance(self._header_payload, bytes):
            raw = self._header_payload
        else:
            raw = json.dumps(self._header_payload).encode("utf-8")
        return SubprocessResult(returncode=self._header_rc, stdout=raw, stderr=b"")

    def run_line_stream(
        self,
        argv: Any,
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
        on_line: Any,
    ) -> int:
        self.invocations.append(list(argv))
        for line in self._frame_lines:
            on_line(line)
        return self._frame_rc


def _header(
    *,
    width: int = 1280,
    height: int = 720,
    r_fps: str = "30/1",
    avg_fps: str = "30/1",
    v_tb: str = "1/15360",
    v_start: str = "0.000000",
    v_dur: str = "2.000000",
    format_dur: str | None = None,
    include_video: bool = True,
    audio_streams: list[dict[str, Any]] | None = None,
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2",
    rotation: int | None = None,
) -> dict[str, Any]:
    streams: list[dict[str, Any]] = []
    if include_video:
        vstream: dict[str, Any] = {
            "index": 0,
            "codec_type": "video",
            "codec_name": "h264",
            "width": width,
            "height": height,
            "r_frame_rate": r_fps,
            "avg_frame_rate": avg_fps,
            "time_base": v_tb,
            "start_time": v_start,
            "duration": v_dur,
            "pix_fmt": "yuv420p",
        }
        if rotation is not None:
            vstream["tags"] = {"rotate": str(rotation)}
        streams.append(vstream)
    if audio_streams is None:
        streams.append(
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "48000",
                "channels": 2,
                "time_base": "1/48000",
                "duration_ts": 96000,
                "start_time": "0.000000",
            }
        )
    else:
        streams.extend(audio_streams)
    fmt_duration = (
        format_dur if format_dur is not None else ("2.000000" if float(v_dur) <= 0 else v_dur)
    )
    return {
        "format": {"format_name": format_name, "duration": fmt_duration},
        "streams": streams,
    }


def _cfr_lines(count: int, step_ticks: int, *, start_tick: int = 0, sidx: int = 0) -> list[bytes]:
    return [
        f"media_type=video|stream_index={sidx}|best_effort_timestamp={start_tick + i * step_ticks}".encode()
        for i in range(count)
    ]


# -------------------------------------------------------------------------
# Metadata parsing & CFR/VFR classification tests
# -------------------------------------------------------------------------
def test_inspect_valid_cfr_mp4_with_audio(tmp_path: Path) -> None:
    media = tmp_path / "cfr.mp4"
    media.write_bytes(b"fake-mp4")
    # 30 fps at tb 1/15360 => 512 ticks per frame
    runner = _FakeRunner(header_payload=_header(), frame_lines=_cfr_lines(60, 512))
    inspector = MediaInspector(MediaInspectionConfig(), runner=runner)

    res = inspector.inspect(media)
    assert res.is_vfr is False
    assert res.frame_count == 60
    assert res.nominal_fps.num == 30 and res.nominal_fps.den == 1
    assert res.video.width == 1280 and res.video.height == 720
    assert res.has_audio is True
    assert res.audio is not None and res.audio.sample_rate == 48_000
    assert "-show_frames" in runner.invocations[1]


def test_inspect_cfr_not_misclassified_when_avg_and_r_fps_differ_slightly(tmp_path: Path) -> None:
    media = tmp_path / "cfr_diff_avg.mp4"
    media.write_bytes(b"fake")
    # Header avg_frame_rate differs slightly, but actual decoded timestamps are exact 30fps CFR
    runner = _FakeRunner(
        header_payload=_header(r_fps="30/1", avg_fps="2997/100"),
        frame_lines=_cfr_lines(30, 512),
    )
    res = MediaInspector(MediaInspectionConfig(), runner=runner).inspect(media)
    assert res.is_vfr is False


def test_inspect_valid_vfr_mp4_irregular_timestamps(tmp_path: Path) -> None:
    media = tmp_path / "vfr.mp4"
    media.write_bytes(b"fake")
    # Irregular intervals at 1/1000 time_base: 0, 33, 66, 200, 233, 450
    ticks = [0, 33, 66, 200, 233, 450]
    lines = [f"media_type=video|stream_index=0|best_effort_timestamp={t}".encode() for t in ticks]
    runner = _FakeRunner(
        header_payload=_header(r_fps="30/1", avg_fps="15/1", v_tb="1/1000"),
        frame_lines=lines,
    )
    res = MediaInspector(MediaInspectionConfig(), runner=runner).inspect(media)
    assert res.is_vfr is True
    assert res.frame_count == 6
    assert res.cfr_classification_reason == "vfr_cadence_detected"


def test_inspect_video_only_missing_audio_stream_allowed(tmp_path: Path) -> None:
    media = tmp_path / "silent.mp4"
    media.write_bytes(b"fake")
    runner = _FakeRunner(
        header_payload=_header(audio_streams=[]),
        frame_lines=_cfr_lines(15, 512),
    )
    res = MediaInspector(MediaInspectionConfig(), runner=runner).inspect(media)
    assert res.has_audio is False
    assert res.audio is None
    assert res.is_vfr is False


def test_inspect_nonzero_and_negative_start_timestamps_and_rotation(tmp_path: Path) -> None:
    media = tmp_path / "offset.mp4"
    media.write_bytes(b"fake")
    runner = _FakeRunner(
        header_payload=_header(v_start="-0.033", rotation=90),
        frame_lines=_cfr_lines(10, 512, start_tick=-512),
    )
    res = MediaInspector(MediaInspectionConfig(), runner=runner).inspect(media)
    assert res.video.start_time_seconds == Fraction(-33, 1000)
    assert res.first_frame_pts_seconds == Fraction(-512, 15360)
    assert res.video.rotation_degrees == 90
    assert res.is_vfr is False


def test_inspect_coarse_time_base_quantization_distinguished_from_vfr(tmp_path: Path) -> None:
    media = tmp_path / "coarse_tb.mp4"
    media.write_bytes(b"fake")
    # 30fps with 1/90000 tb -> exact 3000 ticks, +/- 1 tick quantization stays CFR
    ticks = [0, 3001, 6000, 8999, 12000]
    lines = [f"media_type=video|stream_index=0|best_effort_timestamp={t}".encode() for t in ticks]
    runner = _FakeRunner(
        header_payload=_header(r_fps="30/1", avg_fps="30/1", v_tb="1/90000"),
        frame_lines=lines,
    )
    res = MediaInspector(MediaInspectionConfig(), runner=runner).inspect(media)
    assert res.is_vfr is False


@pytest.mark.parametrize(
    ("bad_payload", "expected_reason"),
    [
        (b"{not-json", "ffprobe_invalid_json"),
        (b'{"format": {}, "format": {}}', "ffprobe_invalid_json"),
        (_header(include_video=False), "missing_video"),
        (_header(width=0, height=720), "video_dimensions_out_of_bounds"),
        (_header(width=9999, height=720), "video_dimensions_out_of_bounds"),
        (_header(r_fps="0/0"), "invalid_video_rate_metadata"),
        (_header(v_dur="9999.0"), "media_duration_exceeded"),
        (_header(v_dur="-1.0"), "invalid_video_duration"),
        (_header(format_dur="-1.0"), "invalid_format_duration"),
    ],
)
def test_inspect_rejects_malformed_or_invalid_metadata(
    tmp_path: Path, bad_payload: Any, expected_reason: str
) -> None:
    media = tmp_path / "bad.mp4"
    media.write_bytes(b"fake")
    runner = _FakeRunner(header_payload=bad_payload, frame_lines=_cfr_lines(5, 512))
    with pytest.raises(AppError) as exc_info:
        MediaInspector(MediaInspectionConfig(), runner=runner).inspect(media)
    assert exc_info.value.detail.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert exc_info.value.detail.details["reason"] == expected_reason


def test_inspect_rejects_duplicate_and_non_monotonic_timestamps(tmp_path: Path) -> None:
    media = tmp_path / "dup_ts.mp4"
    media.write_bytes(b"fake")
    lines = [
        b"media_type=video|stream_index=0|best_effort_timestamp=0",
        b"media_type=video|stream_index=0|best_effort_timestamp=512",
        b"media_type=video|stream_index=0|best_effort_timestamp=512",
    ]
    runner = _FakeRunner(header_payload=_header(), frame_lines=lines)
    with pytest.raises(AppError) as exc_info:
        MediaInspector(MediaInspectionConfig(), runner=runner).inspect(media)
    assert exc_info.value.detail.details["reason"] == "duplicate_or_non_monotonic_timestamp"


def test_inspect_rejects_frame_count_exceeding_scan_limit(tmp_path: Path) -> None:
    media = tmp_path / "too_many.mp4"
    media.write_bytes(b"fake")
    runner = _FakeRunner(header_payload=_header(), frame_lines=_cfr_lines(12, 512))
    cfg = MediaInspectionConfig(max_frames=10)
    with pytest.raises(AppError) as exc_info:
        MediaInspector(cfg, runner=runner).inspect(media)
    assert exc_info.value.detail.details["reason"] == "media_frames_exceeded"


# -------------------------------------------------------------------------
# Real BoundedSubprocessRunner safety tests (timeout, stdout/stderr cap, cancel)
# -------------------------------------------------------------------------
def test_bounded_subprocess_runner_timeout_and_pgid_termination() -> None:
    runner = BoundedSubprocessRunner()
    with pytest.raises(AppError) as exc_info:
        runner.run(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout_seconds=0.3,
            max_stdout_bytes=4096,
            max_stderr_bytes=4096,
            tool_name="ffprobe",
        )
    assert exc_info.value.http_status == 408
    assert exc_info.value.detail.retryable is True
    assert exc_info.value.detail.details["reason"] == "ffprobe_timeout"


def test_bounded_subprocess_runner_stdout_and_stderr_overflow() -> None:
    runner = BoundedSubprocessRunner()
    with pytest.raises(AppError) as out_exc:
        runner.run(
            [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'x' * 50000)"],
            timeout_seconds=5.0,
            max_stdout_bytes=1024,
            max_stderr_bytes=4096,
            tool_name="ffprobe",
        )
    assert out_exc.value.detail.details["reason"] == "ffprobe_stdout_overflow"

    with pytest.raises(AppError) as err_exc:
        runner.run(
            [sys.executable, "-c", "import sys; sys.stderr.buffer.write(b'e' * 50000)"],
            timeout_seconds=5.0,
            max_stdout_bytes=4096,
            max_stderr_bytes=1024,
            tool_name="ffprobe",
        )
    assert err_exc.value.detail.details["reason"] == "ffprobe_stderr_overflow"


def test_bounded_subprocess_runner_cancels_on_callback_error() -> None:
    runner = BoundedSubprocessRunner()

    class _AbortStream(RuntimeError):
        pass

    seen = 0

    def _abort_after_two(_line: bytes) -> None:
        nonlocal seen
        seen += 1
        if seen >= 2:
            raise _AbortStream("stop now")

    with pytest.raises(_AbortStream):
        runner.run_line_stream(
            [
                sys.executable,
                "-c",
                (
                    "import sys, time\n"
                    "for i in range(1000):\n"
                    "  print(f'line={i}', flush=True)\n"
                    "  time.sleep(0.01)\n"
                ),
            ],
            timeout_seconds=5.0,
            max_stdout_bytes=65536,
            max_stderr_bytes=4096,
            tool_name="ffprobe",
            on_line=_abort_after_two,
        )
    assert seen == 2


def test_subprocess_parent_exited_child_alive_termination(tmp_path: Path) -> None:
    """Regression test: parent process exits while child remains alive holding pipes.

    Verifies that timeout signals the entire process group (even when parent has exited),
    escalates cleanly, terminates the child, and does not hang waiting on open pipes.
    """
    runner = BoundedSubprocessRunner()
    pid_file = tmp_path / "child.pid"
    script = (
        "import os, time, sys\n"
        "pid = os.fork()\n"
        "if pid != 0:\n"
        f"    with open(r'{pid_file}', 'w') as f:\n"
        "        f.write(str(pid))\n"
        "    sys.exit(0)\n"
        "time.sleep(60)\n"
    )
    t0 = time.monotonic()
    with pytest.raises(AppError) as exc_info:
        runner.run(
            [sys.executable, "-c", script],
            timeout_seconds=0.5,
            max_stdout_bytes=4096,
            max_stderr_bytes=4096,
            tool_name="test_tool",
        )
    elapsed = time.monotonic() - t0
    assert exc_info.value.http_status == 408
    assert exc_info.value.detail.details.get("reason") == "test_tool_timeout"
    assert elapsed < 3.0

    assert pid_file.exists()
    child_pid = int(pid_file.read_text().strip())
    dead = False
    for _ in range(50):
        try:
            os.kill(child_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            dead = True
            break
    assert dead, f"Orphaned child process {child_pid} was not terminated by terminate_process_group"


def test_subprocess_parent_exited_child_alive_cancellation(tmp_path: Path) -> None:
    """Regression test: parent exits while child is alive, and caller cancels/raises."""
    runner = BoundedSubprocessRunner()
    pid_file = tmp_path / "child_cancel.pid"
    script = (
        "import os, time, sys\n"
        "pid = os.fork()\n"
        "if pid != 0:\n"
        f"    with open(r'{pid_file}', 'w') as f:\n"
        "        f.write(str(pid))\n"
        "    sys.exit(0)\n"
        "for i in range(1000):\n"
        "    sys.stdout.buffer.write(f'line={i}\\n'.encode())\n"
        "    sys.stdout.buffer.flush()\n"
        "    time.sleep(0.02)\n"
    )

    class _StopStream(RuntimeError):
        pass

    seen = 0

    def _abort(_line: bytes) -> None:
        nonlocal seen
        seen += 1
        if seen >= 2:
            raise _StopStream("cancel now")

    t0 = time.monotonic()
    with pytest.raises(_StopStream):
        runner.run_line_stream(
            [sys.executable, "-c", script],
            timeout_seconds=5.0,
            max_stdout_bytes=65536,
            max_stderr_bytes=4096,
            tool_name="test_tool",
            on_line=_abort,
        )
    elapsed = time.monotonic() - t0
    assert seen >= 2
    assert elapsed < 3.0

    assert pid_file.exists()
    child_pid = int(pid_file.read_text().strip())
    dead = False
    for _ in range(50):
        try:
            os.kill(child_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            dead = True
            break
    assert dead, f"Orphaned child process {child_pid} was not terminated by terminate_process_group"


def test_real_ffprobe_inspects_synthetic_cfr_mp4(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "real_cfr.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=128x64:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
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
            str(out_mp4),
        ],
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0:
        pytest.skip("ffmpeg unavailable in test environment")

    res = MediaInspector(MediaInspectionConfig()).inspect(out_mp4)
    assert res.is_vfr is False
    assert res.video.width == 128 and res.video.height == 64
    assert res.nominal_fps.num == 30 and res.nominal_fps.den == 1
    assert res.frame_count == 30
    assert res.has_audio is True
    assert res.audio is not None and res.audio.sample_rate == 48_000
