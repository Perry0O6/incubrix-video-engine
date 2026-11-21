"""Deadlock-free FFmpeg subprocess runner with process-group cancellation and progress parsing.

Design guarantees:
- Launches FFmpeg in a new POSIX session (`start_new_session=True`) so cancellation and
  timeouts terminate the entire process group (`SIGTERM` -> grace window -> `SIGKILL` ->
  `wait()`), preventing orphan descendants and zombies.
- Drains `stdout` (`-progress pipe:1`) and `stderr` concurrently in dedicated threads so
  neither OS pipe buffer (~64 KiB) can ever fill and deadlock FFmpeg.
- Caps retained `stderr` diagnostics with a bounded ring buffer to prevent unbounded memory
  growth on verbose FFmpeg logs.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import BinaryIO

from shared.contracts import ErrorCode, ErrorDetail

_MAX_STDERR_LINES = 500
_POLL_INTERVAL_SECONDS = 0.05


@dataclass(frozen=True)
class ProgressUpdate:
    """Parsed `-progress pipe:1` block emitted by FFmpeg."""

    frame: int | None = None
    out_time_us: int | None = None
    speed: str | None = None
    progress: str = "continue"


@dataclass(frozen=True)
class FFmpegRunResult:
    """Immutable outcome of a single FFmpeg execution."""

    ok: bool
    returncode: int | None
    stderr_tail: str = ""
    progress_updates: tuple[ProgressUpdate, ...] = ()
    cancelled: bool = False
    timed_out: bool = False
    error: ErrorDetail | None = None


def _err(
    code: ErrorCode,
    message: str,
    *,
    retryable: bool = False,
    **details: object,
) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=retryable, details=dict(details))


def terminate_process_group(
    proc: subprocess.Popen[bytes],
    *,
    grace_seconds: float = 2.0,
) -> None:
    """Terminate an FFmpeg process and all descendants in its POSIX process group."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        proc.terminate()

    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        proc.kill()
    proc.wait()


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped.startswith("-"):
        return int(stripped) if stripped[1:].isdigit() else None
    return int(stripped) if stripped.isdigit() else None


def _drain_progress(
    stream: BinaryIO,
    updates: list[ProgressUpdate],
    callback: Callable[[ProgressUpdate], None] | None,
) -> None:
    block: dict[str, str] = {}
    try:
        for raw_line in stream:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            block[key] = val
            if key == "progress":
                update = ProgressUpdate(
                    frame=_parse_optional_int(block.get("frame")),
                    out_time_us=_parse_optional_int(block.get("out_time_us")),
                    speed=block.get("speed"),
                    progress=val,
                )
                updates.append(update)
                if callback is not None:
                    try:
                        callback(update)
                    except Exception:  # noqa: BLE001, S110
                        pass
                block.clear()
    except (OSError, ValueError):
        pass


def _drain_stderr(stream: BinaryIO, ring: deque[str]) -> None:
    try:
        for raw_line in stream:
            ring.append(raw_line.decode("utf-8", errors="replace").rstrip("\r\n"))
    except (OSError, ValueError):
        pass


def run_ffmpeg(
    argv: Sequence[str],
    *,
    stdin_feeder: Callable[[BinaryIO], None] | None = None,
    timeout_seconds: float | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[ProgressUpdate], None] | None = None,
    grace_seconds: float = 2.0,
) -> FFmpegRunResult:
    """Execute FFmpeg with concurrent progress/stderr draining and process-group safety."""
    if cancel_event is not None and cancel_event.is_set():
        return FFmpegRunResult(
            ok=False,
            returncode=None,
            cancelled=True,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Render cancelled before FFmpeg launch.",
                reason="render_cancelled",
            ),
        )

    stdin_mode = subprocess.PIPE if stdin_feeder is not None else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(
            list(argv),
            stdin=stdin_mode,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        return FFmpegRunResult(
            ok=False,
            returncode=None,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Failed to launch FFmpeg: {exc}",
                reason="ffmpeg_launch_failed",
            ),
        )

    assert proc.stdout is not None and proc.stderr is not None
    progress_updates: list[ProgressUpdate] = []
    stderr_ring: deque[str] = deque(maxlen=_MAX_STDERR_LINES)
    feeder_error: list[BaseException] = []

    t_out = threading.Thread(
        target=_drain_progress,
        args=(proc.stdout, progress_updates, progress_callback),
        daemon=True,
    )
    t_err = threading.Thread(
        target=_drain_stderr,
        args=(proc.stderr, stderr_ring),
        daemon=True,
    )
    t_out.start()
    t_err.start()

    t_in: threading.Thread | None = None
    if stdin_feeder is not None:
        assert proc.stdin is not None
        stdin_pipe = proc.stdin

        def _run_feeder() -> None:
            try:
                stdin_feeder(stdin_pipe)
            except BrokenPipeError:
                # Encoder may have exited early; main thread inspects returncode & stderr.
                pass
            except BaseException as exc:  # noqa: BLE001
                feeder_error.append(exc)
            finally:
                try:
                    stdin_pipe.close()
                except OSError:
                    pass

        t_in = threading.Thread(target=_run_feeder, daemon=True)
        t_in.start()

    start_mono = time.monotonic()
    cancelled = False
    timed_out = False

    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                terminate_process_group(proc, grace_seconds=grace_seconds)
                break
            if feeder_error:
                terminate_process_group(proc, grace_seconds=grace_seconds)
                break
            if timeout_seconds is not None and (time.monotonic() - start_mono) >= timeout_seconds:
                timed_out = True
                terminate_process_group(proc, grace_seconds=grace_seconds)
                break
            time.sleep(_POLL_INTERVAL_SECONDS)
    finally:
        if proc.poll() is None:
            terminate_process_group(proc, grace_seconds=grace_seconds)
        if t_in is not None:
            t_in.join(timeout=2.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    stderr_tail = "\n".join(stderr_ring)
    rc = proc.returncode

    if cancelled:
        return FFmpegRunResult(
            ok=False,
            returncode=rc,
            stderr_tail=stderr_tail,
            progress_updates=tuple(progress_updates),
            cancelled=True,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "FFmpeg render was cancelled.",
                returncode=rc,
                reason="render_cancelled",
            ),
        )

    if timed_out:
        return FFmpegRunResult(
            ok=False,
            returncode=rc,
            stderr_tail=stderr_tail,
            progress_updates=tuple(progress_updates),
            timed_out=True,
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"FFmpeg render timed out after {timeout_seconds}s.",
                returncode=rc,
                timeout_seconds=timeout_seconds,
                reason="render_timeout",
            ),
        )

    if feeder_error:
        exc = feeder_error[0]
        return FFmpegRunResult(
            ok=False,
            returncode=rc,
            stderr_tail=stderr_tail,
            progress_updates=tuple(progress_updates),
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"Video frame selector failed while streaming to FFmpeg: {exc}",
                returncode=rc,
                stderr_tail=stderr_tail[-2000:],
                reason="frame_selector_failed",
            ),
        )

    if rc != 0:
        return FFmpegRunResult(
            ok=False,
            returncode=rc,
            stderr_tail=stderr_tail,
            progress_updates=tuple(progress_updates),
            error=_err(
                ErrorCode.RENDER_FAILED,
                f"FFmpeg exited with non-zero status {rc}.",
                returncode=rc,
                stderr_tail=stderr_tail[-2000:],
                reason="ffmpeg_non_zero",
            ),
        )

    return FFmpegRunResult(
        ok=True,
        returncode=0,
        stderr_tail=stderr_tail,
        progress_updates=tuple(progress_updates),
    )
