"""Bounded, deadlock-free subprocess execution with strict wall-clock timeouts and PGID cleanup.

Design guarantees:
- Never invokes a shell (`shell=False`, explicit `Sequence[str]` argv).
- Starts child in a dedicated process group (`start_new_session=True`) so timeout,
  cancellation, output overflow, or malformed-stream aborts terminate the entire process
  group (`SIGTERM` -> grace period -> `SIGKILL`).
- Uses non-blocking pipes + `selectors.DefaultSelector` with a monotonic deadline so
  blocking `stdout`/`stderr` reads can never hang past `timeout_seconds`.
- Bounds both `stdout` and `stderr` bytes and closes all file descriptors unconditionally.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Protocol

from shared.contracts import AppError, ErrorCode

_READ_CHUNK_BYTES = 16_384
_TERM_GRACE_SECONDS = 0.5


@dataclass(frozen=True)
class SubprocessResult:
    """Bounded output captured from a completed subprocess."""

    returncode: int
    stdout: bytes
    stderr: bytes


class SubprocessRunner(Protocol):
    """Injectable subprocess execution interface for FFprobe/FFmpeg and unit test doubles."""

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
    ) -> SubprocessResult: ...

    def run_line_stream(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
        on_line: Callable[[bytes], None],
    ) -> int: ...


def terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate an entire subprocess process group cleanly, escalating to SIGKILL if needed.

    Guarantees:
    1. The process group is signalled even if the parent process has already exited.
    2. SIGTERM is sent to the original process group.
    3. The grace period is bounded.
    4. SIGKILL is sent to the process group if descendants remain.
    5. The parent is reaped safely.
    6. Process lookup and permission errors are handled without hiding genuine failures.
    7. No unrelated process group can be signalled (guards against pid <= 1).
    """
    pgid = proc.pid
    if pgid is None or pgid <= 1:
        return

    # 1 & 2. Signal the process group even if the parent has already exited.
    group_alive = True
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        group_alive = False
    except PermissionError:
        with suppress(ProcessLookupError, PermissionError):
            proc.terminate()

    # 3. Bounded grace period waiting for all processes in the process group to exit.
    if group_alive:
        deadline = time.monotonic() + _TERM_GRACE_SECONDS
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                group_alive = False
                break
            except PermissionError:
                break
            time.sleep(0.02)

    # 4. Escalate to SIGKILL if descendants remain.
    if group_alive:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            group_alive = False
        except PermissionError:
            with suppress(ProcessLookupError, PermissionError):
                proc.kill()

    # Wait briefly after SIGKILL for kernel cleanup of descendants
    if group_alive:
        kill_deadline = time.monotonic() + 0.5
        while time.monotonic() < kill_deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                break
            time.sleep(0.01)

    # 5. Reap the parent process safely.
    with suppress(OSError, subprocess.SubprocessError):
        proc.wait(timeout=2.0)


def _close_pipes(proc: subprocess.Popen[bytes]) -> None:
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            with suppress(OSError):
                stream.close()


def _timeout_error(tool_name: str, timeout_seconds: float) -> AppError:
    return AppError(
        ErrorCode.INVALID_MEDIA_FORMAT,
        f"{tool_name} exceeded the maximum allowed execution time.",
        http_status=408,
        retryable=True,
        details={
            "tool": tool_name,
            "timeout_seconds": timeout_seconds,
            "reason": f"{tool_name}_timeout",
        },
    )


def _overflow_error(tool_name: str, stream_name: str, limit_bytes: int) -> AppError:
    return AppError(
        ErrorCode.INVALID_MEDIA_FORMAT,
        f"{tool_name} {stream_name} exceeded the maximum allowed output size.",
        http_status=400,
        retryable=False,
        details={
            "tool": tool_name,
            "stream": stream_name,
            "max_bytes": limit_bytes,
            "reason": f"{tool_name}_{stream_name}_overflow",
        },
    )


def _spawn_error(tool_name: str, exc: OSError) -> AppError:
    return AppError(
        ErrorCode.INTERNAL_ERROR,
        f"Failed to launch required media tool '{tool_name}'.",
        http_status=500,
        retryable=False,
        details={
            "tool": tool_name,
            "os_error": exc.strerror or str(exc),
            "reason": f"{tool_name}_exec_failed",
        },
    )


class BoundedSubprocessRunner:
    """Production POSIX subprocess runner with selector-enforced deadlines and output caps."""

    def _spawn(self, argv: Sequence[str], tool_name: str) -> subprocess.Popen[bytes]:
        if not argv:
            raise AppError(
                ErrorCode.INTERNAL_ERROR,
                "Subprocess command must not be empty.",
                http_status=500,
                details={"tool": tool_name, "reason": "empty_argv"},
            )
        try:
            return subprocess.Popen(
                list(argv),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                start_new_session=True,
            )
        except OSError as exc:
            raise _spawn_error(tool_name, exc) from exc

    def _drain_pipes(
        self,
        proc: subprocess.Popen[bytes],
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
        on_stdout_chunk: Callable[[bytes], None],
    ) -> tuple[int, bytes]:
        assert proc.stdout is not None and proc.stderr is not None
        out_fd = proc.stdout.fileno()
        err_fd = proc.stderr.fileno()
        os.set_blocking(out_fd, False)
        os.set_blocking(err_fd, False)

        selector = selectors.DefaultSelector()
        selector.register(out_fd, selectors.EVENT_READ, data="stdout")
        selector.register(err_fd, selectors.EVENT_READ, data="stderr")

        deadline = time.monotonic() + timeout_seconds
        stdout_total = 0
        stderr_buf = bytearray()

        try:
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _timeout_error(tool_name, timeout_seconds)
                events = selector.select(timeout=min(remaining, 0.25))
                if not events:
                    if time.monotonic() >= deadline:
                        raise _timeout_error(tool_name, timeout_seconds)
                    continue
                for key, _ in events:
                    fd = key.fd
                    label = key.data
                    try:
                        chunk = os.read(fd, _READ_CHUNK_BYTES)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(fd)
                        continue
                    if label == "stdout":
                        stdout_total += len(chunk)
                        if stdout_total > max_stdout_bytes:
                            raise _overflow_error(tool_name, "stdout", max_stdout_bytes)
                        on_stdout_chunk(chunk)
                    else:
                        if len(stderr_buf) + len(chunk) > max_stderr_bytes:
                            raise _overflow_error(tool_name, "stderr", max_stderr_bytes)
                        stderr_buf.extend(chunk)

            remaining = max(0.0, deadline - time.monotonic())
            try:
                returncode = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise _timeout_error(tool_name, timeout_seconds) from exc
            return returncode, bytes(stderr_buf)
        except BaseException:
            terminate_process_group(proc)
            raise
        finally:
            selector.close()
            _close_pipes(proc)

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
    ) -> SubprocessResult:
        proc = self._spawn(argv, tool_name)
        stdout_buf = bytearray()
        returncode, stderr_bytes = self._drain_pipes(
            proc,
            timeout_seconds=timeout_seconds,
            max_stdout_bytes=max_stdout_bytes,
            max_stderr_bytes=max_stderr_bytes,
            tool_name=tool_name,
            on_stdout_chunk=stdout_buf.extend,
        )
        return SubprocessResult(
            returncode=returncode,
            stdout=bytes(stdout_buf),
            stderr=stderr_bytes,
        )

    def run_line_stream(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
        on_line: Callable[[bytes], None],
    ) -> int:
        proc = self._spawn(argv, tool_name)
        pending = bytearray()

        def _consume(chunk: bytes) -> None:
            pending.extend(chunk)
            while True:
                nl = pending.find(b"\n")
                if nl < 0:
                    break
                line = bytes(pending[:nl]).rstrip(b"\r")
                del pending[: nl + 1]
                on_line(line)

        returncode, _stderr_bytes = self._drain_pipes(
            proc,
            timeout_seconds=timeout_seconds,
            max_stdout_bytes=max_stdout_bytes,
            max_stderr_bytes=max_stderr_bytes,
            tool_name=tool_name,
            on_stdout_chunk=_consume,
        )
        if pending:
            on_line(bytes(pending).rstrip(b"\r"))
        return returncode
