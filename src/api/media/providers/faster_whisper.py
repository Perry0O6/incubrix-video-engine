"""Process-isolated Faster-Whisper STT provider with hard PGID timeout termination (M8.1).

Architecture & resource guarantees:
- Defaults: `model_size="base"`, `device="cpu"`, `compute_type="int8"`.
- CUDA is NEVER silently assumed: `device="cuda"` is explicitly validated inside the
  worker via `ctranslate2.get_cuda_device_count() > 0` before loading the model.
- Runs inference in a single spawned child process (`multiprocessing.get_context("spawn")`)
  that explicitly establishes its own session/process group (`os.setsid()`) and reports
  the verified `pgid` back to the parent.
- Serialized via a `threading.Lock` (worker count == 1; no worker pool) so constrained
  hardware never loads multiple Whisper models simultaneously.
- Keeps the model warm across normal requests; on timeout, crash, cancellation, or
  shutdown, terminates the verified child process group (`SIGTERM` -> grace -> `SIGKILL`)
  even if the main worker already exited, while never signaling an unrelated process group
  if `os.setsid()` failed.
- Never returns raw Faster-Whisper exception messages, filesystem paths, or stack traces
  to API clients; logs diagnostic details server-side and raises sanitized `AppError`s.
- Never silently falls back to a mock provider.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Literal

from api.config import APISettings
from api.media.providers.base import (
    ProviderMode,
    RawTranscriptionResult,
    RawWordTiming,
)
from shared.contracts import AppError, ErrorCode

STTDevice = Literal["cpu", "cuda"]
_TERM_GRACE_SECONDS = 0.5
_SIGKILL_REAP_SECONDS = 1.0
_STARTUP_TIMEOUT_SECONDS = 60.0
_LOGGER = logging.getLogger(__name__)

_SANITIZED_MESSAGES: dict[str, str] = {
    "provider_dependency_missing": "Speech-to-text provider dependency is not installed.",
    "cuda_unavailable": "Configured STT device 'cuda' is not available on this host.",
    "provider_init_failed": "Speech-to-text provider failed to initialize.",
    "provider_processing_failed": "Speech-to-text processing failed.",
    "invalid_worker_command": "Speech-to-text worker received an invalid request.",
    "provider_invalid_response": "Speech-to-text worker returned an invalid response.",
}


@dataclass(frozen=True)
class FasterWhisperConfig:
    """Explicit configuration for local Faster-Whisper inference."""

    model_size: str = "base"
    device: STTDevice = "cpu"
    compute_type: str = "int8"
    language: str | None = None
    timeout_seconds: float = 120.0
    download_root: Path | None = None
    local_files_only: bool = False

    @classmethod
    def from_settings(cls, settings: APISettings) -> FasterWhisperConfig:
        return cls(
            model_size=settings.stt_model_size,
            device=settings.stt_device,
            compute_type=settings.stt_compute_type,
            language=settings.stt_language,
            timeout_seconds=settings.stt_timeout_seconds,
            download_root=settings.stt_download_root,
            local_files_only=settings.stt_local_files_only,
        )


def _sanitized_message(reason: str, default: str) -> str:
    return _SANITIZED_MESSAGES.get(reason, default)


def _whisper_worker_main(conn: Connection, cfg_dict: dict[str, Any]) -> None:
    """Entrypoint executed inside the spawned single-slot Faster-Whisper child process."""
    pgid: int | None = None
    try:
        os.setsid()
        pgid = os.getpgrp()
    except OSError:
        pgid = None

    with suppress(OSError, EOFError):
        conn.send({"type": "started", "pgid": pgid})

    try:
        if cfg_dict["device"] == "cuda":
            try:
                import ctranslate2
            except ImportError as exc:
                conn.send(
                    {
                        "type": "init_error",
                        "reason": "provider_dependency_missing",
                        "detail": f"ctranslate2 import failed: {exc}",
                    }
                )
                return
            if ctranslate2.get_cuda_device_count() <= 0:
                conn.send(
                    {
                        "type": "init_error",
                        "reason": "cuda_unavailable",
                        "detail": "ctranslate2 reported 0 CUDA devices.",
                    }
                )
                return

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            conn.send(
                {
                    "type": "init_error",
                    "reason": "provider_dependency_missing",
                    "detail": f"faster_whisper import failed: {exc}",
                }
            )
            return

        model_kwargs: dict[str, Any] = {
            "device": cfg_dict["device"],
            "compute_type": cfg_dict["compute_type"],
            "local_files_only": bool(cfg_dict["local_files_only"]),
        }
        if cfg_dict.get("download_root"):
            model_kwargs["download_root"] = str(cfg_dict["download_root"])

        model = WhisperModel(cfg_dict["model_size"], **model_kwargs)
        conn.send({"type": "ready", "pgid": pgid})
    except Exception as exc:  # noqa: BLE001
        with suppress(OSError, EOFError):
            conn.send(
                {
                    "type": "init_error",
                    "reason": "provider_init_failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
        return

    try:
        while True:
            try:
                req = conn.recv()
            except EOFError:
                break
            if not isinstance(req, dict) or req.get("cmd") == "shutdown":
                break
            if req.get("cmd") != "transcribe":
                conn.send(
                    {
                        "type": "error",
                        "reason": "invalid_worker_command",
                        "detail": f"Unsupported command: {req.get('cmd')!r}",
                    }
                )
                continue
            try:
                segments, info = model.transcribe(
                    str(req["audio_path"]),
                    word_timestamps=True,
                    language=req.get("language"),
                )
                words: list[dict[str, Any]] = []
                for seg in segments:
                    seg_words = getattr(seg, "words", None)
                    if not seg_words:
                        continue
                    for w in seg_words:
                        words.append(
                            {
                                "text": str(getattr(w, "word", "")),
                                "start": getattr(w, "start", None),
                                "end": getattr(w, "end", None),
                                "confidence": getattr(w, "probability", None),
                            }
                        )
                detected_lang = getattr(info, "language", None)
                conn.send({"type": "ok", "language": detected_lang, "words": words})
            except Exception as exc:  # noqa: BLE001
                conn.send(
                    {
                        "type": "error",
                        "reason": "provider_processing_failed",
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )
    finally:
        with suppress(OSError):
            conn.close()


def _process_group_exists(pgid: int) -> bool:
    """Return True if any process still belongs to `pgid`."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _validate_child_pgid(raw_pgid: object) -> int | None:
    """Accept only a positive integer PGID strictly distinct from the parent's own PGID."""
    if isinstance(raw_pgid, bool) or not isinstance(raw_pgid, int) or raw_pgid <= 0:
        return None
    if raw_pgid == os.getpgrp():
        return None
    return raw_pgid


def _terminate_child_group(proc: multiprocessing.Process, pgid: int | None) -> None:
    """Terminate the worker and any descendants in its verified process group.

    - If `pgid` is verified (distinct from parent's PGID), signals the entire process
      group even when `proc` has already exited, reaping `proc` during the grace wait
      so zombies do not mask PGID liveness, and escalating to `SIGKILL` if any process
      remains in the group after `_TERM_GRACE_SECONDS`.
    - If `pgid` is `None` (session creation failed), NEVER calls `os.killpg()` to avoid
      signaling an unrelated process group; terminates only `proc` directly.
    """
    verified_pgid = _validate_child_pgid(pgid)
    if verified_pgid is not None:
        # Reap worker first if it already exited so a zombie does not keep PGID alive.
        if not proc.is_alive():
            with suppress(OSError, ValueError):
                proc.join(timeout=0.05)

        if proc.is_alive() or _process_group_exists(verified_pgid):
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(verified_pgid, signal.SIGTERM)
            deadline = time.monotonic() + _TERM_GRACE_SECONDS
            while time.monotonic() < deadline:
                with suppress(OSError, ValueError):
                    proc.join(timeout=0.02)
                if not proc.is_alive() and not _process_group_exists(verified_pgid):
                    return
                time.sleep(0.02)

            if proc.is_alive() or _process_group_exists(verified_pgid):
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(verified_pgid, signal.SIGKILL)
                reap_deadline = time.monotonic() + _SIGKILL_REAP_SECONDS
                while time.monotonic() < reap_deadline:
                    with suppress(OSError, ValueError):
                        proc.join(timeout=0.05)
                    if not proc.is_alive() and not _process_group_exists(verified_pgid):
                        break
                    time.sleep(0.02)
        with suppress(OSError, ValueError):
            proc.join(timeout=2.0)
        return

    # Fallback when session creation failed: terminate only the child process directly.
    if proc.is_alive():
        with suppress(OSError, ValueError):
            proc.terminate()
        with suppress(OSError, ValueError):
            proc.join(timeout=_TERM_GRACE_SECONDS)
    if proc.is_alive():
        with suppress(OSError, ValueError):
            proc.kill()
    with suppress(OSError, ValueError):
        proc.join(timeout=2.0)


class _ManagedWhisperWorker:
    """Single-slot spawned worker process manager with hard timeout & restart semantics."""

    def __init__(
        self,
        config: FasterWhisperConfig,
        *,
        worker_target: Callable[[Connection, dict[str, Any]], None] = _whisper_worker_main,
        startup_timeout_seconds: float = _STARTUP_TIMEOUT_SECONDS,
    ) -> None:
        self._config = config
        self._worker_target = worker_target
        self._startup_timeout = startup_timeout_seconds
        self._lock = threading.Lock()
        self._ctx = multiprocessing.get_context("spawn")
        self._proc: multiprocessing.Process | None = None
        self._conn: Connection | None = None
        self._worker_pgid: int | None = None

    @property
    def worker_pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.is_alive() else None

    @property
    def worker_pgid(self) -> int | None:
        return self._worker_pgid

    def _cfg_dict(self) -> dict[str, Any]:
        return {
            "model_size": self._config.model_size,
            "device": self._config.device,
            "compute_type": self._config.compute_type,
            "download_root": str(self._config.download_root)
            if self._config.download_root is not None
            else None,
            "local_files_only": self._config.local_files_only,
        }

    def _kill_and_reset_locked(self) -> None:
        conn = self._conn
        proc = self._proc
        pgid = self._worker_pgid
        self._conn = None
        self._proc = None
        self._worker_pgid = None
        if conn is not None:
            with suppress(OSError):
                conn.close()
        if proc is not None:
            _terminate_child_group(proc, pgid)

    def _ensure_started_locked(self, timeout_seconds: float) -> Connection:
        if self._proc is not None and self._proc.is_alive() and self._conn is not None:
            return self._conn

        self._kill_and_reset_locked()
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=self._worker_target,
            args=(child_conn, self._cfg_dict()),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self._proc = proc
        self._conn = parent_conn
        self._worker_pgid = None

        init_deadline = time.monotonic() + min(self._startup_timeout, max(timeout_seconds, 1.0))
        while True:
            remaining = init_deadline - time.monotonic()
            if remaining <= 0 or not parent_conn.poll(remaining):
                _LOGGER.error(
                    "STT worker initialization timed out",
                    extra={"model_size": self._config.model_size, "device": self._config.device},
                )
                self._kill_and_reset_locked()
                raise AppError(
                    ErrorCode.TRANSCRIPTION_FAILED,
                    "Speech-to-text provider initialization timed out.",
                    http_status=504,
                    retryable=True,
                    details={"reason": "provider_init_timeout"},
                )
            try:
                msg = parent_conn.recv()
            except EOFError as exc:
                _LOGGER.error(
                    "STT worker exited unexpectedly during initialization",
                    extra={"model_size": self._config.model_size, "device": self._config.device},
                )
                self._kill_and_reset_locked()
                raise AppError(
                    ErrorCode.TRANSCRIPTION_FAILED,
                    "Speech-to-text worker exited unexpectedly during initialization.",
                    http_status=503,
                    retryable=True,
                    details={"reason": "provider_init_crashed"},
                ) from exc

            if isinstance(msg, dict) and "pgid" in msg:
                verified = _validate_child_pgid(msg.get("pgid"))
                if verified is not None:
                    self._worker_pgid = verified

            if isinstance(msg, dict) and msg.get("type") == "started":
                continue
            if isinstance(msg, dict) and msg.get("type") == "ready":
                return parent_conn

            reason = (
                str(msg.get("reason", "provider_init_failed"))
                if isinstance(msg, dict)
                else "provider_init_failed"
            )
            detail = msg.get("detail") if isinstance(msg, dict) else None
            _LOGGER.error(
                "STT worker initialization failed",
                extra={
                    "reason": reason,
                    "detail": detail,
                    "model_size": self._config.model_size,
                    "device": self._config.device,
                },
            )
            self._kill_and_reset_locked()
            raise AppError(
                ErrorCode.TRANSCRIPTION_FAILED,
                _sanitized_message(reason, "Speech-to-text provider failed to initialize."),
                http_status=503,
                retryable=False,
                details={"reason": reason or "provider_init_failed"},
            )

    def request(
        self,
        *,
        audio_path: Path,
        language: str | None,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        """Serialize a single transcription request with hard PGID kill on timeout."""
        with self._lock:
            conn = self._ensure_started_locked(timeout_seconds)
            deadline = time.monotonic() + timeout_seconds
            try:
                conn.send(
                    {
                        "cmd": "transcribe",
                        "audio_path": str(audio_path),
                        "language": language,
                    }
                )
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        _LOGGER.error(
                            "STT inference timed out; terminating worker process group",
                            extra={
                                "timeout_seconds": timeout_seconds,
                                "worker_pgid": self._worker_pgid,
                            },
                        )
                        self._kill_and_reset_locked()
                        raise AppError(
                            ErrorCode.TRANSCRIPTION_FAILED,
                            "Speech-to-text inference exceeded the configured timeout.",
                            http_status=504,
                            retryable=True,
                            details={
                                "reason": "provider_timeout",
                                "timeout_seconds": timeout_seconds,
                            },
                        )
                    if conn.poll(min(remaining, 0.25)):
                        break
                reply = conn.recv()
            except AppError:
                raise
            except (EOFError, BrokenPipeError, OSError) as exc:
                _LOGGER.error(
                    "STT worker terminated unexpectedly during inference; cleaning process group",
                    extra={"worker_pgid": self._worker_pgid, "error": str(exc)},
                )
                self._kill_and_reset_locked()
                raise AppError(
                    ErrorCode.TRANSCRIPTION_FAILED,
                    "Speech-to-text worker terminated unexpectedly during inference.",
                    http_status=500,
                    retryable=True,
                    details={"reason": "provider_worker_crashed"},
                ) from exc
            except BaseException:
                self._kill_and_reset_locked()
                raise

            if not isinstance(reply, dict) or reply.get("type") != "ok":
                reason = (
                    str(reply.get("reason", "provider_processing_failed"))
                    if isinstance(reply, dict)
                    else "provider_invalid_response"
                )
                detail = reply.get("detail") if isinstance(reply, dict) else None
                _LOGGER.error(
                    "STT worker reported processing failure",
                    extra={
                        "reason": reason,
                        "detail": detail,
                        "model_size": self._config.model_size,
                    },
                )
                raise AppError(
                    ErrorCode.TRANSCRIPTION_FAILED,
                    _sanitized_message(reason, "Speech-to-text processing failed."),
                    http_status=500,
                    retryable=False,
                    details={"reason": reason},
                )
            return reply

    def close(self) -> None:
        """Gracefully shut down the spawned worker process and clean its process group."""
        with self._lock:
            if self._conn is not None and self._proc is not None and self._proc.is_alive():
                with suppress(OSError, BrokenPipeError):
                    self._conn.send({"cmd": "shutdown"})
                with suppress(OSError, ValueError):
                    self._proc.join(timeout=1.0)
            self._kill_and_reset_locked()


class FasterWhisperProvider:
    """Real local Faster-Whisper provider backed by a single process-isolated worker."""

    def __init__(
        self,
        config: FasterWhisperConfig,
        *,
        worker_target: Callable[[Connection, dict[str, Any]], None] = _whisper_worker_main,
        startup_timeout_seconds: float = _STARTUP_TIMEOUT_SECONDS,
    ) -> None:
        self._config = config
        self._worker = _ManagedWhisperWorker(
            config,
            worker_target=worker_target,
            startup_timeout_seconds=startup_timeout_seconds,
        )

    @property
    def config(self) -> FasterWhisperConfig:
        return self._config

    @property
    def provider_name(self) -> str:
        return "faster_whisper"

    @property
    def provider_mode(self) -> ProviderMode:
        return "real"

    @property
    def model_name(self) -> str:
        return self._config.model_size

    @property
    def worker_pid(self) -> int | None:
        return self._worker.worker_pid

    @property
    def worker_pgid(self) -> int | None:
        return self._worker.worker_pgid

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        timeout_seconds: float | None = None,
    ) -> RawTranscriptionResult:
        eff_timeout = (
            timeout_seconds if timeout_seconds is not None else self._config.timeout_seconds
        )
        eff_lang = language if language is not None else self._config.language
        reply = self._worker.request(
            audio_path=audio_path,
            language=eff_lang,
            timeout_seconds=eff_timeout,
        )
        raw_words = reply.get("words")
        if not isinstance(raw_words, list):
            raise AppError(
                ErrorCode.TRANSCRIPTION_FAILED,
                "Speech-to-text worker returned an invalid response.",
                http_status=500,
                details={"reason": "provider_invalid_response"},
            )
        parsed: list[RawWordTiming] = []
        for entry in raw_words:
            if not isinstance(entry, dict):
                raise AppError(
                    ErrorCode.TRANSCRIPTION_FAILED,
                    "Speech-to-text worker returned an invalid response.",
                    http_status=500,
                    details={"reason": "provider_invalid_response"},
                )
            parsed.append(
                RawWordTiming(
                    text=str(entry.get("text", "")),
                    start_seconds=entry.get("start"),  # type: ignore[arg-type]
                    end_seconds=entry.get("end"),  # type: ignore[arg-type]
                    confidence=entry.get("confidence"),
                    speaker_id=entry.get("speaker_id"),
                )
            )
        return RawTranscriptionResult(
            provider_name=self.provider_name,
            provider_mode=self.provider_mode,
            model_name=self.model_name,
            stt_provider_label=f"faster-whisper:{self._config.model_size}",
            language=reply.get("language") or eff_lang,
            words=tuple(parsed),
        )

    def close(self) -> None:
        self._worker.close()
