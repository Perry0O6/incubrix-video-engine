"""Unit, timing-boundary, and real spawned-worker tests for M8.1 Phase B."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import pytest

from api.config import APISettings
from api.media.audio import AudioPreparationConfig, AudioPreparer
from api.media.inspector import MediaInspectionConfig, MediaInspector
from api.media.providers import (
    DeterministicMockProvider,
    FasterWhisperConfig,
    FasterWhisperProvider,
    RawTranscriptionResult,
    RawWordTiming,
)
from api.media.transcript import (
    build_initial_transcript_version,
    convert_words_to_tokens,
)
from shared.contracts import AppError, ErrorCode, PositiveRational, SourceMedia


def _source(
    *,
    fps_num: int = 30,
    fps_den: int = 1,
    duration_frames: int = 60,
    sample_rate: int = 48_000,
    has_audio: bool = True,
    was_vfr: bool = False,
) -> SourceMedia:
    dur_samples = int(duration_frames * sample_rate * fps_den / fps_num) if has_audio else 0
    return SourceMedia(
        media_id="med_tx_test_1",
        sha256=hashlib.sha256(b"tx-source").hexdigest(),
        width=128,
        height=64,
        fps=PositiveRational(num=fps_num, den=fps_den),
        duration_frames=duration_frames,
        sample_rate=sample_rate,
        duration_samples=dur_samples,
        has_audio=has_audio,
        was_vfr=was_vfr,
    )


# -------------------------------------------------------------------------
# Top-level picklable worker targets for real `spawn` process isolation tests
# -------------------------------------------------------------------------


def _is_pid_running(pid: int) -> bool:
    """Return False if PID does not exist or is a dead zombie (<defunct>) awaiting init reap."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            fields = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
            if fields and fields[0] == "Z":
                return False
        except OSError:
            return False
    return True


_IGNORE_SIGTERM_CMD = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
)


def _spawn_test_worker(conn: Connection, _cfg: dict[str, Any]) -> None:
    """Spawned test worker supporting warm reuse, SIGTERM-ignoring grandchildren, and crash."""
    pgid: int | None = None
    try:
        os.setsid()
        pgid = os.getpgrp()
    except OSError:
        pgid = None
    conn.send({"type": "started", "pgid": pgid})
    conn.send({"type": "ready", "pgid": pgid})
    while True:
        try:
            req = conn.recv()
        except EOFError:
            break
        if not isinstance(req, dict) or req.get("cmd") == "shutdown":
            break
        audio_path = str(req["audio_path"])
        if audio_path.startswith("HANG:"):
            pid_file = Path(audio_path.split(":", 1)[1])
            child = subprocess.Popen(
                [sys.executable, "-c", _IGNORE_SIGTERM_CMD],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pid_file.write_text(str(child.pid), encoding="utf-8")
            time.sleep(60)
        elif audio_path.startswith("CRASH_WITH_CHILD:"):
            # Spawn a SIGTERM-ignoring grandchild, then main worker exits immediately!
            pid_file = Path(audio_path.split(":", 1)[1])
            child = subprocess.Popen(
                [sys.executable, "-c", _IGNORE_SIGTERM_CMD],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pid_file.write_text(str(child.pid), encoding="utf-8")
            os._exit(1)
        elif audio_path.startswith("RAW_ERROR:"):
            conn.send(
                {
                    "type": "error",
                    "reason": "provider_processing_failed",
                    "detail": "RuntimeError: failed reading /internal/secret/model.bin",
                }
            )
        elif audio_path.startswith("DELAY:"):
            time.sleep(float(audio_path.split(":", 1)[1]))
            conn.send(
                {
                    "type": "ok",
                    "language": "en",
                    "words": [{"text": "serialized", "start": 0.0, "end": 0.5, "confidence": 0.99}],
                }
            )
        else:
            conn.send(
                {
                    "type": "ok",
                    "language": "en",
                    "words": [
                        {"text": "hello", "start": 0.0, "end": 0.4, "confidence": 0.97},
                        {"text": "world", "start": 0.5, "end": 0.9, "confidence": 0.95},
                    ],
                }
            )


def _spawn_cuda_fail_worker(conn: Connection, _cfg: dict[str, Any]) -> None:
    try:
        os.setsid()
    except OSError:
        pass
    conn.send(
        {
            "type": "init_error",
            "reason": "cuda_unavailable",
            "message": "Configured STT device 'cuda' is not available on this host.",
        }
    )


# -------------------------------------------------------------------------
# Independent Exact Rational Timestamp Conversion Tests
# -------------------------------------------------------------------------
def test_independent_frame_and_sample_conversion() -> None:
    # At 30 fps / 48 kHz: t=0.010s -> 0.3 frames (rounds to 0), 480 samples (NOT 0!)
    # t=0.110s -> 3.3 frames (rounds to 3), 5280 samples (NOT 3*1600=4800!)
    src = _source(fps_num=30, fps_den=1, duration_frames=60, sample_rate=48_000)
    words = [
        RawWordTiming(text="Quick", start_seconds="0.010", end_seconds="0.110", confidence=0.92),
        RawWordTiming(text="test!", start_seconds="0.110", end_seconds="0.500", confidence=0.95),
    ]
    tokens = convert_words_to_tokens(words, src)
    assert len(tokens) == 2

    assert tokens[0].word_id == "w_000001"
    assert tokens[0].norm_text == "quick"
    assert tokens[0].src_frames.start_frame == 0
    assert tokens[0].src_frames.end_frame == 3
    assert tokens[0].src_samples is not None
    assert tokens[0].src_samples.start_sample == 480
    assert tokens[0].src_samples.end_sample == 5280

    # Adjacent word boundary preserved cleanly
    assert tokens[1].src_frames.start_frame == 3
    assert tokens[1].src_frames.end_frame == 15
    assert tokens[1].silence_before_frames == 0
    assert tokens[1].silence_after_frames == 45
    assert tokens[1].src_samples is not None
    assert tokens[1].src_samples.start_sample == 5280
    assert tokens[1].src_samples.end_sample == 24_000


def test_subframe_positive_duration_vs_literal_zero_duration() -> None:
    src = _source(fps_num=30, fps_den=1, duration_frames=60)
    # 0.005s..0.010s -> both round to frame 0, but strictly positive -> [0, 1) frame, [240, 480)
    tokens = convert_words_to_tokens(
        [RawWordTiming(text="a", start_seconds="0.005", end_seconds="0.010", confidence=0.8)],
        src,
    )
    assert tokens[0].src_frames.start_frame == 0
    assert tokens[0].src_frames.end_frame == 1
    assert tokens[0].src_samples is not None
    assert tokens[0].src_samples.start_sample == 240
    assert tokens[0].src_samples.end_sample == 480

    # Literal zero-duration rejected fail-closed
    with pytest.raises(AppError) as exc_info:
        convert_words_to_tokens(
            [RawWordTiming(text="a", start_seconds="0.20", end_seconds="0.20", confidence=0.8)],
            src,
        )
    assert exc_info.value.http_status == 422
    assert exc_info.value.detail.details["reason"] == "zero_duration_word"


def test_overlapping_words_policy_no_silent_shift() -> None:
    src = _source(fps_num=30, fps_den=1, duration_frames=60)
    # Small overlap (0.02s <= 1/30s): preserved unshifted, silence_before_frames clamped to 0
    tokens = convert_words_to_tokens(
        [
            RawWordTiming(text="one", start_seconds="0.00", end_seconds="0.32", confidence=0.9),
            RawWordTiming(text="two", start_seconds="0.30", end_seconds="0.60", confidence=0.9),
        ],
        src,
    )
    assert tokens[0].src_frames.end_frame == 10
    assert tokens[1].src_frames.start_frame == 9  # NOT silently shifted to 10
    assert tokens[1].silence_before_frames == 0

    # Gross overlap (0.20s > 1/30s): rejected fail-closed
    with pytest.raises(AppError) as exc_info:
        convert_words_to_tokens(
            [
                RawWordTiming(text="one", start_seconds="0.00", end_seconds="0.50", confidence=0.9),
                RawWordTiming(text="two", start_seconds="0.30", end_seconds="0.70", confidence=0.9),
            ],
            src,
        )
    assert exc_info.value.detail.details["reason"] == "overlapping_word_timestamps"


def test_media_end_tolerance_and_out_of_range_rejection() -> None:
    src = _source(fps_num=30, fps_den=1, duration_frames=30)  # exactly 1.000s
    # 1.02s exceeds 1.00s by 0.02s <= 1/30s -> bounded cleanly to 30 frames / 48000 samples
    tokens = convert_words_to_tokens(
        [RawWordTiming(text="end", start_seconds="0.80", end_seconds="1.02", confidence=0.9)],
        src,
    )
    assert tokens[0].src_frames.end_frame == 30
    assert tokens[0].src_samples is not None
    assert tokens[0].src_samples.end_sample == 48_000

    # 1.10s exceeds 1.00s by > 1 frame -> rejected fail-closed
    with pytest.raises(AppError) as exc_info:
        convert_words_to_tokens(
            [RawWordTiming(text="late", start_seconds="0.80", end_seconds="1.10", confidence=0.9)],
            src,
        )
    assert exc_info.value.detail.details["reason"] == "out_of_range_timestamp"


@pytest.mark.parametrize(
    ("words", "expected_reason"),
    [
        ([], "empty_transcription"),
        (
            [RawWordTiming(text="x", start_seconds="0.0", end_seconds="0.5", confidence=None)],
            "missing_word_confidence",
        ),
        (
            [RawWordTiming(text="x", start_seconds="0.0", end_seconds="0.5", confidence=1.5)],
            "invalid_word_confidence",
        ),
        (
            [RawWordTiming(text="x", start_seconds=math.nan, end_seconds="0.5", confidence=0.9)],
            "invalid_provider_timestamps",
        ),
        (
            [RawWordTiming(text="x", start_seconds="-0.1", end_seconds="0.5", confidence=0.9)],
            "invalid_provider_timestamps",
        ),
        (
            [
                RawWordTiming(text="a", start_seconds="0.5", end_seconds="0.7", confidence=0.9),
                RawWordTiming(text="b", start_seconds="0.4", end_seconds="0.6", confidence=0.9),
            ],
            "invalid_provider_timestamps",
        ),
    ],
)
def test_invalid_provider_outputs_fail_closed(
    words: list[RawWordTiming], expected_reason: str
) -> None:
    src = _source()
    with pytest.raises(AppError) as exc_info:
        convert_words_to_tokens(words, src)
    assert exc_info.value.http_status == 422
    assert exc_info.value.detail.code == ErrorCode.TRANSCRIPTION_FAILED
    assert exc_info.value.detail.details["reason"] == expected_reason


def test_build_initial_transcript_version_vfr_normalized_grid_and_defaults() -> None:
    cfg = APISettings(environment="test")
    assert cfg.stt_provider == "faster_whisper"
    assert cfg.stt_model_size == "base"
    assert cfg.stt_device == "cpu"
    assert cfg.stt_compute_type == "int8"

    vfr_src = _source(fps_num=30, fps_den=1, duration_frames=41, was_vfr=True)
    raw = RawTranscriptionResult(
        provider_name="mock",
        provider_mode="mock",
        model_name="deterministic-mock-v1",
        stt_provider_label="mock",
        language="en",
        words=(
            RawWordTiming(text="Hello", start_seconds="0.0", end_seconds="0.5", confidence=0.99),
        ),
    )
    tv = build_initial_transcript_version(raw, vfr_src)
    assert tv.version == 1
    assert tv.parent_version is None
    assert tv.stt_provider == "mock"
    assert tv.speakers == []
    assert tv.words[0].speaker_id is None


# -------------------------------------------------------------------------
# Real Spawned Single-Worker Process Isolation Tests
# -------------------------------------------------------------------------
def test_spawned_worker_reuse_timeout_descendant_kill_restart_and_shutdown(
    tmp_path: Path,
) -> None:
    provider = FasterWhisperProvider(
        FasterWhisperConfig(
            model_size="base", device="cpu", compute_type="int8", timeout_seconds=5.0
        ),
        worker_target=_spawn_test_worker,
        startup_timeout_seconds=10.0,
    )
    try:
        # 1. Warm reuse across consecutive requests (exact same worker PID)
        r1 = provider.transcribe(Path("ok1.wav"))
        pid1 = provider.worker_pid
        assert pid1 is not None
        assert r1.provider_mode == "real"
        assert r1.stt_provider_label == "faster-whisper:base"

        r2 = provider.transcribe(Path("ok2.wav"))
        assert provider.worker_pid == pid1
        assert len(r2.words) == 2

        # 2. Hard timeout kills worker AND its spawned grandchild process group
        pid_file = tmp_path / "grandchild.pid"
        with pytest.raises(AppError) as exc_info:
            provider.transcribe(Path(f"HANG:{pid_file}"), timeout_seconds=0.6)
        assert exc_info.value.http_status == 504
        assert exc_info.value.detail.retryable is True
        assert exc_info.value.detail.details["reason"] == "provider_timeout"
        assert provider.worker_pid is None

        # Verify old worker PID is dead
        with pytest.raises(ProcessLookupError):
            os.kill(pid1, 0)

        # Verify grandchild PID (if spawned before timeout) was also killed by PGID kill
        if pid_file.is_file():
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            assert not _is_pid_running(gc_pid)

        # 3. Clean worker restart on subsequent request (new PID)
        r3 = provider.transcribe(Path("ok3.wav"))
        pid2 = provider.worker_pid
        assert pid2 is not None and pid2 != pid1
        assert len(r3.words) == 2
    finally:
        old_pid = provider.worker_pid
        provider.close()
        assert provider.worker_pid is None
        if old_pid is not None:
            with pytest.raises(ProcessLookupError):
                os.kill(old_pid, 0)


def test_spawned_worker_serializes_concurrent_requests() -> None:
    provider = FasterWhisperProvider(
        FasterWhisperConfig(timeout_seconds=10.0),
        worker_target=_spawn_test_worker,
        startup_timeout_seconds=10.0,
    )
    barrier = threading.Barrier(2)
    pids: list[int | None] = []
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            barrier.wait(timeout=5.0)
            res = provider.transcribe(Path("DELAY:0.15"))
            assert res.words[0].text == "serialized"
            pids.append(provider.worker_pid)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        t1 = threading.Thread(target=_run)
        t2 = threading.Thread(target=_run)
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)
        assert not errors
        assert len(pids) == 2
        assert pids[0] is not None and pids[0] == pids[1]
    finally:
        provider.close()


def test_cuda_unavailable_fails_closed_without_mock_fallback() -> None:
    provider = FasterWhisperProvider(
        FasterWhisperConfig(device="cuda", compute_type="float16"),
        worker_target=_spawn_cuda_fail_worker,
        startup_timeout_seconds=10.0,
    )
    try:
        with pytest.raises(AppError) as exc_info:
            provider.transcribe(Path("any.wav"))
        assert exc_info.value.http_status == 503
        assert exc_info.value.detail.details["reason"] == "cuda_unavailable"
    finally:
        provider.close()


def test_mock_provider_explicit_identity() -> None:
    mock = DeterministicMockProvider()
    res = mock.transcribe(Path("dummy.wav"))
    assert res.provider_mode == "mock"
    assert res.provider_name == "mock"
    assert res.stt_provider_label == "mock"


def test_audio_preparer_real_ffmpeg_extraction_and_cleanup(tmp_path: Path) -> None:
    cfr = tmp_path / "cfr.mp4"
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
            str(cfr),
        ],
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0:
        pytest.skip("ffmpeg unavailable")

    media_root = tmp_path / "media"
    inspector = MediaInspector(MediaInspectionConfig())
    preparer = AudioPreparer(AudioPreparationConfig(), inspector)
    src = _source(duration_frames=30)

    wav_seen: Path | None = None
    with preparer.prepare_for_transcription(cfr, source=src, media_root=media_root) as prep:
        wav_seen = prep.wav_path
        assert prep.wav_path.is_file()
        assert prep.sample_rate == 16_000
        assert prep.channels == 1
        assert prep.wav_path.stat().st_size > 16_000
    assert wav_seen is not None and not wav_seen.exists()


def test_spawned_worker_cleans_sigterm_ignoring_grandchild_after_worker_crash(
    tmp_path: Path,
) -> None:
    """Main worker exits immediately while SIGTERM-ignoring grandchild stays alive -> SIGKILLed."""
    provider = FasterWhisperProvider(
        FasterWhisperConfig(timeout_seconds=5.0),
        worker_target=_spawn_test_worker,
        startup_timeout_seconds=10.0,
    )
    pid_file = tmp_path / "orphan_gc.pid"
    try:
        with pytest.raises(AppError) as exc_info:
            provider.transcribe(Path(f"CRASH_WITH_CHILD:{pid_file}"))
        assert exc_info.value.http_status == 500
        assert exc_info.value.detail.details["reason"] == "provider_worker_crashed"
        assert provider.worker_pid is None
        assert provider.worker_pgid is None

        assert pid_file.is_file()
        gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert not _is_pid_running(gc_pid)
    finally:
        provider.close()


def test_faster_whisper_error_messages_are_sanitized(caplog: pytest.LogCaptureFixture) -> None:
    """Raw Faster-Whisper exception details and internal paths are logged, never returned."""
    provider = FasterWhisperProvider(
        FasterWhisperConfig(timeout_seconds=5.0),
        worker_target=_spawn_test_worker,
        startup_timeout_seconds=10.0,
    )
    try:
        with caplog.at_level("ERROR"), pytest.raises(AppError) as exc_info:
            provider.transcribe(Path("RAW_ERROR:boom"))
        assert exc_info.value.http_status == 500
        assert exc_info.value.detail.message == "Speech-to-text processing failed."
        assert "/internal/secret/model.bin" not in exc_info.value.detail.message
        assert "/internal/secret/model.bin" not in str(exc_info.value.detail.details)
    finally:
        provider.close()
