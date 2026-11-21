"""Unit tests for M5.2 post-render verification, bounded PCM streaming, and A/V sync."""

from __future__ import annotations

import collections.abc
import io
import json
import subprocess
import sys
import threading
import time
import typing
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_real_popen = subprocess.Popen

import renderer.ffmpeg_runner
import renderer.frame_selector
from renderer.filtergraph import build_filtergraph_plan
from renderer.frame_selector import (
    SegmentFramePlan,
    _close_decoder,
    _read_exact_frame,
    _spawn_decoder,
    stream_selected_frames_to_pipe,
)
from renderer.models import RenderAssetMap, RenderConfig
from renderer.verify import (
    decode_audio_pcm_sample_count,
    verify_audio_sample_bounds,
    verify_rendered_output,
)
from shared.canonical import compute_timeline_hash
from shared.contracts import (
    ErrorCode,
    MusicTrackItem,
    PositiveRational,
    TimelineState,
)


def _make_dummy_state(
    *,
    width: int = 1920,
    height: int = 1080,
    fps: tuple[int, int] = (30, 1),
    duration_frames: int = 30,
    sample_rate: int = 48000,
    duration_samples: int | None = None,
    has_audio: bool = True,
    music_tracks: list[MusicTrackItem] | None = None,
) -> TimelineState:
    fps_rat = PositiveRational(num=fps[0], den=fps[1])
    dur_samples = (
        duration_samples
        if duration_samples is not None
        else (duration_frames * 1600 if has_audio else 0)
    )
    raw = {
        "timeline_hash": "0" * 64,
        "project_id": "proj_test",
        "time_policy": "current",
        "source": {
            "media_id": "src_1",
            "sha256": "0" * 64,
            "width": width,
            "height": height,
            "fps": {"num": fps_rat.num, "den": fps_rat.den},
            "duration_frames": duration_frames,
            "sample_rate": sample_rate,
            "duration_samples": dur_samples,
            "has_audio": has_audio,
            "was_vfr": False,
        },
        "transcript_versions": [
            {"version": 1, "parent_version": None, "stt_provider": "mock", "words": []}
        ],
        "active_transcript_version": 1,
        "history": {
            "audit_events": {},
            "branches": {"br_main": {"branch_id": "br_main", "event_ids": [], "cursor": -1}},
            "active_branch_id": "br_main",
        },
        "projection": {
            "duration_frames": duration_frames,
            "duration_samples": dur_samples,
            "segments": [
                {
                    "segment_instance_id": "seg_1",
                    "lineage_root_id": "root_1",
                    "src_frames": {"start_frame": 0, "end_frame": duration_frames},
                    "pres_frames": {"start_frame": 0, "end_frame": duration_frames},
                    "output_frames": duration_frames,
                    "speed": {"num": 1, "den": 1},
                    "audio_transform": (
                        {
                            "sample_rate": sample_rate,
                            "fps": {"num": fps_rat.num, "den": fps_rat.den},
                            "src_samples": {"start_sample": 0, "end_sample": dur_samples},
                            "pres_samples": {"start_sample": 0, "end_sample": dur_samples},
                            "output_samples": dur_samples,
                            "speed": {"num": 1, "den": 1},
                            "atempo_stages": [{"num": 1, "den": 1}],
                            "alignment_policy": "CUMULATIVE_RATIONAL_SAMPLE_TRIM_APAD",
                        }
                        if has_audio and dur_samples > 0
                        else None
                    ),
                    "word_ids": [],
                }
            ],
            "captions": [],
            "audio_effects": [],
            "music_tracks": [m.model_dump() for m in music_tracks] if music_tracks else [],
        },
    }
    raw["timeline_hash"] = compute_timeline_hash(TimelineState.model_validate(raw))
    return TimelineState.model_validate(raw)


# ---------------------------------------------------------------------------
# 1. Defect 1: BinaryIO import from typing
# ---------------------------------------------------------------------------
def test_binaryio_import_contract() -> None:
    """Confirm BinaryIO is imported from typing under Python 3.12."""
    assert renderer.ffmpeg_runner.BinaryIO is typing.BinaryIO
    assert renderer.frame_selector.BinaryIO is typing.BinaryIO
    assert not hasattr(collections.abc, "BinaryIO")


# ---------------------------------------------------------------------------
# 2. Defect 2: Bounded-memory streaming PCM decode and error cleanup
# ---------------------------------------------------------------------------
def test_decode_audio_pcm_sample_count_streaming_and_timeout(tmp_path: Path) -> None:
    dummy_file = tmp_path / "test.mp4"
    dummy_file.write_bytes(b"dummy")

    # 1. Successful bounded decode: script streams 48,000 16-bit stereo sample frames (192,000 bytes)
    stream_script = (
        "import sys; sys.stdout.buffer.write(b'\\x00' * 192000); sys.stdout.buffer.flush()"
    )
    with patch(
        "renderer.verify.subprocess.Popen",
        side_effect=lambda *a, **kw: _real_popen(
            [sys.executable, "-c", stream_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ),
    ):
        samples, err = decode_audio_pcm_sample_count(
            dummy_file,
            ffmpeg_bin=sys.executable,
            sample_rate=48000,
            channels=2,
        )
        assert err is None
        assert samples == 48000

    # 2. Timeout enforcement: script sleeps 10s with timeout=0.1s
    sleep_script = "import time; time.sleep(10)"
    with patch(
        "renderer.verify.subprocess.Popen",
        side_effect=lambda *a, **kw: _real_popen(
            [sys.executable, "-c", sleep_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ),
    ):
        t0 = time.monotonic()
        _, err_t = decode_audio_pcm_sample_count(
            dummy_file,
            ffmpeg_bin=sys.executable,
            sample_rate=48000,
            channels=2,
            timeout_seconds=0.1,
        )
        elapsed = time.monotonic() - t0
        assert err_t is not None
        assert err_t.details["reason"] == "post_render_pcm_timeout"
        assert elapsed < 2.0

    # 3. Non-zero exit code: script exits with code 42
    fail_script = "import sys; sys.stderr.write('fatal codec error\\n'); sys.exit(42)"
    with patch(
        "renderer.verify.subprocess.Popen",
        side_effect=lambda *a, **kw: _real_popen(
            [sys.executable, "-c", fail_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ),
    ):
        _, err_nz = decode_audio_pcm_sample_count(
            dummy_file,
            ffmpeg_bin=sys.executable,
            sample_rate=48000,
            channels=2,
        )
        assert err_nz is not None
        assert err_nz.details["reason"] == "post_render_pcm_decode_non_zero"
        assert err_nz.details["returncode"] == 42

    # 4. Unaligned PCM bytes (e.g. 5 bytes for 4-byte frames)
    unaligned_script = (
        "import sys; sys.stdout.buffer.write(b'\\x00' * 5); sys.stdout.buffer.flush()"
    )
    with patch(
        "renderer.verify.subprocess.Popen",
        side_effect=lambda *a, **kw: _real_popen(
            [sys.executable, "-c", unaligned_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ),
    ):
        _, err_unaligned = decode_audio_pcm_sample_count(
            dummy_file,
            ffmpeg_bin=sys.executable,
            sample_rate=48000,
            channels=2,
        )
        assert err_unaligned is not None
        assert err_unaligned.details["reason"] == "post_render_pcm_unaligned"


# ---------------------------------------------------------------------------
# 3. Defect 3: Exact rational A/V sync drift boundaries
# ---------------------------------------------------------------------------
def test_verify_rendered_output_av_sync_boundaries(tmp_path: Path) -> None:
    staged = tmp_path / "staged.mp4"
    staged.write_bytes(b"dummy")
    cfg = RenderConfig(audio_channels=2)

    def _mock_ffprobe(container_samples: int, channels: int = 2) -> MagicMock:
        v_stream = {
            "index": 0,
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "r_frame_rate": "30/1",
            "time_base": "1/30",
        }
        v_frames = [
            {"media_type": "video", "stream_index": 0, "best_effort_timestamp": i}
            for i in range(30)
        ]
        a_stream = {
            "index": 1,
            "codec_type": "audio",
            "codec_name": "aac",
            "sample_rate": "48000",
            "channels": channels,
            "time_base": "1/48000",
            "duration_ts": container_samples,
        }
        payload = json.dumps({"streams": [v_stream, a_stream], "frames": v_frames})
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdout = payload
        return mock_proc

    # At 30 fps, 48 kHz: 1 frame = 1,600 samples. 30 frames = 48,000 samples.
    # 1. Immediately below limit (+1599 samples): av_delta = +1599/1600 frames < 1.0 -> ACCEPTED
    st_below = _make_dummy_state(
        fps=(30, 1), duration_frames=30, sample_rate=48000, duration_samples=48000 + 1599
    )
    with (
        patch("subprocess.run", return_value=_mock_ffprobe(48000 + 1599)),
        patch("renderer.verify.decode_audio_pcm_sample_count", return_value=(48000 + 1599, None)),
    ):
        res_below = verify_rendered_output(staged, st_below, config=cfg)
        assert res_below.ok is True
        assert res_below.av_sync_delta_frames == Fraction(1599, 1600)

    # 2. Exactly at upper limit (+1600 samples = +1.0 frame) -> ACCEPTED
    st_pos = _make_dummy_state(
        fps=(30, 1), duration_frames=30, sample_rate=48000, duration_samples=48000 + 1600
    )
    with (
        patch("subprocess.run", return_value=_mock_ffprobe(48000 + 1600)),
        patch("renderer.verify.decode_audio_pcm_sample_count", return_value=(48000 + 1600, None)),
    ):
        res_at_pos = verify_rendered_output(staged, st_pos, config=cfg)
        assert res_at_pos.ok is True
        assert res_at_pos.av_sync_delta_frames == Fraction(1, 1)

    # 3. Immediately above limit (+1601 samples > +1.0 frame) -> REJECTED (av_sync_drift_exceeded)
    st_above = _make_dummy_state(
        fps=(30, 1), duration_frames=30, sample_rate=48000, duration_samples=48000 + 1601
    )
    with (
        patch("subprocess.run", return_value=_mock_ffprobe(48000 + 1601)),
        patch("renderer.verify.decode_audio_pcm_sample_count", return_value=(48000 + 1601, None)),
    ):
        res_above = verify_rendered_output(staged, st_above, config=cfg)
        assert res_above.ok is False
        assert res_above.error is not None
        assert res_above.error.details["reason"] == "av_sync_drift_exceeded"
        assert res_above.av_sync_delta_frames == Fraction(1601, 1600)

    # 4. Exactly at lower limit (-1600 samples = -1.0 frame) -> ACCEPTED
    st_neg = _make_dummy_state(
        fps=(30, 1), duration_frames=30, sample_rate=48000, duration_samples=48000 - 1600
    )
    with (
        patch("subprocess.run", return_value=_mock_ffprobe(48000 - 1600)),
        patch("renderer.verify.decode_audio_pcm_sample_count", return_value=(48000 - 1600, None)),
    ):
        res_at_neg = verify_rendered_output(staged, st_neg, config=cfg)
        assert res_at_neg.ok is True
        assert res_at_neg.av_sync_delta_frames == Fraction(-1, 1)

    # 5. Immediately above negative limit (-1601 samples < -1.0 frame) -> REJECTED
    st_below_neg = _make_dummy_state(
        fps=(30, 1), duration_frames=30, sample_rate=48000, duration_samples=48000 - 1601
    )
    with (
        patch("subprocess.run", return_value=_mock_ffprobe(48000 - 1601)),
        patch("renderer.verify.decode_audio_pcm_sample_count", return_value=(48000 - 1601, None)),
    ):
        res_below_neg = verify_rendered_output(staged, st_below_neg, config=cfg)
        assert res_below_neg.ok is False
        assert res_below_neg.error is not None
        assert res_below_neg.error.details["reason"] == "av_sync_drift_exceeded"
        assert res_below_neg.av_sync_delta_frames == Fraction(-1601, 1600)


# ---------------------------------------------------------------------------
# 4. Defect 4: duck_db multiple values and contract semantics
# ---------------------------------------------------------------------------
def test_duck_db_multiple_values_and_contract_semantics(tmp_path: Path) -> None:
    src_path = tmp_path / "src.mp4"
    bgm_path = tmp_path / "bgm.wav"
    src_path.write_bytes(b"src")
    bgm_path.write_bytes(b"bgm")

    assets = RenderAssetMap(source_video_path=src_path, bgm_asset_paths={"bgm_1": bgm_path})
    test_duck_values = [0.0, -3.0, -6.0, -12.0, -18.0, -24.0, -30.0, -45.0, -60.0]
    expected_ratios = [
        "1.0",
        "1.0586",
        "1.1245",
        "1.2844",
        "1.4972",
        "1.7947",
        "2.2397",
        "5.8913",
        "20.0",
    ]

    generated_scripts: list[str] = []
    for d_val, exp_ratio in zip(test_duck_values, expected_ratios, strict=True):
        track = MusicTrackItem(
            track_id="trk_1",
            bgm_asset_id="bgm_1",
            volume_db=-18.0,
            duck_db=d_val,
            attack_samples=2400,
            release_samples=14400,
        )
        st = _make_dummy_state(music_tracks=[track])

        plan = build_filtergraph_plan(st, assets, tmp_path / f"out_{d_val}.mp4")
        assert plan.ok is True, plan.error
        assert f"ratio={exp_ratio}:" in plan.filter_script
        generated_scripts.append(plan.filter_script)

    # Every duck_db value must yield a distinct, deterministic filter script
    assert len(set(generated_scripts)) == len(test_duck_values)

    # Out-of-range duck_db values fail contract validation
    with pytest.raises(ValueError):
        MusicTrackItem(
            track_id="trk_bad",
            bgm_asset_id="bgm_1",
            volume_db=0.0,
            duck_db=0.1,  # > 0.0
            attack_samples=0,
            release_samples=0,
        )
    with pytest.raises(ValueError):
        MusicTrackItem(
            track_id="trk_bad",
            bgm_asset_id="bgm_1",
            volume_db=0.0,
            duck_db=-60.1,  # < -60.0
            attack_samples=0,
            release_samples=0,
        )


# ---------------------------------------------------------------------------
# 5. Defect 5: Stderr pipe deadlock prevention in frame selector
# ---------------------------------------------------------------------------
def test_frame_selector_large_stderr_no_deadlock(tmp_path: Path) -> None:
    """Ensure decoder emitting >64 KiB stderr does not deadlock frame decoding."""
    # Script emits 128 KiB to stderr while streaming rawvideo frames to stdout
    decoder_script = (
        "import sys; "
        "sys.stderr.write('D' * 131072 + '\\n'); sys.stderr.flush(); "
        "frame = b'\\x00' * (64 * 64 * 3 // 2); "
        "sys.stdout.buffer.write(frame * 3); sys.stdout.buffer.flush()"
    )
    with patch(
        "renderer.frame_selector.subprocess.Popen",
        side_effect=lambda *a, **kw: _real_popen(
            [sys.executable, "-c", decoder_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ),
    ):
        proc_mock, ring_mock, t_mock = _spawn_decoder(
            sys.executable,
            tmp_path / "dummy.mp4",
            video_stream_index=0,
        )
        assert proc_mock.stdout is not None
        frame_bytes = 64 * 64 * 3 // 2
        f1 = proc_mock.stdout.read(frame_bytes)
        f2 = proc_mock.stdout.read(frame_bytes)
        f3 = proc_mock.stdout.read(frame_bytes)
        assert len(f1) == frame_bytes
        assert len(f2) == frame_bytes
        assert len(f3) == frame_bytes
        _close_decoder(proc_mock, t_mock)
        # Verify stderr was drained and ring buffer captured diagnostics
        assert len(ring_mock) > 0


# ---------------------------------------------------------------------------
# 6. Defect 6: Channel count validation without concealment
# ---------------------------------------------------------------------------
def test_verify_rendered_output_channel_count_validation(tmp_path: Path) -> None:
    staged = tmp_path / "staged.mp4"
    staged.write_bytes(b"dummy")
    st = _make_dummy_state(fps=(30, 1), duration_frames=30, sample_rate=48000, has_audio=True)
    cfg_stereo = RenderConfig(audio_channels=2)

    def _mock_ffprobe_channels(channels: int) -> MagicMock:
        v_stream = {
            "index": 0,
            "codec_type": "video",
            "width": 1920,
            "height": 1080,
            "r_frame_rate": "30/1",
            "time_base": "1/30",
        }
        v_frames = [
            {"media_type": "video", "stream_index": 0, "best_effort_timestamp": i}
            for i in range(30)
        ]
        a_stream = {
            "index": 1,
            "codec_type": "audio",
            "codec_name": "aac",
            "sample_rate": "48000",
            "channels": channels,
            "time_base": "1/48000",
            "duration_ts": 48000,
        }
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdout = json.dumps({"streams": [v_stream, a_stream], "frames": v_frames})
        return mock_proc

    # 1. Configured stereo (2) but rendered mono (1) -> fails closed with rendered_audio_channels_mismatch
    with (
        patch("subprocess.run", return_value=_mock_ffprobe_channels(1)),
        patch("renderer.verify.decode_audio_pcm_sample_count") as mock_pcm,
    ):
        res_mismatch = verify_rendered_output(staged, st, config=cfg_stereo)
        assert res_mismatch.ok is False
        assert res_mismatch.error is not None
        assert res_mismatch.error.code == ErrorCode.RENDER_FAILED
        assert res_mismatch.error.details["reason"] == "rendered_audio_channels_mismatch"
        assert res_mismatch.error.details["actual_channels"] == 1
        assert res_mismatch.error.details["expected_channels"] == 2
        # Crucial: decode_audio_pcm_sample_count MUST NOT be called with forced channels to conceal mismatch
        mock_pcm.assert_not_called()

    # 2. Configured mono (1) but rendered stereo (2) -> fails closed
    cfg_mono = RenderConfig(audio_channels=1)
    with (
        patch("subprocess.run", return_value=_mock_ffprobe_channels(2)),
        patch("renderer.verify.decode_audio_pcm_sample_count") as mock_pcm_mono,
    ):
        res_mono_mismatch = verify_rendered_output(staged, st, config=cfg_mono)
        assert res_mono_mismatch.ok is False
        assert res_mono_mismatch.error is not None
        assert res_mono_mismatch.error.details["reason"] == "rendered_audio_channels_mismatch"
        assert res_mono_mismatch.error.details["actual_channels"] == 2
        assert res_mono_mismatch.error.details["expected_channels"] == 1
        mock_pcm_mono.assert_not_called()

    # 3. Channel counts match (stereo rendered, stereo configured) -> passes through to PCM decode
    with (
        patch("subprocess.run", return_value=_mock_ffprobe_channels(2)),
        patch(
            "renderer.verify.decode_audio_pcm_sample_count", return_value=(48000, None)
        ) as mock_pcm_ok,
    ):
        res_match = verify_rendered_output(staged, st, config=cfg_stereo)
        assert res_match.ok is True
        mock_pcm_ok.assert_called_once_with(
            staged,
            ffmpeg_bin=cfg_stereo.ffmpeg_bin,
            sample_rate=48000,
            channels=2,
            timeout_seconds=cfg_stereo.timeout_seconds,
        )


# ---------------------------------------------------------------------------
# 7. Defect 7: Truncated frame decoder output fails closed
# ---------------------------------------------------------------------------
def test_frame_selector_truncated_output_fails_closed(tmp_path: Path) -> None:
    frame_bytes = 100
    # 1. Partial frame bytes in stream raises RuntimeError
    partial_stream = io.BytesIO(b"X" * 50)
    with pytest.raises(RuntimeError, match="Truncated rawvideo frame"):
        _read_exact_frame(partial_stream, frame_bytes)

    # 2. Premature stream termination during stream_selected_frames_to_pipe fails closed
    dummy_source = tmp_path / "dummy.mp4"
    dummy_source.write_bytes(b"dummy")
    short_decoder = (
        "import sys; "
        "frame = b'\\x00' * (64 * 64 * 3 // 2); "
        "sys.stdout.buffer.write(frame * 2); sys.stdout.buffer.flush()"  # only 2 frames emitted
    )
    plan = SegmentFramePlan(
        segment_instance_id="seg_short",
        src_start_frame=0,
        src_end_frame=10,
        pres_start_frame=0,
        pres_end_frame=5,
        selected_src_frames=(0, 1, 2, 3, 4),  # requires 5 frames (0..4)
    )
    encoder_in = io.BytesIO()
    with (
        patch(
            "renderer.frame_selector.subprocess.Popen",
            side_effect=lambda *a, **kw: _real_popen(
                [sys.executable, "-c", short_decoder],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            ),
        ),
        pytest.raises(RuntimeError, match="Source video ended prematurely"),
    ):
        stream_selected_frames_to_pipe(
            ffmpeg_bin=sys.executable,
            source_path=dummy_source,
            width=64,
            height=64,
            segment_plans=(plan,),
            encoder_stdin=encoder_in,
        )


# ---------------------------------------------------------------------------
# 8. Defect 8: Frame selector cancellation and process cleanup
# ---------------------------------------------------------------------------
def test_frame_selector_cancellation_and_process_cleanup(tmp_path: Path) -> None:
    dummy_source = tmp_path / "dummy.mp4"
    dummy_source.write_bytes(b"dummy")
    sleep_decoder = (
        "import sys, time; "
        "frame = b'\\x00' * (64 * 64 * 3 // 2); "
        "sys.stdout.buffer.write(frame); sys.stdout.buffer.flush(); "
        "time.sleep(30)"
    )
    plan = SegmentFramePlan(
        segment_instance_id="seg_cancel",
        src_start_frame=0,
        src_end_frame=10,
        pres_start_frame=0,
        pres_end_frame=10,
        selected_src_frames=tuple(range(10)),
    )
    encoder_in = io.BytesIO()
    cancel_ev = threading.Event()
    t_cancel = threading.Timer(0.1, cancel_ev.set)
    t_cancel.start()

    with patch(
        "renderer.frame_selector.subprocess.Popen",
        side_effect=lambda *a, **kw: _real_popen(
            [sys.executable, "-c", sleep_decoder],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ),
    ):
        t0 = time.monotonic()
        emitted = stream_selected_frames_to_pipe(
            ffmpeg_bin=sys.executable,
            source_path=dummy_source,
            width=64,
            height=64,
            segment_plans=(plan,),
            encoder_stdin=encoder_in,
            cancel_event=cancel_ev,
        )
        elapsed = time.monotonic() - t0
        t_cancel.join()
        assert elapsed < 3.0
        assert emitted < 10


# ---------------------------------------------------------------------------
# 9. Defect 9: Sample rate validation fails closed
# ---------------------------------------------------------------------------
def test_verify_rendered_output_sample_rate_validation(tmp_path: Path) -> None:
    staged = tmp_path / "staged.mp4"
    staged.write_bytes(b"dummy")
    st = _make_dummy_state(fps=(30, 1), duration_frames=30, sample_rate=48000, has_audio=True)
    cfg = RenderConfig(audio_channels=2)

    v_stream = {
        "index": 0,
        "codec_type": "video",
        "width": 1920,
        "height": 1080,
        "r_frame_rate": "30/1",
        "time_base": "1/30",
    }
    v_frames = [
        {"media_type": "video", "stream_index": 0, "best_effort_timestamp": i} for i in range(30)
    ]
    # Rendered audio with 44100 Hz when state expected 48000 Hz
    a_stream_44k = {
        "index": 1,
        "codec_type": "audio",
        "codec_name": "aac",
        "sample_rate": "44100",
        "channels": 2,
        "time_base": "1/44100",
        "duration_ts": 44100,
    }
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.stdout = json.dumps({"streams": [v_stream, a_stream_44k], "frames": v_frames})

    with patch("subprocess.run", return_value=mock_proc):
        res = verify_rendered_output(staged, st, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.details["reason"] == "rendered_audio_sample_rate_mismatch"


# ---------------------------------------------------------------------------
# 10. Defect 10: AAC sample bounds underrun and excess bounds
# ---------------------------------------------------------------------------
def test_verify_audio_sample_bounds_aac_underrun_and_excess() -> None:
    expected = 48000
    fps = PositiveRational(num=30, den=1)

    # 1. Underrun by even 1 sample fails closed
    _, err_under = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=expected,
        container_time_base=Fraction(1, 48000),
        decoded_pcm_samples=expected - 1,
        expected_samples=expected,
        sample_rate=48000,
        fps=fps,
    )
    assert err_under is not None
    assert err_under.details["reason"] == "rendered_audio_underrun"

    # 2. Decoded PCM within trailing pad (48000 % 1024 = 896, pad = 128 -> 48128)
    warns_ok, err_ok = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=expected,
        container_time_base=Fraction(1, 48000),
        decoded_pcm_samples=expected + 128,
        expected_samples=expected,
        sample_rate=48000,
        fps=fps,
    )
    assert err_ok is None and warns_ok == ()

    # 3. Decoded PCM with extra flush frame emits warning
    warns_flush, err_flush = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=expected,
        container_time_base=Fraction(1, 48000),
        decoded_pcm_samples=expected + 128 + 1024,
        expected_samples=expected,
        sample_rate=48000,
        fps=fps,
    )
    assert err_flush is None
    assert len(warns_flush) == 1
    assert warns_flush[0].code == "AAC_FLUSH_FRAME_PADDING"

    # 4. Decoded PCM exceeding flush upper bound fails closed
    _, err_excess = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=expected,
        container_time_base=Fraction(1, 48000),
        decoded_pcm_samples=expected + 128 + 1025,
        expected_samples=expected,
        sample_rate=48000,
        fps=fps,
    )
    assert err_excess is not None
    assert err_excess.details["reason"] == "rendered_audio_excess"
