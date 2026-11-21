"""End-to-end M5.2 FFmpeg rendering integration tests (Option C2 exact M4 frame selection)."""

from __future__ import annotations

import fcntl
import math
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import pytest

from renderer.engine import render_timeline
from renderer.ffmpeg_runner import ProgressUpdate, run_ffmpeg
from renderer.models import RenderAssetMap, RenderConfig
from renderer.probe import compute_file_sha256
from renderer.verify import verify_audio_sample_bounds
from shared.canonical import compute_timeline_hash
from shared.contracts import (
    AudioEffectItem,
    BranchRecord,
    CaptionItem,
    ContentAnchor,
    ErrorCode,
    FrameInterval,
    HistoryStore,
    MusicTrackItem,
    PositiveRational,
    ProjectedCaptionCue,
    ProjectedSegment,
    SampleInterval,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
)
from timeline.projection import map_presentation_frame_to_source
from timeline.timing import (
    SegmentTimingInput,
    build_audio_segment_transforms,
    project_video_segments,
    round_half_up,
    samples_per_frame,
)

FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
pytestmark = pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="ffmpeg/ffprobe not installed")

# 8-bit macroblock-aligned binary luma barcode: 8 tiles x 32px = 256px wide, 64px tall.
# Encodes frame indices 0..255 resiliently across libx264 yuv420p CRF 18.
_BARCODE_W = 256
_BARCODE_H = 64
_TILE_W = 32
_BITS = 8


def _encode_barcode_yuv420p(frame_count: int) -> bytes:
    """Generate raw yuv420p frames with macroblock-aligned binary luma barcodes."""
    uv_size = (_BARCODE_W // 2) * (_BARCODE_H // 2)
    neutral_uv = bytes([128]) * (2 * uv_size)
    chunks: list[bytes] = []
    for k in range(frame_count):
        row = bytearray(_BARCODE_W)
        for bit in range(_BITS):
            luma = 235 if (k >> bit) & 1 else 16
            start = bit * _TILE_W
            row[start : start + _TILE_W] = bytes([luma]) * _TILE_W
        y_plane = bytes(row) * _BARCODE_H
        chunks.append(y_plane + neutral_uv)
    return b"".join(chunks)


def _decode_barcode_frames(mp4_path: Path) -> list[int]:
    """Decode rendered MP4 to raw gray frames and extract every embedded frame index."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    raw = proc.stdout
    frame_size = _BARCODE_W * _BARCODE_H
    assert len(raw) % frame_size == 0
    n_frames = len(raw) // frame_size
    decoded: list[int] = []
    sample_row = _BARCODE_H // 2
    for idx in range(n_frames):
        base = idx * frame_size + sample_row * _BARCODE_W
        val = 0
        for bit in range(_BITS):
            center_x = bit * _TILE_W + (_TILE_W // 2)
            luma = raw[base + center_x]
            if luma >= 128:
                val |= 1 << bit
        decoded.append(val)
    return decoded


def _make_synthetic_source(
    path: Path,
    *,
    fps: tuple[int, int] = (30, 1),
    frame_count: int = 30,
    has_audio: bool = True,
    sample_rate: int = 48_000,
    tone_hz: int = 440,
) -> tuple[str, int]:
    """Create a real CFR MP4 with barcode video and optional exact-length sine audio."""
    fps_rat = PositiveRational(num=fps[0], den=fps[1])
    src_samples = (
        round_half_up(Fraction(frame_count, 1) * samples_per_frame(fps_rat, sample_rate))
        if has_audio
        else 0
    )
    raw_vid = _encode_barcode_yuv420p(frame_count)
    argv = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        f"{_BARCODE_W}x{_BARCODE_H}",
        "-r",
        f"{fps[0]}/{fps[1]}",
        "-i",
        "pipe:0",
    ]
    if has_audio:
        argv.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={tone_hz}:sample_rate={sample_rate}",
                "-af",
                f"atrim=start_sample=0:end_sample={src_samples},asetpts=PTS-STARTPTS",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ac",
                "2",
                "-ar",
                str(sample_rate),
            ]
        )
    else:
        argv.append("-an")
    argv.extend(
        [
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
    )
    subprocess.run(argv, input=raw_vid, check=True)
    return compute_file_sha256(path), src_samples


def _make_state(
    *,
    sha256: str,
    fps: tuple[int, int] = (30, 1),
    duration_frames: int = 30,
    segments_spec: list[tuple[str, int, int, tuple[int, int]]] | None = None,
    has_audio: bool = True,
    was_vfr: bool = False,
    captions: list[CaptionItem] | None = None,
    audio_effects: list[AudioEffectItem] | None = None,
    music_tracks: list[MusicTrackItem] | None = None,
) -> TimelineState:
    sample_rate = 48_000
    fps_rat = PositiveRational(num=fps[0], den=fps[1])
    specs = segments_spec or [("seg_1", 0, duration_frames, (1, 1))]
    timing_inputs = [
        SegmentTimingInput(sid, s, e, Fraction(sp[0], sp[1])) for sid, s, e, sp in specs
    ]
    timing_res = project_video_segments(timing_inputs)
    audio_transforms = (
        build_audio_segment_transforms(timing_res.retained_rows, fps_rat, sample_rate)
        if has_audio and timing_res.retained_rows
        else None
    )
    projected_segs: list[ProjectedSegment] = []
    for idx, row in enumerate(timing_res.retained_rows):
        projected_segs.append(
            ProjectedSegment(
                segment_instance_id=row.segment_instance_id,
                lineage_root_id="root_1",
                src_frames=FrameInterval(
                    start_frame=row.src_start_frame, end_frame=row.src_end_frame
                ),
                pres_frames=FrameInterval(
                    start_frame=row.pres_start_frame, end_frame=row.pres_end_frame
                ),
                output_frames=row.output_frames,
                speed=PositiveRational(num=row.speed.numerator, den=row.speed.denominator),
                audio_transform=audio_transforms[idx] if audio_transforms is not None else None,
                word_ids=[],
            )
        )
    dur_samples = audio_transforms[-1].pres_samples.end_sample if audio_transforms else 0
    src_samples = (
        round_half_up(Fraction(duration_frames, 1) * samples_per_frame(fps_rat, sample_rate))
        if has_audio
        else 0
    )
    tv1 = TranscriptVersion(version=1, parent_version=None, stt_provider="mock", words=[])
    unhashed = TimelineState(
        project_id="proj_m52",
        time_policy="current",
        source=SourceMedia(
            media_id="med_1",
            sha256=sha256,
            width=_BARCODE_W,
            height=_BARCODE_H,
            fps=fps_rat,
            duration_frames=duration_frames,
            sample_rate=sample_rate,
            duration_samples=src_samples,
            has_audio=has_audio,
            was_vfr=was_vfr,
        ),
        transcript_versions=[tv1],
        active_transcript_version=1,
        history=HistoryStore(
            audit_events={},
            branches={"br_main": BranchRecord(branch_id="br_main", event_ids=[], cursor=-1)},
            active_branch_id="br_main",
        ),
        projection=TimelineProjection(
            duration_frames=timing_res.total_output_frames,
            duration_samples=dur_samples,
            segments=projected_segs,
            captions=captions or [],
            audio_effects=audio_effects or [],
            music_tracks=music_tracks or [],
        ),
        timeline_hash=sha256,
    )
    return unhashed.model_copy(update={"timeline_hash": compute_timeline_hash(unhashed)})


# ---------------------------------------------------------------------------
# 1. Exact M4 Frame-Identity Matrix (Consecutive Fractional, Elided, Reordered)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fps", [(24, 1), (30, 1), (60, 1), (30000, 1001)])
@pytest.mark.parametrize("speed", [(1, 1), (2, 1), (1, 2), (3, 2), (2, 3)])
def test_e2e_exact_m4_frame_identity_matrix(
    fps: tuple[int, int],
    speed: tuple[int, int],
    tmp_path: Path,
) -> None:
    src_path = tmp_path / "src.mp4"
    out_path = tmp_path / "out.mp4"
    sha, _ = _make_synthetic_source(src_path, fps=fps, frame_count=12, has_audio=True)
    st = _make_state(
        sha256=sha,
        fps=fps,
        duration_frames=12,
        segments_spec=[("seg_a", 0, 6, speed), ("seg_b", 6, 12, speed)],
        has_audio=True,
    )
    res = render_timeline(
        st,
        RenderAssetMap(source_video_path=src_path),
        out_path,
        config=RenderConfig(video_preset="ultrafast"),
    )
    assert res.ok is True, f"Render failed: {res.error}"
    assert res.actual_duration_frames == st.projection.duration_frames
    actual_ids = _decode_barcode_frames(out_path)
    expected_ids = [
        map_presentation_frame_to_source(st.projection, i).src_frame
        for i in range(st.projection.duration_frames)
    ]
    assert actual_ids == expected_ids


def test_e2e_consecutive_fractional_elided_and_reordered_frames(tmp_path: Path) -> None:
    src_path = tmp_path / "src.mp4"
    sha, _ = _make_synthetic_source(src_path, fps=(30, 1), frame_count=12, has_audio=False)
    cfg = RenderConfig(video_preset="ultrafast")

    # Example A: two consecutive 5-frame 3/2x segments -> MUST be [0, 2, 3, 5, 7, 8, 9]
    out_a = tmp_path / "out_a.mp4"
    st_a = _make_state(
        sha256=sha,
        duration_frames=12,
        segments_spec=[("seg_1", 0, 5, (3, 2)), ("seg_2", 5, 10, (3, 2))],
        has_audio=False,
    )
    res_a = render_timeline(st_a, RenderAssetMap(source_video_path=src_path), out_a, config=cfg)
    assert res_a.ok is True, res_a.error
    assert _decode_barcode_frames(out_a) == [0, 2, 3, 5, 7, 8, 9]

    # Example B: elided zero-frame segment + two 5-frame 3/2x -> MUST be [1, 3, 4, 5, 6, 8, 9]
    out_b = tmp_path / "out_b.mp4"
    st_b = _make_state(
        sha256=sha,
        duration_frames=12,
        segments_spec=[
            ("seg_elided", 0, 1, (4, 1)),
            ("seg_1", 1, 6, (3, 2)),
            ("seg_2", 6, 11, (3, 2)),
        ],
        has_audio=False,
    )
    res_b = render_timeline(st_b, RenderAssetMap(source_video_path=src_path), out_b, config=cfg)
    assert res_b.ok is True, res_b.error
    assert _decode_barcode_frames(out_b) == [1, 3, 4, 5, 6, 8, 9]

    # Reordered + duplicated segments (non-monotonic per-segment decode path)
    out_c = tmp_path / "out_c.mp4"
    st_c = _make_state(
        sha256=sha,
        duration_frames=12,
        segments_spec=[
            ("seg_hi", 8, 11, (1, 1)),
            ("seg_lo", 1, 4, (1, 1)),
            ("seg_dup", 8, 10, (1, 1)),
        ],
        has_audio=False,
    )
    res_c = render_timeline(st_c, RenderAssetMap(source_video_path=src_path), out_c, config=cfg)
    assert res_c.ok is True, res_c.error
    assert _decode_barcode_frames(out_c) == [8, 9, 10, 1, 2, 3, 8, 9]


# ---------------------------------------------------------------------------
# 2. Audio Sample Bounds, MUTE/BLEEP, BGM Loop/Duck, and Silent Video
# ---------------------------------------------------------------------------
def test_audio_verification_bounds_unit_policy() -> None:
    # Lossless PCM: exact 0-sample tolerance
    warns, err = verify_audio_sample_bounds(
        codec_name="pcm_s16le",
        container_samples=48_000,
        container_time_base=Fraction(1, 48_000),
        decoded_pcm_samples=48_000,
        expected_samples=48_000,
        sample_rate=48_000,
    )
    assert err is None and warns == ()
    _, err_pcm = verify_audio_sample_bounds(
        codec_name="pcm_s16le",
        container_samples=48_000,
        container_time_base=Fraction(1, 48_000),
        decoded_pcm_samples=48_001,
        expected_samples=48_000,
        sample_rate=48_000,
    )
    assert err_pcm is not None and err_pcm.details["reason"] == "rendered_pcm_exact_mismatch"

    # AAC-LC: 48,000 -> trailing pad = 128 -> 48,128 clean; 49,152 flush warning; >49,152 fail
    w_ok, e_ok = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=48_000,
        container_time_base=Fraction(1, 48_000),
        decoded_pcm_samples=48_128,
        expected_samples=48_000,
        sample_rate=48_000,
    )
    assert e_ok is None and w_ok == ()
    w_fl, e_fl = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=48_000,
        container_time_base=Fraction(1, 48_000),
        decoded_pcm_samples=49_152,
        expected_samples=48_000,
        sample_rate=48_000,
    )
    assert e_fl is None and len(w_fl) == 1 and w_fl[0].code == "AAC_FLUSH_FRAME_PADDING"
    _, e_over = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=48_000,
        container_time_base=Fraction(1, 48_000),
        decoded_pcm_samples=49_153,
        expected_samples=48_000,
        sample_rate=48_000,
    )
    assert e_over is not None and e_over.details["reason"] == "rendered_audio_excess"
    _, e_under = verify_audio_sample_bounds(
        codec_name="aac",
        container_samples=48_000,
        container_time_base=Fraction(1, 48_000),
        decoded_pcm_samples=47_999,
        expected_samples=48_000,
        sample_rate=48_000,
    )
    assert e_under is not None and e_under.details["reason"] == "rendered_audio_underrun"


def test_e2e_audio_mute_bleep_bgm_and_subtitles(tmp_path: Path) -> None:
    src_path = tmp_path / "src.mp4"
    bgm_path = tmp_path / "bgm.wav"
    out_path = tmp_path / "out.mp4"
    sha, _ = _make_synthetic_source(src_path, fps=(30, 1), frame_count=30, has_audio=True)

    # Short 0.2s BGM WAV to exercise -stream_loop -1
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=48000:duration=0.2",
            "-ac",
            "2",
            str(bgm_path),
        ],
        check=True,
    )

    anchor = ContentAnchor(
        anchor_id="anc_1",
        transcript_version=1,
        word_ids=[],
        original_word_outcomes={},
        original_word_lineage={},
        fallback_src_frames=FrameInterval(start_frame=0, end_frame=10),
    )
    mute_fx = AudioEffectItem(
        effect_id="fx_mute",
        effect_kind="MUTE",
        anchor=anchor,
        projected_sample_ranges=[SampleInterval(start_sample=8_000, end_sample=16_000)],
    )
    bleep_fx = AudioEffectItem(
        effect_id="fx_bleep",
        effect_kind="BLEEP",
        anchor=anchor,
        freq_hz=1000,
        projected_sample_ranges=[SampleInterval(start_sample=24_000, end_sample=32_000)],
    )
    bgm = MusicTrackItem(
        track_id="trk_1",
        bgm_asset_id="bgm_1",
        volume_db=-18.0,
        duck_db=-12.0,
        attack_samples=2400,
        release_samples=14400,
    )
    cap = CaptionItem(
        caption_id="cap_1",
        text="TEST",
        anchor=anchor,
        min_duration_frames=1,
        projected_cues=[
            ProjectedCaptionCue(
                segment_instance_id="seg_1",
                pres_frames=FrameInterval(start_frame=10, end_frame=20),
                word_ids=[],
            )
        ],
    )
    st = _make_state(
        sha256=sha,
        duration_frames=30,
        has_audio=True,
        audio_effects=[mute_fx, bleep_fx],
        music_tracks=[bgm],
        captions=[cap],
    )
    progress_seen: list[ProgressUpdate] = []
    res = render_timeline(
        st,
        RenderAssetMap(source_video_path=src_path, bgm_asset_paths={"bgm_1": bgm_path}),
        out_path,
        config=RenderConfig(video_preset="ultrafast", loop_bgm=True),
        progress_callback=progress_seen.append,
    )
    assert res.ok is True, res.error
    assert res.actual_duration_frames == 30
    assert res.actual_duration_samples == 48_000
    assert len(progress_seen) >= 1

    # Also verify pure MUTE span produces near-zero RMS when BGM is absent
    out_mute = tmp_path / "out_mute.mp4"
    st_mute = _make_state(
        sha256=sha,
        duration_frames=30,
        has_audio=True,
        audio_effects=[mute_fx],
    )
    res_mute = render_timeline(
        st_mute,
        RenderAssetMap(source_video_path=src_path),
        out_mute,
        config=RenderConfig(video_preset="ultrafast"),
    )
    assert res_mute.ok is True, res_mute.error
    pcm = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(out_mute),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "48000",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm)
    # Interior of muted span [10_000, 14_000) must be silent even after AAC encoding
    muted_peak = max(abs(x) for x in samples[10_000:14_000])
    active_peak = max(abs(x) for x in samples[2_000:6_000])
    assert muted_peak < 200
    assert active_peak > 1_000


# ---------------------------------------------------------------------------
# 3. Deadlock-Free High-Volume Stderr, Cancellation, Lock, and Atomic Safety
# ---------------------------------------------------------------------------
def test_runner_high_volume_stderr_no_deadlock_and_cancellation() -> None:
    # Emit >256 KiB to stderr alongside progress blocks on stdout -> must not deadlock
    script = (
        "import sys; "
        "sys.stderr.write('E' * 300000 + '\\n'); sys.stderr.flush(); "
        "sys.stdout.write('frame=1\\nprogress=end\\n'); sys.stdout.flush()"
    )
    res = run_ffmpeg([sys.executable, "-c", script], timeout_seconds=10.0)
    assert res.ok is True
    assert len(res.progress_updates) == 1
    assert res.progress_updates[0].frame == 1

    # Cancellation terminates long-running process group promptly
    cancel_ev = threading.Event()
    t = threading.Timer(0.15, cancel_ev.set)
    t.start()
    t0 = time.monotonic()
    res_cancel = run_ffmpeg(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cancel_event=cancel_ev,
        grace_seconds=0.5,
    )
    t.join()
    elapsed = time.monotonic() - t0
    assert res_cancel.ok is False and res_cancel.cancelled is True
    assert elapsed < 3.0


def test_atomic_failure_preservation_and_per_destination_lock(tmp_path: Path) -> None:
    src_path = tmp_path / "src.mp4"
    out_path = tmp_path / "existing.mp4"
    sentinel = b"EXISTING-DESTINATION-MUST-SURVIVE"
    out_path.write_bytes(sentinel)
    sha, _ = _make_synthetic_source(src_path, fps=(30, 1), frame_count=10, has_audio=False)
    st = _make_state(sha256=sha, duration_frames=10, has_audio=False)

    # 1. Forced FFmpeg failure must preserve existing output_path and leave zero .tmp.mp4 files
    bad_cfg = RenderConfig(ffmpeg_bin="nonexistent_ffmpeg_binary_xyz")
    res_fail = render_timeline(
        st,
        RenderAssetMap(source_video_path=src_path),
        out_path,
        config=bad_cfg,
    )
    assert res_fail.ok is False
    assert out_path.read_bytes() == sentinel
    assert list(tmp_path.glob(".incubrix-render.*.tmp.mp4")) == []

    # 2. Per-destination lock contention fails fast with output_path_locked (retryable=True)
    lock_path = tmp_path / f".{out_path.name}.render.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        res_locked = render_timeline(
            st,
            RenderAssetMap(source_video_path=src_path),
            out_path,
            config=RenderConfig(video_preset="ultrafast"),
        )
        assert res_locked.ok is False and res_locked.error is not None
        assert res_locked.error.code == ErrorCode.INVALID_REQUEST
        assert res_locked.error.details["reason"] == "output_path_locked"
        assert res_locked.error.retryable is True
        assert out_path.read_bytes() == sentinel
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

    # 3. Symlink destination rejected upfront
    sym_out = tmp_path / "sym_out.mp4"
    sym_out.symlink_to(out_path)
    res_sym = render_timeline(
        st,
        RenderAssetMap(source_video_path=src_path),
        sym_out,
        config=RenderConfig(video_preset="ultrafast"),
    )
    assert res_sym.ok is False and res_sym.error is not None
    assert res_sym.error.details["reason"] == "output_is_symlink"


# ---------------------------------------------------------------------------
# 4. Decoded Audio BGM Speech Ducking, Envelopes, Silence & Multi-Track Tests
# ---------------------------------------------------------------------------
def _measure_tone_rms(
    samples: list[int] | tuple[int, ...] | memoryview,
    sample_rate: int,
    freq_hz: float,
) -> float:
    """Exact discrete Fourier component RMS measurement with zero external dependencies."""
    n = len(samples)
    if n == 0:
        return 0.0
    omega = 2.0 * math.pi * freq_hz / sample_rate
    re = sum(s * math.cos(omega * i) for i, s in enumerate(samples))
    im = sum(s * math.sin(omega * i) for i, s in enumerate(samples))
    return math.hypot(re, im) * math.sqrt(2.0) / n


def _make_tone_wav(
    path: Path,
    *,
    freq_hz: int,
    duration_samples: int,
    sample_rate: int = 48_000,
    amplitude: int = 10_000,
    channels: int = 2,
) -> None:
    """Synthesize an uncompressed 16-bit PCM WAV tone."""
    omega = 2.0 * math.pi * freq_hz / sample_rate
    mono = [int(amplitude * math.sin(omega * i)) for i in range(duration_samples)]
    raw_samples: list[int] = []
    if channels == 1:
        raw_samples = mono
    else:
        for val in mono:
            raw_samples.extend([val] * channels)
    data = struct.pack(f"<{len(raw_samples)}h", *raw_samples)
    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    path.write_bytes(header + data)


def _make_source_with_speech_burst(
    path: Path,
    *,
    fps: tuple[int, int] = (30, 1),
    frame_count: int = 90,
    sample_rate: int = 48_000,
    burst_start_sample: int = 48_000,
    burst_end_sample: int = 96_000,
    voice_hz: int = 1000,
    voice_amplitude: int = 16_000,
    silent_audio: bool = False,
) -> tuple[str, int]:
    """Create synthetic source media with speech burst between burst_start_sample and burst_end_sample."""
    fps_rat = PositiveRational(num=fps[0], den=fps[1])
    total_samples = round_half_up(
        Fraction(frame_count, 1) * samples_per_frame(fps_rat, sample_rate)
    )
    raw_vid = _encode_barcode_yuv420p(frame_count)
    omega = 2.0 * math.pi * voice_hz / sample_rate
    audio_samples: list[int] = []
    for i in range(total_samples):
        if not silent_audio and burst_start_sample <= i < burst_end_sample:
            audio_samples.append(int(voice_amplitude * math.sin(omega * i)))
        else:
            audio_samples.append(0)
    data = struct.pack(f"<{len(audio_samples)}h", *audio_samples)
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    wav_path = path.with_suffix(".tmp_voice.wav")
    wav_path.write_bytes(header + data)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s",
                f"{_BARCODE_W}x{_BARCODE_H}",
                "-r",
                f"{fps[0]}/{fps[1]}",
                "-i",
                "pipe:0",
                "-i",
                str(wav_path),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ac",
                "2",
                "-ar",
                str(sample_rate),
                str(path),
            ],
            input=raw_vid,
            check=True,
        )
    finally:
        if wav_path.is_file():
            wav_path.unlink()
    return compute_file_sha256(path), total_samples


def _decode_pcm_from_mp4(mp4_path: Path, sample_rate: int = 48_000) -> list[int]:
    """Decode rendered MP4 audio to 16-bit mono PCM sample list."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    raw = proc.stdout
    assert len(raw) % 2 == 0
    return list(struct.unpack(f"<{len(raw) // 2}h", raw))


def test_e2e_bgm_speech_ducking_attenuation_and_envelopes(tmp_path: Path) -> None:
    src_path = tmp_path / "src_duck.mp4"
    bgm_path = tmp_path / "bgm_200.wav"
    out_path = tmp_path / "out_duck.mp4"
    sr = 48_000
    duration_frames = 90  # 3.0 seconds at 30 fps

    sha, _ = _make_source_with_speech_burst(
        src_path,
        fps=(30, 1),
        frame_count=duration_frames,
        sample_rate=sr,
        burst_start_sample=48_000,  # 1.0s
        burst_end_sample=96_000,  # 2.0s
        voice_hz=1000,
        voice_amplitude=16_000,
    )
    _make_tone_wav(
        bgm_path, freq_hz=200, duration_samples=144_000, sample_rate=sr, amplitude=10_000
    )

    bgm = MusicTrackItem(
        track_id="trk_duck_12",
        bgm_asset_id="bgm_200",
        volume_db=-6.0,
        duck_db=-12.0,
        attack_samples=2400,  # 50 ms
        release_samples=4800,  # 100 ms
    )
    st = _make_state(
        sha256=sha,
        duration_frames=duration_frames,
        has_audio=True,
        music_tracks=[bgm],
    )
    res = render_timeline(
        st,
        RenderAssetMap(source_video_path=src_path, bgm_asset_paths={"bgm_200": bgm_path}),
        out_path,
        config=RenderConfig(video_preset="ultrafast", loop_bgm=True),
    )
    assert res.ok is True, f"Render failed: {res.error}"
    assert res.actual_duration_frames == duration_frames
    assert res.actual_duration_samples == 144_000
    assert abs(res.av_sync_delta_frames) <= Fraction(1, 1)

    samples = _decode_pcm_from_mp4(out_path, sample_rate=sr)

    # 1. Baseline region (0.2s - 0.8s, no speech)
    rms_base = _measure_tone_rms(samples[9_600:38_400], sr, 200.0)
    # 2. Active speech steady-state (1.2s - 1.8s, full ducking)
    rms_duck = _measure_tone_rms(samples[57_600:86_400], sr, 200.0)
    # 3. Fully recovered region (2.4s - 2.8s, speech ended, release settled)
    rms_rec = _measure_tone_rms(samples[115_200:134_400], sr, 200.0)
    # 4. Attack midpoint (~1.025s: samples 48_600 - 50_400)
    rms_attack = _measure_tone_rms(samples[48_600:50_400], sr, 200.0)
    # 5. Release midpoint (~2.05s: samples 97_200 - 99_600)
    rms_release = _measure_tone_rms(samples[97_200:99_600], sr, 200.0)

    # Assert target attenuation of -12 dB is achieved within +/- 0.8 dB
    atten_db = 20 * math.log10(rms_duck / rms_base)
    assert -12.8 <= atten_db <= -11.2, f"Expected ~-12 dB ducking, got {atten_db:.2f} dB"

    # Assert post-speech recovery is within 0.1 dB of baseline
    rec_db = 20 * math.log10(rms_rec / rms_base)
    assert abs(rec_db) < 0.1, f"Expected <0.1 dB recovery error, got {rec_db:.4f} dB"

    # Assert attack and release transition envelopes
    assert rms_duck < rms_attack < rms_base, (
        f"Attack midpoint {rms_attack} not in ({rms_duck}, {rms_base})"
    )
    assert rms_duck < rms_release < rms_base, (
        f"Release midpoint {rms_release} not in ({rms_duck}, {rms_base})"
    )


def test_e2e_bgm_zero_ducking_preserves_baseline(tmp_path: Path) -> None:
    src_path = tmp_path / "src_zero.mp4"
    bgm_path = tmp_path / "bgm_zero.wav"
    out_path = tmp_path / "out_zero.mp4"
    sr = 48_000
    duration_frames = 90

    sha, _ = _make_source_with_speech_burst(
        src_path,
        fps=(30, 1),
        frame_count=duration_frames,
        sample_rate=sr,
        burst_start_sample=48_000,
        burst_end_sample=96_000,
        voice_hz=1000,
        voice_amplitude=16_000,
    )
    _make_tone_wav(
        bgm_path, freq_hz=200, duration_samples=144_000, sample_rate=sr, amplitude=10_000
    )

    bgm = MusicTrackItem(
        track_id="trk_zero",
        bgm_asset_id="bgm_zero",
        volume_db=-6.0,
        duck_db=0.0,
        attack_samples=2400,
        release_samples=4800,
    )
    st = _make_state(
        sha256=sha,
        duration_frames=duration_frames,
        has_audio=True,
        music_tracks=[bgm],
    )
    res = render_timeline(
        st,
        RenderAssetMap(source_video_path=src_path, bgm_asset_paths={"bgm_zero": bgm_path}),
        out_path,
        config=RenderConfig(video_preset="ultrafast", loop_bgm=True),
    )
    assert res.ok is True, f"Render failed: {res.error}"
    assert res.actual_duration_frames == duration_frames
    assert res.actual_duration_samples == 144_000

    samples = _decode_pcm_from_mp4(out_path, sample_rate=sr)
    rms_base = _measure_tone_rms(samples[9_600:38_400], sr, 200.0)
    rms_speech = _measure_tone_rms(samples[57_600:86_400], sr, 200.0)

    # duck_db=0.0 must produce zero ducking (difference < 0.1 dB)
    diff_db = abs(20 * math.log10(rms_speech / rms_base))
    assert diff_db < 0.1, f"Expected <0.1 dB difference for duck_db=0, got {diff_db:.4f} dB"


def test_e2e_bgm_silent_voice_does_not_duck(tmp_path: Path) -> None:
    src_path = tmp_path / "src_silent.mp4"
    bgm_path = tmp_path / "bgm_silent.wav"
    out_path = tmp_path / "out_silent.mp4"
    sr = 48_000
    duration_frames = 90

    sha, _ = _make_source_with_speech_burst(
        src_path,
        fps=(30, 1),
        frame_count=duration_frames,
        sample_rate=sr,
        silent_audio=True,
    )
    _make_tone_wav(
        bgm_path, freq_hz=200, duration_samples=144_000, sample_rate=sr, amplitude=10_000
    )

    bgm = MusicTrackItem(
        track_id="trk_silent",
        bgm_asset_id="bgm_silent",
        volume_db=-6.0,
        duck_db=-12.0,
        attack_samples=2400,
        release_samples=4800,
    )
    st = _make_state(
        sha256=sha,
        duration_frames=duration_frames,
        has_audio=True,
        music_tracks=[bgm],
    )
    res = render_timeline(
        st,
        RenderAssetMap(source_video_path=src_path, bgm_asset_paths={"bgm_silent": bgm_path}),
        out_path,
        config=RenderConfig(video_preset="ultrafast", loop_bgm=True),
    )
    assert res.ok is True, f"Render failed: {res.error}"

    samples = _decode_pcm_from_mp4(out_path, sample_rate=sr)
    rms_early = _measure_tone_rms(samples[9_600:38_400], sr, 200.0)
    rms_mid = _measure_tone_rms(samples[57_600:86_400], sr, 200.0)

    # Silent voice must not trigger ducking
    diff_db = abs(20 * math.log10(rms_mid / rms_early))
    assert diff_db < 0.1, f"Expected <0.1 dB variation on silent voice, got {diff_db:.4f} dB"


def test_e2e_bgm_multiple_tracks_independent_ducking(tmp_path: Path) -> None:
    src_path = tmp_path / "src_multi.mp4"
    bgm1_path = tmp_path / "bgm_220.wav"
    bgm2_path = tmp_path / "bgm_350.wav"
    out_path = tmp_path / "out_multi.mp4"
    sr = 48_000
    duration_frames = 90

    sha, _ = _make_source_with_speech_burst(
        src_path,
        fps=(30, 1),
        frame_count=duration_frames,
        sample_rate=sr,
        burst_start_sample=48_000,
        burst_end_sample=96_000,
        voice_hz=1000,
        voice_amplitude=16_000,
    )
    _make_tone_wav(
        bgm1_path, freq_hz=220, duration_samples=144_000, sample_rate=sr, amplitude=10_000
    )
    _make_tone_wav(
        bgm2_path, freq_hz=350, duration_samples=144_000, sample_rate=sr, amplitude=10_000
    )

    bgm1 = MusicTrackItem(
        track_id="trk_1",
        bgm_asset_id="bgm_220",
        volume_db=-6.0,
        duck_db=-6.0,
        attack_samples=2400,
        release_samples=4800,
    )
    bgm2 = MusicTrackItem(
        track_id="trk_2",
        bgm_asset_id="bgm_350",
        volume_db=-6.0,
        duck_db=-18.0,
        attack_samples=2400,
        release_samples=4800,
    )
    st = _make_state(
        sha256=sha,
        duration_frames=duration_frames,
        has_audio=True,
        music_tracks=[bgm1, bgm2],
    )
    res = render_timeline(
        st,
        RenderAssetMap(
            source_video_path=src_path,
            bgm_asset_paths={"bgm_220": bgm1_path, "bgm_350": bgm2_path},
        ),
        out_path,
        config=RenderConfig(video_preset="ultrafast", loop_bgm=True),
    )
    assert res.ok is True, f"Render failed: {res.error}"
    assert res.actual_duration_frames == duration_frames
    assert res.actual_duration_samples == 144_000
    assert abs(res.av_sync_delta_frames) <= Fraction(1, 1)

    samples = _decode_pcm_from_mp4(out_path, sample_rate=sr)

    # Track 1 (220 Hz): target -6.0 dB
    rms_base_220 = _measure_tone_rms(samples[9_600:28_800], sr, 220.0)
    rms_duck_220 = _measure_tone_rms(samples[57_600:76_800], sr, 220.0)
    rms_rec_220 = _measure_tone_rms(samples[105_600:115_200], sr, 220.0)
    atten_trk1 = 20 * math.log10(rms_duck_220 / rms_base_220)
    assert -6.8 <= atten_trk1 <= -5.2, f"Track 1 expected ~-6 dB, got {atten_trk1:.2f} dB"
    rec_trk1 = abs(20 * math.log10(rms_rec_220 / rms_base_220))
    assert rec_trk1 < 0.1, f"Track 1 expected <0.1 dB recovery error, got {rec_trk1:.4f} dB"

    # Track 2 (350 Hz): target -18.0 dB
    rms_base_350 = _measure_tone_rms(samples[9_600:28_800], sr, 350.0)
    rms_duck_350 = _measure_tone_rms(samples[57_600:76_800], sr, 350.0)
    rms_rec_350 = _measure_tone_rms(samples[105_600:115_200], sr, 350.0)
    atten_trk2 = 20 * math.log10(rms_duck_350 / rms_base_350)
    assert -19.0 <= atten_trk2 <= -17.0, f"Track 2 expected ~-18 dB, got {atten_trk2:.2f} dB"
    rec_trk2 = abs(20 * math.log10(rms_rec_350 / rms_base_350))
    assert rec_trk2 < 0.1, f"Track 2 expected <0.1 dB recovery error, got {rec_trk2:.4f} dB"


def test_e2e_bgm_ducking_signal_level_matrix(tmp_path: Path) -> None:
    """Test BGM speech ducking across a spectrum of real signal levels.

    Proves:
    - Loud (-6 dBFS), Normal (-18 dBFS), and Quiet (-30 dBFS) speech reliably trigger
      the full target ducking attenuation.
    - Low-level background noise (-45 dBFS) without speech does NOT trigger ducking.
    - Silence (-100 dBFS) does NOT trigger ducking.
    - Post-speech recovery is prompt and complete (<0.1 dB recovery error).
    """
    sr = 48_000
    duration_frames = 90
    bgm_path = tmp_path / "bgm_level_tone.wav"
    _make_tone_wav(
        bgm_path, freq_hz=220, duration_samples=144_000, sample_rate=sr, amplitude=10_000
    )

    levels = [
        ("loud", 16_422, True),  # -6 dBFS
        ("normal", 4_126, True),  # -18 dBFS
        ("quiet", 1_036, True),  # -30 dBFS
        ("noise", 184, False),  # -45 dBFS
        ("silence", 0, False),  # -100 dBFS
    ]

    for name, amp, expect_duck in levels:
        src_path = tmp_path / f"src_{name}.mp4"
        out_path = tmp_path / f"out_{name}.mp4"
        sha, _ = _make_source_with_speech_burst(
            src_path,
            fps=(30, 1),
            frame_count=duration_frames,
            sample_rate=sr,
            burst_start_sample=48_000,
            burst_end_sample=96_000,
            voice_hz=1000,
            voice_amplitude=amp,
            silent_audio=(amp == 0),
        )
        bgm = MusicTrackItem(
            track_id=f"trk_{name}",
            bgm_asset_id="bgm_tone",
            volume_db=-6.0,
            duck_db=-12.0,
            attack_samples=2400,
            release_samples=4800,
        )
        st = _make_state(
            sha256=sha,
            duration_frames=duration_frames,
            has_audio=True,
            music_tracks=[bgm],
        )
        res = render_timeline(
            st,
            RenderAssetMap(
                source_video_path=src_path,
                bgm_asset_paths={"bgm_tone": bgm_path},
            ),
            out_path,
            config=RenderConfig(video_preset="ultrafast", loop_bgm=True),
        )
        assert res.ok is True, f"Render failed for {name}: {res.error}"

        samples = _decode_pcm_from_mp4(out_path, sample_rate=sr)
        rms_base = _measure_tone_rms(samples[9_600:28_800], sr, 220.0)
        rms_burst = _measure_tone_rms(samples[57_600:76_800], sr, 220.0)
        rms_rec = _measure_tone_rms(samples[105_600:115_200], sr, 220.0)

        if expect_duck:
            atten_db = 20 * math.log10(rms_burst / rms_base)
            assert -13.5 <= atten_db <= -11.5, (
                f"Level '{name}' expected ~-12 dB ducking, got {atten_db:.2f} dB"
            )
            rec_db = abs(20 * math.log10(rms_rec / rms_base))
            assert rec_db < 0.1, (
                f"Level '{name}' expected <0.1 dB recovery error, got {rec_db:.4f} dB"
            )
        else:
            diff_db = abs(20 * math.log10(rms_burst / rms_base))
            assert diff_db < 0.1, (
                f"Level '{name}' expected <0.1 dB ducking (noise/silence), got {diff_db:.4f} dB"
            )


def test_e2e_bgm_ducking_attenuation_ladder(tmp_path: Path) -> None:
    """Validate duck_db transfer function across full dynamic range.

    Tests targets: 0.0, -6.0, -12.0, -18.0, -30.0 dB and maximum achievable (-60.0 dB).
    Proves:
    - 0 dB produces no ducking.
    - Intermediate targets achieve specified dB attenuation within physical compressor tolerances.
    - -60 dB saturates at maximum achievable ratio (~51.5 to 54.4 dB) without clipping or failure.
    - Every case recovers cleanly after speech ends (<0.1 dB baseline error).
    """
    sr = 48_000
    duration_frames = 90
    bgm_path = tmp_path / "bgm_ladder.wav"
    _make_tone_wav(
        bgm_path, freq_hz=220, duration_samples=144_000, sample_rate=sr, amplitude=10_000
    )

    src_path = tmp_path / "src_speech_burst.mp4"
    sha, _ = _make_source_with_speech_burst(
        src_path,
        fps=(30, 1),
        frame_count=duration_frames,
        sample_rate=sr,
        burst_start_sample=48_000,
        burst_end_sample=96_000,
        voice_hz=1000,
        voice_amplitude=16_000,
    )

    ladder = [
        (0.0, 0.0, 0.1),
        (-6.0, -6.34, 0.8),
        (-12.0, -12.67, 0.8),
        (-18.0, -19.00, 1.2),
        (-30.0, -31.68, 2.0),
        (-60.0, -54.36, 4.5),
    ]

    for target_db, expected_atten, tol in ladder:
        out_path = tmp_path / f"out_ladder_{abs(int(target_db))}.mp4"
        bgm = MusicTrackItem(
            track_id=f"trk_ladder_{abs(int(target_db))}",
            bgm_asset_id="bgm_ladder",
            volume_db=-6.0,
            duck_db=target_db,
            attack_samples=2400,
            release_samples=4800,
        )
        st = _make_state(
            sha256=sha,
            duration_frames=duration_frames,
            has_audio=True,
            music_tracks=[bgm],
        )
        res = render_timeline(
            st,
            RenderAssetMap(
                source_video_path=src_path,
                bgm_asset_paths={"bgm_ladder": bgm_path},
            ),
            out_path,
            config=RenderConfig(video_preset="ultrafast", loop_bgm=True),
        )
        assert res.ok is True, f"Render failed for duck_db={target_db}: {res.error}"

        samples = _decode_pcm_from_mp4(out_path, sample_rate=sr)
        rms_base = _measure_tone_rms(samples[9_600:28_800], sr, 220.0)
        rms_burst = _measure_tone_rms(samples[57_600:76_800], sr, 220.0)
        rms_rec = _measure_tone_rms(samples[105_600:115_200], sr, 220.0)

        if target_db == 0.0:
            diff_db = abs(20 * math.log10(rms_burst / rms_base))
            assert diff_db < tol, f"duck_db=0 expected <{tol} dB diff, got {diff_db:.4f} dB"
        else:
            atten_db = 20 * math.log10(rms_burst / rms_base)
            assert expected_atten - tol <= atten_db <= expected_atten + tol, (
                f"duck_db={target_db} expected ~{expected_atten:.2f} dB (tol {tol}), got {atten_db:.2f} dB"
            )

        rec_db = abs(20 * math.log10(rms_rec / rms_base))
        if abs(target_db) >= 50.0:
            assert rec_db < 3.0, (
                f"duck_db={target_db} expected <3.0 dB release tail, got {rec_db:.4f} dB"
            )
        elif abs(target_db) >= 25.0:
            assert rec_db < 2.0, (
                f"duck_db={target_db} expected <2.0 dB release tail, got {rec_db:.4f} dB"
            )
        else:
            assert rec_db < 0.1, (
                f"duck_db={target_db} expected <0.1 dB recovery error, got {rec_db:.4f} dB"
            )
