"""Unit tests for M5.1 renderer planning, subtitles, audio partitioning, and CFR probing."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from renderer.filtergraph import (
    build_filtergraph_plan,
    partition_audio_effects,
    validate_output_path_safety,
)
from renderer.models import RenderAssetMap, RenderConfig
from renderer.probe import (
    compute_file_sha256,
    extract_video_frame_timestamps,
    parse_strict_exact_duration,
    parse_strict_positive_int,
    probe_source_media,
    validate_audio_duration_metadata,
    validate_ffprobe_payload,
    verify_cfr_timestamps,
    verify_source_asset_hash,
)
from renderer.subtitles import build_ass_subtitles, format_ass_timestamp, frame_to_ass_centiseconds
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
from timeline.timing import (
    SegmentTimingInput,
    build_audio_segment_transforms,
    project_video_segments,
    round_half_up,
    samples_per_frame,
)

ORIG_HASH = "a" * 64
NORM_HASH = "b" * 64


def _make_state(
    *,
    fps: tuple[int, int] = (30, 1),
    duration_frames: int = 60,
    segments_spec: list[tuple[str, int, int, tuple[int, int]]] | None = None,
    has_audio: bool = True,
    was_vfr: bool = False,
    captions: list[CaptionItem] | None = None,
    audio_effects: list[AudioEffectItem] | None = None,
    music_tracks: list[MusicTrackItem] | None = None,
) -> TimelineState:
    fps_rat = PositiveRational(num=fps[0], den=fps[1])
    specs = segments_spec or [("seg_1", 0, duration_frames, (1, 1))]
    timing_inputs = [
        SegmentTimingInput(sid, s, e, Fraction(sp[0], sp[1])) for sid, s, e, sp in specs
    ]
    timing_res = project_video_segments(timing_inputs)
    sample_rate = 48_000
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
        project_id="proj_m51",
        time_policy="current",
        source=SourceMedia(
            media_id="med_1",
            sha256=ORIG_HASH,
            width=1920,
            height=1080,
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
        timeline_hash=ORIG_HASH,
    )
    return unhashed.model_copy(update={"timeline_hash": compute_timeline_hash(unhashed)})


# ---------------------------------------------------------------------------
# 1. Video Filtergraph Planning (FPS Matrix, Rational Speeds, Short & Elided)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fps", [(24, 1), (30, 1), (60, 1), (30000, 1001)])
@pytest.mark.parametrize("speed", [(1, 1), (2, 1), (1, 2), (3, 2), (2, 3)])
def test_video_filtergraph_fps_and_speed_matrix(
    fps: tuple[int, int],
    speed: tuple[int, int],
    tmp_path: Path,
) -> None:
    st = _make_state(
        fps=fps,
        duration_frames=30,
        segments_spec=[("seg_a", 0, 15, speed), ("seg_b", 15, 30, speed)],
    )
    assets = RenderAssetMap(source_video_path=tmp_path / "src.mp4")
    plan = build_filtergraph_plan(st, assets, tmp_path / "out.mp4")
    assert plan.ok is True
    assert f"fps=fps={fps[0]}/{fps[1]}:start_time=0:round=near" in plan.filter_script
    assert f"setpts=({speed[1]}/{speed[0]})*PTS" in plan.filter_script
    assert "settb=AVTB" in plan.filter_script
    assert "tpad=stop_mode=clone:stop=1" in plan.filter_script
    expected_src_samples = {
        (24, 1): 60_000,
        (30, 1): 48_000,
        (60, 1): 24_000,
        (30000, 1001): 48_048,
    }[fps]
    assert st.source.duration_samples == expected_src_samples
    for seg in st.projection.segments:
        assert seg.audio_transform is not None
        assert seg.audio_transform.src_samples.end_sample <= st.source.duration_samples
        assert f"trim=start_frame=0:end_frame={seg.output_frames}" in plan.filter_script


def test_short_and_consecutive_fractional_and_elided_segment_compatibility(tmp_path: Path) -> None:
    # Consecutive 5-frame 3/2x segments -> stored output_frames = 3 and 4; plus 1-frame 4x elided
    st = _make_state(
        fps=(30000, 1001),
        duration_frames=20,
        segments_spec=[
            ("seg_elided", 0, 1, (4, 1)),  # quantizes to 0 frames -> omitted from projection
            ("seg_1", 1, 6, (3, 2)),
            ("seg_2", 6, 11, (3, 2)),
        ],
        has_audio=False,
    )
    assert [s.segment_instance_id for s in st.projection.segments] == ["seg_1", "seg_2"]
    assets = RenderAssetMap(source_video_path=tmp_path / "src.mp4")
    plan = build_filtergraph_plan(st, assets, tmp_path / "out.mp4")
    assert plan.ok is True
    assert plan.has_audio is False
    # Authoritative stored output_frames preserved directly without reconstructing elided phase
    for seg in st.projection.segments:
        assert f"trim=start_frame=0:end_frame={seg.output_frames}" in plan.filter_script


# ---------------------------------------------------------------------------
# 2. Audio Effect Partitioning, Overlap Precedence, Normalization & Bounds
# ---------------------------------------------------------------------------
def _fx(
    effect_id: str,
    kind: str,
    ranges: list[tuple[int, int]],
    freq: int | None = None,
) -> AudioEffectItem:
    return AudioEffectItem(
        effect_id=effect_id,
        effect_kind=kind,  # type: ignore[arg-type]
        anchor=ContentAnchor(
            anchor_id=f"anc_{effect_id}",
            transcript_version=1,
            word_ids=[],
            original_word_outcomes={},
            original_word_lineage={},
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=10),
        ),
        freq_hz=freq,
        projected_sample_ranges=[SampleInterval(start_sample=s, end_sample=e) for s, e in ranges],
    )


def test_audio_effect_partition_coverage_precedence_and_warnings() -> None:
    # [0, 10000):
    # - MUTE_1: [1000, 3000)
    # - MUTE_2: [2000, 4000)       -> MUTE+MUTE on [2000, 3000) => MUTE
    # - BLEEP_B: [3000, 6000) 800Hz -> BLEEP+MUTE on [3000, 4000) => BLEEP
    # - BLEEP_A: [5000, 7000) 1200Hz -> BLEEP+BLEEP on [5000, 6000) => BLEEP_A wins + warning
    # - Adjacent MUTE_3: [7000, 8000)
    effects = [
        _fx("m1", "MUTE", [(1000, 3000)]),
        _fx("m2", "MUTE", [(2000, 4000)]),
        _fx("bleep_b", "BLEEP", [(3000, 6000)], freq=800),
        _fx("bleep_a", "BLEEP", [(5000, 7000)], freq=1200),
        _fx("m3", "MUTE", [(7000, 8000)]),
    ]
    spans, warns, err = partition_audio_effects(effects, 10_000)
    assert err is None
    # Exact partition coverage of [0, 10000) with zero gaps and zero overlaps
    assert spans[0].start_sample == 0
    assert spans[-1].end_sample == 10_000
    for idx in range(1, len(spans)):
        assert spans[idx - 1].end_sample == spans[idx].start_sample
    assert sum(sp.end_sample - sp.start_sample for sp in spans) == 10_000

    by_range = {(sp.start_sample, sp.end_sample): sp for sp in spans}
    assert by_range[(0, 1000)].action == "PASSTHROUGH"
    assert by_range[(1000, 2000)].action == "MUTE"
    assert by_range[(2000, 3000)].action == "MUTE"
    assert by_range[(3000, 4000)].action == "BLEEP"
    assert by_range[(3000, 4000)].effect_id == "bleep_b"
    assert by_range[(5000, 6000)].action == "BLEEP"
    assert by_range[(5000, 6000)].effect_id == "bleep_a"
    assert by_range[(5000, 6000)].freq_hz == 1200
    assert by_range[(7000, 8000)].action == "MUTE"
    assert by_range[(8000, 10000)].action == "PASSTHROUGH"

    assert len(warns) == 1
    assert warns[0].code == "OVERLAPPING_BLEEP_EFFECTS"
    assert warns[0].target_id == "bleep_a"
    assert warns[0].details["competing_effect_ids"] == ["bleep_a", "bleep_b"]

    # Out-of-bounds audio effect interval -> INVALID_TIME_RANGE
    bad_spans, _, bad_err = partition_audio_effects([_fx("m_oob", "MUTE", [(9000, 11000)])], 10_000)
    assert bad_spans == ()
    assert bad_err is not None
    assert bad_err.code == ErrorCode.INVALID_TIME_RANGE


def test_audio_normalization_and_bgm_and_path_collision(tmp_path: Path) -> None:
    fx = _fx("b1", "BLEEP", [(1600, 3200)], freq=1000)
    bgm = MusicTrackItem(
        track_id="trk_1",
        bgm_asset_id="bgm_1",
        volume_db=-18.0,
        duck_db=-12.0,
        attack_samples=2400,
        release_samples=14400,
    )
    st = _make_state(audio_effects=[fx], music_tracks=[bgm])
    src_p = tmp_path / "src.mp4"
    bgm_p = tmp_path / "bgm.wav"
    out_p = tmp_path / "out.mp4"
    assets = RenderAssetMap(source_video_path=src_p, bgm_asset_paths={"bgm_1": bgm_p})

    plan = build_filtergraph_plan(st, assets, out_p)
    assert plan.ok is True
    assert (
        "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo" in plan.filter_script
    )
    assert "sidechaincompress=" in plan.filter_script
    assert plan.input_paths == (src_p, bgm_p)

    # Path collision with source or BGM rejected
    assert validate_output_path_safety(assets, src_p) is not None
    assert validate_output_path_safety(assets, bgm_p) is not None
    bad_plan = build_filtergraph_plan(st, assets, src_p)
    assert bad_plan.ok is False
    assert bad_plan.error is not None
    assert bad_plan.error.code == ErrorCode.INVALID_REQUEST


# ---------------------------------------------------------------------------
# 3. ASS Subtitle Exact Rounding & Unrepresentable Sub-Centisecond Cues
# ---------------------------------------------------------------------------
def test_ass_subtitle_one_frame_rounding_and_sub_centisecond_failure() -> None:
    # 1-frame cue at 60 fps = 16.67 ms -> 0 -> 2 cs (valid)
    fps_60 = PositiveRational(num=60, den=1)
    assert frame_to_ass_centiseconds(0, fps_60) == 0
    assert frame_to_ass_centiseconds(1, fps_60) == 2
    assert format_ass_timestamp(366105) == "1:01:01.05"

    cap_ok = CaptionItem(
        caption_id="cap_1f",
        text="Flash",
        anchor=ContentAnchor(
            anchor_id="anc_1f",
            transcript_version=1,
            word_ids=[],
            original_word_outcomes={},
            original_word_lineage={},
            fallback_src_frames=FrameInterval(start_frame=0, end_frame=1),
        ),
        min_duration_frames=1,
        projected_cues=[
            ProjectedCaptionCue(
                segment_instance_id="seg_1",
                pres_frames=FrameInterval(start_frame=0, end_frame=1),
                word_ids=[],
            )
        ],
    )
    st_60 = _make_state(fps=(60, 1), duration_frames=10, captions=[cap_ok], has_audio=False)
    ass_text, _, err = build_ass_subtitles(st_60)
    assert err is None
    assert ass_text is not None
    assert "0:00:00.00,0:00:00.02" in ass_text

    # Sub-centisecond 1-frame cue at 240 fps (4.17 ms -> cs(0)=0, cs(1)=0) MUST fail closed
    st_240 = _make_state(fps=(240, 1), duration_frames=10, captions=[cap_ok], has_audio=False)
    ass_bad, _, err_bad = build_ass_subtitles(st_240)
    assert ass_bad is None
    assert err_bad is not None
    assert err_bad.code == ErrorCode.RENDER_FAILED
    assert err_bad.details["reason"] == "sub_centisecond_caption_unrepresentable_in_ass"


# ---------------------------------------------------------------------------
# 4. CFR Timestamp Policy & Source Asset Identity Verification
# ---------------------------------------------------------------------------
def test_cfr_timestamps_tolerance_missing_duplicate_and_vfr() -> None:
    fps_ntsc = PositiveRational(num=30000, den=1001)
    tb_ms = Fraction(1, 1000)
    # 30000/1001 fps in 1/1000s timebase: alternating 33/34 ms ticks stay within CFR tolerance
    cfr_ts = [round(i * 1001 / 30) for i in range(10)]
    ok, err = verify_cfr_timestamps(cfr_ts, tb_ms, fps_ntsc)
    assert ok is True and err is None

    # Missing timestamp -> INVALID_MEDIA_FORMAT
    ok_miss, err_miss = verify_cfr_timestamps([0, 33, None, 100], tb_ms, fps_ntsc)
    assert ok_miss is False and err_miss is not None
    assert err_miss.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert err_miss.details["reason"] == "missing_frame_timestamp"

    # Duplicate / non-monotonic timestamp -> INVALID_MEDIA_FORMAT
    ok_dup, err_dup = verify_cfr_timestamps([0, 33, 33, 67], tb_ms, fps_ntsc)
    assert ok_dup is False and err_dup is not None
    assert err_dup.details["reason"] == "duplicate_or_non_monotonic_timestamp"

    # Genuine VFR jump -> INVALID_MEDIA_FORMAT
    ok_vfr, err_vfr = verify_cfr_timestamps([0, 33, 67, 150, 183], tb_ms, fps_ntsc)
    assert ok_vfr is False and err_vfr is not None
    assert err_vfr.details["reason"] == "vfr_cadence_detected"


def test_source_asset_hash_original_vs_normalized_vfr(tmp_path: Path) -> None:
    src_cfr = _make_state(was_vfr=False).source
    src_vfr = _make_state(was_vfr=True).source
    assets_no_norm = RenderAssetMap(source_video_path=tmp_path / "s.mp4")
    assets_with_norm = RenderAssetMap(
        source_video_path=tmp_path / "s_cfr.mp4",
        normalized_source_sha256=NORM_HASH,
    )

    # was_vfr=False verifies against SourceMedia.sha256
    assert verify_source_asset_hash(src_cfr, assets_no_norm, actual_sha256=ORIG_HASH) is None
    err_orig_mis = verify_source_asset_hash(src_cfr, assets_no_norm, actual_sha256=NORM_HASH)
    assert err_orig_mis is not None and err_orig_mis.code == ErrorCode.INVALID_MEDIA_FORMAT

    # was_vfr=True requires normalized_source_sha256 and never compares against SourceMedia.sha256
    err_missing = verify_source_asset_hash(src_vfr, assets_no_norm, actual_sha256=ORIG_HASH)
    assert err_missing is not None
    assert err_missing.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert err_missing.details["reason"] == "missing_normalized_source_sha256"

    assert verify_source_asset_hash(src_vfr, assets_with_norm, actual_sha256=NORM_HASH) is None
    err_norm_mis = verify_source_asset_hash(src_vfr, assets_with_norm, actual_sha256=ORIG_HASH)
    assert err_norm_mis is not None
    assert err_norm_mis.details["reason"] == "normalized_source_sha256_mismatch"

    # RenderConfig validates invalid channels
    with pytest.raises(ValueError):
        RenderConfig(audio_channels=6)


def _mock_proc(stdout_text: str, returncode: int = 0) -> MagicMock:
    proc = MagicMock()
    proc.returncode = returncode
    proc.stdout = stdout_text
    proc.stderr = ""
    return proc


# ---------------------------------------------------------------------------
# 5. M5.1 Regression Tests: Video Stream Isolation, duck_db, Audio Validation,
#    Output Path Safety, and BGM-Only Policy
# ---------------------------------------------------------------------------
def test_video_stream_isolation_with_interleaved_streams(tmp_path: Path) -> None:
    src_file = tmp_path / "src.mp4"
    src_file.write_bytes(b"dummy_media")
    st = _make_state(fps=(30, 1), duration_frames=10, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    cfg = RenderConfig(verify_source_sha256=False)

    # Interleaved frame records from Stream 0 (valid CFR 30fps, 10 frames)
    # and Stream 1 (reverse/bad timestamps that would corrupt sequence if mixed)
    frames: list[dict[str, object]] = []
    for i in range(10):
        frames.append({"media_type": "video", "stream_index": 0, "best_effort_timestamp": i})
        frames.append({"media_type": "video", "stream_index": 1, "best_effort_timestamp": 100 - i})

    payload = json.dumps(
        {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "r_frame_rate": "30/1",
                    "time_base": "1/30",
                },
                {
                    "index": 1,
                    "codec_type": "video",
                    "width": 1280,
                    "height": 720,
                    "r_frame_rate": "24/1",
                    "time_base": "1/24",
                },
            ],
            "frames": frames,
        }
    )

    with patch("subprocess.run", return_value=_mock_proc(payload)):
        res = probe_source_media(st.source, assets, config=cfg)
        assert res.ok is True
        assert res.frame_count == 10
        assert res.is_cfr is True
        assert res.error is None


def test_video_stream_invalid_or_missing_stream_indices(tmp_path: Path) -> None:
    src_file = tmp_path / "src.mp4"
    src_file.write_bytes(b"dummy_media")
    st = _make_state(fps=(30, 1), duration_frames=5, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    cfg = RenderConfig(verify_source_sha256=False)

    # 1. Selected video stream has missing stream index
    bad_stream_payload = json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "r_frame_rate": "30/1",
                    "time_base": "1/30",
                }
            ],
            "frames": [],
        }
    )
    with patch("subprocess.run", return_value=_mock_proc(bad_stream_payload)):
        res = probe_source_media(st.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert res.error.details["reason"] == "invalid_video_stream_index"

    # 2. Frame has missing stream index
    bad_frame_payload = json.dumps(
        {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "r_frame_rate": "30/1",
                    "time_base": "1/30",
                }
            ],
            "frames": [{"media_type": "video", "best_effort_timestamp": 0}],
        }
    )
    with patch("subprocess.run", return_value=_mock_proc(bad_frame_payload)):
        res = probe_source_media(st.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert res.error.details["reason"] == "missing_video_frame_stream_index"


def test_bgm_duck_db_exact_ratios_and_determinism(tmp_path: Path) -> None:
    duck_values = [0.0, -6.0, -12.0, -15.0, -24.0, -30.0, -60.0]
    expected_ratios = ["1.0", "1.1245", "1.2844", "1.3827", "1.7947", "2.2397", "20.0"]
    scripts: list[str] = []

    for d_val, exp_ratio in zip(duck_values, expected_ratios, strict=True):
        bgm = MusicTrackItem(
            track_id="trk_1",
            bgm_asset_id="bgm_1",
            volume_db=-18.0,
            duck_db=d_val,
            attack_samples=4800,  # 4800/48000 = 100.00 ms
            release_samples=24000,  # 24000/48000 = 500.00 ms
        )
        st = _make_state(music_tracks=[bgm])
        assets = RenderAssetMap(
            source_video_path=tmp_path / "src.mp4",
            bgm_asset_paths={"bgm_1": tmp_path / "bgm.wav"},
        )
        plan1 = build_filtergraph_plan(st, assets, tmp_path / "out.mp4")
        plan2 = build_filtergraph_plan(st, assets, tmp_path / "out.mp4")
        assert plan1.ok is True
        assert plan1.filter_script == plan2.filter_script  # Determinism
        expected_compressor = (
            f"sidechaincompress=threshold=0.001:ratio={exp_ratio}:"
            f"attack=100.00:release=500.00:detection=peak:knee=1:makeup=1"
        )
        assert expected_compressor in plan1.filter_script
        assert (
            "agate=threshold=0.010:range=0:ratio=9000:attack=10:release=100:knee=1:detection=peak"
            in plan1.filter_script
        )
        assert "volume=40dB,alimiter=limit=1.0:attack=1:release=10" in plan1.filter_script
        scripts.append(plan1.filter_script)

    # Prove each duck_db value produces a distinct filtergraph script
    assert len(set(scripts)) == len(duck_values)

    # Test invalid values rejected according to existing model contract [-60.0, 0.0]
    with pytest.raises(ValidationError):
        MusicTrackItem(
            track_id="bad_1",
            bgm_asset_id="bgm_1",
            volume_db=-18.0,
            duck_db=0.1,  # > 0.0
            attack_samples=2400,
            release_samples=14400,
        )
    with pytest.raises(ValidationError):
        MusicTrackItem(
            track_id="bad_2",
            bgm_asset_id="bgm_1",
            volume_db=-18.0,
            duck_db=-60.1,  # < -60.0
            attack_samples=2400,
            release_samples=14400,
        )


def test_audio_duration_metadata_exact_conversion_and_strict_validation() -> None:
    fps_30 = PositiveRational(num=30, den=1)
    # At 30 fps, 48000 Hz, exactly 1 video frame is 1600 samples.

    # 1. Exact conversion and match
    astream_exact = {
        "duration_ts": "96000",
        "time_base": "1/48000",
    }
    samples, warns, err = validate_audio_duration_metadata(
        astream_exact, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err is None
    assert samples == 96000
    assert warns == ()

    # 2. Acceptance of Fraction for fps
    samples_frac, warns_frac, err_frac = validate_audio_duration_metadata(
        astream_exact, fps=Fraction(30, 1), sample_rate=48000, expected_samples=96000
    )
    assert err_frac is None
    assert samples_frac == 96000
    assert warns_frac == ()

    # 3. Small underrun within 1-video-frame tolerance is accepted
    astream_short_tol = {
        "duration_ts": 96000 - 256,
        "time_base": "1/48000",
    }
    samples_st, warns_st, err_st = validate_audio_duration_metadata(
        astream_short_tol, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_st is None
    assert samples_st == 95744
    assert warns_st == ()

    # Exact boundary underrun (tol = 1600 samples)
    astream_bound_under = {
        "duration_ts": 96000 - 1600,
        "time_base": "1/48000",
    }
    samples_bu, _, err_bu = validate_audio_duration_metadata(
        astream_bound_under, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_bu is None
    assert samples_bu == 94400

    # 4. Gross underrun exceeding 1-video-frame tolerance fails closed
    astream_short_gross = {
        "duration_ts": 96000 - 1601,
        "time_base": "1/48000",
    }
    samples_sg, _, err_sg = validate_audio_duration_metadata(
        astream_short_gross, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_sg is not None
    assert err_sg.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert err_sg.details["reason"] == "audio_duration_underrun"
    assert err_sg.details["tolerance_samples"] == 1600
    assert samples_sg == 94399

    # 5. Small excess within 1-video-frame tolerance (AAC priming/padding pattern) is accepted
    astream_aac_priming = {
        "duration_ts": 96000 + 256,
        "time_base": "1/48000",
    }
    samples_p, warns_p, err_p = validate_audio_duration_metadata(
        astream_aac_priming, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_p is None
    assert samples_p == 96256
    assert warns_p == ()

    # Exact boundary excess (tol = 1600 samples)
    astream_bound_excess = {
        "duration_ts": 96000 + 1600,
        "time_base": "1/48000",
    }
    samples_be, _, err_be = validate_audio_duration_metadata(
        astream_bound_excess, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_be is None
    assert samples_be == 97600

    # 6. Gross excess exceeding 1-video-frame tolerance fails closed
    astream_long_gross = {
        "duration_ts": 96000 + 1601,
        "time_base": "1/48000",
    }
    samples_lg, _, err_lg = validate_audio_duration_metadata(
        astream_long_gross, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_lg is not None
    assert err_lg.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert err_lg.details["reason"] == "audio_duration_excess"
    assert err_lg.details["tolerance_samples"] == 1600
    assert samples_lg == 97601

    # 7. Malformed duration_ts fails closed without fallback to duration
    astream_bad_ts = {
        "duration_ts": "not_a_number",
        "time_base": "1/48000",
        "duration": "2.000000",
    }
    _, _, err_bad_ts = validate_audio_duration_metadata(
        astream_bad_ts, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_bad_ts is not None
    assert err_bad_ts.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert err_bad_ts.details["reason"] == "invalid_audio_duration_ts"

    # 8. Malformed time_base fails closed
    astream_bad_tb = {
        "duration_ts": 96000,
        "time_base": "0/0",
    }
    _, _, err_bad_tb = validate_audio_duration_metadata(
        astream_bad_tb, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_bad_tb is not None
    assert err_bad_tb.code == ErrorCode.INVALID_MEDIA_FORMAT
    assert err_bad_tb.details["reason"] == "invalid_audio_time_base"

    # 9. Fallback to duration when duration_ts is None
    astream_fallback = {
        "duration_ts": None,
        "duration": "2.000000",
    }
    samples_fb, warns_fb, err_fb = validate_audio_duration_metadata(
        astream_fallback, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_fb is None
    assert samples_fb == 96000
    assert warns_fb == ()

    # Fallback to duration with small acceptable difference within tolerance
    astream_fallback_tol = {
        "duration_ts": None,
        "duration": "2.010000",  # 2.01 * 48000 = 96480, diff 480 <= 1600
    }
    samples_fbt, warns_fbt, err_fbt = validate_audio_duration_metadata(
        astream_fallback_tol, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_fbt is None
    assert samples_fbt == 96480
    assert warns_fbt == ()

    # 10. Malformed duration fallback fails closed
    for bad_dur in ["abc", "-2.0", True, 2.5]:
        astream_bad_dur = {
            "duration_ts": None,
            "duration": bad_dur,
        }
        _, _, err_bad_dur = validate_audio_duration_metadata(
            astream_bad_dur, fps=fps_30, sample_rate=48000, expected_samples=96000
        )
        assert err_bad_dur is not None
        assert err_bad_dur.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert err_bad_dur.details["reason"] == "invalid_audio_duration"

    # 11. Missing both duration_ts and duration (e.g. PCM in Matroska) returns None without error
    astream_missing = {
        "duration_ts": None,
        "duration": None,
    }
    samples_m, warns_m, err_m = validate_audio_duration_metadata(
        astream_missing, fps=fps_30, sample_rate=48000, expected_samples=96000
    )
    assert err_m is None
    assert samples_m is None
    assert warns_m == ()


def test_audio_metadata_validation_supported_and_rejected_cases(tmp_path: Path) -> None:
    src_file = tmp_path / "src.mp4"
    src_file.write_bytes(b"dummy_media")
    st_audio = _make_state(fps=(30, 1), duration_frames=60, has_audio=True)
    st_silent = _make_state(fps=(30, 1), duration_frames=60, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    cfg = RenderConfig(verify_source_sha256=False)

    base_video_stream = {
        "index": 0,
        "codec_type": "video",
        "width": 1920,
        "height": 1080,
        "r_frame_rate": "30/1",
        "time_base": "1/30",
    }
    video_frames = [
        {"media_type": "video", "stream_index": 0, "best_effort_timestamp": i} for i in range(60)
    ]

    def _payload(audio_streams: list[dict[str, object]]) -> str:
        return json.dumps(
            {
                "streams": [base_video_stream, *audio_streams],
                "frames": video_frames,
            }
        )

    # Case 1: Unexpected audio when SourceMedia.has_audio is False
    pl_unexpected = _payload(
        [
            {
                "index": 1,
                "codec_type": "audio",
                "sample_rate": "48000",
                "time_base": "1/48000",
                "duration_ts": 96000,
            }
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_unexpected)):
        res = probe_source_media(st_silent.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert res.error.details["reason"] == "unexpected_audio_stream"

    # Case 2: Missing expected audio when SourceMedia.has_audio is True
    pl_missing = json.dumps({"streams": [base_video_stream], "frames": video_frames})
    with patch("subprocess.run", return_value=_mock_proc(pl_missing)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.NO_AUDIO_STREAM
        assert res.error.details["reason"] == "missing_audio_stream"

    # Case 3: Multiple audio streams rejected
    pl_multi = _payload(
        [
            {"index": 1, "codec_type": "audio", "sample_rate": "48000", "time_base": "1/48000"},
            {"index": 2, "codec_type": "audio", "sample_rate": "48000", "time_base": "1/48000"},
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_multi)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert res.error.details["reason"] == "multiple_audio_streams"

    # Case 4: Audio sample rate mismatch
    pl_sr_mismatch = _payload(
        [
            {
                "index": 1,
                "codec_type": "audio",
                "sample_rate": "44100",
                "time_base": "1/44100",
                "duration_ts": 88200,
            }
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_sr_mismatch)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert res.error.details["reason"] == "audio_sample_rate_mismatch"

    # Case 5: Audio duration exact match -> ok, audio_duration_samples populated
    dur_exact = st_audio.source.duration_samples
    pl_exact = _payload(
        [
            {
                "index": 1,
                "codec_type": "audio",
                "sample_rate": "48000",
                "time_base": "1/48000",
                "duration_ts": dur_exact,
            }
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_exact)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is True
        assert res.has_audio is True
        assert res.audio_duration_samples == dur_exact
        assert res.warnings == ()

    # Case 6: AAC in MP4 container priming/padding pattern (+256 samples, within 1 frame tolerance)
    pl_priming = _payload(
        [
            {
                "index": 1,
                "codec_type": "audio",
                "sample_rate": "48000",
                "time_base": "1/48000",
                "duration_ts": dur_exact + 256,
            }
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_priming)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is True
        assert res.has_audio is True
        assert res.audio_duration_samples == dur_exact + 256
        assert res.warnings == ()

    # Case 7: Missing optional container stream duration metadata (PCM in Matroska pattern)
    pl_mkv_pcm = _payload(
        [
            {
                "index": 1,
                "codec_type": "audio",
                "sample_rate": "48000",
                "time_base": "1/1000",
                "duration_ts": None,
                "duration": None,
            }
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_mkv_pcm)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is True
        assert res.has_audio is True
        assert res.audio_duration_samples is None
        assert res.warnings == ()

    # Case 8: Audio duration underruns source.duration_samples beyond 1 frame tolerance (1600 samples)
    pl_short = _payload(
        [
            {
                "index": 1,
                "codec_type": "audio",
                "sample_rate": "48000",
                "time_base": "1/48000",
                "duration_ts": dur_exact - 1601,
            }
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_short)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert res.error.details["reason"] == "audio_duration_underrun"

    # Case 9: Audio duration exceeds source.duration_samples beyond 1 frame tolerance (1600 samples)
    pl_long = _payload(
        [
            {
                "index": 1,
                "codec_type": "audio",
                "sample_rate": "48000",
                "time_base": "1/48000",
                "duration_ts": dur_exact + 1601,
            }
        ]
    )
    with patch("subprocess.run", return_value=_mock_proc(pl_long)):
        res = probe_source_media(st_audio.source, assets, config=cfg)
        assert res.ok is False
        assert res.error is not None
        assert res.error.code == ErrorCode.INVALID_MEDIA_FORMAT
        assert res.error.details["reason"] == "audio_duration_excess"


def test_probe_parsers_and_structural_validation() -> None:
    # 1. parse_strict_positive_int
    assert parse_strict_positive_int(10, "test") == 10
    assert parse_strict_positive_int("48000", "test") == 48000
    for bad in [-1, 0, True, False, "0", "-5", "48.5", "abc"]:
        with pytest.raises(ValueError):
            parse_strict_positive_int(bad, "test")

    # 2. parse_strict_exact_duration
    assert parse_strict_exact_duration(2, "dur") == Fraction(2, 1)
    assert parse_strict_exact_duration("2.5", "dur") == Fraction(5, 2)
    assert parse_strict_exact_duration("1001/30000", "dur") == Fraction(1001, 30000)
    for bad in [-1, 0, True, 2.5, "0", "-1.5", "abc", "1/0"]:
        with pytest.raises((ValueError, TypeError)):
            parse_strict_exact_duration(bad, "dur")

    # 3. validate_ffprobe_payload
    streams, frames, err = validate_ffprobe_payload({"streams": [{}], "frames": [{}]})
    assert err is None
    assert len(streams) == 1 and len(frames) == 1

    _, _, err_not_dict = validate_ffprobe_payload([])
    assert (
        err_not_dict is not None and err_not_dict.details["reason"] == "ffprobe_payload_not_object"
    )

    _, _, err_no_streams = validate_ffprobe_payload({"frames": []})
    assert (
        err_no_streams is not None and err_no_streams.details["reason"] == "ffprobe_streams_invalid"
    )

    _, _, err_no_frames = validate_ffprobe_payload({"streams": []})
    assert err_no_frames is not None and err_no_frames.details["reason"] == "ffprobe_frames_invalid"

    # 4. extract_video_frame_timestamps contradictory media type
    contradictory_frames = [{"media_type": "audio", "stream_index": 0, "best_effort_timestamp": 0}]
    ts_c, err_c = extract_video_frame_timestamps(contradictory_frames, selected_video_index=0)
    assert err_c is not None
    assert err_c.details["reason"] == "contradictory_frame_media_type"
    assert ts_c == []


def test_output_path_safety_hard_links_and_symlinks(tmp_path: Path) -> None:
    src_p = tmp_path / "source.mp4"
    src_p.write_bytes(b"source data")
    bgm_p = tmp_path / "bgm.wav"
    bgm_p.write_bytes(b"bgm data")
    assets = RenderAssetMap(source_video_path=src_p, bgm_asset_paths={"bgm_1": bgm_p})

    # Nonexistent output path is safe
    nonexistent = tmp_path / "output_clean.mp4"
    assert validate_output_path_safety(assets, nonexistent) is None

    # Direct collision
    assert validate_output_path_safety(assets, src_p) is not None
    assert validate_output_path_safety(assets, bgm_p) is not None

    # Symlink collisions
    sym_src = tmp_path / "sym_src.mp4"
    sym_src.symlink_to(src_p)
    err_sym_src = validate_output_path_safety(assets, sym_src)
    assert err_sym_src is not None
    assert err_sym_src.details["reason"] == "output_overwrites_source"

    sym_bgm = tmp_path / "sym_bgm.mp4"
    sym_bgm.symlink_to(bgm_p)
    err_sym_bgm = validate_output_path_safety(assets, sym_bgm)
    assert err_sym_bgm is not None
    assert err_sym_bgm.details["reason"] == "output_overwrites_bgm"

    # Hard link collisions
    hard_src = tmp_path / "hard_src.mp4"
    try:
        os.link(src_p, hard_src)
        err_hard_src = validate_output_path_safety(assets, hard_src)
        assert err_hard_src is not None
        assert err_hard_src.details["reason"] == "output_overwrites_source"
    except OSError:
        pass

    hard_bgm = tmp_path / "hard_bgm.mp4"
    try:
        os.link(bgm_p, hard_bgm)
        err_hard_bgm = validate_output_path_safety(assets, hard_bgm)
        assert err_hard_bgm is not None
        assert err_hard_bgm.details["reason"] == "output_overwrites_bgm"
    except OSError:
        pass


def test_bgm_on_silent_source_rejected(tmp_path: Path) -> None:
    bgm = MusicTrackItem(
        track_id="trk_1",
        bgm_asset_id="bgm_1",
        volume_db=-18.0,
        duck_db=-12.0,
        attack_samples=2400,
        release_samples=14400,
    )
    st = _make_state(has_audio=False, music_tracks=[bgm])
    assets = RenderAssetMap(
        source_video_path=tmp_path / "src.mp4",
        bgm_asset_paths={"bgm_1": tmp_path / "bgm.wav"},
    )
    plan = build_filtergraph_plan(st, assets, tmp_path / "out.mp4")
    assert plan.ok is False
    assert plan.error is not None
    assert plan.error.code == ErrorCode.NO_AUDIO_STREAM
    assert plan.error.details["reason"] == "bgm_requires_source_audio"


def test_real_ffmpeg_ffprobe_aac_mp4_and_pcm_mkv_compatibility(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg or ffprobe binary unavailable in environment")

    # 1. AAC in MP4 container test (container delay/padding tolerance)
    mp4_path = tmp_path / "real_aac.mp4"
    cmd_mp4 = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=0.5:size=320x240:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:duration=0.5:sample_rate=48000",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(mp4_path),
    ]
    subprocess.run(cmd_mp4, check=True)
    mp4_sha = compute_file_sha256(mp4_path)
    source_mp4 = SourceMedia(
        media_id="src_mp4_test",
        sha256=mp4_sha,
        width=320,
        height=240,
        fps=PositiveRational(num=30, den=1),
        duration_frames=15,
        sample_rate=48000,
        duration_samples=24000,
        has_audio=True,
        was_vfr=False,
    )
    res_mp4 = probe_source_media(source_mp4, RenderAssetMap(source_video_path=mp4_path))
    assert res_mp4.ok is True
    assert res_mp4.is_cfr is True
    assert res_mp4.has_audio is True
    assert res_mp4.frame_count == 15
    assert res_mp4.audio_sample_rate == 48000
    assert res_mp4.audio_duration_samples is not None
    # Container metadata duration must be within 1 video frame (1600 samples)
    assert abs(res_mp4.audio_duration_samples - 24000) <= 1600

    # 2. PCM in Matroska container test (missing optional stream duration metadata)
    mkv_path = tmp_path / "real_pcm.mkv"
    cmd_mkv = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=0.5:size=320x240:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=1000:duration=0.5:sample_rate=48000",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-shortest",
        str(mkv_path),
    ]
    subprocess.run(cmd_mkv, check=True)
    mkv_sha = compute_file_sha256(mkv_path)
    source_mkv = SourceMedia(
        media_id="src_mkv_test",
        sha256=mkv_sha,
        width=320,
        height=240,
        fps=PositiveRational(num=30, den=1),
        duration_frames=15,
        sample_rate=48000,
        duration_samples=24000,
        has_audio=True,
        was_vfr=False,
    )
    res_mkv = probe_source_media(source_mkv, RenderAssetMap(source_video_path=mkv_path))
    assert res_mkv.ok is True
    assert res_mkv.is_cfr is True
    assert res_mkv.has_audio is True
    assert res_mkv.frame_count == 15
    assert res_mkv.audio_sample_rate == 48000
    # Stream duration metadata is absent for PCM in Matroska -> audio_duration_samples is None
    assert res_mkv.audio_duration_samples is None
