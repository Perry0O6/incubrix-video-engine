"""Unit and real-FFmpeg tests for M8.0 Phase C deterministic VFR normalization."""

from __future__ import annotations

import hashlib
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from api.media.inspector import (
    AudioStreamMetadata,
    MediaInspectionConfig,
    MediaInspectionResult,
    MediaInspector,
    VideoStreamMetadata,
)
from api.media.normalizer import (
    VFRNormalizer,
    VFRNormalizerConfig,
    build_vfr_normalize_command,
    build_vfr_preflight_command,
    check_av_start_offset,
    check_source_audio_duration,
    compute_expected_audio_samples,
    max_allowed_audio_excess_samples,
    parse_preflight_frame_count,
    select_target_cfr_fps,
)
from api.media.subprocess_runner import SubprocessResult
from renderer.engine import render_timeline
from renderer.models import RenderAssetMap, RenderConfig
from renderer.probe import probe_source_media
from shared.canonical import compute_timeline_hash
from shared.contracts import (
    AppError,
    BranchRecord,
    FrameInterval,
    HistoryStore,
    PositiveRational,
    ProjectedSegment,
    SourceMedia,
    TimelineProjection,
    TimelineState,
    TranscriptVersion,
)
from timeline.timing import (
    SegmentTimingInput,
    build_audio_segment_transforms,
    project_video_segments,
)


def _inspection(
    *,
    is_vfr: bool = True,
    r_fps: Fraction = Fraction(30, 1),
    avg_fps: Fraction = Fraction(29, 1),
    frame_count: int = 30,
    has_audio: bool = True,
    sample_rate: int = 48_000,
    audio_samples: int = 48_500,
    video_start: Fraction = Fraction(0, 1),
    audio_start: Fraction = Fraction(0, 1),
) -> MediaInspectionResult:
    audio = (
        AudioStreamMetadata(
            stream_index=1,
            codec_name="aac",
            sample_rate=sample_rate,
            channels=2,
            time_base=Fraction(1, sample_rate),
            duration_seconds=Fraction(audio_samples, sample_rate),
            duration_samples_metadata=audio_samples,
            start_time_seconds=audio_start,
        )
        if has_audio
        else None
    )
    video_dur = Fraction(frame_count * r_fps.denominator, r_fps.numerator)
    return MediaInspectionResult(
        format_name="mov,mp4",
        container_duration_seconds=video_dur,
        video=VideoStreamMetadata(
            stream_index=0,
            video_ordinal=0,
            codec_name="h264",
            width=128,
            height=64,
            r_frame_rate=r_fps,
            avg_frame_rate=avg_fps,
            time_base=Fraction(1, 15360),
            duration_seconds=video_dur,
            start_time_seconds=video_start,
            nb_frames_header=frame_count,
            pix_fmt="yuv420p",
            rotation_degrees=0,
        ),
        audio=audio,
        frame_count=frame_count,
        first_frame_pts_seconds=video_start,
        is_vfr=is_vfr,
        nominal_fps=PositiveRational(num=r_fps.numerator, den=r_fps.denominator),
        cfr_classification_reason="vfr_cadence_detected" if is_vfr else "verified_cfr_timestamps",
    )


class _StubInspector:
    def __init__(self, result: MediaInspectionResult) -> None:
        self._result = result

    def inspect(self, _path: Path) -> MediaInspectionResult:
        return self._result


class _FakeFFmpegRunner:
    def __init__(
        self,
        *,
        returncode: int = 0,
        write_bytes: bytes = b"norm-mp4",
        preflight_frames: int = 30,
        fail_preflight: bool = False,
        preflight_rc: int = 0,
        preflight_stdout: bytes | None = None,
        timeout: bool = False,
    ) -> None:
        self._rc = returncode
        self._write_bytes = write_bytes
        self._preflight_frames = preflight_frames
        self._fail_preflight = fail_preflight
        self._preflight_rc = preflight_rc
        self._preflight_stdout = preflight_stdout
        self._timeout = timeout
        self.last_argv: list[str] | None = None
        self.calls: list[list[str]] = []

    def run(
        self,
        argv: Any,
        *,
        timeout_seconds: float,
        max_stdout_bytes: int,
        max_stderr_bytes: int,
        tool_name: str,
    ) -> SubprocessResult:
        if self._timeout:
            from api.media.subprocess_runner import _timeout_error

            raise _timeout_error(tool_name, timeout_seconds)
        cmd = list(argv)
        self.calls.append(cmd)
        self.last_argv = cmd
        if "-progress" in cmd:
            if self._fail_preflight or self._preflight_rc != 0:
                rc = self._preflight_rc if self._preflight_rc != 0 else 1
                return SubprocessResult(returncode=rc, stdout=b"", stderr=b"preflight failed")
            if self._preflight_stdout is not None:
                return SubprocessResult(returncode=0, stdout=self._preflight_stdout, stderr=b"")
            stdout = f"frame={self._preflight_frames}\nprogress=end\n".encode()
            return SubprocessResult(returncode=0, stdout=stdout, stderr=b"")
        if self._rc != 0:
            return SubprocessResult(returncode=self._rc, stdout=b"", stderr=b"error")
        Path(cmd[-1]).write_bytes(self._write_bytes)
        return SubprocessResult(returncode=0, stdout=b"", stderr=b"")

    def run_line_stream(self, *args: Any, **kwargs: Any) -> int:
        raise AssertionError("run_line_stream should not be called by normalizer")


def _make_timeline_state(source: SourceMedia) -> TimelineState:
    tv1 = TranscriptVersion(version=1, parent_version=None, stt_provider="mock", words=[])
    timing_res = project_video_segments(
        [SegmentTimingInput("seg_1", 0, source.duration_frames, Fraction(1, 1))]
    )
    audio_transforms = (
        build_audio_segment_transforms(timing_res.retained_rows, source.fps, source.sample_rate)
        if source.has_audio and timing_res.retained_rows
        else None
    )
    projected_segs = [
        ProjectedSegment(
            segment_instance_id="seg_inst_1",
            lineage_root_id="root_1",
            src_frames=FrameInterval(start_frame=0, end_frame=source.duration_frames),
            pres_frames=FrameInterval(start_frame=0, end_frame=source.duration_frames),
            output_frames=source.duration_frames,
            speed=PositiveRational(num=1, den=1),
            audio_transform=audio_transforms[0] if audio_transforms else None,
            word_ids=[],
        )
    ]
    dur_samples = audio_transforms[-1].pres_samples.end_sample if audio_transforms else 0
    unhashed = TimelineState(
        project_id="proj_test_vfr",
        time_policy="current",
        source=source,
        transcript_versions=[tv1],
        active_transcript_version=1,
        history=HistoryStore(
            audit_events={},
            branches={"br_main": BranchRecord(branch_id="br_main", event_ids=[], cursor=-1)},
            active_branch_id="br_main",
        ),
        projection=TimelineProjection(
            duration_frames=source.duration_frames,
            duration_samples=dur_samples,
            segments=projected_segs,
            captions=[],
        ),
        timeline_hash="a" * 64,
    )
    return unhashed.model_copy(update={"timeline_hash": compute_timeline_hash(unhashed)})


# -------------------------------------------------------------------------
# Deterministic CFR FPS Ladder & A/V Start Offset
# -------------------------------------------------------------------------
def test_select_target_cfr_fps_deterministic_ladder() -> None:
    assert select_target_cfr_fps(Fraction(30, 1), Fraction(28, 1)) == PositiveRational(
        num=30, den=1
    )
    assert select_target_cfr_fps(Fraction(90000, 1), Fraction(299, 10)) == PositiveRational(
        num=30000, den=1001
    )
    assert select_target_cfr_fps(None, Fraction(49, 2)) == PositiveRational(num=25, den=1)
    assert select_target_cfr_fps(None, Fraction(15, 1)) == PositiveRational(num=15, den=1)
    with pytest.raises(AppError) as exc_info:
        select_target_cfr_fps(None, Fraction(15001, 1009))
    assert exc_info.value.detail.details["reason"] == "unsafe_vfr_target_fps"


def test_check_av_start_offset_enforces_tolerance() -> None:
    fps = PositiveRational(num=30, den=1)
    check_av_start_offset(
        _inspection(video_start=Fraction(0, 1), audio_start=Fraction(1, 100)), fps
    )
    with pytest.raises(AppError) as exc_info:
        check_av_start_offset(
            _inspection(video_start=Fraction(0, 1), audio_start=Fraction(1, 10)), fps
        )
    assert exc_info.value.detail.details["reason"] == "av_start_offset_exceeds_tolerance"


def test_check_source_audio_duration_enforces_underrun_tolerance() -> None:
    fps = PositiveRational(num=30, den=1)
    # 30 frames at 30 fps = 1.0s video => expected 48,000 audio samples at 48kHz.
    # Tolerance is max(1024, 1600) = 1600 samples.
    # Case 1: Deficit strictly below tolerance (1599 samples deficit < 1600) -> accepted
    check_source_audio_duration(_inspection(frame_count=30, audio_samples=48_000 - 1599), fps)
    # Case 2: Deficit exactly at tolerance boundary (1600 samples deficit == 1600) -> accepted
    check_source_audio_duration(_inspection(frame_count=30, audio_samples=48_000 - 1600), fps)
    # Case 3: Deficit strictly above tolerance (1601 samples deficit > 1600) -> rejected
    with pytest.raises(AppError) as exc_info:
        check_source_audio_duration(_inspection(frame_count=30, audio_samples=48_000 - 1601), fps)
    assert exc_info.value.detail.details["reason"] == "audio_duration_underrun"
    # Case 4: Audio equal or longer than video -> accepted
    check_source_audio_duration(_inspection(frame_count=30, audio_samples=48_000 + 5000), fps)


def test_build_vfr_normalize_command_policy_flags(tmp_path: Path) -> None:
    cmd = build_vfr_normalize_command(
        ffmpeg_bin="ffmpeg",
        input_path=tmp_path / "in.mp4",
        output_path=tmp_path / "out.mp4",
        target_fps=PositiveRational(num=30, den=1),
        inspection=_inspection(has_audio=True),
    )
    assert "-shortest" in cmd
    assert "atempo" not in " ".join(cmd)
    assert "setpts=PTS-STARTPTS" in cmd
    assert "asetpts=PTS-STARTPTS,apad" in cmd
    assert "-fps_mode" in cmd and "cfr" in cmd
    assert "-r" in cmd and "30/1" in cmd
    assert "+bitexact" in cmd


def test_build_vfr_preflight_command(tmp_path: Path) -> None:
    cmd = build_vfr_preflight_command(
        ffmpeg_bin="ffmpeg",
        input_path=tmp_path / "in.mp4",
        target_fps=PositiveRational(num=30, den=1),
        video_stream_index=0,
    )
    cmd_str = " ".join(cmd)
    assert "-f null -" in cmd_str
    assert "-progress pipe:1" in cmd_str
    assert "setpts=PTS-STARTPTS" in cmd
    assert "-fps_mode" in cmd and "cfr" in cmd
    assert "-r" in cmd and "30/1" in cmd
    assert "-an" in cmd and "-sn" in cmd and "-dn" in cmd


def test_parse_preflight_frame_count() -> None:
    progress_text = """
frame=10
fps=0.00
total_size=0
out_time_us=333333
frame=25
fps=150.00
frame=39
fps=200.00
progress=end
"""
    assert parse_preflight_frame_count(progress_text) == 39
    with pytest.raises(AppError) as exc_empty:
        parse_preflight_frame_count("")
    assert exc_empty.value.detail.details["reason"] == "vfr_preflight_incomplete_progress"

    with pytest.raises(AppError) as exc_malformed:
        parse_preflight_frame_count("frame=invalid\nprogress=end\n")
    assert exc_malformed.value.detail.details["reason"] == "vfr_preflight_malformed_progress"

    with pytest.raises(AppError) as exc_no_end:
        parse_preflight_frame_count("frame=39\nfps=100.0\n")
    assert exc_no_end.value.detail.details["reason"] == "vfr_preflight_incomplete_progress"

    with pytest.raises(AppError) as exc_zero:
        parse_preflight_frame_count("frame=0\nprogress=end\n")
    assert exc_zero.value.detail.details["reason"] == "vfr_preflight_zero_frames"


# -------------------------------------------------------------------------
# Normalizer behavior & failure cleanup
# -------------------------------------------------------------------------
def test_normalizer_rejects_already_cfr_input(tmp_path: Path) -> None:
    src = tmp_path / "cfr.mp4"
    src.write_bytes(b"orig")
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(_inspection(is_vfr=False)),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(),
    )
    with pytest.raises(AppError) as exc_info:
        norm.normalize(src, _inspection(is_vfr=False), media_root=tmp_path / "media")
    assert exc_info.value.detail.details["reason"] == "cfr_normalization_unnecessary"


def test_normalizer_rejects_source_audio_underrun_before_encoding(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"orig")
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(_inspection(is_vfr=False)),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(),
    )
    # Source audio is shorter by 5,000 samples (> 1600 tolerance)
    short_insp = _inspection(is_vfr=True, frame_count=30, audio_samples=48_000 - 5000)
    with pytest.raises(AppError) as exc_info:
        norm.normalize(src, short_insp, media_root=tmp_path / "media")
    assert exc_info.value.detail.details["reason"] == "audio_duration_underrun"


def test_normalizer_rejects_invalid_outputs_and_cleans_temp(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    orig_bytes = b"original-vfr-bytes"
    src.write_bytes(orig_bytes)
    media_root = tmp_path / "media"

    # Case 1: FFmpeg non-zero exit cleans temp & preserves original
    norm_fail = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(_inspection(is_vfr=False)),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(returncode=1),
    )
    with pytest.raises(AppError) as exc1:
        norm_fail.normalize(src, _inspection(is_vfr=True), media_root=media_root)
    assert exc1.value.detail.details["reason"] == "ffmpeg_normalize_failed"
    assert list((media_root / "tmp").glob("*")) == []
    assert src.read_bytes() == orig_bytes

    # Case 2: Audio sample excess beyond max(1024, ceil(spf)) rejected & cleaned up
    excess_insp = _inspection(is_vfr=False, frame_count=30, audio_samples=48_000 + 5000)
    norm_excess = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(excess_insp),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(returncode=0),
    )
    with pytest.raises(AppError) as exc2:
        norm_excess.normalize(src, _inspection(is_vfr=True), media_root=media_root)
    assert exc2.value.detail.details["reason"] == "normalized_audio_excess"
    assert list((media_root / "tmp").glob("*")) == []

    # Case 3: Normalized derivative audio underrun beyond symmetric tolerance rejected & cleaned up
    underrun_insp = _inspection(is_vfr=False, frame_count=30, audio_samples=48_000 - 5000)
    norm_underrun = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(underrun_insp),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(returncode=0),
    )
    with pytest.raises(AppError) as exc3:
        norm_underrun.normalize(src, _inspection(is_vfr=True), media_root=media_root)
    assert exc3.value.detail.details["reason"] == "normalized_audio_underrun"
    assert list((media_root / "tmp").glob("*")) == []


def test_normalizer_accepts_valid_verified_output(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"original-vfr")
    media_root = tmp_path / "media"
    # Audio excess within +1024 samples accepted
    verified = _inspection(is_vfr=False, frame_count=30, audio_samples=48_000 + 1024)
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(verified),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(returncode=0, write_bytes=b"normalized-cfr-bytes"),
    )
    res = norm.normalize(src, _inspection(is_vfr=True), media_root=media_root)
    assert res.temp_path.is_file()
    assert res.normalized_sha256 == hashlib.sha256(b"normalized-cfr-bytes").hexdigest()
    assert res.expected_audio_samples == compute_expected_audio_samples(
        30, PositiveRational(num=30, den=1), 48_000
    )


def test_normalizer_preflight_failure_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"orig")
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(_inspection(is_vfr=False)),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(fail_preflight=True),
    )
    with pytest.raises(AppError) as exc_info:
        norm.normalize(src, _inspection(is_vfr=True), media_root=tmp_path / "media")
    assert exc_info.value.detail.details["reason"] == "vfr_preflight_failed"


def test_normalizer_preflight_zero_frames_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"orig")
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(_inspection(is_vfr=False)),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(preflight_frames=0),
    )
    with pytest.raises(AppError) as exc_info:
        norm.normalize(src, _inspection(is_vfr=True), media_root=tmp_path / "media")
    assert exc_info.value.detail.details["reason"] == "vfr_preflight_zero_frames"


def test_normalizer_preflight_timeout_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"orig")
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(_inspection(is_vfr=False)),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(timeout=True),
    )
    with pytest.raises(AppError) as exc_info:
        norm.normalize(src, _inspection(is_vfr=True), media_root=tmp_path / "media")
    assert exc_info.value.detail.details["reason"] == "ffmpeg_timeout"
    assert exc_info.value.http_status == 408


def test_normalizer_preflight_incomplete_progress_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"orig")
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(_inspection(is_vfr=False)),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(preflight_stdout=b"frame=30\nfps=100.0\n"),
    )
    with pytest.raises(AppError) as exc_info:
        norm.normalize(src, _inspection(is_vfr=True), media_root=tmp_path / "media")
    assert exc_info.value.detail.details["reason"] == "vfr_preflight_incomplete_progress"


def test_normalizer_frame_count_mismatch_fails_closed(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"orig")
    media_root = tmp_path / "media"
    # Preflight returned 30 frames, but derivative inspection found 35 frames
    mismatch_insp = _inspection(is_vfr=False, frame_count=35, audio_samples=56_000)
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(mismatch_insp),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(returncode=0, preflight_frames=30),
    )
    with pytest.raises(AppError) as exc_info:
        norm.normalize(src, _inspection(is_vfr=True, frame_count=30), media_root=media_root)
    assert exc_info.value.detail.details["reason"] == "normalized_frame_count_mismatch"
    assert list((media_root / "tmp").glob("*")) == []


def test_normalizer_accepts_symmetric_deficit_within_tolerance(tmp_path: Path) -> None:
    src = tmp_path / "vfr.mp4"
    src.write_bytes(b"original-vfr")
    media_root = tmp_path / "media"
    # Audio deficit within -1024 samples accepted (due to AAC packetization)
    verified = _inspection(is_vfr=False, frame_count=30, audio_samples=48_000 - 416)
    norm = VFRNormalizer(
        VFRNormalizerConfig(),
        _StubInspector(verified),  # type: ignore[arg-type]
        runner=_FakeFFmpegRunner(returncode=0, write_bytes=b"normalized-cfr-bytes"),
    )
    res = norm.normalize(src, _inspection(is_vfr=True), media_root=media_root)
    assert res.temp_path.is_file()
    assert res.expected_audio_samples == compute_expected_audio_samples(
        30, PositiveRational(num=30, den=1), 48_000
    )


# -------------------------------------------------------------------------
# Real FFmpeg Integration Tests
# -------------------------------------------------------------------------
def test_real_ffmpeg_vfr_normalization_longer_audio_truncated_to_video(tmp_path: Path) -> None:
    # 38-frame 30fps VFR with 1.37s audio (longer than video by 0.103s = 4,960 samples)
    vfr_mp4 = tmp_path / "vfr_longer.mp4"
    build = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x64:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.37",
            "-vf",
            "trim=start_frame=0:end_frame=25,setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
            "-fps_mode",
            "vfr",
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
            str(vfr_mp4),
        ],
        check=False,
        capture_output=True,
    )
    if build.returncode != 0:
        pytest.skip("ffmpeg unavailable in test environment")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mp4)
    assert insp.is_vfr is True
    assert insp.audio is not None
    assert insp.audio.duration_samples_metadata == 65_760

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    res = normalizer.normalize(vfr_mp4, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.frame_count == 38
    assert res.inspection.nominal_fps == PositiveRational(num=30, den=1)
    assert res.expected_audio_samples == 60_800
    # Output audio container duration must be within 1 frame (1600 samples)
    assert res.inspection.audio is not None
    tol = max_allowed_audio_excess_samples(res.target_fps, res.inspection.audio.sample_rate)
    assert abs(res.inspection.audio.duration_samples_metadata - 60_800) <= tol

    # Verify M5 probe and render compatibility
    source_media = SourceMedia(
        media_id="test_vfr_med",
        sha256=res.normalized_sha256,
        width=128,
        height=64,
        fps=PositiveRational(num=30, den=1),
        duration_frames=38,
        sample_rate=48000,
        duration_samples=60_800,
        has_audio=True,
        was_vfr=True,
    )
    asset_map = RenderAssetMap(
        source_video_path=res.temp_path,
        normalized_source_sha256=res.normalized_sha256,
    )
    probe_res = probe_source_media(source_media, asset_map)
    assert probe_res.ok is True

    render_out = tmp_path / "rendered.mp4"
    st = _make_timeline_state(source_media)
    render_res = render_timeline(
        st, asset_map, render_out, config=RenderConfig(video_preset="ultrafast")
    )
    assert render_res.ok is True
    assert render_out.is_file()


def test_real_ffmpeg_vfr_normalization_shorter_audio_within_tolerance_accepted(
    tmp_path: Path,
) -> None:
    # 38-frame 30fps VFR with audio shorter by 0.016s (~768 samples < 1600 tolerance)
    vfr_mp4 = tmp_path / "vfr_short_ok.mp4"
    build = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x64:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.25",
            "-vf",
            "trim=start_frame=0:end_frame=25,setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
            "-fps_mode",
            "vfr",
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
            str(vfr_mp4),
        ],
        check=False,
        capture_output=True,
    )
    if build.returncode != 0:
        pytest.skip("ffmpeg unavailable in test environment")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mp4)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    res = normalizer.normalize(vfr_mp4, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.frame_count == 38
    assert res.expected_audio_samples == 60_800
    assert res.inspection.audio is not None
    tol = max_allowed_audio_excess_samples(res.target_fps, res.inspection.audio.sample_rate)
    assert abs(res.inspection.audio.duration_samples_metadata - 60_800) <= tol


def test_real_ffmpeg_vfr_normalization_shorter_audio_exceeding_tolerance_rejected(
    tmp_path: Path,
) -> None:
    # 38-frame 30fps VFR with audio of only 1.0s (shorter by 12,800 samples > 1600 tolerance)
    vfr_mp4 = tmp_path / "vfr_short_fail.mp4"
    build = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x64:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.00",
            "-vf",
            "trim=start_frame=0:end_frame=25,setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
            "-fps_mode",
            "vfr",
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
            str(vfr_mp4),
        ],
        check=False,
        capture_output=True,
    )
    if build.returncode != 0:
        pytest.skip("ffmpeg unavailable in test environment")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mp4)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    with pytest.raises(AppError) as exc_info:
        normalizer.normalize(vfr_mp4, insp, media_root=tmp_path / "media")
    assert exc_info.value.detail.details["reason"] == "audio_duration_underrun"


def test_real_ffmpeg_vfr_normalization_no_audio(tmp_path: Path) -> None:
    # Silent VFR input without audio stream
    vfr_mp4 = tmp_path / "vfr_silent.mp4"
    build = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1:size=128x64:rate=30",
            "-vf",
            "setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(vfr_mp4),
        ],
        check=False,
        capture_output=True,
    )
    if build.returncode != 0:
        pytest.skip("ffmpeg unavailable in test environment")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mp4)
    assert insp.is_vfr is True
    assert insp.has_audio is False

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    res = normalizer.normalize(vfr_mp4, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.has_audio is False
    assert res.expected_audio_samples == 0


def test_real_ffmpeg_vfr_normalization_equal_duration(tmp_path: Path) -> None:
    # 1.366667s video, 1.366667s audio (equal duration)
    vfr_mp4 = tmp_path / "vfr_equal.mp4"
    build = subprocess.run(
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
            "sine=frequency=440:sample_rate=48000:duration=1.366667",
            "-vf",
            "setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
            "-fps_mode",
            "vfr",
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
            str(vfr_mp4),
        ],
        check=False,
        capture_output=True,
    )
    if build.returncode != 0:
        pytest.skip("ffmpeg unavailable in test environment")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mp4)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    res = normalizer.normalize(vfr_mp4, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.has_audio is True
    tol = max_allowed_audio_excess_samples(res.target_fps, res.inspection.audio.sample_rate)
    assert abs(res.inspection.audio.duration_samples_metadata - res.expected_audio_samples) <= tol


# -------------------------------------------------------------------------
# Real FFmpeg Boundary & Frame-Grid Preflight Tests
# -------------------------------------------------------------------------
def _generate_vfr_boundary_fixture(
    path: Path,
    *,
    audio_samples: int | None = None,
) -> None:
    # 27 frames with VFR cadence: 15 frames at 15fps (1.0s) + 12 frames at 45fps (0.2667s).
    # When normalized to 30fps CFR, produces exactly 39 frames (62,400 expected audio samples at 48kHz).
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x64:rate=30",
    ]
    if audio_samples is not None:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"aevalsrc=0:sample_rate=48000,atrim=end_sample={audio_samples}",
            ]
        )
    cmd.extend(
        [
            "-vf",
            "trim=start_frame=0:end_frame=27,setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if audio_samples is not None:
        cmd.extend(["-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2"])
    else:
        cmd.append("-an")
    cmd.append(str(path))
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        pytest.skip(f"ffmpeg fixture generation failed: {res.stderr.decode()}")


def test_real_ffmpeg_vfr_boundary_preflight_matches_encode(tmp_path: Path) -> None:
    vfr_mov = tmp_path / "vfr_bnd_preflight.mov"
    _generate_vfr_boundary_fixture(vfr_mov, audio_samples=62_400)
    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    preflight_frames = normalizer.preflight_cfr_frame_count(
        input_path=vfr_mov,
        target_fps=PositiveRational(num=30, den=1),
        video_stream_index=insp.video.stream_index,
    )
    assert preflight_frames == 39

    res = normalizer.normalize(vfr_mov, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.frame_count == 39
    assert res.expected_audio_samples == 62_400


def test_real_ffmpeg_vfr_boundary_deficit_1599_accepted(tmp_path: Path) -> None:
    # 39 frames * 1600 spf = 62,400 samples. Deficit 1,599 -> 60,801 samples
    vfr_mov = tmp_path / "vfr_bnd_1599.mov"
    _generate_vfr_boundary_fixture(vfr_mov, audio_samples=60_801)
    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    res = normalizer.normalize(vfr_mov, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.frame_count == 39
    assert res.expected_audio_samples == 62_400
    assert res.inspection.audio is not None
    tol = max_allowed_audio_excess_samples(res.target_fps, res.inspection.audio.sample_rate)
    assert abs(res.inspection.audio.duration_samples_metadata - 62_400) <= tol


def test_real_ffmpeg_vfr_boundary_deficit_1600_accepted(tmp_path: Path) -> None:
    # 39 frames * 1600 spf = 62,400 samples. Deficit 1,600 (exact 1-frame boundary) -> 60,800 samples
    vfr_mov = tmp_path / "vfr_bnd_1600.mov"
    _generate_vfr_boundary_fixture(vfr_mov, audio_samples=60_800)
    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    res = normalizer.normalize(vfr_mov, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.frame_count == 39
    assert res.expected_audio_samples == 62_400
    assert res.inspection.audio is not None
    tol = max_allowed_audio_excess_samples(res.target_fps, res.inspection.audio.sample_rate)
    assert abs(res.inspection.audio.duration_samples_metadata - 62_400) <= tol


def test_real_ffmpeg_vfr_boundary_deficit_1601_rejected_before_encode(tmp_path: Path) -> None:
    # 39 frames * 1600 spf = 62,400 samples. Deficit 1,601 -> 60,799 samples
    vfr_mov = tmp_path / "vfr_bnd_1601.mov"
    media_root = tmp_path / "media"
    _generate_vfr_boundary_fixture(vfr_mov, audio_samples=60_799)
    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    with pytest.raises(AppError) as exc_info:
        normalizer.normalize(vfr_mov, insp, media_root=media_root)
    assert exc_info.value.detail.details["reason"] == "audio_duration_underrun"
    # Verify no temp files left behind
    assert not (media_root / "tmp").exists() or list((media_root / "tmp").glob("*")) == []


def test_real_ffmpeg_vfr_boundary_deficit_3200_rejected_before_encode(tmp_path: Path) -> None:
    # 39 frames * 1600 spf = 62,400 samples. Deficit 3,200 -> 59,200 samples
    # (Previously accepted by un-preflighted estimate of 38 frames = 60,800 samples)
    vfr_mov = tmp_path / "vfr_bnd_3200.mov"
    media_root = tmp_path / "media"
    _generate_vfr_boundary_fixture(vfr_mov, audio_samples=59_200)
    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    with pytest.raises(AppError) as exc_info:
        normalizer.normalize(vfr_mov, insp, media_root=media_root)
    assert exc_info.value.detail.details["reason"] == "audio_duration_underrun"
    # Verify no temp files left behind
    assert not (media_root / "tmp").exists() or list((media_root / "tmp").glob("*")) == []


def test_real_ffmpeg_vfr_boundary_longer_audio_trimmed_to_preflight_grid(tmp_path: Path) -> None:
    # 39 frames * 1600 spf = 62,400 samples. Audio is 70,000 samples (+7,600 excess)
    vfr_mov = tmp_path / "vfr_bnd_longer.mov"
    _generate_vfr_boundary_fixture(vfr_mov, audio_samples=70_000)
    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    res = normalizer.normalize(vfr_mov, insp, media_root=tmp_path / "media")
    assert res.inspection.is_vfr is False
    assert res.inspection.frame_count == 39
    assert res.expected_audio_samples == 62_400
    assert res.inspection.audio is not None
    tol = max_allowed_audio_excess_samples(res.target_fps, res.inspection.audio.sample_rate)
    assert abs(res.inspection.audio.duration_samples_metadata - 62_400) <= tol


def test_real_ffmpeg_vfr_below_cfr_boundary(tmp_path: Path) -> None:
    # 24 frames: 15 frames at 15fps + 9 frames at 45fps (1.20s). Preflight produces 37 frames at 30fps.
    vfr_mov = tmp_path / "vfr_below.mov"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x64:rate=30",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0:sample_rate=48000,atrim=end_sample=59200",
        "-vf",
        "trim=start_frame=0:end_frame=24,setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(vfr_mov),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        pytest.skip(f"ffmpeg fixture generation failed: {res.stderr.decode()}")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    preflight_frames = normalizer.preflight_cfr_frame_count(
        input_path=vfr_mov,
        target_fps=PositiveRational(num=30, den=1),
        video_stream_index=insp.video.stream_index,
    )
    assert preflight_frames == 37

    norm_res = normalizer.normalize(vfr_mov, insp, media_root=tmp_path / "media")
    assert norm_res.inspection.is_vfr is False
    assert norm_res.inspection.frame_count == 37
    assert norm_res.expected_audio_samples == 59_200


def test_real_ffmpeg_vfr_above_cfr_boundary(tmp_path: Path) -> None:
    # 28 frames: 15 frames at 15fps + 13 frames at 45fps (1.2889s). Preflight produces 40 frames at 30fps.
    vfr_mov = tmp_path / "vfr_above.mov"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x64:rate=30",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0:sample_rate=48000,atrim=end_sample=64000",
        "-vf",
        "trim=start_frame=0:end_frame=28,setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(vfr_mov),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        pytest.skip(f"ffmpeg fixture generation failed: {res.stderr.decode()}")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    preflight_frames = normalizer.preflight_cfr_frame_count(
        input_path=vfr_mov,
        target_fps=PositiveRational(num=30, den=1),
        video_stream_index=insp.video.stream_index,
    )
    assert preflight_frames == 40

    norm_res = normalizer.normalize(vfr_mov, insp, media_root=tmp_path / "media")
    assert norm_res.inspection.is_vfr is False
    assert norm_res.inspection.frame_count == 40
    assert norm_res.expected_audio_samples == 64_000


def test_real_ffmpeg_vfr_non_integer_fps(tmp_path: Path) -> None:
    # Non-integer 29.97fps (30000/1001) target
    vfr_mov = tmp_path / "vfr_non_int.mov"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x64:rate=30000/1001",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0:sample_rate=48000,atrim=end_sample=60000",
        "-vf",
        "trim=start_frame=0:end_frame=25,setpts='if(lt(N,15),N/(15*TB),(1+(N-15)/45)/TB)'",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(vfr_mov),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        pytest.skip(f"ffmpeg fixture generation failed: {res.stderr.decode()}")

    inspector = MediaInspector(MediaInspectionConfig())
    insp = inspector.inspect(vfr_mov)
    assert insp.is_vfr is True

    target_fps = select_target_cfr_fps(insp.video.r_frame_rate, insp.video.avg_frame_rate)
    assert target_fps == PositiveRational(num=30000, den=1001)

    normalizer = VFRNormalizer(VFRNormalizerConfig(), inspector)
    preflight_frames = normalizer.preflight_cfr_frame_count(
        input_path=vfr_mov,
        target_fps=target_fps,
        video_stream_index=insp.video.stream_index,
    )
    assert preflight_frames > 0

    norm_res = normalizer.normalize(vfr_mov, insp, media_root=tmp_path / "media")
    assert norm_res.inspection.is_vfr is False
    assert norm_res.inspection.nominal_fps == target_fps
    assert norm_res.inspection.frame_count == preflight_frames
