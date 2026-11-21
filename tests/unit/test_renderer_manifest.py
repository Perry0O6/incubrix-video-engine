"""Unit tests for M6 Verification & Output Manifest (`src/renderer/manifest.py`)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Self

import pytest

import renderer.manifest as manifest_mod
from renderer.manifest import (
    ExternalAssetProvenance,
    ManifestCreationMetadata,
    ManifestDigests,
    OutputArtifactInfo,
    SourceProvenance,
    VerificationSummary,
    VerifiedRenderManifest,
    build_render_spec_payload,
    build_verified_manifest,
    compute_render_spec_sha256,
    compute_renderer_environment_sha256,
    parse_ffmpeg_version_output,
    probe_ffmpeg_build_info,
    serialize_verified_manifest,
    write_verified_manifest,
)
from renderer.models import RenderAssetMap, RenderConfig, RenderResult
from renderer.verify import PostRenderVerification
from shared.canonical import canonical_json_bytes, canonical_sha256, compute_timeline_hash
from shared.contracts import (
    BranchRecord,
    ErrorCode,
    ErrorDetail,
    FrameInterval,
    HistoryStore,
    MusicTrackItem,
    OutputManifest,
    PositiveRational,
    ProjectedSegment,
    ProviderVersionInfo,
    RightsInfo,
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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_state(
    *,
    sha256: str,
    fps: tuple[int, int] = (30, 1),
    width: int = 1280,
    height: int = 720,
    duration_frames: int = 30,
    has_audio: bool = True,
    was_vfr: bool = False,
    music_tracks: list[MusicTrackItem] | None = None,
) -> TimelineState:
    sr = 48_000
    fps_rat = PositiveRational(num=fps[0], den=fps[1])
    timing_res = project_video_segments(
        [SegmentTimingInput("seg_1", 0, duration_frames, Fraction(1))]
    )
    audio_tf = (
        build_audio_segment_transforms(timing_res.retained_rows, fps_rat, sr) if has_audio else None
    )
    row = timing_res.retained_rows[0]
    seg = ProjectedSegment(
        segment_instance_id=row.segment_instance_id,
        lineage_root_id="root_1",
        src_frames=FrameInterval(start_frame=row.src_start_frame, end_frame=row.src_end_frame),
        pres_frames=FrameInterval(start_frame=row.pres_start_frame, end_frame=row.pres_end_frame),
        output_frames=row.output_frames,
        speed=PositiveRational(num=1, den=1),
        audio_transform=audio_tf[0] if audio_tf is not None else None,
        word_ids=[],
    )
    dur_samples = audio_tf[-1].pres_samples.end_sample if audio_tf else 0
    src_samples = (
        round_half_up(Fraction(duration_frames, 1) * samples_per_frame(fps_rat, sr))
        if has_audio
        else 0
    )
    tv1 = TranscriptVersion(version=1, parent_version=None, stt_provider="mock", words=[])
    unhashed = TimelineState(
        project_id="proj_m6",
        time_policy="current",
        source=SourceMedia(
            media_id="med_1",
            sha256=sha256,
            width=width,
            height=height,
            fps=fps_rat,
            duration_frames=duration_frames,
            sample_rate=sr,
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
            segments=[seg],
            captions=[],
            audio_effects=[],
            music_tracks=music_tracks or [],
        ),
        timeline_hash=sha256,
    )
    return unhashed.model_copy(update={"timeline_hash": compute_timeline_hash(unhashed)})


def _mock_output_ffprobe_and_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
    *,
    has_audio: bool = True,
    width: int = 1280,
    height: int = 720,
    fps_str: str = "30/1",
    video_codec: str = "h264",
    pix_fmt: str = "yuv420p",
    audio_codec: str = "aac",
    audio_channels: int = 2,
    sample_rate: str = "48000",
    duration_frames: int = 30,
    decoded_pcm_samples: int = 48_128,
    ffmpeg_version_stdout: str = (
        "ffmpeg version 8.0.1 Copyright (c) 2000-2026 the FFmpeg developers\n"
        "configuration: --enable-gpl --enable-libx264 --enable-libass\n"
        "libavutil      60.  8.100 / 60.  8.100\n"
        "libavcodec     62. 11.100 / 62. 11.100\n"
    ),
) -> None:
    """Install subprocess.run and subprocess.Popen mocks for manifest unit tests.

    Two distinct ffprobe call patterns are served:

    1. Manifest ffprobe (``-show_entries stream=…`` only, no ``frame`` entry):
       Returns a minimal ``{"streams": [...]}`` JSON — the same response as the
       original archive mock.

    2. Verify ffprobe (``verify_rendered_output()`` internal call, includes
       ``frame`` in ``-show_entries``):
       Returns a richer response with ``streams`` that include ``time_base`` and
       ``duration_ts`` / ``duration`` fields (required for CFR + audio duration
       validation) and a synthetic ``frames`` list of *duration_frames* CFR video
       frames.

    ``subprocess.Popen`` is also monkeypatched so that
    ``decode_audio_pcm_sample_count()`` receives the expected number of stereo
    s16le PCM bytes without spawning a real FFmpeg process.
    """
    # --- manifest-only streams (minimal, no timing fields) ---
    manifest_streams: list[dict[str, Any]] = [
        {
            "index": 0,
            "codec_type": "video",
            "codec_name": video_codec,
            "pix_fmt": pix_fmt,
            "width": width,
            "height": height,
            "r_frame_rate": fps_str,
        }
    ]
    if has_audio:
        manifest_streams.append(
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": audio_codec,
                "sample_rate": sample_rate,
                "channels": audio_channels,
            }
        )
    manifest_ffprobe_json = json.dumps({"streams": manifest_streams})

    # --- verify-call streams (full timing fields required by verify_rendered_output) ---
    # Use time_base=1/30000 so that timestamps i*1000 (i=0..N-1) produce exact 30 fps CFR.
    verify_streams: list[dict[str, Any]] = [
        {
            "index": 0,
            "codec_type": "video",
            "codec_name": video_codec,
            "pix_fmt": pix_fmt,
            "width": width,
            "height": height,
            "r_frame_rate": fps_str,
            "time_base": "1/30000",
        }
    ]
    if has_audio:
        # duration_ts = duration_frames * (sample_rate / fps) samples at time_base=1/sample_rate
        sr_int = int(sample_rate)
        # For 30fps, 1 frame = 48000/30 = 1600 samples; 30 frames = 48000 samples.
        # We use the *container* sample count = duration_frames * sr_int / fps_num.
        # For the default 30/1 fps and 30 frames: 48000 samples.
        fps_num = int(fps_str.split("/")[0])
        fps_den = int(fps_str.split("/")[1]) if "/" in fps_str else 1
        container_samples = duration_frames * sr_int * fps_den // fps_num
        verify_streams.append(
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": audio_codec,
                "sample_rate": sample_rate,
                "channels": audio_channels,
                "time_base": f"1/{sr_int}",
                "duration_ts": container_samples,
            }
        )
    # Synthetic CFR video frames: best_effort_timestamp = i * 1000 for time_base=1/30000
    verify_frames: list[dict[str, Any]] = [
        {"media_type": "video", "stream_index": 0, "best_effort_timestamp": i * 1000}
        for i in range(duration_frames)
    ]
    verify_ffprobe_json = json.dumps({"streams": verify_streams, "frames": verify_frames})

    def _fake_run(
        argv: list[str], *args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if "-version" in argv:
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout=ffmpeg_version_stdout, stderr=""
            )
        # Detect verify_rendered_output's ffprobe call by presence of "frame" in -show_entries
        joined = " ".join(argv)
        if "frame" in joined:
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout=verify_ffprobe_json, stderr=""
            )
        # Manifest's _probe_output_stream_metadata call (streams only)
        return subprocess.CompletedProcess(
            args=argv, returncode=0, stdout=manifest_ffprobe_json, stderr=""
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    # Mock subprocess.Popen so decode_audio_pcm_sample_count() gets valid PCM bytes.
    # decoded_pcm_samples stereo s16le = decoded_pcm_samples * 2 channels * 2 bytes/sample.
    if has_audio:
        pcm_bytes = b"\x00" * (decoded_pcm_samples * 2 * 2)

        class _FakePopen:
            def __init__(self, *a: object, **kw: object) -> None:
                self.stdout = io.BytesIO(pcm_bytes)
                self.stderr = io.BytesIO(b"")
                self.returncode = 0
                self.stdin = None
                self.pid = 12345

            def poll(self) -> int:
                return 0

            def wait(self, timeout: float | None = None) -> int:
                return 0

            def kill(self) -> None:
                pass

            def terminate(self) -> None:
                pass

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *a: object) -> None:
                pass

        # Also patch threading.Thread used by decode_audio_pcm_sample_count to drain stderr/stdout.
        # The actual streaming reader threads call proc.stdout.read() on our BytesIO — that works
        # without special treatment. We only need start_new_session not to fail on Windows/WSL,
        # which Popen itself handles; our mock ignores it.
        monkeypatch.setattr(subprocess, "Popen", _FakePopen)


# ---------------------------------------------------------------------------
# 1. RenderSpecPayload & RendererEnvironment Hash Sensitivity / Invariance
# ---------------------------------------------------------------------------
def test_render_spec_hash_sensitivity_and_exclusions() -> None:
    h_src = _sha256_bytes(b"src")
    h_bgm = _sha256_bytes(b"bgm")
    st = _make_state(sha256=h_src)
    prov = SourceProvenance(
        media_id="med_1",
        original_sha256=h_src,
        original_hash_verification="VERIFIED_ON_DISK",
        was_vfr=False,
        normalized_sha256=None,
        normalized_hash_verified_on_disk=False,
    )
    ext = [ExternalAssetProvenance(asset_kind="bgm", asset_id="bgm_1", sha256=h_bgm, size_bytes=10)]
    base_cfg = RenderConfig()
    base_hash = compute_render_spec_sha256(st, prov, ext, config=base_cfg, seed=42)

    # Excluded fields MUST NOT change render_spec_sha256
    for excluded_cfg in (
        RenderConfig(verify_source_sha256=False),
        RenderConfig(verify_timeline_hash=False),
        RenderConfig(ffmpeg_bin="/custom/bin/ffmpeg"),
        RenderConfig(ffprobe_bin="/custom/bin/ffprobe"),
        RenderConfig(timeout_seconds=123.0),
    ):
        assert compute_render_spec_sha256(st, prov, ext, config=excluded_cfg, seed=42) == base_hash

    # Every output-affecting RenderConfig field (including channel_layout via audio_channels)
    for mutated_cfg in (
        RenderConfig(video_codec="libx265"),
        RenderConfig(video_crf=20),
        RenderConfig(video_preset="fast"),
        RenderConfig(pixel_format="yuv444p"),
        RenderConfig(audio_codec="libopus"),
        RenderConfig(audio_bitrate="128k"),
        RenderConfig(audio_channels=1),  # also changes derived channel_layout stereo -> mono
        RenderConfig(bleep_amplitude_db=-6.0),
        RenderConfig(loop_bgm=False),
        RenderConfig(deterministic_metadata=False),
    ):
        assert compute_render_spec_sha256(st, prov, ext, config=mutated_cfg, seed=42) != base_hash

    # Seed, timeline, BGM hash, and every pipeline policy constant MUST change render_spec_sha256
    assert compute_render_spec_sha256(st, prov, ext, config=base_cfg, seed=43) != base_hash
    st_diff_dim = _make_state(sha256=h_src, width=1920, height=1080)
    assert compute_render_spec_sha256(st_diff_dim, prov, ext, config=base_cfg, seed=42) != base_hash
    ext_diff = [
        ExternalAssetProvenance(
            asset_kind="bgm", asset_id="bgm_1", sha256=_sha256_bytes(b"bgm2"), size_bytes=10
        )
    ]
    assert compute_render_spec_sha256(st, prov, ext_diff, config=base_cfg, seed=42) != base_hash

    for policy_key in (
        "frame_selection_policy",
        "audio_resampling_policy",
        "audio_effect_overlap_policy",
        "bleep_generator_policy",
        "bgm_ducking_policy",
        "subtitle_policy",
        "container_mux_policy",
    ):
        payload_mod = build_render_spec_payload(
            st,
            prov,
            ext,
            config=base_cfg,
            seed=42,
            pipeline_policies={policy_key: "alternative_policy_v2"},
        )
        assert canonical_sha256(payload_mod) != base_hash


def test_ffmpeg_build_classification_and_environment_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = [
        (
            "ffmpeg version 8.0.1\nconfiguration: --enable-gpl --enable-libx264\n",
            "GPL-2.0-or-later",
        ),
        (
            "ffmpeg version 8.0.1\nconfiguration: --enable-gpl --enable-version3\n",
            "GPL-3.0-or-later",
        ),
        ("ffmpeg version 8.0.1\nconfiguration: --enable-version3\n", "LGPL-3.0-or-later"),
        ("ffmpeg version 8.0.1\nconfiguration: --enable-libass\n", "LGPL-2.1-or-later"),
        (
            "ffmpeg version 8.0.1\nconfiguration: --enable-gpl --enable-nonfree\n",
            "nonfree-unredistributable",
        ),
        ("ffmpeg version 8.0.1\n", "unknown"),
    ]
    for stdout, expected_lic in cases:
        info = parse_ffmpeg_version_output(stdout, cpu_arch="x86_64")
        assert info.version == "8.0.1"
        assert info.licence_classification == expected_lic

    info_a = parse_ffmpeg_version_output(
        "ffmpeg version 8.0.1\nconfiguration: --enable-gpl\nlibavutil 60. 8.100 / 60. 8.100\n",
        cpu_arch="x86_64",
    )
    info_b = parse_ffmpeg_version_output(
        "ffmpeg version 8.0.2\nconfiguration: --enable-gpl\nlibavutil 60. 8.100 / 60. 8.100\n",
        cpu_arch="x86_64",
    )
    assert compute_renderer_environment_sha256(info_a) != (
        compute_renderer_environment_sha256(info_b)
    )

    # Probe failure falls back to unknown + FFMPEG_VERSION_PROBE_FAILED warning
    def _fail_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("missing binary")

    monkeypatch.setattr(subprocess, "run", _fail_run)
    bad_info, warn = probe_ffmpeg_build_info("missing_ffmpeg")
    assert bad_info.version == "unknown"
    assert bad_info.licence_classification == "unknown"
    assert warn is not None and warn.code == "FFMPEG_VERSION_PROBE_FAILED"


# ---------------------------------------------------------------------------
# 2. Live Provenance, VFR Semantics, Mandatory Inputs & TOCTOU Protection
# ---------------------------------------------------------------------------
def test_build_verified_manifest_live_provenance_vfr_bgm_and_canonical_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_output_ffprobe_and_ffmpeg(monkeypatch, has_audio=True)

    orig_bytes = b"original-vfr-upload"
    norm_bytes = b"normalized-cfr-asset"
    bgm_a_bytes = b"bgm-alpha"
    bgm_b_bytes = b"bgm-beta"
    out_bytes = b"final-rendered-mp4-bytes"

    orig_file = tmp_path / "orig.mp4"
    norm_file = tmp_path / "norm.mp4"
    bgm_a = tmp_path / "bgm_a.wav"
    bgm_b = tmp_path / "bgm_b.wav"
    bgm_unused = tmp_path / "bgm_unused.wav"
    out_file = tmp_path / "out.mp4"
    for p, b in (
        (orig_file, orig_bytes),
        (norm_file, norm_bytes),
        (bgm_a, bgm_a_bytes),
        (bgm_b, bgm_b_bytes),
        (bgm_unused, b"unused"),
        (out_file, out_bytes),
    ):
        p.write_bytes(b)

    orig_h = _sha256_bytes(orig_bytes)
    norm_h = _sha256_bytes(norm_bytes)
    out_h = _sha256_bytes(out_bytes)

    tracks = [
        MusicTrackItem(
            track_id="t2",
            bgm_asset_id="bgm_b",
            volume_db=-18.0,
            duck_db=-12.0,
            attack_samples=2400,
            release_samples=14400,
        ),
        MusicTrackItem(
            track_id="t1",
            bgm_asset_id="bgm_a",
            volume_db=-18.0,
            duck_db=-12.0,
            attack_samples=2400,
            release_samples=14400,
        ),
        MusicTrackItem(
            track_id="t3",
            bgm_asset_id="bgm_a",  # duplicate reference -> deduplicated once in manifest
            volume_db=-15.0,
            duck_db=-10.0,
            attack_samples=2400,
            release_samples=14400,
        ),
    ]
    st = _make_state(sha256=orig_h, was_vfr=True, music_tracks=tracks)
    assets = RenderAssetMap(
        source_video_path=norm_file,
        bgm_asset_paths={"bgm_b": bgm_b, "bgm_a": bgm_a, "bgm_unused": bgm_unused},
        normalized_source_sha256=norm_h,
    )
    rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=48_000,
        av_sync_delta_frames=Fraction(0, 1),
    )
    ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=48_000,
        actual_decoded_pcm_samples=48_128,
        av_sync_delta_frames=Fraction(0, 1),
    )
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=orig_h,
    )
    cfg = RenderConfig()

    # VFR without original_source_path -> INHERITED_FROM_SOURCE_MEDIA
    res_inh = build_verified_manifest(
        st,
        assets,
        rr,
        ver,
        config=cfg,
        job_id="job_1",
        rights=rights,
        seed=7,
        cost_estimate_usd=0.0,
        created_at_utc="2026-11-21T12:00:00Z",
    )
    assert res_inh.ok is True and res_inh.manifest is not None
    m = res_inh.manifest
    assert m.source_provenance.original_sha256 == orig_h
    assert m.source_provenance.original_hash_verification == "INHERITED_FROM_SOURCE_MEDIA"
    assert m.source_provenance.normalized_sha256 == norm_h
    assert m.source_provenance.normalized_hash_verified_on_disk is True
    assert m.base_manifest.rights.source_media_sha256 == orig_h
    assert [a.asset_id for a in m.external_assets] == ["bgm_a", "bgm_b"]
    assert m.digests.output_sha256 == out_h
    assert m.output_artifact.size_bytes == len(out_bytes)

    # VFR with original_source_path -> VERIFIED_ON_DISK
    res_ver = build_verified_manifest(
        st,
        assets,
        rr,
        ver,
        config=cfg,
        job_id="job_2",
        rights=rights,
        seed=7,
        cost_estimate_usd=0.0,
        original_source_path=orig_file,
        timings_ms={"render_ms": 999},
        created_at_utc="2026-11-21T13:00:00Z",
    )
    assert res_ver.ok is True and res_ver.manifest is not None
    assert res_ver.manifest.source_provenance.original_hash_verification == "VERIFIED_ON_DISK"
    # render_spec_sha256 invariant across different job_id / timings_ms / created_at_utc
    assert res_ver.manifest.digests.render_spec_sha256 == m.digests.render_spec_sha256

    # Single canonical JSON policy + atomic write + Pydantic round-trip
    manifest_path = tmp_path / "manifest.json"
    wr = write_verified_manifest(m, manifest_path, assets=assets, video_output_path=out_file)
    assert wr.ok is True and wr.manifest_path == manifest_path
    disk_bytes = manifest_path.read_bytes()
    assert disk_bytes == canonical_json_bytes(m)
    assert disk_bytes.decode("utf-8") == serialize_verified_manifest(m)
    roundtripped = VerifiedRenderManifest.model_validate_json(disk_bytes)
    assert roundtripped == m


def test_fail_closed_gates_toctou_and_atomic_preservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_output_ffprobe_and_ffmpeg(monkeypatch, has_audio=False)
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(b"output-bytes")
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )
    ok_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=0,
        actual_decoded_pcm_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )

    # 1. Missing mandatory config / seed / cost / failed render / failed verification
    r_no_cfg = build_verified_manifest(
        st,
        assets,
        ok_rr,
        ok_ver,
        config=None,  # type: ignore[arg-type]
        job_id="j1",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert r_no_cfg.ok is False and r_no_cfg.error is not None
    assert r_no_cfg.error.details["reason"] == "missing_required_render_config"

    r_no_seed = build_verified_manifest(
        st,
        assets,
        ok_rr,
        ok_ver,
        config=cfg,
        job_id="j1",
        rights=rights,
        seed=None,  # type: ignore[arg-type]
        cost_estimate_usd=0.0,
    )
    assert r_no_seed.ok is False and r_no_seed.error is not None
    assert r_no_seed.error.details["reason"] == "missing_required_seed"

    r_no_cost = build_verified_manifest(
        st,
        assets,
        ok_rr,
        ok_ver,
        config=cfg,
        job_id="j1",
        rights=rights,
        seed=1,
        cost_estimate_usd=None,  # type: ignore[arg-type]
    )
    assert r_no_cost.ok is False and r_no_cost.error is not None
    assert r_no_cost.error.details["reason"] == "missing_required_cost_estimate"

    failed_rr = RenderResult(
        ok=False,
        output_path=None,
        timeline_hash=st.timeline_hash,
        error=ErrorDetail(code=ErrorCode.RENDER_FAILED, message="boom", retryable=False),
    )
    assert (
        build_verified_manifest(
            st,
            assets,
            failed_rr,
            ok_ver,
            config=cfg,
            job_id="j1",
            rights=rights,
            seed=1,
            cost_estimate_usd=0.0,
        ).ok
        is False
    )

    failed_ver = PostRenderVerification(
        ok=False,
        error=ErrorDetail(code=ErrorCode.RENDER_SYNC_FAILED, message="drift", retryable=False),
    )
    assert (
        build_verified_manifest(
            st,
            assets,
            ok_rr,
            failed_ver,
            config=cfg,
            job_id="j1",
            rights=rights,
            seed=1,
            cost_estimate_usd=0.0,
        ).ok
        is False
    )

    # 2. Symlink output file rejected via O_NOFOLLOW
    sym_out = tmp_path / "sym_out.mp4"
    sym_out.symlink_to(out_file)
    sym_rr = RenderResult(ok=True, output_path=sym_out, timeline_hash=st.timeline_hash)
    res_sym = build_verified_manifest(
        st,
        assets,
        sym_rr,
        ok_ver,
        config=cfg,
        job_id="j1",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res_sym.ok is False and res_sym.error is not None
    assert res_sym.error.details["reason"] == "output_file_is_symlink"

    # 3. Output sharing inode (hardlink) with source rejected
    hl_out = tmp_path / "hl_out.mp4"
    os.link(src_file, hl_out)
    hl_rr = RenderResult(ok=True, output_path=hl_out, timeline_hash=st.timeline_hash)
    res_hl = build_verified_manifest(
        st,
        assets,
        hl_rr,
        ok_ver,
        config=cfg,
        job_id="j1",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res_hl.ok is False and res_hl.error is not None
    assert res_hl.error.details["reason"] == "output_shares_input_inode"

    # 4. Atomic write failure preserves pre-existing valid manifest.json
    good_res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        ok_ver,
        config=cfg,
        job_id="j1",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
        created_at_utc="2026-11-21T12:00:00Z",
    )
    assert good_res.ok is True and good_res.manifest is not None
    manifest_path = tmp_path / "manifest.json"
    sentinel = b'{"existing":"valid"}'
    manifest_path.write_bytes(sentinel)

    def _boom_replace(src: object, dst: object) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    wr_fail = write_verified_manifest(good_res.manifest, manifest_path)
    assert wr_fail.ok is False and wr_fail.error is not None
    assert wr_fail.error.code == ErrorCode.STORAGE_ERROR
    assert manifest_path.read_bytes() == sentinel
    assert list(tmp_path.glob(".incubrix-manifest.*.tmp.json")) == []


def test_cross_field_model_invariants_reject_inconsistent_manifest() -> None:
    h1 = _sha256_bytes(b"1")
    h2 = _sha256_bytes(b"2")
    base = OutputManifest(
        project_id="proj_1",
        job_id="job_1",
        timeline_hash=h1,
        providers=[
            ProviderVersionInfo(
                stage="renderer",
                provider="ffmpeg",
                model_id="h264",
                version="8.0.1",
                licence="GPL-2.0-or-later",
            )
        ],
        settings={},
        seed=0,
        timings_ms={},
        cost_estimate_usd=0.0,
        warnings=[],
        rights=RightsInfo(
            commercial_use_verified=True, ai_generated_media=False, source_media_sha256=h1
        ),
    )
    prov = SourceProvenance(
        media_id="m1",
        original_sha256=h1,
        original_hash_verification="VERIFIED_ON_DISK",
        was_vfr=False,
        normalized_sha256=None,
        normalized_hash_verified_on_disk=False,
    )
    art = OutputArtifactInfo(
        sha256=h2,
        size_bytes=100,
        width=640,
        height=360,
        fps="30/1",
        duration_frames=30,
        has_audio=False,
        duration_samples=0,
        decoded_pcm_samples=0,
        video_codec="h264",
        pixel_format="yuv420p",
    )
    ver = VerificationSummary(
        verified=True,
        cfr_verified=True,
        actual_duration_frames=30,
        actual_duration_samples=0,
        actual_decoded_pcm_samples=0,
        av_sync_delta_frames="0/1",
    )
    meta = ManifestCreationMetadata(
        created_at_utc="2026-11-21T12:00:00Z",
        ffmpeg_version="8.0.1",
        ffmpeg_licence_classification="GPL-2.0-or-later",
        cpu_arch="x86_64",
    )
    # Mismatched output_sha256 in digests vs output_artifact MUST fail validation
    with pytest.raises(ValueError, match="digests.output_sha256"):
        VerifiedRenderManifest(
            base_manifest=base,
            source_provenance=prov,
            external_assets=[],
            output_artifact=art,
            verification=ver,
            creation_metadata=meta,
            digests=ManifestDigests(
                render_spec_sha256=h1,
                renderer_environment_sha256=h1,
                output_sha256=h1,
            ),
        )
    # Audio fields present when has_audio=False MUST fail validation
    with pytest.raises(ValueError, match="has_audio is False"):
        OutputArtifactInfo(
            sha256=h2,
            size_bytes=100,
            width=640,
            height=360,
            fps="30/1",
            duration_frames=30,
            has_audio=False,
            audio_codec="aac",
            duration_samples=0,
            video_codec="h264",
            pixel_format="yuv420p",
        )


# ---------------------------------------------------------------------------
# 3. Corrective Audit Tests: Verification Binding & Cost Estimate Validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "invalid_cost",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.01,
        -100.0,
    ],
)
def test_cost_estimate_non_finite_or_negative_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_cost: float,
) -> None:
    _mock_output_ffprobe_and_ffmpeg(monkeypatch, has_audio=False)
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(b"output-bytes")
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )
    ok_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=0,
        actual_decoded_pcm_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )

    res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        ok_ver,
        config=cfg,
        job_id="j_cost",
        rights=rights,
        seed=1,
        cost_estimate_usd=invalid_cost,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.details.get("reason") == "invalid_cost_estimate"


def test_verification_binding_mismatched_duration_frames_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale verification object from another render with different frame count is rejected."""
    _mock_output_ffprobe_and_ffmpeg(monkeypatch, has_audio=False, duration_frames=30)
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(b"output-bytes")
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )
    # Stale verification claims 60 frames, but output actually has 30 frames
    stale_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=60,
        actual_duration_samples=0,
        actual_decoded_pcm_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )

    res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        stale_ver,
        config=cfg,
        job_id="j_bind_frames",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.details.get("reason") == "verification_output_mismatch"


def test_verification_binding_mismatched_duration_samples_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale verification object with mismatched sample count is rejected."""
    _mock_output_ffprobe_and_ffmpeg(
        monkeypatch,
        has_audio=True,
        duration_frames=30,
        sample_rate="48000",
        decoded_pcm_samples=48_128,
    )
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(b"output-bytes")
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=True)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=48_000,
        av_sync_delta_frames=Fraction(0, 1),
    )
    # Stale verification claims 96_000 samples, but output actually has 48_000 samples
    stale_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=96_000,
        actual_decoded_pcm_samples=48_128,
        av_sync_delta_frames=Fraction(0, 1),
    )

    res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        stale_ver,
        config=cfg,
        job_id="j_bind_samples",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.details.get("reason") == "verification_output_mismatch"


def test_verification_binding_fresh_verification_failure_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the output file fails fresh verification on disk, manifest build fails closed."""
    # Mock returns 0 frames which does not match expected 30 frames
    _mock_output_ffprobe_and_ffmpeg(monkeypatch, has_audio=False, duration_frames=0)
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(b"output-bytes")
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )
    claimed_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=0,
        actual_decoded_pcm_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )

    res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        claimed_ver,
        config=cfg,
        job_id="j_fail_ver",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.details.get("reason") == "fresh_verification_failed"


def test_verification_binding_identical_durations_mismatched_pcm_samples_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale verification with identical frame and sample durations but differing PCM samples is rejected."""
    _mock_output_ffprobe_and_ffmpeg(
        monkeypatch,
        has_audio=True,
        duration_frames=30,
        sample_rate="48000",
        decoded_pcm_samples=48_128,
    )
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(b"output-bytes")
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=True)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=48_000,
        av_sync_delta_frames=Fraction(0, 1),
    )
    # Stale verification has IDENTICAL duration_frames (30) and duration_samples (48_000),
    # but claims 48_000 decoded PCM samples (whereas output actually decoded 48_128 samples).
    stale_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=48_000,
        actual_decoded_pcm_samples=48_000,
        av_sync_delta_frames=Fraction(0, 1),
    )

    res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        stale_ver,
        config=cfg,
        job_id="j_bind_pcm",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.details.get("reason") == "verification_output_mismatch"
    assert res.error.details.get("supplied_decoded_pcm_samples") == 48_000
    assert res.error.details.get("fresh_decoded_pcm_samples") == 48_128


def test_verification_binding_identical_durations_mismatched_av_sync_delta_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale verification with identical frame/sample/PCM counts but differing A/V sync delta is rejected."""
    _mock_output_ffprobe_and_ffmpeg(
        monkeypatch,
        has_audio=True,
        duration_frames=30,
        sample_rate="48000",
        decoded_pcm_samples=48_128,
    )
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(b"output-bytes")
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=True)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=48_000,
        av_sync_delta_frames=Fraction(0, 1),
    )
    # Stale verification has identical frames (30), samples (48_000), and PCM samples (48_128),
    # but claims av_sync_delta_frames = 1/30 (vs fresh 0/1).
    stale_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=48_000,
        actual_decoded_pcm_samples=48_128,
        av_sync_delta_frames=Fraction(1, 30),
    )

    res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        stale_ver,
        config=cfg,
        job_id="j_bind_sync",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.details.get("reason") == "verification_output_mismatch"
    assert res.error.details.get("supplied_av_sync_delta_frames") == "1/30"
    assert res.error.details.get("fresh_av_sync_delta_frames") == "0/1"


def test_output_mutation_during_fresh_verification_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Output content tampering during fresh verification is caught by post-verification re-hashing."""
    _mock_output_ffprobe_and_ffmpeg(monkeypatch, has_audio=False, duration_frames=30)
    src_file = tmp_path / "src.mp4"
    out_file = tmp_path / "out.mp4"
    src_bytes = b"source-bytes"
    out_initial_bytes = b"initial-rendered-mp4-payload-bytes"
    src_file.write_bytes(src_bytes)
    out_file.write_bytes(out_initial_bytes)
    src_h = _sha256_bytes(src_bytes)
    st = _make_state(sha256=src_h, has_audio=False)
    assets = RenderAssetMap(source_video_path=src_file)
    rights = RightsInfo(
        commercial_use_verified=True,
        ai_generated_media=False,
        source_media_sha256=src_h,
    )
    cfg = RenderConfig()
    ok_rr = RenderResult(
        ok=True,
        output_path=out_file,
        timeline_hash=st.timeline_hash,
        actual_duration_frames=30,
        actual_duration_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )
    ok_ver = PostRenderVerification(
        ok=True,
        actual_duration_frames=30,
        actual_duration_samples=0,
        actual_decoded_pcm_samples=0,
        av_sync_delta_frames=Fraction(0, 1),
    )

    real_verify = manifest_mod.verify_rendered_output

    def _mutating_verify(
        path: Path, state: TimelineState, *, config: RenderConfig | None = None
    ) -> PostRenderVerification:
        # Mutate the output file on disk during verification:
        # Write tampered content of the EXACT same length so size_bytes does not change!
        # This proves that re-hashing via SHA-256 specifically detects content mutation.
        assert len(b"tampered-mutated-mp4-payload-bytes") == len(out_initial_bytes)
        path.write_bytes(b"tampered-mutated-mp4-payload-bytes")
        return real_verify(path, state, config=config)

    monkeypatch.setattr(manifest_mod, "verify_rendered_output", _mutating_verify)

    res = build_verified_manifest(
        st,
        assets,
        ok_rr,
        ok_ver,
        config=cfg,
        job_id="j_tamper_out",
        rights=rights,
        seed=1,
        cost_estimate_usd=0.0,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.details.get("reason") == "output_file_changed_during_hashing"
    assert res.error.details.get("initial_sha256") != res.error.details.get("post_sha256")
