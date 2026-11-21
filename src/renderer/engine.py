"""End-to-end deterministic FFmpeg rendering engine (M5.2 — Option C2).

Orchestrates:
1. Destination safety checks (rejects directory/symlink outputs, input collisions) and
   per-destination non-blocking advisory locking (`fcntl.flock`) so concurrent renders
   targeting the same path fail fast (`output_path_locked`, `retryable=True`).
2. Authoritative source probing (`probe_source_media`: SHA-256 provenance, CFR cadence,
   stream structure, dimensions, fps, frame count, and audio metadata).
3. Option C2 exact M4 frame selection (`build_segment_frame_plan` + streaming rawvideo
   decode into FFmpeg encoder stdin) paired with M5.1 ASS subtitles and audio filtergraph.
4. Same-filesystem temp staging (`.incubrix-render.<pid>.*.tmp.mp4`), post-render
   verification (`verify_rendered_output`), TOCTOU pre-commit inode re-check under lock,
   `fsync`, and POSIX atomic `os.replace()`.
5. Guaranteed `finally` cleanup of temporary files so failed, cancelled, or timed-out
   renders never destroy an existing destination file.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

from renderer.ffmpeg_runner import ProgressUpdate, run_ffmpeg
from renderer.filtergraph import build_filtergraph_plan, validate_output_path_safety
from renderer.frame_selector import build_segment_frame_plan, stream_selected_frames_to_pipe
from renderer.models import RenderAssetMap, RenderConfig, RenderResult
from renderer.probe import probe_source_media
from renderer.verify import verify_rendered_output
from shared.contracts import ErrorCode, ErrorDetail, TimelineState, WarningItem


def _err(
    code: ErrorCode,
    message: str,
    *,
    retryable: bool = False,
    **details: object,
) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, retryable=retryable, details=dict(details))


def _stat_dev_ino(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


def _lstat_dev_ino(path: Path) -> tuple[int, int] | None:
    try:
        st = os.lstat(path)
        return (st.st_dev, st.st_ino)
    except OSError:
        return None


def _check_toctou_inode_collision(assets: RenderAssetMap, target_path: Path) -> ErrorDetail | None:
    """Re-verify under the destination lock that `target_path` shares no inode with any input."""
    if target_path.is_symlink():
        return _err(
            ErrorCode.INVALID_REQUEST,
            f"Render output_path must not be a symlink: {target_path}",
            output_path=str(target_path),
            reason="output_is_symlink",
        )
    target_id = _lstat_dev_ino(target_path)
    if target_id is None:
        return None
    src_id = _stat_dev_ino(assets.source_video_path)
    if src_id is not None and target_id == src_id:
        return _err(
            ErrorCode.INVALID_REQUEST,
            "Render output_path shares an inode with source_video_path.",
            output_path=str(target_path),
            reason="output_overwrites_source",
        )
    for asset_id, bgm_path in assets.bgm_asset_paths.items():
        bgm_id = _stat_dev_ino(bgm_path)
        if bgm_id is not None and target_id == bgm_id:
            return _err(
                ErrorCode.INVALID_REQUEST,
                f"Render output_path shares an inode with BGM asset '{asset_id}'.",
                output_path=str(target_path),
                bgm_asset_id=asset_id,
                reason="output_overwrites_bgm",
            )
    return None


def _fsync_file(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _build_encoder_argv(
    *,
    state: TimelineState,
    cfg: RenderConfig,
    input_paths: tuple[Path, ...],
    filter_script_path: Path,
    staged_output_path: Path,
) -> list[str]:
    fps = state.source.fps
    argv = [
        cfg.ffmpeg_bin,
        "-y",
        "-nostdin",
        "-v",
        "warning",
        "-progress",
        "pipe:1",
        "-nostats",
        # Input 0: Option C2 exact M4 rawvideo stream
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        f"{state.source.width}x{state.source.height}",
        "-r",
        f"{fps.num}/{fps.den}",
        "-i",
        "pipe:0",
    ]

    # Remaining inputs from external_pipe plan:
    # - When has_audio=True: input_paths[0] is source_video_path (audio), input_paths[1:] are BGM
    # - When has_audio=False: input_paths is empty
    if state.source.has_audio and input_paths:
        argv.extend(["-i", str(input_paths[0])])
        for bgm_path in input_paths[1:]:
            if cfg.loop_bgm:
                argv.extend(["-stream_loop", "-1"])
            argv.extend(["-i", str(bgm_path)])

    argv.extend(
        [
            "-filter_complex_script",
            str(filter_script_path),
            "-map",
            "[v_out]",
            "-c:v",
            cfg.video_codec,
            "-crf",
            str(cfg.video_crf),
            "-preset",
            cfg.video_preset,
            "-pix_fmt",
            cfg.pixel_format,
        ]
    )

    if state.source.has_audio:
        argv.extend(
            [
                "-map",
                "[a_out]",
                "-c:a",
                cfg.audio_codec,
                "-b:a",
                cfg.audio_bitrate,
                "-ac",
                str(cfg.audio_channels),
                "-ar",
                str(state.source.sample_rate),
            ]
        )
    else:
        argv.append("-an")

    if cfg.deterministic_metadata:
        argv.extend(
            [
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:v",
                "+bitexact",
                "-flags:a",
                "+bitexact",
            ]
        )

    argv.extend(["-movflags", "+faststart", str(staged_output_path)])
    return argv


def render_timeline(
    state: TimelineState,
    assets: RenderAssetMap,
    output_path: Path | str,
    *,
    config: RenderConfig | None = None,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[ProgressUpdate], None] | None = None,
) -> RenderResult:
    """Render a validated `TimelineState` to `output_path` atomically using Option C2."""
    if not isinstance(state, TimelineState):
        raise TypeError(f"Expected TimelineState, got {type(state).__name__}.")
    if not isinstance(assets, RenderAssetMap):
        raise TypeError(f"Expected RenderAssetMap, got {type(assets).__name__}.")

    cfg = config if config is not None else RenderConfig()
    out_path = Path(output_path)

    if out_path.is_dir():
        return RenderResult(
            ok=False,
            output_path=None,
            timeline_hash=state.timeline_hash,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"Render output_path is an existing directory: {out_path}",
                output_path=str(out_path),
                reason="output_is_directory",
            ),
        )
    if out_path.is_symlink():
        return RenderResult(
            ok=False,
            output_path=None,
            timeline_hash=state.timeline_hash,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"Render output_path must not be a symlink: {out_path}",
                output_path=str(out_path),
                reason="output_is_symlink",
            ),
        )

    path_err = validate_output_path_safety(assets, out_path)
    if path_err is not None:
        return RenderResult(
            ok=False,
            output_path=None,
            timeline_hash=state.timeline_hash,
            error=path_err,
        )

    parent_dir = out_path.parent.resolve()
    if not parent_dir.is_dir():
        return RenderResult(
            ok=False,
            output_path=None,
            timeline_hash=state.timeline_hash,
            error=_err(
                ErrorCode.INVALID_REQUEST,
                f"Output parent directory does not exist: {parent_dir}",
                output_path=str(out_path),
                reason="output_parent_missing",
            ),
        )

    target_path = parent_dir / out_path.name
    lock_path = parent_dir / f".{out_path.name}.render.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return RenderResult(
                ok=False,
                output_path=None,
                timeline_hash=state.timeline_hash,
                error=_err(
                    ErrorCode.INVALID_REQUEST,
                    f"Another render is already in progress for destination: {target_path}",
                    retryable=True,
                    output_path=str(target_path),
                    reason="output_path_locked",
                ),
            )

        return _render_under_lock(
            state=state,
            assets=assets,
            target_path=target_path,
            parent_dir=parent_dir,
            cfg=cfg,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(lock_fd)


def _render_under_lock(
    *,
    state: TimelineState,
    assets: RenderAssetMap,
    target_path: Path,
    parent_dir: Path,
    cfg: RenderConfig,
    cancel_event: threading.Event | None,
    progress_callback: Callable[[ProgressUpdate], None] | None,
) -> RenderResult:
    warnings: list[WarningItem] = []

    if cancel_event is not None and cancel_event.is_set():
        return RenderResult(
            ok=False,
            output_path=None,
            timeline_hash=state.timeline_hash,
            error=_err(
                ErrorCode.RENDER_FAILED,
                "Render cancelled before probing.",
                reason="render_cancelled",
            ),
        )

    probe = probe_source_media(state.source, assets, config=cfg)
    warnings.extend(probe.warnings)
    if not probe.ok:
        return RenderResult(
            ok=False,
            output_path=None,
            timeline_hash=state.timeline_hash,
            warnings=tuple(warnings),
            error=probe.error,
        )

    work_dir = Path(tempfile.mkdtemp(prefix=f".incubrix-work.{os.getpid()}.", dir=str(parent_dir)))
    staged_path = parent_dir / f".incubrix-render.{os.getpid()}.{uuid.uuid4().hex}.tmp.mp4"
    committed = False

    try:
        ass_path = work_dir / "subtitles.ass"
        plan = build_filtergraph_plan(
            state,
            assets,
            target_path,
            config=cfg,
            ass_path_placeholder=str(ass_path),
            video_mode="external_pipe",
        )
        warnings.extend(plan.warnings)
        if not plan.ok:
            return RenderResult(
                ok=False,
                output_path=None,
                timeline_hash=state.timeline_hash,
                warnings=tuple(warnings),
                error=plan.error,
            )

        if plan.ass_subtitle_text is not None:
            ass_path.write_text(plan.ass_subtitle_text, encoding="utf-8")

        filter_script_path = work_dir / "filtergraph.txt"
        filter_script_path.write_text(plan.filter_script, encoding="utf-8")

        segment_plans = build_segment_frame_plan(state.projection)
        argv = _build_encoder_argv(
            state=state,
            cfg=cfg,
            input_paths=plan.input_paths,
            filter_script_path=filter_script_path,
            staged_output_path=staged_path,
        )

        def _feed_frames(stdin_pipe: object) -> None:
            stream_selected_frames_to_pipe(
                ffmpeg_bin=cfg.ffmpeg_bin,
                source_path=assets.source_video_path,
                width=state.source.width,
                height=state.source.height,
                segment_plans=segment_plans,
                encoder_stdin=stdin_pipe,  # type: ignore[arg-type]
                cancel_event=cancel_event,
            )

        run_res = run_ffmpeg(
            argv,
            stdin_feeder=_feed_frames,
            timeout_seconds=cfg.timeout_seconds,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
        if not run_res.ok:
            return RenderResult(
                ok=False,
                output_path=None,
                timeline_hash=state.timeline_hash,
                warnings=tuple(warnings),
                error=run_res.error,
            )

        ver = verify_rendered_output(staged_path, state, config=cfg)
        warnings.extend(ver.warnings)
        if not ver.ok:
            return RenderResult(
                ok=False,
                output_path=None,
                timeline_hash=state.timeline_hash,
                actual_duration_frames=ver.actual_duration_frames,
                actual_duration_samples=ver.actual_duration_samples,
                av_sync_delta_frames=ver.av_sync_delta_frames,
                warnings=tuple(warnings),
                error=ver.error,
            )

        if cancel_event is not None and cancel_event.is_set():
            return RenderResult(
                ok=False,
                output_path=None,
                timeline_hash=state.timeline_hash,
                warnings=tuple(warnings),
                error=_err(
                    ErrorCode.RENDER_FAILED,
                    "Render cancelled prior to atomic commit.",
                    reason="render_cancelled",
                ),
            )

        # TOCTOU pre-commit inode re-check under the destination lock
        toctou_err = _check_toctou_inode_collision(assets, target_path)
        if toctou_err is not None:
            return RenderResult(
                ok=False,
                output_path=None,
                timeline_hash=state.timeline_hash,
                warnings=tuple(warnings),
                error=toctou_err,
            )

        _fsync_file(staged_path)
        os.replace(staged_path, target_path)
        committed = True
        _fsync_dir(parent_dir)

        return RenderResult(
            ok=True,
            output_path=target_path,
            timeline_hash=state.timeline_hash,
            actual_duration_frames=ver.actual_duration_frames,
            actual_duration_samples=ver.actual_duration_samples,
            av_sync_delta_frames=ver.av_sync_delta_frames,
            warnings=tuple(warnings),
            error=None,
        )
    finally:
        if not committed and staged_path.exists():
            try:
                staged_path.unlink()
            except OSError:
                pass
        shutil.rmtree(work_dir, ignore_errors=True)
