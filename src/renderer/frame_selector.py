"""Exact M4-driven video frame selector (Option C2) using streaming FFmpeg rawvideo decode.

Design:
- Calls `timeline.projection.map_presentation_frame_to_source(projection, pres_frame)` for
  every presentation frame in `[0, projection.duration_frames)` so rendered source-frame
  identity matches M4 by construction across all rational frame rates, rational speeds,
  elided zero-frame segments, repeated frames (`speed < 1`), and reordered/duplicated
  segments.
- Zero additional Python dependencies (uses stdlib `subprocess` + existing `ffmpeg`).
- O(1) frame memory: holds at most one decoded `yuv420p` frame buffer (`width * height * 3 // 2`
  bytes, ~3.1 MB at 1080p) at a time.
- Uses a single sequential FFmpeg decode pass when segments are monotonically non-overlapping,
  and opens a targeted segment decoder (`trim=start_frame=a:end_frame=b`) whenever a segment
  rewinds or duplicates earlier source frames.
"""

from __future__ import annotations

import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from renderer.ffmpeg_runner import terminate_process_group
from shared.contracts import TimelineProjection
from timeline.projection import map_presentation_frame_to_source


@dataclass(frozen=True)
class SegmentFramePlan:
    """Exact M4 source-frame selection plan for a single ProjectedSegment."""

    segment_instance_id: str
    src_start_frame: int
    src_end_frame: int
    pres_start_frame: int
    pres_end_frame: int
    selected_src_frames: tuple[int, ...]


def build_segment_frame_plan(projection: TimelineProjection) -> tuple[SegmentFramePlan, ...]:
    """Compute exact M4 source-frame indices for every projected presentation frame."""
    plans: list[SegmentFramePlan] = []
    for seg in projection.segments:
        selected = tuple(
            map_presentation_frame_to_source(projection, pres_f).src_frame
            for pres_f in range(seg.pres_frames.start_frame, seg.pres_frames.end_frame)
        )
        plans.append(
            SegmentFramePlan(
                segment_instance_id=seg.segment_instance_id,
                src_start_frame=seg.src_frames.start_frame,
                src_end_frame=seg.src_frames.end_frame,
                pres_start_frame=seg.pres_frames.start_frame,
                pres_end_frame=seg.pres_frames.end_frame,
                selected_src_frames=selected,
            )
        )
    return tuple(plans)


def _read_exact_frame(stream: BinaryIO, frame_bytes: int) -> bytes | None:
    """Read exactly `frame_bytes` from a binary pipe; return None on clean EOF."""
    buf = bytearray(frame_bytes)
    view = memoryview(buf)
    offset = 0
    while offset < frame_bytes:
        chunk = stream.read(frame_bytes - offset)
        if not chunk:
            if offset == 0:
                return None
            raise RuntimeError(
                f"Truncated rawvideo frame from FFmpeg decoder: expected {frame_bytes} bytes, "
                f"got {offset}."
            )
        n = len(chunk)
        view[offset : offset + n] = chunk
        offset += n
    return bytes(buf)


def _spawn_decoder(
    ffmpeg_bin: str,
    source_path: Path,
    *,
    video_stream_index: int | None,
    trim_range: tuple[int, int] | None = None,
) -> tuple[subprocess.Popen[bytes], deque[str], threading.Thread]:
    map_spec = f"0:{video_stream_index}" if video_stream_index is not None else "0:v:0"
    argv = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(source_path),
        "-map",
        map_spec,
    ]
    if trim_range is not None:
        start_f, end_f = trim_range
        argv.extend(["-vf", f"trim=start_frame={start_f}:end_frame={end_f},setpts=PTS-STARTPTS"])
    argv.extend(
        [
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ]
    )
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stderr is not None
    stderr_ring: deque[str] = deque(maxlen=200)

    def _drain_stderr() -> None:
        try:
            assert proc.stderr is not None
            for raw_line in proc.stderr:
                stderr_ring.append(raw_line.decode("utf-8", errors="replace").rstrip("\r\n"))
        except (OSError, ValueError):
            pass

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()
    return proc, stderr_ring, t_err


def _close_decoder(
    proc: subprocess.Popen[bytes] | None,
    t_err: threading.Thread | None = None,
) -> None:
    if proc is None:
        return
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            pass
    if proc.poll() is None:
        terminate_process_group(proc, grace_seconds=1.0)
    else:
        proc.wait()
    if t_err is not None:
        t_err.join(timeout=1.0)
    if proc.stderr is not None:
        try:
            proc.stderr.close()
        except OSError:
            pass
    if proc.poll() is None:
        terminate_process_group(proc, grace_seconds=1.0)
    else:
        proc.wait()


def _is_monotonic_non_overlapping(plans: tuple[SegmentFramePlan, ...]) -> bool:
    prev_end = -1
    for plan in plans:
        if plan.src_start_frame < prev_end:
            return False
        prev_end = plan.src_end_frame
    return True


def stream_selected_frames_to_pipe(
    *,
    ffmpeg_bin: str,
    source_path: Path,
    width: int,
    height: int,
    segment_plans: tuple[SegmentFramePlan, ...],
    encoder_stdin: BinaryIO,
    video_stream_index: int | None = None,
    cancel_event: threading.Event | None = None,
) -> int:
    """Decode source video and write exact M4-selected `yuv420p` frames into `encoder_stdin`.

    Returns the exact number of presentation frames written. Closes `encoder_stdin` on exit.
    """
    if width <= 0 or height <= 0 or width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"yuv420p requires positive even dimensions, got {width}x{height}.")
    frame_bytes = width * height * 3 // 2
    emitted = 0

    try:
        if _is_monotonic_non_overlapping(segment_plans):
            emitted = _stream_single_pass(
                ffmpeg_bin=ffmpeg_bin,
                source_path=source_path,
                frame_bytes=frame_bytes,
                segment_plans=segment_plans,
                encoder_stdin=encoder_stdin,
                video_stream_index=video_stream_index,
                cancel_event=cancel_event,
            )
        else:
            emitted = _stream_per_segment(
                ffmpeg_bin=ffmpeg_bin,
                source_path=source_path,
                frame_bytes=frame_bytes,
                segment_plans=segment_plans,
                encoder_stdin=encoder_stdin,
                video_stream_index=video_stream_index,
                cancel_event=cancel_event,
            )
    finally:
        try:
            encoder_stdin.flush()
        except OSError:
            pass
        try:
            encoder_stdin.close()
        except OSError:
            pass

    return emitted


def _stream_single_pass(
    *,
    ffmpeg_bin: str,
    source_path: Path,
    frame_bytes: int,
    segment_plans: tuple[SegmentFramePlan, ...],
    encoder_stdin: BinaryIO,
    video_stream_index: int | None,
    cancel_event: threading.Event | None,
) -> int:
    """Single-pass sequential decode for monotonically ordered, non-overlapping segments."""
    proc, stderr_ring, t_err = _spawn_decoder(
        ffmpeg_bin, source_path, video_stream_index=video_stream_index
    )
    assert proc.stdout is not None
    emitted = 0
    current_idx = -1
    current_buf: bytes | None = None

    t_cancel: threading.Thread | None = None
    if cancel_event is not None:

        def _watch_cancel() -> None:
            assert cancel_event is not None
            cancel_event.wait()
            if cancel_event.is_set():
                terminate_process_group(proc, grace_seconds=0.5)

        t_cancel = threading.Thread(target=_watch_cancel, daemon=True)
        t_cancel.start()

    try:
        for plan in segment_plans:
            for target_src in plan.selected_src_frames:
                if cancel_event is not None and cancel_event.is_set():
                    return emitted
                while current_idx < target_src:
                    if cancel_event is not None and cancel_event.is_set():
                        return emitted
                    frame = _read_exact_frame(proc.stdout, frame_bytes)
                    if frame is None:
                        if cancel_event is not None and cancel_event.is_set():
                            return emitted
                        diag = "\n".join(stderr_ring)[-1000:]
                        raise RuntimeError(
                            f"Source video ended prematurely before frame {target_src} "
                            f"(last decoded frame: {current_idx}). "
                            f"FFmpeg stderr diagnostics: {diag}"
                        )
                    current_idx += 1
                    current_buf = frame
                assert current_buf is not None
                encoder_stdin.write(current_buf)
                emitted += 1
    finally:
        _close_decoder(proc, t_err)
        if t_cancel is not None:
            t_cancel.join(timeout=1.0)

    return emitted


def _stream_per_segment(
    *,
    ffmpeg_bin: str,
    source_path: Path,
    frame_bytes: int,
    segment_plans: tuple[SegmentFramePlan, ...],
    encoder_stdin: BinaryIO,
    video_stream_index: int | None,
    cancel_event: threading.Event | None,
) -> int:
    """Per-segment bounded decode supporting arbitrary reordering and duplication."""
    emitted = 0
    for plan in segment_plans:
        if cancel_event is not None and cancel_event.is_set():
            return emitted
        proc, stderr_ring, t_err = _spawn_decoder(
            ffmpeg_bin,
            source_path,
            video_stream_index=video_stream_index,
            trim_range=(plan.src_start_frame, plan.src_end_frame),
        )
        assert proc.stdout is not None
        local_idx = -1
        current_buf: bytes | None = None

        t_cancel: threading.Thread | None = None
        if cancel_event is not None:

            def _watch_cancel_multi(p: subprocess.Popen[bytes] = proc) -> None:
                assert cancel_event is not None
                cancel_event.wait()
                if cancel_event.is_set():
                    terminate_process_group(p, grace_seconds=0.5)

            t_cancel = threading.Thread(target=_watch_cancel_multi, daemon=True)
            t_cancel.start()

        try:
            for target_src in plan.selected_src_frames:
                if cancel_event is not None and cancel_event.is_set():
                    return emitted
                target_local = target_src - plan.src_start_frame
                while local_idx < target_local:
                    if cancel_event is not None and cancel_event.is_set():
                        return emitted
                    frame = _read_exact_frame(proc.stdout, frame_bytes)
                    if frame is None:
                        if cancel_event is not None and cancel_event.is_set():
                            return emitted
                        diag = "\n".join(stderr_ring)[-1000:]
                        raise RuntimeError(
                            f"Segment '{plan.segment_instance_id}' ended prematurely before "
                            f"source frame {target_src}. "
                            f"FFmpeg stderr diagnostics: {diag}"
                        )
                    local_idx += 1
                    current_buf = frame
                assert current_buf is not None
                encoder_stdin.write(current_buf)
                emitted += 1
        finally:
            _close_decoder(proc, t_err)
            if t_cancel is not None:
                t_cancel.join(timeout=1.0)
    return emitted
