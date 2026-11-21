"""M5 FFmpeg Rendering Engine — Planning, Probe, Option C2 Execution & Verification."""

from renderer.engine import render_timeline
from renderer.ffmpeg_runner import (
    FFmpegRunResult,
    ProgressUpdate,
    run_ffmpeg,
    terminate_process_group,
)
from renderer.filtergraph import (
    build_filtergraph_plan,
    partition_audio_effects,
    validate_output_path_safety,
)
from renderer.frame_selector import (
    SegmentFramePlan,
    build_segment_frame_plan,
    stream_selected_frames_to_pipe,
)
from renderer.models import (
    AudioEffectSpan,
    FilterGraphPlan,
    ProbeResult,
    RenderAssetMap,
    RenderConfig,
    RenderResult,
)
from renderer.probe import (
    compute_file_sha256,
    probe_source_media,
    verify_cfr_timestamps,
    verify_source_asset_hash,
)
from renderer.subtitles import (
    build_ass_subtitles,
    format_ass_timestamp,
    frame_to_ass_centiseconds,
)
from renderer.verify import (
    PostRenderVerification,
    verify_audio_sample_bounds,
    verify_rendered_output,
)

__all__ = [
    "AudioEffectSpan",
    "FFmpegRunResult",
    "FilterGraphPlan",
    "PostRenderVerification",
    "ProbeResult",
    "ProgressUpdate",
    "RenderAssetMap",
    "RenderConfig",
    "RenderResult",
    "SegmentFramePlan",
    "build_ass_subtitles",
    "build_filtergraph_plan",
    "build_segment_frame_plan",
    "compute_file_sha256",
    "format_ass_timestamp",
    "frame_to_ass_centiseconds",
    "partition_audio_effects",
    "probe_source_media",
    "render_timeline",
    "run_ffmpeg",
    "stream_selected_frames_to_pipe",
    "terminate_process_group",
    "validate_output_path_safety",
    "verify_audio_sample_bounds",
    "verify_cfr_timestamps",
    "verify_rendered_output",
    "verify_source_asset_hash",
]
